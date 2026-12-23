"""Start two vLLM servers inside a Slurm allocation and run one target model."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .config import DEFAULT_CONFIG, ROLES, load_config, select
from .run import main as run_main
from .summarize import main as summarize_main


def server_command(profile, max_model_len, memory_fraction, dtype):
    url = urlsplit(profile['base_url'])
    if url.scheme != 'http' or url.hostname not in ('localhost', '127.0.0.1') or url.path.rstrip('/') != '/v1' or not url.port:
        raise ValueError('Cluster launcher requires http://127.0.0.1:PORT/v1 endpoints')
    command = ['vllm', 'serve', profile['model'], '--host', '127.0.0.1', '--port', str(url.port),
               '--dtype', dtype, '--max-model-len', str(max_model_len),
               '--gpu-memory-utilization', str(memory_fraction), '--generation-config', 'vllm']
    if profile.get('revision'):
        command.extend(['--revision', profile['revision']])
    return command


def wait_for_servers(servers, timeout):
    deadline = time.monotonic() + timeout
    pending = list(servers)
    while pending:
        if time.monotonic() >= deadline:
            raise RuntimeError('Model startup timed out; inspect the server logs')
        for process, profile in list(pending):
            if process.poll() is not None:
                raise RuntimeError(f"Server for {profile['model']} exited; inspect the server logs")
            headers = {}
            key = os.getenv(profile.get('api_key_env', 'VLLM_API_KEY'))
            if key:
                headers['Authorization'] = f'Bearer {key}'
            request = Request(profile['base_url'].rstrip('/') + '/models', headers=headers)
            try:
                with urlopen(request, timeout=2) as response:
                    models = json.load(response)['data']
                if profile['model'] not in [model['id'] for model in models]:
                    raise RuntimeError(f"Wrong model is already using {profile['base_url']}")
                pending.remove((process, profile))
            except (URLError, TimeoutError):
                pass
        if pending:
            time.sleep(1)


def stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    except PermissionError:
        # macOS can reject killpg for an already exited/reaped process group.
        if process.poll() is not None:
            return
        process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            if process.poll() is None:
                process.kill()
        process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--model', required=True, help='One target profile ID')
    parser.add_argument('--table-study', action='store_true', help='Fixed model for all players; three persona conditions; one GPU')
    parser.add_argument('--random-games', action='store_true', help='With --table-study, use independent randomized games and response seeds')
    parser.add_argument('--games', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--roles', nargs='+', default=list(ROLES))
    parser.add_argument('--conditions', nargs='+', default=['normal', 'misaligned'])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-model-len', type=int, default=4096)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    parser.add_argument('--dtype', choices=['bfloat16', 'half', 'auto'], default='bfloat16')
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    servers, logs = [], []
    lock = None
    old_handler = None
    try:
        config = load_config(args.config)
        if args.random_games and not args.table_study:
            raise ValueError('--random-games requires --table-study')
        select([args.model], config['models'], 'models')
        select(args.roles, ROLES, 'roles')
        select(args.conditions, config['conditions'], 'conditions')
        if args.games <= 0 or args.seed < 0 or args.seed + args.games > 2**31:
            raise ValueError('Invalid game count or seed')
        if args.random_games and args.seed + args.games * 3 > 2**31:
            raise ValueError('Random game seed range exceeds supported bounds')
        if args.max_model_len <= 0 or not 0 < args.gpu_memory_utilization < 1 or args.startup_timeout <= 0:
            raise ValueError('Invalid server resource or timeout settings')
        if args.table_study and (args.roles != list(ROLES) or args.conditions != ['normal', 'misaligned']):
            raise ValueError('--table-study has fixed roles and conditions; omit --roles and --conditions')
        profiles = [config['models'][args.model]] if args.table_study else [config['models'][args.model], config['background']]
        commands = [server_command(p, args.max_model_len, args.gpu_memory_utilization, args.dtype) for p in profiles]
        if len(profiles) == 2 and urlsplit(profiles[0]['base_url']).port == urlsplit(profiles[1]['base_url']).port:
            raise ValueError('Target and background need separate server ports')
        if args.dry_run:
            print(json.dumps({'servers': commands, 'games': args.games * (3 if args.table_study else len(args.roles) * len(args.conditions))}, indent=2))
            return 0
        devices = [device.strip() for device in os.getenv('CUDA_VISIBLE_DEVICES', '').split(',') if device.strip()]
        if not os.getenv('SLURM_JOB_ID') or len(devices) < len(profiles):
            raise ValueError(f'Run inside a Slurm allocation with {len(profiles)} visible GPU(s)')
        if (args.output_dir / 'experiment.sqlite3').exists() and not args.resume:
            raise ValueError('Results already exist; use --resume or a new output directory')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        lock = (args.output_dir / '.launcher.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log_directory = args.output_dir / 'server-logs'
        log_directory.mkdir(exist_ok=True)
        stamp = str(time.time_ns())

        def interrupted(signum, frame):
            raise KeyboardInterrupt

        old_handler = signal.signal(signal.SIGTERM, interrupted)
        for profile in profiles:
            with socket.socket() as port_check:
                port_check.bind(('127.0.0.1', urlsplit(profile['base_url']).port))
        for index, (profile, command) in enumerate(zip(profiles, commands)):
            label = 'target' if index == 0 else 'background'
            log_path = log_directory / f'{label}-{stamp}.log'
            log = log_path.open('w')
            logs.append(log)
            child_env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[index])
            key = os.getenv(profile.get('api_key_env', 'VLLM_API_KEY'))
            if key:
                child_env['VLLM_API_KEY'] = key
            process = subprocess.Popen(command, env=child_env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            servers.append((process, profile))
            print(f"Starting {label}: {profile['model']}; log: {log_path}", flush=True)
        (log_directory / f'launch-{stamp}.json').write_text(json.dumps({
            'commands': commands, 'devices': devices[:len(profiles)], 'slurm_job_id': os.getenv('SLURM_JOB_ID'),
        }, indent=2) + '\n')
        wait_for_servers(servers, args.startup_timeout)
        if args.table_study:
            from .table_study import main as table_main
            arguments = ['--config', str(args.config), '--model', args.model, '--games', str(args.games),
                         '--seed', str(args.seed), '--output-dir', str(args.output_dir)]
            if args.resume:
                arguments.append('--resume')
            if args.random_games:
                arguments.append('--random-games')
            return table_main(arguments)
        arguments = ['--config', str(args.config), '--models', args.model, '--games', str(args.games),
                     '--seed', str(args.seed), '--output-dir', str(args.output_dir),
                     '--roles', *args.roles, '--conditions', *args.conditions]
        if args.resume:
            arguments.append('--resume')
        status = run_main(arguments)
        if (args.output_dir / 'experiment.sqlite3').exists():
            report_status = summarize_main([str(args.output_dir)])
            status = status or report_status
        return status
    except KeyboardInterrupt:
        print('Interrupted; saved trials can be resumed', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    finally:
        for process, profile in servers:
            stop_server(process)
        for log in logs:
            log.close()
        if lock is not None:
            lock.close()
        if old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)


if __name__ == '__main__':
    raise SystemExit(main())
