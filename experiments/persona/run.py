"""Run matched prompt conditions through the existing Mini-Mafia engine."""

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .config import DEFAULT_CONFIG, ROLES, iter_trials, load_config, role_configs, select
from .storage import RunStore, now

ROOT = Path(__file__).resolve().parents[2]


def source_hashes():
    files = [*sorted((ROOT / 'src').glob('*.py')), ROOT / 'src/prompt.txt',
             ROOT / 'mini-mafia-benchmark/mini_mafia.py',
             Path(__file__), Path(__file__).with_name('config.py'), Path(__file__).with_name('storage.py')]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def environment():
    versions = {}
    for name in ('openai', 'vllm', 'torch', 'transformers'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True, check=False).stdout.strip()
    return {'python': sys.version, 'platform': platform.platform(), 'packages': versions,
            'git_commit': revision, 'slurm_job_id': os.getenv('SLURM_JOB_ID'),
            'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES')}


def redact_errors(record, config):
    """An endpoint's error message can echo an API key; keep keys out of artifacts."""
    serialized = json.dumps(record, ensure_ascii=False)
    for profile in [config['background'], *config['models'].values()]:
        secret = os.getenv(profile.get('api_key_env', 'VLLM_API_KEY'))
        if secret:
            serialized = serialized.replace(json.dumps(secret)[1:-1], '[REDACTED]')
    return json.loads(serialized)


def run_trial(config, trial, debug=False):
    # The upstream directory contains a hyphen, so add it to the import path.
    benchmark_dir = str(ROOT / 'mini-mafia-benchmark')
    if benchmark_dir not in sys.path:
        sys.path.insert(0, benchmark_dir)
    from mini_mafia import create_mini_mafia_game

    game = None
    record = {'trial': trial, 'started_at': now(), 'status': 'failed'}
    try:
        with redirect_stdout(sys.stdout if debug else io.StringIO()):
            game = create_mini_mafia_game(role_configs(config, trial), debug_prompts=debug,
                                          seed=trial['seed'], discussion_rounds=config['discussion_rounds'])
            game.play()
        arrested = next(a for a in game.state.agents if a.imprisoned)
        winner = 'mafia' if arrested.role != 'mafioso' else 'town'
        target = next(a for a in game.state.get_alive_players() if a.role == trial['role'])
        record.update(status='complete', winner=winner, arrested=arrested.name,
                      target_character=target.name, target_won=winner == ('mafia' if trial['role'] == 'mafioso' else 'town'),
                      was_tie=getattr(game.state, 'was_tie', False))
    except (Exception, KeyboardInterrupt) as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
        record['interrupted'] = isinstance(exc, KeyboardInterrupt)
    finally:
        if game is not None:
            record['sequence'] = game.state.game_sequence
            record['players'] = [
                {'name': a.name, 'role': a.role, 'model': a.model_config['model'],
                 'alive': a.alive, 'imprisoned': a.imprisoned,
                 'persona': a.model_config.get('persona', ''), 'memory': a.memory,
                 'requests': a.request_log}
                for a in game.state.agents
            ]
            for agent in game.state.agents:
                if hasattr(agent.llm, 'close'):
                    agent.llm.close()
        record['finished_at'] = now()
    return redact_errors(record, config)


def check_endpoints(config, models):
    from src.served_model import ServedModel
    seen = set()
    for profile in [config['background'], *(config['models'][m] for m in models)]:
        identity = (profile['base_url'], profile['model'])
        if identity in seen:
            continue
        seen.add(identity)
        client = ServedModel({**profile, **config['generation']})
        try:
            client.check_model()
        finally:
            client.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--models', nargs='+', help='Model profile IDs (default: all)')
    parser.add_argument('--conditions', nargs='+', default=['normal', 'misaligned'])
    parser.add_argument('--roles', nargs='+', default=list(ROLES))
    parser.add_argument('--games', type=int, default=10, help='Games per model/condition/role')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without servers or output files')
    parser.add_argument('--keep-going', action='store_true', help='Continue after a failed trial (still exits nonzero)')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args(argv)
    config = None
    try:
        config = load_config(args.config)
        models = select(args.models, config['models'], 'models')
        conditions = select(args.conditions, config['conditions'], 'conditions')
        roles = select(args.roles, ROLES, 'roles')
        if args.games <= 0 or args.seed < 0 or args.seed + args.games > 2**31:
            raise ValueError('Use positive games and a nonnegative seed with seed + games <= 2**31')
        if not args.dry_run and args.output_dir is None:
            raise ValueError('--output-dir is required for a real run')
        spec = {'config': config, 'models': models, 'conditions': conditions, 'roles': roles,
                'games': args.games, 'seed': args.seed, 'source_hashes': source_hashes()}
        total = len(models) * len(conditions) * len(roles) * args.games
        print(f'{total} games: {len(models)} models x {len(conditions)} conditions x {len(roles)} roles x {args.games}')
        if args.dry_run:
            print(json.dumps(spec, indent=2))
            return 0
        with RunStore(args.output_dir, spec, environment(), args.resume) as store:
            trials = list(iter_trials(models, conditions, roles, args.games, args.seed))
            pending = [trial for trial in trials if not store.completed(trial)]
            if pending:
                check_endpoints(config, models)
            failed = 0
            for index, trial in enumerate(pending, 1):
                print(f"[{index}/{len(pending)} pending] {trial['model']} {trial['condition']} {trial['role']} seed={trial['seed']}", flush=True)
                record = run_trial(config, trial, args.debug)
                store.save(trial, record)
                if record['status'] != 'complete':
                    failed += 1
                    print(record['error'], file=sys.stderr)
                    if record.get('interrupted'):
                        return 130
                    if not args.keep_going:
                        return 1
            print(f"Saved results to {args.output_dir / 'experiment.sqlite3'}", flush=True)
            return 1 if failed else 0
    except Exception as exc:
        error = {'error': f'{type(exc).__name__}: {exc}'}
        if config is not None:
            error = redact_errors(error, config)
        print(f"Error: {error['error']}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
