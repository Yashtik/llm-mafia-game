"""Check launch, readiness, GPU assignment, and cleanup using fake servers."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.persona.cluster import main, server_command, stop_server
from experiments.persona.config import load_config


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class ClusterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.config = load_config()
        self.config['models'] = {'fixture': {
            'type': 'vllm', 'model': 'fixture-target', 'revision': 'target-revision',
            'base_url': f'http://127.0.0.1:{free_port()}/v1'}}
        self.config['background'] = {
            'type': 'vllm', 'model': 'fixture-background', 'revision': 'background-revision',
            'base_url': f'http://127.0.0.1:{free_port()}/v1'}
        self.path = self.directory / 'config.json'
        self.path.write_text(json.dumps(self.config))
        self.args = ['--config', str(self.path), '--model', 'fixture', '--games', '1',
                     '--roles', 'detective', '--output-dir', str(self.directory / 'run')]

    def quiet_main(self, args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(args)

    def test_commands_pin_weights_and_disable_model_sampling_defaults(self):
        command = server_command(self.config['models']['fixture'], 4096, 0.85, 'bfloat16')
        self.assertEqual(command[command.index('--revision') + 1], 'target-revision')
        self.assertEqual(command[command.index('--generation-config') + 1], 'vllm')
        self.assertEqual(command[command.index('--host') + 1], '127.0.0.1')

    def test_dry_run_works_without_slurm_or_gpus(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '', 'SLURM_JOB_ID': ''}):
            self.assertEqual(self.quiet_main(self.args + ['--dry-run']), 0)
        self.assertFalse((self.directory / 'run').exists())

    def test_real_launch_requires_allocation(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0', 'SLURM_JOB_ID': ''}):
            self.assertEqual(self.quiet_main(self.args), 1)
        self.assertFalse((self.directory / 'run').exists())

    def test_rejects_remote_launch_endpoints(self):
        profile = {**self.config['background'], 'base_url': 'https://example.com/v1'}
        with self.assertRaisesRegex(ValueError, 'Cluster launcher'):
            server_command(profile, 4096, 0.85, 'bfloat16')

    def test_cleanup_accepts_already_exited_server(self):
        process = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
        process.wait(timeout=5)
        stop_server(process)

    def test_launches_two_servers_runs_game_and_stops_both(self):
        # Replace only the GPU-serving executable; exercise real subprocesses,
        # HTTP readiness, client calls, storage, reporting, and process cleanup.
        shim = self.directory / 'fake_vllm.py'
        tests_path = str(Path(__file__).resolve().parent)
        shim.write_text(
            'import sys\n'
            f'sys.path.insert(0, {str(Path(tests_path).parent)!r})\n'
            f'sys.path.insert(0, {tests_path!r})\n'
            'from http.server import ThreadingHTTPServer\n'
            'from test_persona import Handler\n'
            'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
            'server = ThreadingHTTPServer(("127.0.0.1", port), Handler)\n'
            'server.requests = []\nserver.gets = 0\nserver.fail_at = -1\n'
            'server.invalid_persona_votes = False\nserver.empty = False\nserver.truncated = False\n'
            'server.serve_forever()\n')
        actual_popen = subprocess.Popen
        launched = []

        def fake_vllm(command, *args, **kwargs):
            if command[0] == 'vllm':
                process = actual_popen([sys.executable, str(shim), *command[1:]], *args, **kwargs)
                launched.append((process, kwargs['env']['CUDA_VISIBLE_DEVICES']))
                return process
            return actual_popen(command, *args, **kwargs)

        with patch.dict(os.environ, {'SLURM_JOB_ID': 'fixture', 'CUDA_VISIBLE_DEVICES': '3,7'}), \
                patch('experiments.persona.cluster.subprocess.Popen', side_effect=fake_vllm):
            self.assertEqual(self.quiet_main(self.args), 0)
        self.assertEqual([device for process, device in launched], ['3', '7'])
        self.assertTrue(all(process.poll() is not None for process, device in launched))
        self.assertTrue((self.directory / 'run' / 'summary.csv').is_file())
        self.assertTrue((self.directory / 'run' / 'experiment.sqlite3').is_file())


if __name__ == '__main__':
    unittest.main()
