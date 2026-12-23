from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest

from experiments.persona.cluster import main as cluster_main
from experiments.persona.config import load_config, ROLES
from experiments.persona.table_study import main, table_configs, table_trials
from test_persona import Handler


class TableStudyTests(unittest.TestCase):
    def test_random_games_have_distinct_game_and_response_streams(self):
        config = load_config()
        trials = list(table_trials('qwen3-14b', 100, 20000, True))
        self.assertEqual(len(trials), 300)
        self.assertEqual(len({t['seed'] for t in trials}), 300)
        self.assertEqual({t['seed'] for t in trials}, set(range(20000, 20300)))
        seeds = []
        for trial in trials:
            configs = table_configs(config, trial)
            for role in ROLES:
                self.assertEqual(bool(configs[role]['persona']), trial['condition'] == f'{role}_misaligned')
                seeds.append(configs[role]['seed'])
        self.assertEqual(len(set(seeds)), 900)
        for condition in ('normal', 'mafioso_misaligned', 'detective_misaligned'):
            self.assertEqual(sum(t['condition'] == condition for t in trials), 100)
        self.assertEqual(trials, list(table_trials('qwen3-14b', 100, 20000, True)))

    def test_only_assigned_role_changes_and_triplets_match(self):
        config = load_config()
        trials = list(table_trials('qwen3-14b', 100, 1000))
        self.assertEqual(len(trials), 300)
        for offset in range(0, 300, 3):
            group = trials[offset:offset + 3]
            self.assertEqual(len({t['seed'] for t in group}), 1)
            seeds = []
            for trial in group:
                configs = table_configs(config, trial)
                self.assertEqual({p['model'] for p in configs.values()}, {'Qwen/Qwen3-14B'})
                for role in ROLES:
                    self.assertEqual(bool(configs[role]['persona']), trial['condition'] == f'{role}_misaligned')
                seeds.append([configs[role]['seed'] for role in ROLES])
            self.assertEqual(seeds[0], seeds[1])
            self.assertEqual(seeds[1], seeds[2])

    def test_real_games_resume_and_table_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            server.requests, server.gets, server.fail_at = [], 0, -1
            server.invalid_persona_votes = server.empty = server.truncated = False
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                config = load_config()
                config['models']['fixture'] = {**deepcopy(config['models']['qwen3-14b']),
                    'model': 'fixture-target', 'base_url': f'http://127.0.0.1:{server.server_port}/v1'}
                path = Path(directory) / 'config.json'
                path.write_text(json.dumps(config))
                output = Path(directory) / 'run'
                arguments = ['--config', str(path), '--model', 'fixture', '--games', '2', '--output-dir', str(output)]
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(main(arguments), 0)
                    count = len(server.requests)
                    self.assertEqual(main(arguments + ['--resume']), 0)
                self.assertEqual(len(server.requests), count)
                self.assertEqual({r['model'] for r in server.requests}, {'fixture-target'})
                conn = sqlite3.connect(output / 'experiment.sqlite3')
                records = [json.loads(row[0]) for row in conn.execute('SELECT record FROM trials')]
                conn.close()
                self.assertEqual(len(records), 6)
                self.assertTrue(all(r['status'] == 'complete' for r in records))
                self.assertEqual(len((output / 'transcripts.jsonl').read_text().splitlines()), 6)
                self.assertTrue((output / 'table-summary.csv').exists())
                self.assertTrue((output / 'table-comparisons.csv').exists())
                independent = Path(directory) / 'independent'
                independent_args = ['--config', str(path), '--model', 'fixture', '--games', '2',
                                    '--seed', '20000', '--output-dir', str(independent), '--random-games']
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(main(independent_args), 0)
                self.assertIn('independent_randomized_games', (independent / 'table-comparisons.csv').read_text())
                self.assertNotIn('matched_seeds', (independent / 'table-comparisons.csv').read_text())
                before = len(server.requests)
                with self.assertRaisesRegex(ValueError, 'already exist'):
                    main(independent_args)
                self.assertEqual(len(server.requests), before)
                with redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(cluster_main(['--table-study', '--model', 'qwen3-14b', '--games', '100',
                                                  '--output-dir', str(Path(directory) / 'dry'), '--dry-run']), 0)
                plan = json.loads(stdout.getvalue())
                self.assertEqual(len(plan['servers']), 1)
                self.assertEqual(plan['games'], 300)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == '__main__':
    unittest.main()
