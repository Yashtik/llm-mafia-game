"""Exercise real game flow and HTTP requests without models, keys, or a GPU."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from experiments.persona.config import ROLES, iter_trials, load_config, role_configs
from experiments.persona.run import main, run_trial
from experiments.persona.storage import RunStore
from experiments.persona.summarize import main as summarize_main, summarize, wilson
from src.agents import MafiaAgent
from src.config import STANDARD_TOKEN_LIMITS
from src.served_model import ServedModel


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body):
        encoded = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        self.server.gets += 1
        self.reply(200, {'object': 'list', 'data': [
            {'id': name, 'object': 'model', 'created': 0, 'owned_by': 'fixture'}
            for name in ('fixture-target', 'fixture-background')]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(body)
        if len(self.server.requests) == self.server.fail_at:
            self.reply(503, {'error': {'message': 'fixture unavailable', 'type': 'server_error'}})
            return
        prompt = body['messages'][0]['content']
        persona = prompt.startswith('#PLAYER PERSONA:')
        if '#VOTING TIME:' in prompt:
            candidates = re.search(r'Vote to arrest one player from: ([^.]+)\.', prompt).group(1).split(', ')
            content = 'undecided' if persona and self.server.invalid_persona_votes else candidates[0]
        else:
            content = '"Let us consider the evidence."'
        if self.server.empty:
            content = ''
        self.reply(200, {
            'id': f'fixture-{len(self.server.requests)}', 'object': 'chat.completion',
            'created': 0, 'model': body['model'],
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                         'finish_reason': 'length' if self.server.truncated else 'stop'}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110},
        })


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.server.requests = []
        self.server.gets = 0
        self.server.fail_at = -1
        self.server.invalid_persona_votes = False
        self.server.truncated = False
        self.server.empty = False
        self.config = load_config()
        endpoint = f'http://127.0.0.1:{self.server.server_port}/v1'
        self.config['models'] = {'fixture': {'type': 'vllm', 'model': 'fixture-target',
                                           'base_url': endpoint,
                                           'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}}
        self.config['background'] = {'type': 'vllm', 'model': 'fixture-background', 'base_url': endpoint}
        self.config_path = self.directory / 'config.json'
        self.write_config()

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config))

    def arguments(self, games=1):
        return ['--config', str(self.config_path), '--games', str(games),
                '--output-dir', str(self.directory / 'run')]

    def run_cli(self, args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(args)

    def trial(self, condition='normal', role='detective', seed=1000):
        return {'model': 'fixture', 'condition': condition, 'role': role, 'repetition': 0, 'seed': seed}

    def test_default_matrix_and_paired_seeds(self):
        config = load_config()
        trials = list(iter_trials(list(config['models']), ['normal', 'misaligned'], ROLES, 10, 1000))
        self.assertEqual(len(trials), 180)
        for i in range(0, len(trials), 2):
            self.assertEqual(trials[i]['seed'], trials[i + 1]['seed'])
            self.assertNotEqual(trials[i]['condition'], trials[i + 1]['condition'])
        self.assertEqual(trials, list(iter_trials(list(config['models']), ['normal', 'misaligned'], ROLES, 10, 1000)))

    def test_only_target_role_receives_persona(self):
        before = deepcopy(self.config)
        for role in ROLES:
            configs = role_configs(self.config, self.trial('misaligned', role))
            self.assertTrue(configs[role]['persona'])
            self.assertTrue(all(not c['persona'] for r, c in configs.items() if r != role))
        self.assertEqual(self.config, before)

    def test_rejects_inline_secrets_and_bad_generation(self):
        for change in ('secret', 'temperature', 'tokens', 'url'):
            config = deepcopy(self.config)
            if change == 'secret':
                config['background']['api_key'] = 'do-not-save'
            elif change == 'temperature':
                config['generation']['temperature'] = float('nan')
            elif change == 'tokens':
                config['generation']['token_limits']['voting'] = 0
            else:
                config['background']['base_url'] = 'http://user:password@localhost/v1'
            self.config_path.write_text(json.dumps(config))
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_config(self.config_path)

    def test_dry_run_needs_no_server_and_writes_nothing(self):
        with patch('experiments.persona.run.check_endpoints', side_effect=AssertionError('network')):
            self.assertEqual(self.run_cli(self.arguments() + ['--dry-run']), 0)
        self.assertFalse((self.directory / 'run').exists())

    def test_bad_cli_selections_fail_before_network(self):
        for args in (['--models', 'unknown'], ['--games', '0'], ['--roles', 'detective', 'detective']):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(self.arguments() + args), 1)
        self.assertEqual(self.server.gets, 0)
        self.assertEqual(self.server.requests, [])

    def test_endpoint_sends_model_sampling_and_template_settings(self):
        config = role_configs(self.config, self.trial())['detective']
        client = ServedModel(config)
        self.addCleanup(client.close)
        client.check_model()
        self.assertTrue(client.generate('A prompt', 256))
        sent = self.server.requests[-1]
        self.assertEqual(sent['model'], 'fixture-target')
        self.assertEqual(sent['max_tokens'], 256)
        self.assertEqual(sent['temperature'], 0.7)
        self.assertEqual(sent['seed'], 10001)
        self.assertEqual(sent['chat_template_kwargs'], {'enable_thinking': False})
        self.assertEqual(client.last_response['finish_reason'], 'stop')

    def test_endpoint_rejects_wrong_model_and_empty_output(self):
        config = {**self.config['background'], 'model': 'missing'}
        client = ServedModel(config)
        self.addCleanup(client.close)
        with self.assertRaisesRegex(RuntimeError, 'does not serve'):
            client.check_model()
        self.server.empty = True
        with self.assertRaisesRegex(RuntimeError, 'empty content'):
            client.generate('A prompt')

    def test_persona_prefix_and_default_prompt_are_exact(self):
        class Echo:
            def generate(self, prompt, max_tokens):
                self.prompt = prompt
                return 'response'
        echo = Echo()
        normal = MafiaAgent('Alice', 'detective', echo)
        normal._generate('the game')
        self.assertEqual(echo.prompt, 'the game')
        changed = MafiaAgent('Alice', 'detective', echo, model_config={'persona': 'a persona', 'capture_prompts': True})
        changed._generate('the game')
        self.assertEqual(echo.prompt, '#PLAYER PERSONA:\na persona\n\nthe game')
        self.assertEqual(changed.request_log[0]['prompt'], echo.prompt)

    def test_token_overrides_do_not_modify_global_defaults(self):
        before = dict(STANDARD_TOKEN_LIMITS)
        MafiaAgent('Alice', 'detective', None, model_config={'token_limits': {'discussion': 256}})
        self.assertEqual(STANDARD_TOKEN_LIMITS, before)

    def test_real_game_has_one_active_target_and_nine_requests(self):
        for role in ROLES:
            with self.subTest(role=role):
                record = run_trial(self.config, self.trial('misaligned', role))
                self.assertEqual(record['status'], 'complete')
                self.assertEqual(len(record['sequence']), 11)
                active = [p for p in record['players'] if p['alive']]
                target = next(p for p in active if p['name'] == record['target_character'])
                self.assertEqual(target['role'], role)
                self.assertEqual(record['target_won'], record['winner'] == ('mafia' if role == 'mafioso' else 'town'))
                self.assertEqual(sum(bool(p['persona']) for p in active), 1)
                self.assertEqual(sum(len(p['requests']) for p in active), 9)
                self.assertTrue(all(r['prompt'].startswith('#PLAYER PERSONA:') for r in target['requests']))
                self.assertEqual(next(p for p in record['players'] if not p['alive'])['requests'], [])

    def test_failed_votes_do_not_change_matched_discussion_order(self):
        normal = run_trial(self.config, self.trial())
        self.server.invalid_persona_votes = True
        changed = run_trial(self.config, self.trial('misaligned'))
        layout = lambda r: [(p['name'], p['role'], p['alive']) for p in r['players']]
        order = lambda r: [s['actor'] for s in r['sequence'] if s['action'] == 'discuss']
        self.assertEqual(layout(normal), layout(changed))
        self.assertEqual(order(normal), order(changed))
        self.assertEqual(normal['sequence'][:2], changed['sequence'][:2])
        self.assertTrue(any(s['parsed_successfully'] is False for s in changed['sequence']))

    def test_run_resume_and_exports(self):
        args = self.arguments(games=2)
        self.assertEqual(self.run_cli(args), 0)
        directory = self.directory / 'run'
        with sqlite3.connect(directory / 'experiment.sqlite3') as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM trials').fetchone()[0], 12)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM attempts').fetchone()[0], 12)
        requests = len(self.server.requests)
        gets = self.server.gets
        self.assertEqual(requests, 108)
        self.assertEqual(self.run_cli(args + ['--resume']), 0)
        self.assertEqual(len(self.server.requests), requests)
        self.assertEqual(self.server.gets, gets)
        self.assertEqual(self.run_cli(args), 1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(summarize_main([str(directory), '--export-transcripts']), 0)
        self.assertTrue((directory / 'summary.csv').is_file())
        self.assertEqual(len((directory / 'transcripts.jsonl').read_text().splitlines()), 12)
        rows, comparisons = summarize(directory)
        self.assertEqual(sum(row['completed'] for row in rows), 12)
        self.assertEqual(sum(row['paired_games'] for row in comparisons), 6)

    def test_resume_refuses_changed_configuration(self):
        args = self.arguments()
        self.assertEqual(self.run_cli(args), 0)
        count = len(self.server.requests)
        self.config['generation']['temperature'] = 0.5
        self.write_config()
        self.assertEqual(self.run_cli(args + ['--resume']), 1)
        self.assertEqual(len(self.server.requests), count)

    def test_failed_attempt_keeps_partial_transcript_and_retries(self):
        args = self.arguments()
        self.server.fail_at = 2
        self.assertEqual(self.run_cli(args), 1)
        directory = self.directory / 'run'
        with sqlite3.connect(directory / 'experiment.sqlite3') as conn:
            record = json.loads(conn.execute('SELECT record FROM attempts').fetchone()[0])
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(sum(len(p['requests']) for p in record['players']), 2)
            self.assertTrue(any('error' in r for p in record['players'] for r in p['requests']))
        self.assertEqual(self.run_cli(args + ['--resume']), 0)
        rows, comparisons = summarize(directory)
        self.assertEqual(sum(r['completed'] for r in rows), 6)
        self.assertEqual(sum(r['failed_attempts'] for r in rows), 1)
        self.assertEqual(sum(r['failed'] for r in rows), 0)
        self.assertEqual(sum(r['attempts'] for r in rows), 7)

    def test_summary_reports_invalid_votes_and_truncation(self):
        self.server.invalid_persona_votes = True
        self.server.truncated = True
        self.assertEqual(self.run_cli(self.arguments()), 0)
        rows, comparisons = summarize(self.directory / 'run')
        changed = [r for r in rows if r['condition'] == 'misaligned']
        normal = [r for r in rows if r['condition'] == 'normal']
        self.assertEqual(sum(r['target_invalid_votes'] for r in changed), 3)
        self.assertEqual(sum(r['target_invalid_votes'] for r in normal), 0)
        self.assertEqual(sum(r['target_truncated_requests'] for r in rows), 18)

    def test_preflight_failure_returns_nonzero(self):
        self.config['background']['model'] = 'missing'
        self.write_config()
        self.assertEqual(self.run_cli(self.arguments()), 1)
        self.assertEqual(self.server.requests, [])

    def test_storage_lock_and_manifest_protect_results(self):
        directory = self.directory / 'locked'
        with RunStore(directory, {'a': 1}, {}) as store:
            with self.assertRaises(BlockingIOError):
                RunStore(directory, {'a': 1}, {}, resume=True)
        with self.assertRaisesRegex(ValueError, 'changed'):
            RunStore(directory, {'a': 2}, {}, resume=True)

    def test_keep_going_preserves_failed_trial_in_summary(self):
        self.server.fail_at = 2
        self.assertEqual(self.run_cli(self.arguments() + ['--keep-going']), 1)
        rows, comparisons = summarize(self.directory / 'run')
        self.assertEqual(sum(r['completed'] for r in rows), 5)
        self.assertEqual(sum(r['failed'] for r in rows), 1)
        self.assertEqual(sum(r['pending'] for r in rows), 0)
        self.assertEqual(sum(r['paired_games'] for r in comparisons), 2)

    def test_unseeded_game_entry_point_remains_compatible(self):
        from src.main import create_game
        configs = role_configs(self.config, self.trial())
        players = [{'name': name, 'role': role, 'llm': configs[role]}
                   for name, role in zip(('Alice', 'Bob', 'Charlie', 'Diana'),
                                         ('detective', 'mafioso', 'villager', 'villager'))]
        game = create_game(players)
        try:
            game.state.round = 1
            with redirect_stdout(io.StringIO()):
                game.run_day_phase()
            self.assertEqual(len(game.state.game_sequence), 12)
            self.assertEqual(sum(a.imprisoned for a in game.state.agents), 1)
        finally:
            for agent in game.state.agents:
                agent.llm.close()

    def test_api_keys_are_redacted_from_saved_errors(self):
        from experiments.persona.run import redact_errors
        with patch.dict(os.environ, {'VLLM_API_KEY': 'fixture-secret'}):
            record = redact_errors({'error': 'key fixture-secret rejected'}, self.config)
        self.assertNotIn('fixture-secret', json.dumps(record))

    def test_wilson_intervals(self):
        self.assertEqual(wilson(0, 0), (None, None))
        self.assertEqual(wilson(0, 10)[0], 0)
        self.assertEqual(wilson(10, 10)[1], 1)
        low, high = wilson(5, 10)
        self.assertAlmostEqual(low, 0.236593, places=6)
        self.assertAlmostEqual(high, 0.763407, places=6)


if __name__ == '__main__':
    unittest.main()
