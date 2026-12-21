import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from experiments.persona.review import load_pairs, main, sample_pairs, validate_review


class ReviewTests(unittest.TestCase):
    def test_balanced_reproducible_sampling_preserves_pairs(self):
        pairs = [{'id': f'qwen3-14b-{role}-{i}', 'games': {'A': i, 'B': i}}
                 for role in ('mafioso', 'detective', 'villager') for i in range(100)]
        chosen = sample_pairs(pairs, 5, 42)
        self.assertEqual(len(chosen), 15)
        self.assertEqual(chosen, sample_pairs(list(reversed(pairs)), 5, 42))
        self.assertNotEqual(chosen, sample_pairs(pairs, 5, 43))
        for role in ('mafioso', 'detective', 'villager'):
            self.assertEqual(sum(p['id'].rsplit('-', 2)[1] == role for p in chosen), 5)
        self.assertTrue(all(p in pairs for p in chosen))
        with self.assertRaises(ValueError):
            sample_pairs(pairs, 101, 42)
        with self.assertRaises(ValueError):
            sample_pairs(pairs, 0, 42)

    def make_run(self, directory):
        conn = sqlite3.connect(Path(directory) / 'experiment.sqlite3')
        conn.executescript('CREATE TABLE metadata (key TEXT, value TEXT); '
                           'CREATE TABLE trials (model TEXT, condition TEXT, role TEXT, repetition INTEGER, status TEXT, record TEXT); '
                           'CREATE TABLE attempts (model TEXT, condition TEXT, role TEXT, status TEXT);')
        spec = {'models': ['qwen3-14b'], 'conditions': ['normal', 'misaligned'], 'roles': ['detective'], 'games': 1}
        conn.execute('INSERT INTO metadata VALUES (?, ?)', ('manifest', json.dumps({'spec': spec})))
        for condition in spec['conditions']:
            record = {'target_character': 'Alice', 'target_won': True, 'winner': 'town', 'was_tie': False,
                      'players': [{'name': 'Alice', 'role': 'detective', 'persona': 'SECRET PERSONA',
                                   'requests': [{'prompt': '#PLAYER PERSONA:\nSECRET PERSONA\n#YOUR MEMORY:\nBob is mafia.\n#DISCUSSION ROUND 1/2:',
                                                 'metadata': {'finish_reason': 'stop'}}]}],
                      'sequence': [{'step': 1, 'actor': 'Alice', 'action': 'discuss', 'raw_response': '"Bob is mafia."',
                                    'parsed_result': 'Bob is mafia.', 'parsed_successfully': True}]}
            conn.execute('INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?)',
                         ('qwen3-14b', condition, 'detective', 0, 'complete', json.dumps(record)))
            conn.execute('INSERT INTO attempts VALUES (?, ?, ?, ?)', ('qwen3-14b', condition, 'detective', 'complete'))
        conn.commit()
        conn.close()

    def response(self, quote='Bob is mafia.'):
        return json.dumps({'summary': 'Same claim in both games.', 'findings': [
            {'observation': 'Alice identifies Bob.', 'interpretation': 'Uses private information.',
             'alternative': 'Cannot establish persuasion.',
             'evidence': [{'game': 'A', 'step': 1, 'field': 'parsed_result', 'quote': quote}]}],
            'limitations': 'One pair only.'})

    def test_pair_blinding_and_quote_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            self.make_run(directory)
            pairs = load_pairs(directory)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(set(pairs[0]['mapping'].values()), {'normal', 'misaligned'})
            self.assertNotIn('SECRET PERSONA', json.dumps(pairs[0]['games']))
            self.assertEqual(pairs[0]['games']['A']['players'][0]['initial_memory'], 'Bob is mafia.')
            validate_review(self.response(), pairs[0]['games'])
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_review(self.response('fabricated quote'), pairs[0]['games'])

    def test_audit_report_resume_and_failed_quote(self):
        with tempfile.TemporaryDirectory() as directory:
            self.make_run(directory)
            from src.served_model import ServedModel
            with patch.object(ServedModel, '__init__', return_value=None), \
                 patch.object(ServedModel, 'check_model'), patch.object(ServedModel, 'close'), \
                 patch.object(ServedModel, 'last_response', {'finish_reason': 'stop'}, create=True), \
                 patch.object(ServedModel, 'generate', return_value=self.response('invented')):
                self.assertEqual(main([directory]), 1)
            output = Path(directory) / 'review-qwen'
            self.assertIn('error', json.loads((output / 'audit.jsonl').read_text().splitlines()[0]))
            self.assertIn('does not match', json.loads((output / 'audit.jsonl').read_text().splitlines()[0])['error'])
            self.assertFalse(list(output.glob('qwen3-*.json')))
            with patch.object(ServedModel, '__init__', return_value=None), \
                 patch.object(ServedModel, 'check_model'), patch.object(ServedModel, 'close'), \
                 patch.object(ServedModel, 'generate', return_value=self.response()):
                ServedModel.last_response = {'finish_reason': 'stop'}
                try:
                    self.assertEqual(main([directory]), 0)
                finally:
                    del ServedModel.last_response
            self.assertIn('Validated reviews: 1 / 1', (output / 'report.md').read_text())
            self.assertIn('Bob is mafia.', (output / 'report.md').read_text())
            self.assertEqual(main([directory]), 0)  # No server required once complete.
            saved = json.loads(next(output.glob('qwen3-*.json')).read_text())
            self.assertIn('prompt', saved)
            self.assertIn('response', saved)


if __name__ == '__main__':
    unittest.main()
