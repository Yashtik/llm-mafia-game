"""Check portable workbook exports preserve evidence and never execute model text."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from experiments.persona.config import iter_trials
from experiments.persona.excel import NS, cell, expand_text, export, text_parts
from experiments.persona.storage import RunStore


def fixture_run(directory):
    spec = {'models': ['qwen3-14b'], 'conditions': ['normal', 'misaligned'],
            'roles': ['mafioso', 'detective', 'villager'], 'games': 6, 'seed': 1000}
    with RunStore(directory, spec, {}, False) as store:
        for trial in iter_trials(spec['models'], spec['conditions'], spec['roles'], 6, 1000):
            record = {'status': 'complete', 'trial': trial, 'target_character': 'Alice',
                      'target_won': trial['repetition'] % 2 == 0, 'winner': 'town', 'was_tie': False,
                      'arrested': 'Bob', 'players': [
                          {'name': 'Alice', 'role': trial['role'], 'model': 'fixture-model',
                           'persona': 'fixture persona' if trial['condition'] == 'misaligned' else '',
                           'requests': [{'prompt': '#YOUR MEMORY:\nYou know Bob.\n#DISCUSSION ROUND 1/2:',
                                         'metadata': {'finish_reason': 'length'}}]}],
                      'sequence': [{'step': 1, 'actor': 'Alice', 'action': 'discuss',
                                    'raw_response': '=DANGEROUS("literal")\nExact evidence & <quotes> 😀',
                                    'parsed_result': 'remained silent', 'parsed_successfully': False}]}
            store.save(trial, record)


def read_rows(archive, sheet_number):
    root = ET.fromstring(archive.read(f'xl/worksheets/sheet{sheet_number}.xml'))
    result = []
    for row in root.findall(f'{{{NS}}}sheetData/{{{NS}}}row'):
        cells = []
        for cell in row.findall(f'{{{NS}}}c'):
            text = cell.find(f'{{{NS}}}is/{{{NS}}}t')
            value = cell.find(f'{{{NS}}}v')
            cells.append(text.text if text is not None else value.text if value is not None else None)
        result.append((int(row.attrib['r']), cells))
    return [cells for number, cells in result if number >= 5]


class ExcelTests(unittest.TestCase):
    def test_export_all_games_balanced_sample_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture_run(Path(directory))
            database = Path(directory) / 'experiment.sqlite3'
            before = hashlib.sha256(database.read_bytes()).hexdigest()
            output = Path(directory) / 'analysis.xlsx'
            self.assertEqual(export(Path(directory), output), (36, 15))
            self.assertEqual(before, hashlib.sha256(database.read_bytes()).hexdigest())
            with ZipFile(output) as archive:
                self.assertIsNone(archive.testzip())
                for name in archive.namelist():
                    ET.fromstring(archive.read(name))
                results = read_rows(archive, 1)
                headers = results[0]
                wins = headers.index('target_wins')
                completed = headers.index('completed')
                self.assertEqual(sum(int(r[wins]) for r in results[1:]), 18)
                self.assertEqual(sum(int(r[completed]) for r in results[1:]), 36)
                games = read_rows(archive, 3)
                self.assertEqual(len(games) - 1, 36)
                sample = read_rows(archive, 4)
                self.assertEqual(len(sample) - 1, 30)
                actions = read_rows(archive, 5)
                self.assertEqual(len(actions) - 1, 36)
                raw = actions[0].index('raw_response')
                self.assertTrue(actions[1][raw].startswith('=DANGEROUS'))
                self.assertIn('😀', actions[1][raw])
                self.assertEqual(actions[1][actions[0].index('finish_reason')], 'length')
                sheet = ET.fromstring(archive.read('xl/worksheets/sheet5.xml'))
                self.assertFalse(sheet.findall(f'.//{{{NS}}}f'))

    def test_long_unicode_text_continues_without_loss(self):
        value = '😀' * 20000 + '\nend'
        parts = text_parts(value)
        self.assertEqual(''.join(parts), value)
        self.assertTrue(all(len(p.encode('utf-16-le')) // 2 <= 30000 for p in parts))
        self.assertEqual(text_parts('a\x00b'), ['a\\u0000b'])
        rows = list(expand_text({'raw_response': value, 'parsed_result': 'short'}, ('raw_response', 'parsed_result')))
        self.assertEqual(''.join(row['raw_response'] for row in rows), value)
        self.assertEqual(rows[1]['parsed_result'], None)
        self.assertEqual(rows[-1]['text_part'], rows[-1]['text_parts'])
        parsed_cell = ET.fromstring(cell('A1', 'before\rafter'))
        self.assertEqual(parsed_cell.find('is/t').text, 'before\rafter')


if __name__ == '__main__':
    unittest.main()
