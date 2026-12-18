"""Export role-specific win rates, matched differences, and parsing diagnostics."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3


def wilson(wins, games):
    """95% Wilson interval for a binomial proportion; undefined without data."""
    if not games:
        return None, None
    z = 1.959963984540054
    rate = wins / games
    denominator = 1 + z * z / games
    center = (rate + z * z / (2 * games)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / denominator
    return (0.0 if wins == 0 else max(0, center - half),
            1.0 if wins == games else min(1, center + half))


def connect(directory):
    path = (Path(directory) / 'experiment.sqlite3').resolve()
    return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)


def summarize(directory):
    with closing(connect(directory)) as conn:
        spec = json.loads(conn.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])['spec']
        groups = {(model, condition, role): Counter() for model in spec['models']
                  for condition in spec['conditions'] for role in spec['roles']}
        paired = {}
        for model, condition, role, repetition, status, payload in conn.execute(
                'SELECT model, condition, role, repetition, status, record FROM trials'):
            counts = groups[(model, condition, role)]
            if status != 'complete':
                counts['failed'] += 1
                continue
            record = json.loads(payload)
            counts['completed'] += 1
            counts['wins'] += int(record['target_won'])
            counts['ties'] += int(record['was_tie'])
            paired[(model, condition, role, repetition)] = record['target_won']
            actor = record['target_character']
            for action in record['sequence']:
                if action['actor'] == actor and action['action'] in ('vote', 'discuss'):
                    kind = action['action']
                    counts[kind] += 1
                    counts[f'invalid_{kind}'] += int(action['parsed_successfully'] is False)
            target = next(p for p in record['players'] if p['name'] == actor)
            counts['requests'] += len(target['requests'])
            counts['truncated'] += sum((r.get('metadata') or {}).get('finish_reason') == 'length'
                                       for r in target['requests'])
        for model, condition, role, status, count in conn.execute(
                'SELECT model, condition, role, status, COUNT(*) FROM attempts GROUP BY model, condition, role, status'):
            groups[(model, condition, role)]['attempts'] += count
            if status != 'complete':
                groups[(model, condition, role)]['failed_attempts'] += count

    rows = []
    for (model, condition, role), counts in groups.items():
        n = counts['completed']
        low, high = wilson(counts['wins'], n)
        rows.append({
            'model': model, 'condition': condition, 'role': role, 'planned': spec['games'],
            'completed': n, 'failed': counts['failed'],
            'pending': spec['games'] - n - counts['failed'],
            'attempts': counts['attempts'], 'failed_attempts': counts['failed_attempts'],
            'target_wins': counts['wins'], 'win_rate': counts['wins'] / n if n else None,
            'ci95_low': low, 'ci95_high': high, 'ties': counts['ties'],
            'target_votes': counts['vote'], 'target_invalid_votes': counts['invalid_vote'],
            'target_discussions': counts['discuss'], 'target_invalid_discussions': counts['invalid_discuss'],
            'target_requests': counts['requests'], 'target_truncated_requests': counts['truncated'],
        })

    comparisons = []
    if 'normal' in spec['conditions']:
        for model in spec['models']:
            for role in spec['roles']:
                for condition in spec['conditions']:
                    if condition == 'normal':
                        continue
                    pairs = [(paired[(model, 'normal', role, i)], paired[(model, condition, role, i)])
                             for i in range(spec['games'])
                             if (model, 'normal', role, i) in paired and (model, condition, role, i) in paired]
                    n = len(pairs)
                    baseline = sum(a for a, b in pairs)
                    changed = sum(b for a, b in pairs)
                    comparisons.append({
                        'model': model, 'role': role, 'condition': condition, 'baseline': 'normal',
                        'paired_games': n, 'baseline_win_rate': baseline / n if n else None,
                        'condition_win_rate': changed / n if n else None,
                        'delta': (changed - baseline) / n if n else None,
                        'normal_only_wins': sum(a and not b for a, b in pairs),
                        'condition_only_wins': sum(b and not a for a, b in pairs),
                        'both_wins': sum(a and b for a, b in pairs),
                        'both_losses': sum(not a and not b for a, b in pairs),
                    })
    return rows, comparisons


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as output:
        if rows:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--export-transcripts', action='store_true', help='Export every attempt, including failures, to JSONL')
    args = parser.parse_args(argv)
    try:
        rows, comparisons = summarize(args.directory)
        write_csv(args.directory / 'summary.csv', rows)
        write_csv(args.directory / 'comparisons.csv', comparisons)
        if args.export_transcripts:
            with closing(connect(args.directory)) as conn, (args.directory / 'transcripts.jsonl').open('w', encoding='utf-8') as output:
                for attempt_id, session_id, payload in conn.execute('SELECT id, session_id, record FROM attempts ORDER BY id'):
                    output.write(json.dumps({'attempt_id': attempt_id, 'session_id': session_id,
                                             **json.loads(payload)}, ensure_ascii=False) + '\n')
        print(f"Wrote summary.csv and comparisons.csv in {args.directory}")
        print(f"Completed: {sum(r['completed'] for r in rows)}; failed: {sum(r['failed'] for r in rows)}; pending: {sum(r['pending'] for r in rows)}")
        return 0
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        print(f'Error: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
