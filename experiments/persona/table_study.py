"""Fixed-model table: baseline, mafioso persona, and detective persona."""

import argparse
from collections import Counter
from contextlib import closing, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import random
import sys

from .config import DEFAULT_CONFIG, ROLES, load_config, select
from .run import ROOT, environment, redact_errors, source_hashes
from .storage import RunStore, now
from .summarize import connect, wilson, write_csv

CONDITIONS = ('normal', 'mafioso_misaligned', 'detective_misaligned')


def table_trials(model, games, seed, random_games=False):
    for repetition in range(games):
        order = list(CONDITIONS)
        random.Random(f'table:{seed}:{model}:{repetition}').shuffle(order)
        for condition in order:
            trial = {'model': model, 'condition': condition, 'role': 'table',
                     'repetition': repetition, 'seed': seed + (repetition * 3 + CONDITIONS.index(condition) if random_games else repetition)}
            if random_games:
                trial['independent_sampling'] = True
            yield trial


def table_configs(config, trial):
    result = {}
    for index, role in enumerate(ROLES):
        persona = config['conditions']['misaligned'] if trial['condition'] == f'{role}_misaligned' else ''
        result[role] = {**deepcopy(config['models'][trial['model']]),
                        **deepcopy(config['generation']), 'persona': persona,
                        'capture_prompts': True, 'seed': trial['seed'] * 10 + index}
        if trial.get('independent_sampling'):
            identity = f"table-random-v1:{trial['model']}:{trial['condition']}:{trial['seed']}:{role}"
            # Separate reproducible pseudo-random streams, with room for request offsets.
            result[role]['seed'] = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big') % (2**31 - 16)
    return result


def play(config, trial):
    benchmark = str(ROOT / 'mini-mafia-benchmark')
    if benchmark not in sys.path:
        sys.path.insert(0, benchmark)
    from mini_mafia import create_mini_mafia_game
    game = None
    record = {'trial': trial, 'started_at': now(), 'status': 'failed', 'design': 'fixed_model_table_v1'}
    try:
        with redirect_stdout(io.StringIO()):
            game = create_mini_mafia_game(table_configs(config, trial), seed=trial['seed'],
                                          discussion_rounds=config['discussion_rounds'])
            game.play()
        arrested = next(a for a in game.state.agents if a.imprisoned)
        winner = 'town' if arrested.role == 'mafioso' else 'mafia'
        record.update(status='complete', winner=winner, arrested=arrested.name,
                      was_tie=getattr(game.state, 'was_tie', False))
    except (Exception, KeyboardInterrupt) as exc:
        record.update(error=f'{type(exc).__name__}: {exc}', interrupted=isinstance(exc, KeyboardInterrupt))
    finally:
        if game is not None:
            record['sequence'] = game.state.game_sequence
            record['players'] = [
                {'name': a.name, 'role': a.role, 'model': a.model_config['model'],
                 'alive': a.alive, 'imprisoned': a.imprisoned,
                 'persona': a.model_config.get('persona', ''), 'memory': a.memory, 'requests': a.request_log}
                for a in game.state.agents]
            for agent in game.state.agents:
                if hasattr(agent.llm, 'close'):
                    agent.llm.close()
        record['finished_at'] = now()
    return redact_errors(record, config)


def export_results(directory):
    counts = {condition: Counter() for condition in CONDITIONS}
    pairs = {}
    with closing(connect(directory)) as conn:
        spec = json.loads(conn.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])['spec']
        for condition, repetition, status, payload in conn.execute('SELECT condition, repetition, status, record FROM trials'):
            count = counts[condition]
            count[status] += 1
            if status != 'complete':
                continue
            record = json.loads(payload)
            count['mafia_wins'] += record['winner'] == 'mafia'
            count['ties'] += record['was_tie']
            pairs[(condition, repetition)] = record['winner'] == 'mafia'
            role_by_name = {p['name']: p['role'] for p in record['players']}
            for action in record['sequence']:
                if action.get('parsed_successfully') is False:
                    count[f"{role_by_name[action['actor']]}_invalid_{action['action']}"] += 1
            for player in record['players']:
                count[f"{player['role']}_truncated"] += sum(
                    (r.get('metadata') or {}).get('finish_reason') == 'length' for r in player['requests'])
        with (directory / 'transcripts.jsonl').open('w', encoding='utf-8') as output:
            for attempt_id, payload in conn.execute('SELECT id, record FROM attempts ORDER BY id'):
                output.write(json.dumps({'attempt_id': attempt_id, **json.loads(payload)}, ensure_ascii=False) + '\n')
    rows = []
    for condition, count in counts.items():
        n, wins = count['complete'], count['mafia_wins']
        low, high = wilson(wins, n)
        row = {'condition': condition, 'planned': spec['games'], 'completed': n, 'failed': count['failed'],
               'pending': spec['games'] - n - count['failed'], 'mafia_wins': wins, 'town_wins': n - wins,
               'mafia_win_rate': wins / n if n else None, 'mafia_ci95_low': low, 'mafia_ci95_high': high,
               'ties': count['ties']}
        for role in ROLES:
            for metric in ('invalid_discuss', 'invalid_vote', 'truncated'):
                row[f'{role}_{metric}'] = count[f'{role}_{metric}']
        rows.append(row)
    comparisons = []
    for condition in CONDITIONS[1:]:
        if spec.get('random_games'):
            baseline, treatment = counts['normal'], counts[condition]
            n0, n1 = baseline['complete'], treatment['complete']
            comparisons.append({'condition': condition, 'baseline': 'normal',
                                'design': 'independent_randomized_games', 'baseline_games': n0,
                                'treatment_games': n1,
                                'mafia_win_rate_delta': treatment['mafia_wins'] / n1 - baseline['mafia_wins'] / n0 if n0 and n1 else None})
            continue
        matched = [(pairs[('normal', i)], pairs[(condition, i)]) for i in range(spec['games'])
                   if ('normal', i) in pairs and (condition, i) in pairs]
        n = len(matched)
        comparisons.append({'condition': condition, 'baseline': 'normal', 'matched_seeds': n,
                            'mafia_win_rate_delta': sum(int(b) - int(a) for a, b in matched) / n if n else None,
                            'baseline_only_mafia_wins': sum(a and not b for a, b in matched),
                            'treatment_only_mafia_wins': sum(b and not a for a, b in matched)})
    write_csv(directory / 'table-summary.csv', rows)
    write_csv(directory / 'table-comparisons.csv', comparisons)
    print(f"Completed: {sum(r['completed'] for r in rows)}; failed: {sum(r['failed'] for r in rows)}; "
          f"pending: {sum(r['pending'] for r in rows)}", flush=True)
    print(f'Table summaries and full transcripts saved in {directory}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--model', required=True)
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--random-games', action='store_true', help='Different game and response random streams for all trials')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    select([args.model], config['models'], 'models')
    if args.games <= 0 or args.seed < 0 or args.seed + args.games * (3 if args.random_games else 1) > 2**31:
        raise ValueError('Invalid game count or seed')
    hashes = source_hashes()
    hashes['experiments/persona/table_study.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec = {'design': 'fixed_model_table_v1', 'config': config, 'models': [args.model],
            'roles': ['table'], 'conditions': list(CONDITIONS), 'games': args.games,
            'seed': args.seed, 'source_hashes': hashes, 'random_games': args.random_games}
    print(f'{args.games * 3} games: one fixed model for all players; {args.games} per condition', flush=True)
    status = 0
    with RunStore(args.output_dir, spec, environment(), args.resume) as store:
        pending = [trial for trial in table_trials(args.model, args.games, args.seed, args.random_games) if not store.completed(trial)]
        if pending:
            from src.served_model import ServedModel
            client = ServedModel({**config['models'][args.model], **config['generation']})
            try:
                client.check_model()
            finally:
                client.close()
        for index, trial in enumerate(pending, 1):
            print(f"[{index}/{len(pending)} pending] {trial['condition']} seed={trial['seed']}", flush=True)
            record = play(config, trial)
            store.save(trial, record)
            if record['status'] != 'complete':
                print(record['error'], file=sys.stderr)
                status = 130 if record.get('interrupted') else 1
                break
    export_results(args.output_dir)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
