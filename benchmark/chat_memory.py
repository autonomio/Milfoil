"""Offline retrieval and admission benchmark. Run with python -m benchmark.chat_memory."""

from collections import Counter
from contextlib import closing
import json
import sqlite3
from unittest.mock import patch

import codex_world as world


def benchmark():
    checks = Counter()
    failures = []
    peaks = Counter()

    def check(metric, passed):
        checks[metric] += 1
        if not passed:
            failures.append(dict(metric=metric, entity=entity, noise=noise))

    def change(key, value, kind='fact'):
        return dict(key=key, kind=kind, value=value)

    def turn(message, *changes):
        # Fix extraction so a failure identifies the memory layer, independent of model drift.
        with patch.object(world, 'ask', return_value=('fixture', dict(answer='ok', changes=list(changes)))) as ask:
            chat.turn(message, 'fixture')
        return ask.call_args.args[1]

    for entity, other in [('cedar', 'birch'), ('cedar-1', 'cedar-10'), ('red_oak', 'red')]:
        owner, peer = entity + '.owner', other + '.owner'
        for noise in (0, 4, 16, 48):
            with closing(sqlite3.connect(':memory:')) as db:
                chat = world.Chat(db)
                turn('init', change(owner, 'Nika', 'decision'), change(peer, 'Lee', 'decision'),
                     change('policy', 'Ask first. ' + 'ä' * 170, 'rule'))
                for n in range(noise):
                    turn(entity, change(f'{entity}.owner_log{n}', 'Release notes ' + 'ä' * 135))
                view = turn(f'Compare the owners for {entity} and {other}.')
                check('comparison', {owner, peer} <= view.keys())
                turn(f'Omar now owns {entity}.', change(owner, 'Omar', 'decision'))
                check('correction', chat.snapshot().get(owner, {}).get('value') == 'Omar')
                view = turn(f'Who owns {entity}?')
                check('recall', view.get(owner, {}).get('value') == 'Omar')
                other_view = turn(f'Who owns {other}?')
                check('isolation', peer not in view and owner not in other_view and
                      other_view.get(peer, {}).get('value') == 'Lee')
                check('unknown_key', set(turn('What is maple.owner?')) == {'policy'})
                turn(f'Forget {owner}.', change(owner, '', 'decision'))
                after = turn(entity)
                check('forget', owner not in chat.snapshot() and owner not in after)
                events = list(chat.events(0))
                reads = [e for e in events if e['event'] == 'read']
                check('pinned', all('policy' in e['versions'] for e in reads[1:]))
                check('admissions', not any(e['event'] == 'reject' for e in events))
                if noise == 48:
                    check('eviction', any(e['event'] == 'evict' for e in events))
                replay = {}
                for event in events:
                    if event['event'] == 'admit':
                        replay[event['key']] = dict(kind=event['kind'], value=event['value'], version=event['id'])
                    elif event['event'] in ('delete', 'evict'):
                        del replay[event['key']]
                check('replay', replay == chat.snapshot())
                for field, cap in [('world_bytes', 8192), ('view_bytes', 1024)]:
                    peak = max(e.get(field, 0) for e in events)
                    peaks[field] = max(peaks[field], peak)
                    check(field, peak <= cap)
    # All keys tie on the entity-only prompt. The previous selector took newest first.
    # Fix the subsequent requests in advance, including a change of interest.
    hits = Counter(previous=0, adaptive=0)
    savings = 0.
    with closing(sqlite3.connect(':memory:')) as db:
        chat = world.Chat(db)
        turn('init', *(change(f'lab.item{i}', 'x' * 360) for i in range(6)))
        for index in (0, 0, 0, 0, 1, 1, 1, 1, 5, 5, 5, 5):
            baseline = {}
            for key, row in reversed(list(chat.snapshot().items())):
                baseline[key] = dict(kind=row['kind'], value=row['value'])
                if world.size(baseline) > world.VIEW_BYTES:
                    del baseline[key]
            view = turn('lab')
            query = f'lab.item{index}'
            turn(query)
            metrics = list(chat.events(0))[-1]['memory']
            hits['previous'] += query in baseline
            hits['adaptive'] += metrics['previous_hits']
            savings += metrics['uniform_bits'] - metrics['surprise_bits']
            check('held_out_key', (query in view) == metrics['previous_hits'] and world.size(view) <= 1024)
        check('prediction', hits['adaptive'] > hits['previous'] and savings > 0)
    return dict(checks=checks, peaks=peaks, next_key_hits=hits, bits_saved_vs_uniform=savings, failures=failures)


if __name__ == '__main__':
    result = benchmark()
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result['failures'])))
