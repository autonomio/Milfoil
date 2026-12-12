"""Replay synthetic user judgments. Each prediction is recorded before revealing its label."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

from codex_world import Chat
from formalgen.preferences import Preferences


def replay(policy, topic, choices):
    for i, actual in enumerate(choices):
        arms = ('local', 'shared') if i % 2 else ('shared', 'local')
        decision = policy.choose(topic, *arms)
        if decision['reason'] == 'ask':
            source = 'card'
        elif decision['reason'] == 'prediction':
            source = 'chat' if decision['choice'] == actual else 'correction'
        else:
            raise ValueError(f'Unexpected decision in preference replay: {decision}')
        policy.feedback(decision['id'], actual, source)
    stats = policy.report(topic)
    return {key: stats[key] for key in ('decisions', 'questions', 'matched', 'judged')}


def contextual_replay(policy, *, conditions, matching):
    """Same 40 cases in each run. Equivalences are supplied, not inferred by this benchmark."""
    variants = [
        ('engineering.fix', 'local-patch', 'shared-helper'),
        ('engineering.bugfix', 'local-patch', 'shared-helper'),
        ('engineering.fix', 'minimal-fix', 'reusable-helper'),
        ('engineering.bugfix', 'minimal-fix', 'reusable-helper'),
    ]
    context, *prior = variants[0]
    for i in range(40):
        j = i // 2 % len(variants)
        topic, *options = variants[j]
        order = -1 if (i // 8 + j) % 2 else 1
        match = (context, *prior[::order]) if matching and j else None
        when = ('single-caller', 'multiple-callers')[i % 2] if conditions else None
        decision = policy.choose(topic, *options[::order], match=match, when=when)
        actual = options[i % 2]
        source = 'card' if decision['reason'] == 'ask' else 'chat'
        policy.feedback(decision['id'], actual, source)
    stats = [policy.report(topic) for topic in {v[0] for v in variants}]
    return {key: sum(row[key] for row in stats) for key in ('decisions', 'questions', 'matched', 'judged')}


def benchmark():
    cases = {
        'stable': (['local'] * 20, (3, 17, 17)),
        'reversal': (['local'] * 10 + ['shared'] * 10, (5, 14, 15)),
        'ambiguous': (['local', 'shared'] * 10, (20, 0, 0)),
    }
    results = {}
    with tempfile.TemporaryDirectory() as root, closing(sqlite3.connect(':memory:')) as db:
        policy = Preferences(Chat(db), Path(root), 'replay')
        for topic, (choices, expected) in cases.items():
            row = results[topic] = replay(policy, topic, choices)
            if (row['questions'], row['matched'], row['judged']) != expected:
                raise ValueError(f'Unexpected behavior for {topic}: {row}')
    for name, conditions, matching, expected in [('exact', False, False, 40), ('conditional', True, False, 24),
                                                  ('conditional_matched', True, True, 6)]:
        with tempfile.TemporaryDirectory() as root, closing(sqlite3.connect(':memory:')) as db:
            policy = Preferences(Chat(db), Path(root), 'replay')
            row = results[name] = contextual_replay(policy, conditions=conditions, matching=matching)
            if row != dict(decisions=40, questions=expected, matched=40 - expected, judged=40 - expected):
                raise ValueError(f'Unexpected behavior for {name}: {row}')
    return results


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2))
