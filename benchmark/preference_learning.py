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
    return results


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2))
