"""Compare paired SolverGen schedules with the same deterministic arithmetic bindings."""

from collections import Counter, defaultdict
from contextlib import closing
import json
import sqlite3
from statistics import median
from time import perf_counter_ns, process_time_ns

from formalgen.composition import digest
from formalgen.solvergen import Claim, Stage, evaluate
from formalgen.world import PAIR, World


def cases():
    # Ties, cancellations that interval arithmetic overestimates, and unique witnesses.
    for n in range(1, 13):
        for label, lower, expression, coefficient, bound, expected in (
            ('linear', 0, ['*', 2, 'x'], 2, 2 * n, ('supported', 'supported')),
            ('dependent', 0, ['-', ['*', n + 1, 'x'], ['*', n, 'x']], 1, n, ('inconclusive', 'supported')),
            ('witness', n, 'x', 1, n - 1, ('counterexample', 'counterexample')),
        ):
            interval = dict(box={'x': [lower, n]}, expression=expression, target=[0, bound])
            z3 = dict(variables={'x': 'real'}, assumptions=[
                dict(coefficients={'x': 1}, op='>=', rhs=lower),
                dict(coefficients={'x': 1}, op='<=', rhs=n),
            ], target=dict(coefficients={'x': coefficient}, op='<=', rhs=bound))
            yield Claim(f'{label}-{n}', f'Upper bound {bound}', parameters=dict(interval=interval, z3=z3)), expected


def benchmark():
    modes = ('parallel', 'interval_first', 'adaptive')
    stages = (Stage(PAIR),)
    samples = defaultdict(list)
    first_counts = Counter()
    # Warm imports and Z3 outside the measured pairs. Rotate order to share startup effects.
    evaluate(next(cases())[0], stages)
    for trial in range(len(modes)):
        with closing(sqlite3.connect(':memory:')) as db:
            world = World(db, 'benchmark')
            for index, (claim, expected) in enumerate(cases()):
                start = (trial + index) % len(modes)
                reference = None
                for mode in modes[start:] + modes[:start]:
                    first = None if mode == 'parallel' else 'interval'
                    if mode == 'adaptive':
                        view, event, revision = world.read('route', claim.id)
                        first = view['preferred_backend']
                        first_counts[first] += 1
                    wall, cpu = perf_counter_ns(), process_time_ns()
                    result = evaluate(claim, stages, first=first)
                    samples[mode].append((perf_counter_ns() - wall, process_time_ns() - cpu))
                    statuses = {e['solver']: e['status'] for e in result['evidence']}
                    if (tuple(e['solver'] for e in result['evidence']) != PAIR or
                            tuple(statuses.values()) != expected or (reference is not None and reference != result)):
                        raise ValueError(f'Unexpected evidence for {claim.id} under {mode}: {statuses}')
                    reference = result
                    if mode == 'adaptive':
                        world.observe(digest(claim.parameters), statuses, event, revision)
    if set(first_counts) != set(PAIR):
        raise ValueError('The benchmark did not exercise both routing preferences')
    report = {}
    for mode, pairs in samples.items():
        wall, cpu = zip(*pairs)
        report[mode] = dict(pairs=len(pairs), receipts=2 * len(pairs), median_ms=median(wall) / 1e6,
                            total_ms=sum(wall) / 1e6, cpu_ms=sum(cpu) / 1e6)
    return dict(adaptive_first=first_counts, schedules=report)


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2))
