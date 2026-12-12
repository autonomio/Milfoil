"""Freshness checks use real solvers and never require a model account."""

from contextlib import closing, redirect_stderr
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import codex_world as world
from formalgen.preferences import Preferences
from formalgen.solvergen import evaluate_plan


KEYS = ['spring.k4', 'spring.k5']
PAIR = ('spring.force', 'k4', 'k5')


def spring(k, extension):
    return dict(id=f'k{k}', statement=f'Force at {k} N/m stays at or below 480 mN',
                assumptions=['Ideal linear spring'], domain={'mm': [80, extension]},
                parameters=dict(
                    interval=dict(box={'x': [80, extension]}, expression=['*', k, 'x'], target=[0, 480]),
                    z3=dict(variables={'x': 'real'},
                            assumptions=[dict(coefficients={'x': 1}, op='>=', rhs=80),
                                         dict(coefficients={'x': 1}, op='<=', rhs=extension)],
                            target=dict(coefficients={'x': k}, op='<=', rhs=480))),
                stages=[{'solvers': ['z3', 'interval']}])


def change(key, value, *parents):
    return dict(key=key, kind='fact', value=value, depends_on=list(parents))


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plan = self.root / 'plan.json'
        self.db = self.enterContext(closing(sqlite3.connect(self.root / 'chat.sqlite3')))
        self.chat = world.Chat(self.db)
        self.policy = Preferences(self.chat, self.root, 'demo')
        self.specs = [spring(4, 120), spring(5, 120)]
        self.write()
        self.enterContext(redirect_stderr(io.StringIO()))

    def write(self):
        self.plan.write_text(json.dumps({'claims': self.specs}))

    def verify(self, i=0):
        return self.chat.verify(self.plan, self.specs[i]['id'], KEYS[i])['receipt']

    def turn(self, prompt, *changes):
        with patch.object(world, 'ask', return_value=('test', dict(answer='ok', changes=list(changes)))) as worker:
            self.chat.turn(prompt, 'test')
            return worker.call_args.args[1]

    def test_spring_regression_rechecks_on_demand_and_preserves_receipts(self):
        first = self.verify()
        self.verify(1)
        original = self.policy.choose(*PAIR, checks=KEYS)
        self.assertEqual((original['reason'], original['choice']), ('verified', 'k4'))
        self.specs = [spring(4, 140), spring(5, 140)]
        self.write()
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            self.policy.take(original['id'])
        with patch('formalgen.solvergen.evaluate_plan', wraps=evaluate_plan) as run:
            inspected = self.chat.read()[2]
            self.assertEqual(inspected[KEYS[0]]['stale'], first)
            self.assertNotIn('receipt', inspected[KEYS[0]])
            run.assert_not_called()
            for _ in range(2):
                new = self.policy.choose(*PAIR, checks=KEYS)
                self.assertEqual((new['reason'], new['choice']), ('blocked', None))
            self.assertEqual(run.call_count, 2)
        self.assertEqual(self.chat.receipt(first)['result']['claim']['domain']['mm'], [80, 120])
        events = list(self.chat.events(0))
        self.assertEqual(sum(e['event'] == 'invalidate' for e in events), 2)
        self.assertEqual(sum(e.get('refresh_of') == first for e in events), 1)
        self.assertEqual(self.policy.report(PAIR[0])['decisions'], 0)

    def test_only_affected_claim_runs_and_only_when_needed(self):
        first = self.verify()
        other = self.chat.verify(self.plan, 'k5', 'other.force')
        self.specs[0]['assumptions'].append('New assumption')
        self.write()
        with patch('formalgen.solvergen.evaluate_plan', wraps=evaluate_plan) as run:
            self.turn('Hello')
            self.assertEqual(self.turn('other.force')['other.force']['receipt'], other['receipt'])
            run.assert_not_called()
            view = self.turn('spring.k4')
            self.assertNotEqual(view['spring.k4']['receipt'], first)
            self.assertNotIn(str(self.root), world.encode(view))
            self.plan.write_text(json.dumps({'claims': self.specs[::-1]}, sort_keys=True, indent=2))
            self.turn('spring.k4')
            run.assert_called_once()

    def test_missing_ambiguous_and_external_replacements_cannot_run(self):
        first = self.verify()
        self.plan.unlink()
        with patch('formalgen.solvergen.evaluate_plan') as run:
            self.assertEqual(self.turn('spring.k4')['spring.k4']['stale'], first)
            self.specs.append(self.specs[0])
            self.write()
            with self.assertRaisesRegex(ValueError, 'current solver receipt'):
                self.policy.choose(*PAIR, checks=KEYS)
            self.specs = [dict(spring(4, 120), stages=[dict(solvers=['calculix'])],
                               parameters=dict(calculix={'calculix_ccx': 'changed'}))]
            self.write()
            self.assertNotIn('receipt', self.turn('spring.k4')['spring.k4'])
            run.assert_not_called()
        self.specs = [spring(4, 140)]
        self.write()
        self.assertIn('counterexample', self.turn('spring.k4')['spring.k4']['value'])

    def test_exact_key_does_not_refresh_other_stale_claims(self):
        self.verify()
        other = self.verify(1)
        self.specs = [spring(4, 140), spring(5, 140)]
        self.write()
        with patch('formalgen.solvergen.evaluate_plan', wraps=evaluate_plan) as run:
            view = self.turn('Check spring.k4')
            self.assertIn('counterexample', view['spring.k4']['value'])
            self.assertEqual(view['spring.k5']['stale'], other)
            run.assert_called_once()

    def test_external_file_changes_invalidate_without_automatic_execution(self):
        for i, (solver, params) in enumerate([('lean', dict(lean_certificate='check.lean')),
                                              ('calculix', dict(calculix_deck_files=['mesh.inp']))]):
            source = self.root / ('check.lean' if not i else 'mesh.inp')
            source.write_text('v1')
            self.specs[i].update(stages=[dict(solvers=[solver])], parameters={solver: params})
            self.write()
            fixture = {'profiles': {'example': [{'evidence': [dict(solver=solver, status='supported')]}]}}
            with patch('formalgen.solvergen.evaluate_plan', return_value=fixture) as run:
                seq = self.verify(i)
                source.write_text('v2')
                self.assertEqual(self.turn(KEYS[i])[KEYS[i]]['stale'], seq)
                run.assert_called_once()

    def test_changed_during_verification_does_not_commit(self):
        def move(*args, **kwargs):
            self.specs[0] = spring(4, 140)
            self.write()
            return evaluate_plan(*args, **kwargs)
        with patch('formalgen.solvergen.evaluate_plan', side_effect=move):
            with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
                self.verify()
        self.assertEqual(self.chat.snapshot(), {})
        self.assertEqual([e['event'] for e in self.chat.events(0)], ['read', 'failed'])

    def test_chained_conclusions_expire_on_source_change(self):
        self.verify()
        self.turn('spring.k4', change('spring.limit', 'OK', 'spring.k4'),
                  change('spring.design', 'Use k4', 'spring.limit'), change('spring.owner', 'Lee'))
        self.assertIn('spring.design', self.chat.snapshot())
        self.specs[0] = spring(4, 140)
        self.write()
        view = self.turn('spring.design')
        self.assertEqual(set(view), {'spring.k4', 'spring.owner'})
        self.assertIn('counterexample', view['spring.k4']['value'])
        self.assertEqual(sum(e['event'] == 'invalidate' for e in self.chat.events(0)), 3)

    def test_worker_cannot_commit_after_hidden_input_changes(self):
        self.verify()
        self.turn('spring.k4', change('project.design', 'Use k4', 'spring.k4'))

        def move(request, view, *args):
            self.assertEqual(set(view), {'project.design'})
            self.specs[0] = spring(4, 140)
            self.write()
            return 'test', dict(answer='ok', changes=[change('project.next', 'Proceed')])

        with patch.object(world, 'ask', side_effect=move), self.assertRaisesRegex(ValueError, 'evidence changed'):
            self.chat.turn('project.design', 'test')
        self.assertEqual(set(self.chat.read()[2]), {'spring.k4'})

    def test_correction_deletion_eviction_and_unknown_parent(self):
        for replacement in ('revised', ''):
            self.turn('project', change('project.input', 'original'),
                      change('project.output', 'result', 'project.input'),
                      change('project.unknown', 'invented', 'missing'))
            self.assertNotIn('project.unknown', self.chat.snapshot())
            self.turn('project.input', change('project.input', replacement))
            self.assertNotIn('project.output', self.chat.snapshot())
        self.turn('project', change('project.a', 'base'), change('project.b', 'result', 'project.a'))
        self.turn('fill', *(change(f'noise.item{i}', 'x' * 385) for i in range(20)))
        self.assertNotIn('project.b', self.chat.snapshot())
        self.assertTrue(any(e['event'] == 'invalidate' and e['key'] == 'project.b' for e in self.chat.events(0)))
        self.assertLessEqual(world.size(self.chat.snapshot()), 8192)
