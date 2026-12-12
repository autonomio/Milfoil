import json
from contextlib import closing, redirect_stderr
from io import StringIO
from pathlib import Path
import sqlite3
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from formalgen.solver_evidence import Evidence
from formalgen.world import HOLDOUT, VIEW_BYTES, World, chat, main, size


class WorldPilotTests(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(TemporaryDirectory())
        self.root = Path(scratch)
        self.db = self.enterContext(closing(sqlite3.connect(self.root / 'world.sqlite3')))
        self.world = World(self.db, 'kolmogorov')

    def response(self, digest, winner='z3'):
        _, read, revision = self.world.read('route')
        statuses = dict.fromkeys(('interval', 'z3'), 'inconclusive')
        statuses[winner] = 'supported'
        return self.world.observe(digest, statuses, read, revision)

    def test_admission_uses_fresh_cases_and_keeps_both_rules_for_routing(self):
        self.response('discovery')
        self.response('discovery')
        for n in range(HOLDOUT - 1):
            self.response(f'holdout-{n}')
        self.assertEqual(self.world.read('turn')[0]['preferred_backend'], 'interval')
        admitted = self.response('heldout-last', 'interval')
        view, _, _ = self.world.read('turn')
        self.assertEqual(view['preferred_backend'], 'z3')
        self.assertEqual(view['routing_evidence']['admission'], admitted)
        self.response('regime-return', 'interval')
        view, _, _ = self.world.read('turn')
        self.assertEqual(view['preferred_backend'], 'interval')
        self.assertEqual(view['routing_evidence']['admission'], admitted)
        events = list(self.world.events(0))
        self.assertEqual([e['sequence'] for e in events if e['event'] == 'admit'], [admitted])
        self.assertTrue(any(e['event'] == 'skip' and e['details']['reason'] == 'evidence already observed'
                            for e in events))

    def test_rejects_weak_confirmation(self):
        self.response('discovery')
        for n in range(HOLDOUT):
            self.response(f'holdout-{n}', 'z3' if n < 4 else 'interval')
        self.assertEqual(list(self.world.events(0))[-1]['event'], 'reject')
        self.assertEqual(self.world.read('turn')[0]['preferred_backend'], 'interval')

    def test_stale_evidence_cannot_advance_a_new_trial(self):
        _, read, revision = self.world.read('route')
        self.response('proposal')
        self.world.observe('stale', {'interval': 'inconclusive', 'z3': 'supported'}, read, revision)
        self.assertEqual(list(self.world.events(0))[-1]['details']['reason'], 'routing changed during the check')

    def test_bound_and_scope_survive_explicit_correction(self):
        initial = self.world.note('location', 'p. 10')
        correction = self.world.note('location', 'p. 11')
        self.assertEqual(list(self.world.events(initial))[-1]['details']['replaces'], initial)
        self.assertEqual(self.world.read('turn')[0]['notes'], {'location': 'p. 11'})
        for n in range(12):
            self.world.note(f'source-{n}', 'x' * 400)
        view, _, _ = self.world.read('turn')
        self.assertLessEqual(size(view), VIEW_BYTES)
        self.assertEqual(World(self.db, 'other').read('turn')[0]['notes'], {})
        self.assertIsNotNone(correction)
        secondary = World(self.db, 'other')
        with self.assertRaisesRegex(ValueError, 'memory is full'):
            for n in range(20):
                secondary.note(f'source-{n}', 'y' * 400)

    def test_verify_preserves_receipts_and_prioritizes_admitted_backend(self):
        plan = self.root / 'plan.json'
        calls = []

        def backend(name, claim):
            calls.append(name)
            status = 'supported' if name == 'z3' else 'inconclusive'
            return Evidence(name, claim.id, 'constraint' if name == 'z3' else 'bound', status, {})

        def verify(n):
            plan.write_text(json.dumps({'claims': [{'id': f'case-{n}', 'statement': 'Check x',
                                                   'parameters': {'interval': {'case': n}, 'z3': {'case': n}},
                                                   'stages': [{'solvers': ['interval', 'z3']}]}]}))
            profile = self.world.verify(plan)['profiles']['mathematical_possibility'][0]
            self.assertEqual([r['solver'] for r in profile['evidence']], ['interval', 'z3'])

        with patch('formalgen.solvergen._evaluate_backend', side_effect=backend):
            for n in range(HOLDOUT + 1):
                verify(n)
            self.assertEqual(calls[-2:], ['interval', 'z3'])
            verify(HOLDOUT + 1)
            self.assertEqual(calls[-2:], ['z3', 'interval'])
        self.assertEqual(self.world.read('turn')[0]['latest']['supported_claims'], 1)

    def test_turn_reloads_state_and_drops_transient_payload(self):
        self.world.note('next', 'Verify the threshold')
        args = SimpleNamespace(timeout_s=30, paper=[], model='test', message='SINGLE_TURN_MARKER')
        with patch('formalgen.world.CodexCLI.generate', return_value={'answer': 'Ready.'}) as generate:
            self.assertEqual(chat(self.world, args)['answer'], 'Ready.')
            args.message = 'What is next?'
            self.assertEqual(chat(self.world, args)['answer'], 'Ready.')
        first, second = [call.args for call in generate.call_args_list]
        self.assertNotEqual(first[4], second[4])
        self.assertFalse(first[4].exists())
        self.assertNotIn('SINGLE_TURN_MARKER', json.dumps(second[2]))
        self.assertEqual(second[2]['project_state']['notes']['next'], 'Verify the threshold')
        self.assertEqual([event['event'] for event in self.world.events(0)], ['note', 'read', 'read'])

    def test_conflicting_evidence_does_not_open_a_trial_or_count_as_support(self):
        plan = self.root / 'contradicted.json'
        plan.write_text(json.dumps({'claims': [{'id': 'case', 'statement': 'Check x',
                                               'parameters': {'interval': {}, 'z3': {}, 'scipy': {}},
                                               'stages': [{'solvers': ['interval', 'z3']}, {'solvers': ['scipy']}]}]}))
        statuses = {'interval': 'inconclusive', 'z3': 'supported', 'scipy': 'counterexample'}
        with patch('formalgen.solvergen._evaluate_backend',
                   side_effect=lambda name, claim: Evidence(name, claim.id, 'constraint', statuses[name], {})):
            self.world.verify(plan)
        self.assertEqual([event['event'] for event in self.world.events(0)], ['read', 'skip', 'verify'])
        latest = self.world.read('turn')[0]['latest']
        self.assertEqual((latest['supported_claims'], latest['counterexample_claims']), (0, 1))

    def test_verify_rejects_empty_stages_before_reading_the_world(self):
        plan = self.root / 'empty-stages.json'
        plan.write_text(json.dumps({'claims': [{'id': 'case', 'statement': 'Check x', 'stages': []}]}))
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main(['--db', str(self.root / 'world.sqlite3'), '--scope', 'kolmogorov', 'verify', str(plan)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('Each claim needs at least one solver stage', stderr.getvalue())
        self.assertEqual(list(self.world.events(0)), [])

    def test_turn_reports_a_paper_extraction_failure_without_starting_codex(self):
        paper = self.root / 'unreadable.pdf'
        paper.touch()
        stderr = StringIO()
        with (patch('formalgen.world.read_pdf', side_effect=CalledProcessError(1, ['pdftotext'])),
              patch('formalgen.world.CodexCLI.generate') as generate,
              redirect_stderr(stderr), self.assertRaises(SystemExit) as error):
            main(['--db', str(self.root / 'world.sqlite3'), '--scope', 'kolmogorov',
                  'turn', 'Read it', '--paper', str(paper)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn(f'Could not extract text from {paper.resolve()}', stderr.getvalue())
        generate.assert_not_called()
        self.assertEqual(list(self.world.events(0)), [])
