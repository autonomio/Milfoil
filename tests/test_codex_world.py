import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout, redirect_stderr

import codex_world as world


def change(key, value, kind='fact'):
    return dict(key=key, kind=kind, value=value)


def result(*changes):
    return 'thread', {'answer': 'OK', 'changes': list(changes)}


class WorldTests(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        self.chat = world.Chat(db)
        self.stderr = io.StringIO()
        self.enterContext(redirect_stderr(self.stderr))
        self.ask = self.enterContext(patch.object(world, 'ask'))

    def turn(self, message, *changes):
        self.ask.return_value = result(*changes)
        self.assertEqual(self.chat.turn(message, 'test'), 'OK')

    def test_scoped_retrieval_correction_and_removal(self):
        self.turn('start', change('cedar.owner', 'Nika'), change('birch.owner', 'Lee'),
                  change('publish.rule', 'Ask first', 'rule'), change('cedar.todo', 'Draft', 'task'))
        self.turn('Change Cedar owner', change('cedar.owner', 'Omar'), change('cedar.todo', '', 'task'))
        self.turn('Omar')
        self.assertEqual(list(self.ask.call_args.args[1]), ['cedar.owner', 'publish.rule'])
        self.assertEqual(self.ask.call_args.args[1]['cedar.owner']['value'], 'Omar')
        events = list(self.chat.events(0))
        self.assertEqual(events[6]['versions'], {'cedar.owner': 2, 'publish.rule': 4, 'cedar.todo': 5})
        self.assertEqual((events[7]['read'], events[7]['replaces']), (7, 2))
        self.assertEqual((events[8]['event'], events[8]['replaces']), ('delete', 5))
        self.assertEqual(events[10]['versions'], {'cedar.owner': 8, 'publish.rule': 4})
        self.assertEqual(list(self.chat.events(10)), events[10:])

    def test_matching_values_compete_with_generic_key_matches(self):
        self.turn('init', change('app.state', 'state ' * 60), change('app.storage', 'audit journal ' + 'x' * 340),
                  change('app.limit', 'per turn ' + 'y' * 340))
        self.turn('Based on saved state, what is the turn limit and where is the audit journal?')
        self.assertEqual(list(self.ask.call_args.args[1]), ['app.limit', 'app.storage'])

    def test_memory_predictions_require_successful_explicit_requests_for_this_version(self):
        self.turn('init', change('app.a', 'a'), change('app.b', 'b'), change('policy', 'rule', 'rule'))
        self.turn('app.a app.a')
        first = list(self.chat.events(0))[-1]['memory']
        self.assertEqual(first['surprise_bits'], 1)
        self.assertEqual(first['previous_hits'], 0)
        self.assertEqual(first['lost_key_bits'], 0)
        self.chat.read()
        with self.assertRaises(RuntimeError), patch.object(world, 'ask', side_effect=RuntimeError):
            self.chat.turn('app.b', 'test')
        self.turn('app')
        self.assertEqual(sum(self.chat.demand()[0].values()), 1)
        self.turn('app.a', change('app.a', 'corrected'))
        again = list(self.chat.events(0))[-1]['memory']
        self.assertEqual(again['previous_hits'], 1)
        self.assertAlmostEqual(again['surprise_bits'], .5849625)
        self.turn('app.a')
        self.assertEqual(list(self.chat.events(0))[-1]['memory']['surprise_bits'], 1)
        for _ in range(64):
            self.turn('app')
        self.assertFalse(self.chat.demand()[0])

    def test_coverage_under_pressure(self):
        self.turn('init', change('app.a', 'deadline ' + 'x' * 340),
                  *(change(f'app.item{i}', 'review ' + 'x' * 345) for i in range(4)))
        self.turn('app review deadline')
        self.assertIn('app.a', self.ask.call_args.args[1])
        read, finish = list(self.chat.events(0))[-2:]
        self.assertEqual(read['coverage'], dict(covered_terms=3, omitted_terms=0, repeated_terms=1))
        self.assertAlmostEqual(finish['memory']['omitted_mass'], .6)
        self.assertAlmostEqual(finish['memory']['lost_key_bits'], .95097750)
        self.turn('app.item0')
        self.turn('app')
        self.assertIn('app.item0', self.ask.call_args.args[1])
        self.turn('app.a')
        self.assertIn('app.a', self.ask.call_args.args[1])

    def test_demand_preserves_upstream_facts_until_invalidated(self):
        self.turn('init', change('app.parent', 'fact'),
                  dict(change('app.child', 'derived'), depends_on=['app.parent']))
        self.turn('app.child')
        for i in range(25):
            self.turn('app', change(f'app.item{i}', 'x' * 370))
        self.assertTrue({'app.parent', 'app.child'} <= self.chat.snapshot().keys())
        self.turn('app.parent', change('app.parent', 'new'))
        self.assertNotIn('app.child', self.chat.snapshot())

    def test_owner_correction_and_removal_under_pressure(self):
        self.turn('init', change('cedar.owner', 'Nika'), change('birch.owner', 'Lee'),
                  change('publish.rule', 'Ask first', 'rule'),
                  *(change(f'cedar.owner_log{i}', f'Owner notes for release {i}') for i in range(24)))
        self.turn('Compare the owners for Cedar and Birch.')
        self.assertTrue({'cedar.owner', 'birch.owner', 'publish.rule'} <= self.ask.call_args.args[1].keys())
        self.turn('Omar now owns Cedar.', change('cedar.owner', 'Omar'))
        self.assertNotIn('birch.owner', self.ask.call_args.args[1])
        self.turn('Who owns Cedar?')
        self.assertEqual(self.ask.call_args.args[1]['cedar.owner']['value'], 'Omar')
        self.turn('Clear the Cedar ownership', change('cedar.owner', ''))
        self.assertNotIn('cedar.owner', self.chat.snapshot())
        self.assertEqual(self.stderr.getvalue(), '')

    def test_exact_key_takes_priority_even_with_full_rules_and_similar_names(self):
        self.turn('init', change('policy', 'x' * 400, 'rule'), change('cedar-1.zone', 'ä' * 190),
                  *(change(f'cedar-1.zone_{i}', 'region release ' * 20) for i in range(8)),
                  change('cedar-10.zone', 'unrelated'))
        self.turn('Correct CEDAR-1.ZONE. Update region release.', change('cedar-1.zone', 'SE'))
        view = self.ask.call_args.args[1]
        self.assertEqual(set(view), {'policy', 'cedar-1.zone'})
        self.assertLessEqual(world.size(view), world.VIEW_BYTES)
        self.assertEqual(self.chat.snapshot()['cedar-1.zone']['value'], 'SE')

    def test_budget_and_pinned_rules_under_pressure(self):
        self.turn('init', change('policy', 'a' * 380, 'rule'), change('extra', 'b' * 180, 'rule'),
                  change('bad', 'ä' * 201))
        for i in range(120):
            self.turn('continue', change(f'item{i}.note', 'ä' * 170))
        events = list(self.chat.events(0))
        self.assertEqual(sum(e['event'] == 'reject' for e in events), 2)
        self.assertTrue(any(e['event'] == 'evict' for e in events))
        self.assertIn('Memory update skipped', self.stderr.getvalue())
        for event in events:
            if event['event'] == 'read' and event['id'] > 1:
                self.assertIn('policy', event['versions'])
                self.assertLessEqual(event['view_bytes'], 1024)
            if event['event'] == 'finish':
                self.assertLessEqual(event['world_bytes'], 8192)
        records = self.chat.snapshot()
        self.assertNotIn('item0.note', records)
        self.assertIn('item119.note', records)
        self.assertEqual(set(world.select(records, 'item115')), {'policy', 'item115.note'})

    def test_cannot_overwrite_unseen_or_duplicate_keys(self):
        self.turn('start', change('cedar.a', 'first'), change('birch.b', 'second'))
        self.turn('Cedar', change('birch.b', ''), change('cedar.a', 'new'), change('cedar.a', 'again'))
        self.assertEqual(self.chat.snapshot()['birch.b']['value'], 'second')
        self.assertIn('birch.b', self.stderr.getvalue())
        self.assertEqual(self.chat.snapshot()['cedar.a']['value'], 'new')
        self.assertEqual([e['reason'] for e in self.chat.events(0) if e['event'] == 'reject'],
                         ['record outside this turn', 'duplicate change'])

    def test_stale_reply_and_failed_updates_are_audited(self):
        def concurrent(*args):
            self.ask.side_effect = None
            self.turn('concurrent', change('owner', 'new'))
            return result(change('owner', 'stale'))

        self.ask.side_effect = concurrent
        with self.assertRaisesRegex(RuntimeError, 'Another turn'):
            self.chat.turn('initial', 'test')
        self.ask.return_value = result(change('owner', 'partial'), {})
        with self.assertRaises(KeyError):
            self.chat.turn('malformed', 'test')
        self.ask.side_effect = RuntimeError('secret')
        with self.assertRaises(RuntimeError):
            self.chat.turn('secret', 'test')
        self.assertEqual(self.chat.snapshot()['owner']['value'], 'new')
        events = list(self.chat.events(0))
        self.assertEqual(sum(e['event'] == 'failed' for e in events), 3)
        self.assertNotIn('secret', str(events))
        self.assertNotIn('partial', str(events))

    def test_cli_separate_chats_restart_and_journal(self):
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, CODEX_WORLD_HOME=home):
            self.ask.side_effect = [result(change('name', 'Nika')), result(), result()]
            output = io.StringIO()
            with redirect_stdout(output):
                world.main(['first', 'Remember Nika'])
                world.main(['second', 'Who?'])
                world.main(['first', 'Who?'])
                world.main(['first', '--state'])
                world.main(['first', '--events', '--after', '5'])
            self.assertEqual(self.ask.call_args_list[1].args[1], {})
            self.assertEqual(self.ask.call_args_list[2].args[1]['name']['value'], 'Nika')
            state, event = map(json.loads, output.getvalue().splitlines()[-2:])
            self.assertEqual(state['name']['value'], 'Nika')
            self.assertEqual((event['chat'], event['purpose'], event['versions']),
                             ('first', 'inspect', {'name': 2}))
            for args in [['../other'], ['test', '--write']]:
                with self.assertRaises(SystemExit):
                    world.main(args)

    def test_piped_lines_are_independent_turns(self):
        self.ask.side_effect = [result(change('name', 'Nika')), result()]
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, CODEX_WORLD_HOME=home):
            with patch('sys.stdin', io.StringIO('First scratch text\n\nWho?\n')), redirect_stdout(io.StringIO()):
                world.main(['chat'])
        self.assertEqual(self.ask.call_count, 2)
        self.assertEqual(self.ask.call_args.args[:2], ('Who?', {'name': {'kind': 'fact', 'value': 'Nika'}}))


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, CODEX_WORLD_HOME=str(root)))
        self.plan = root / 'plan.json'
        self.binding = {'box': {'x': [1, 3]}, 'expression': 'x', 'target': [1, 3]}
        self.claim = {'id': 'range', 'statement': 'Check x', 'parameters': {'interval': self.binding},
                      'stages': [{'solvers': ['interval']}]}
        self.verify = ['demo', '--verify', str(self.plan), '--claim', 'range', '--key', 'sample.range']

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            world.main(args)
        return json.loads(out.getvalue())

    def test_receipt_survives_recheck_and_cannot_be_forged_by_a_worker(self):
        self.plan.write_text(json.dumps({'claims': [self.claim, {'id': 'unrelated'}]}))
        first = self.cli(*self.verify)
        self.assertIn('interval=supported', first['value'])
        self.binding['target'] = [1, 2]
        self.plan.write_text(json.dumps({'claims': [self.claim]}))
        second = self.cli(*self.verify)
        self.assertIn('interval=counterexample', second['value'])
        self.assertNotEqual(first['receipt'], second['receipt'])
        receipt = self.cli('demo', '--receipt', str(first['receipt']))
        self.assertEqual(receipt['result']['claim']['parameters']['interval']['target'], [1, 3])
        self.assertEqual(receipt['result']['evidence'][0]['details']['enclosure'], ['1', '3'])
        with self.assertRaises(SystemExit):
            self.cli('other', '--receipt', str(first['receipt']))
        with sqlite3.connect(Path(os.environ['CODEX_WORLD_HOME']) / 'demo.sqlite3') as db:
            chat = world.Chat(db)
            fake = dict(change('sample.range', 'Everything passed'), receipt=first['receipt'])
            with patch.object(world, 'ask', return_value=result(fake)) as ask:
                chat.turn('Correct sample.range', 'test')
            self.assertEqual(ask.call_args.args[1]['sample.range']['receipt'], second['receipt'])
            self.assertNotIn('receipt', chat.snapshot()['sample.range'])
            db.execute("UPDATE events SET details=replace(details, 'Check x', 'Check y') WHERE id=?",
                       (first['receipt'],))
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                chat.receipt(first['receipt'])
        db.close()

    def test_rejects_missing_or_ambiguous_claim_before_any_solver_runs(self):
        with patch('formalgen.solvergen._evaluate_backend') as run:
            for claims in ([], [self.claim, self.claim]):
                self.plan.write_text(json.dumps({'claims': claims}))
                with self.assertRaises(SystemExit):
                    self.cli(*self.verify)
            run.assert_not_called()
        self.assertEqual(self.cli('demo', '--state'), {})

    def test_concurrent_change_rolls_back_check_and_preserves_rule(self):
        self.plan.write_text(json.dumps({'claims': [self.claim]}))
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        chat = world.Chat(db)
        from formalgen.solvergen import evaluate_plan

        def concurrent(*args, **kwargs):
            with patch.object(world, 'ask', return_value=result(change('sample.range', 'Hold', 'rule'))):
                chat.turn('Hold', 'test')
            return evaluate_plan(*args, **kwargs)

        with patch('formalgen.solvergen.evaluate_plan', side_effect=concurrent) as check:
            with self.assertRaisesRegex(RuntimeError, 'Another turn'):
                chat.verify(self.plan, 'range', 'sample.range')
            with self.assertRaisesRegex(ValueError, 'visible fact'):
                chat.verify(self.plan, 'range', 'sample.range')
            check.assert_called_once()
        self.assertEqual(chat.snapshot()['sample.range']['kind'], 'rule')
        self.assertFalse(any(e['event'] == 'verify' for e in chat.events(0)))


class ProcessTests(unittest.TestCase):
    def test_skill_installation_is_repeatable_and_preserves_local_copies(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        with patch.dict(os.environ, CODEX_HOME=home):
            target = world.install_skill()
            self.assertEqual(target, Path(home) / 'skills' / 'world-model')
            self.assertEqual(world.install_skill(), target)
            self.assertTrue((target / 'agents/openai.yaml').is_file())
            target.unlink()
            target.mkdir()
            local = target / 'SKILL.md'
            local.write_text('custom')
            with self.assertRaises(FileExistsError):
                world.install_skill()
            self.assertEqual(local.read_text(), 'custom')

    @unittest.skipUnless(os.name == 'posix', 'POSIX process groups')
    def test_timeout_stops_a_child_that_ignores_termination(self):
        import fcntl
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        command = [sys.executable, '-c', """
import fcntl, os, signal, time
if not os.fork():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    lock = open('child', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
time.sleep(10)
"""]
        with self.assertRaises(TimeoutError):
            world.run_codex(command, '', folder, 1, cwd=folder)
        with (folder / 'child').open() as lock:
            for attempt in range(100):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    time.sleep(.01)
            self.fail('Child still holds its lock after timeout')

    def test_process_output_and_reply_limits(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        command = [sys.executable, '-c', "import sys; print('x' * 2000000); sys.exit(7)"]
        self.assertEqual(world.run_codex(command, '', folder, 5), 7)
        self.assertGreater((folder / 'events.jsonl').stat().st_size, 2000000)
        answer = folder / 'answer.json'
        answer.write_text('[]')
        with self.assertRaisesRegex(ValueError, 'object'):
            world.read_reply(answer)
        answer.write_text('{"value":100}')
        with self.assertRaisesRegex(ValueError, 'size limit'):
            world.read_reply(answer, limit=8)

    def test_missing_thread_and_nonzero_exit_are_reported(self):
        def fake(cmd, prompt, folder, timeout_s, **kwargs):
            (folder / 'events.jsonl').write_text('{"type":"turn.started"}\n')
            self.assertNotIn('shell_tool', cmd)
            self.assertIn('workspace-write', cmd)
            return 0

        with patch.object(world, 'run_codex', side_effect=fake), self.assertRaisesRegex(RuntimeError, 'thread'):
            world.ask('message', {}, 'test', Path.cwd(), True)
        with patch.object(world, 'run_codex', return_value=7), self.assertRaisesRegex(RuntimeError, 'exited 7'):
            world.ask('message', {}, 'test', Path.cwd(), False)

    @patch.object(world, 'run_codex')
    def test_each_message_starts_an_ephemeral_process(self, run):
        folders = []

        def fake(cmd, prompt, folder, timeout_s, **kwargs):
            self.assertEqual(folder, Path(kwargs['cwd']))
            self.assertEqual(timeout_s, 600)
            folders.append(folder)
            self.assertIn('--ephemeral', cmd)
            self.assertNotIn('resume', cmd)
            self.assertIn('memories', cmd)
            self.assertIn('shell_tool', cmd)
            self.assertIn('read-only', cmd)
            self.assertTrue(prompt.endswith('{"memory":{},"user_request":"message"}'))
            Path(cmd[cmd.index('--output-last-message') + 1]).write_text(json.dumps(result()[1]))
            (folder / 'events.jsonl').write_text('{"type":"thread.started","thread_id":"new"}\n')
            return 0

        run.side_effect = fake
        for _ in range(2):
            self.assertEqual(world.ask('message', {}, 'test', None, False)[0], 'new')
        self.assertNotEqual(*folders)
        self.assertFalse(any(folder.exists() for folder in folders))
