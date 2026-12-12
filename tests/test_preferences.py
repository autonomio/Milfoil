import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from unittest.mock import patch

import codex_world as world
from formalgen.preferences import Preferences


PAIR = ('engineering.fix', 'local', 'shared')


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, CODEX_WORLD_HOME=str(self.root)))

    def policy(self, chat='demo', profile=None):
        db = self.enterContext(closing(sqlite3.connect(self.root / f'{chat}.sqlite3')))
        return Preferences(world.Chat(db), self.root, chat, profile)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            world.main(args)
        return json.loads(out.getvalue())

    def teach(self, policy, count=3):
        for _ in range(count):
            decision = policy.choose(*PAIR)
            policy.feedback(decision['id'], 'local', 'card')

    def verify(self, policy, key, upper):
        spec = dict(id='range', statement='Check x', stages=[dict(solvers=['interval'])],
                    parameters={'interval': dict(box={'x': [1, 3]}, expression='x', target=[1, upper])})
        path = self.root / f'{key}.json'
        path.write_text(json.dumps({'claims': [spec]}))
        return policy.chat.verify(path, 'range', key)

    def test_cold_start_asks_before_a_worker_can_run(self):
        decision = self.cli('demo', '--choose', *PAIR)
        self.assertEqual(decision['card']['options'][:2], ['local', 'shared'])
        self.assertIsNone(decision['choice'])
        with patch.object(world, 'ask') as ask:
            with self.assertRaises(SystemExit):
                self.cli('demo', '--use', decision['id'], '-C', '.', '--write', '--', 'Implement')
            ask.assert_not_called()
        self.cli('demo', '--feedback', decision['id'], 'shared', '--source', 'once')
        reply = {'answer': '"Done"', 'changes': [], 'feedback': {'choice': 'shared', 'source': 'rule'}}
        with patch.object(world, 'ask', return_value=('fixture', reply)) as ask:
            self.assertEqual(self.cli('demo', '--use', decision['id'], '--', 'Implement'), 'Done')
            self.assertEqual(ask.call_args.args[-1], dict(context='engineering.fix', choice='shared'))
            with self.assertRaises(SystemExit):
                self.cli('demo', '--use', decision['id'], '--', 'Implement')
            ask.assert_called_once()
        self.assertEqual(self.cli('demo', '--choose', *PAIR)['model']['observations'], 0)

    def test_predictions_do_not_train_or_inflate_agreement(self):
        policy = self.policy()
        self.teach(policy)
        for _ in range(20):
            decision = policy.choose('engineering.fix', 'shared', 'local')
            self.assertEqual((decision['reason'], decision['choice']), ('prediction', 'local'))
            self.assertEqual(decision['model']['observations'], 3)
            self.assertIn('3 of 3', decision['explanation'])
            self.assertEqual(policy.take(decision['id'])['explanation'], decision['explanation'])
        report = policy.report(PAIR[0])
        self.assertEqual((report['decisions'], report['questions'], report['judged']), (23, 3, 0))
        with self.assertRaisesRegex(ValueError, 'No card'):
            policy.feedback(decision['id'], 'local', 'card')
        policy.feedback(decision['id'], 'local', 'chat')
        correction = policy.choose(*PAIR)
        policy.feedback(correction['id'], 'shared', 'correction')
        report = policy.report(PAIR[0])
        self.assertEqual((report['matched'], report['judged']), (1, 2))
        self.assertEqual(policy.choose(*PAIR)['reason'], 'ask')
        self.assertEqual(policy.choose(*PAIR)['model']['observations'], 1)

    def test_conflict_forces_questions_despite_long_prior_agreement(self):
        policy = self.policy()
        self.teach(policy)
        for _ in range(20):
            policy.feedback(policy.choose(*PAIR)['id'], 'local', 'chat')
        surprise = policy.choose(*PAIR, uncertain=True)
        self.assertEqual(surprise['reason'], 'ask')
        policy.feedback(surprise['id'], 'shared', 'card')
        self.assertEqual(policy.choose(*PAIR)['reason'], 'ask')

    def test_rule_one_off_exception_and_explicit_retraction(self):
        p = self.policy()
        p.feedback(p.choose(*PAIR)['id'], 'shared', 'rule')
        auto = p.choose(*PAIR)
        self.assertEqual((auto['reason'], auto['choice']), ('rule', 'shared'))
        with self.assertRaisesRegex(ValueError, 'Explicit rule'):
            p.feedback(auto['id'], 'local', 'chat')
        p.feedback(auto['id'], 'local', 'once')
        self.assertEqual(p.take(auto['id'])['choice'], 'local')
        self.assertEqual(p.choose(*PAIR)['choice'], 'shared')
        clarification = p.choose(*PAIR, uncertain=True)
        p.feedback(clarification['id'], 'local', 'card')
        self.assertEqual(p.take(clarification['id'])['choice'], 'local')
        self.assertEqual(p.choose(*PAIR)['choice'], 'shared')
        p.feedback(p.choose(*PAIR)['id'], '-', 'reset')
        self.assertEqual(p.choose(*PAIR)['reason'], 'ask')
        self.assertEqual(p.choose(*PAIR)['model']['observations'], 0)

    def test_deferral_and_an_ordinary_chat_choice(self):
        p = self.policy()
        token = p.choose(*PAIR)['id']
        p.feedback(token, '-', 'defer')
        with self.assertRaisesRegex(ValueError, 'Unanswered'):
            p.take(token)
        next_choice = p.choose(*PAIR)
        self.assertEqual(next_choice['model']['observations'], 0)
        p.feedback(next_choice['id'], 'local', 'chat')
        self.assertEqual(p.report(PAIR[0])['questions'], 1)
        self.assertEqual(p.report(PAIR[0])['models'][0]['observations'], 1)

    def test_profile_requires_opt_in_and_decisions_belong_to_one_chat(self):
        first = self.policy('one', 'work')
        second = self.policy('two', 'work')
        self.teach(first)
        self.assertEqual(second.choose(*PAIR)['choice'], 'local')
        self.assertEqual(second.choose('translation.fix', 'local', 'shared')['reason'], 'ask')
        self.assertEqual(second.choose('engineering.fix', 'local', 'rewrite')['reason'], 'ask')
        for p in (self.policy('one'), self.policy('two'), self.policy('two', 'other')):
            self.assertEqual(p.choose(*PAIR)['reason'], 'ask')
        pending = first.choose(*PAIR)
        with self.assertRaisesRegex(ValueError, 'Unknown decision'):
            second.feedback(pending['id'], 'shared', 'correction')
        second.feedback(second.choose(*PAIR)['id'], 'shared', 'correction')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            first.feedback(pending['id'], 'local', 'chat')
        with self.assertRaisesRegex(ValueError, 'stale'):
            first.take(pending['id'])

    def test_rejects_repeated_or_malformed_labels(self):
        policy = self.policy()
        decision = policy.choose(*PAIR)
        for pick, source in [('alternative', 'card'), ('shared', 'prediction'), ('local', 'reset')]:
            with self.assertRaises(ValueError):
                policy.feedback(decision['id'], pick, source)
        policy.feedback(decision['id'], 'local', 'card')
        with self.assertRaisesRegex(ValueError, 'already'):
            policy.feedback(decision['id'], 'local', 'card')
        with patch.object(world.Chat, 'verify') as verify, self.assertRaises(SystemExit):
            self.cli('demo', '--verify', 'test.json', '--key', 'abc', '--claim', 'abc', '--trial', 'bad context', 'abc')
        verify.assert_not_called()
        for args in [('--choose', 'scope', 'same', 'same'), ('--choose', *PAIR, '--profile', '../other'),
                     ('--source', 'rule'), ('--checks', 'one', 'two'), ('--use', 'x')]:
            with self.assertRaises(SystemExit):
                self.cli('demo', *args)

    def test_receipts_gate_choices_and_only_order_future_tests(self):
        p = self.policy()
        self.teach(p)
        self.verify(p, 'a', 2)
        self.verify(p, 'b', 3)
        for _ in range(2):
            decision = p.choose(*PAIR, checks=['a', 'b'])
            self.assertEqual((decision['reason'], decision['choice']), ('verified', 'shared'))
        with self.assertRaisesRegex(ValueError, 'solver outcome'):
            p.feedback(decision['id'], 'shared', 'chat')
        ranking = p.test_order(*PAIR)
        self.assertEqual(ranking['test_first'], 'shared')
        self.assertEqual(ranking['scores']['shared']['tested'], 1)
        self.assertEqual(p.choose(*PAIR)['choice'], 'local')
        self.verify(p, 'b', 1)
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            p.take(decision['id'])
        blocked = p.choose(*PAIR, checks=['a', 'b'])
        self.assertEqual(blocked['reason'], 'blocked')
        with self.assertRaises(ValueError):
            p.take(blocked['id'])
        with self.assertRaisesRegex(ValueError, 'current solver receipt'):
            p.choose(*PAIR, checks=['a', 'missing'])
        self.assertEqual(p.choose(*PAIR)['model']['observations'], 3)

    def test_solver_cannot_override_a_standing_constraint(self):
        p = self.policy()
        p.feedback(p.choose(*PAIR)['id'], 'local', 'rule')
        self.verify(p, 'a', 2)
        self.verify(p, 'b', 3)
        self.assertEqual(p.choose(*PAIR, checks=['a', 'b'])['reason'], 'blocked')
        self.verify(p, 'a', 3)
        self.assertEqual(p.choose(*PAIR, checks=['a', 'b'])['choice'], 'local')

    def test_objective_exploration_deduplication_and_abstention(self):
        def trial(arm, claim, params):
            plan = self.root / f'{arm}.json'
            spec = dict(id=claim, statement=claim, stages=[dict(solvers=['interval'])],
                        parameters={'interval': params})
            plan.write_text(json.dumps({'claims': [spec]}))
            return self.cli('demo', '--verify', str(plan), '--claim', claim, '--key', arm,
                            '--trial', 'engineering.fix', arm)

        def order():
            return self.cli('demo', '--test-first', *PAIR)

        binding = dict(box={'x': [1, 3]}, expression='x', target=[1, 3])
        self.assertEqual(order()['test_first'], 'local')
        trial('local', 'ok', binding)
        trial('local', 'renamed', binding)
        self.assertEqual(order()['scores']['local']['tested'], 1)
        self.assertEqual(order()['test_first'], 'shared')
        trial('shared', 'missing', {})
        self.assertEqual(order()['scores']['shared']['tested'], 0)
        trial('shared', 'fail', dict(binding, target=[1, 2]))
        self.assertEqual(order()['test_first'], 'local')
        self.assertEqual(order()['scores']['shared'], dict(tested=1, supported=0))
        self.assertEqual(self.cli('demo', '--choose', *PAIR)['model']['observations'], 0)
        self.assertEqual(self.cli('demo', '--choose', *PAIR, '--checks', 'local', 'shared')['choice'], 'local')

    def test_bounded_prompt_and_visible_rationale(self):
        p = self.policy()
        self.teach(p)
        changes = [dict(key='policy', kind='rule', value='a' * 380)]
        changes += [dict(key=f'item{i}.value', kind='fact', value='ä' * 45) for i in range(20)]
        with patch.object(world, 'ask', return_value=('fixture', dict(answer='ok', changes=changes))):
            p.chat.turn('seed', 'fixture')
        choice = p.choose(*PAIR)

        def fake(cmd, prompt, folder, *args, **kwargs):
            payload = json.loads(prompt.splitlines()[-1])
            self.assertEqual(payload.pop('user_request'), 'Implement')
            self.assertEqual(payload['preference'], dict(context='engineering.fix', choice='local'))
            self.assertIn('policy', payload['memory'])
            self.assertNotIn(choice['id'], prompt)
            self.assertLessEqual(world.size(payload['memory']) + world.size({'preference': payload['preference']}) - 1,
                                 world.VIEW_BYTES)
            (folder / 'events.jsonl').write_text('{"type":"thread.started","thread_id":"new"}\n')
            (folder / 'answer.json').write_text('{"answer":"ok","changes":[]}')
            return 0

        with (patch.object(world, 'run_codex', side_effect=fake), redirect_stdout(io.StringIO()),
              redirect_stderr(io.StringIO()) as stderr):
            world.main(['demo', '--use', choice['id'], '--', 'Implement'])
        self.assertEqual(stderr.getvalue().strip(), choice['explanation'])
