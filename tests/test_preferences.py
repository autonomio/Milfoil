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

    def test_capture_scores_before_learning_and_never_asks_an_answered_question(self):
        pair = ('engineering.fix', 'local-patch', 'shared-helper')
        with patch.object(world, 'ask') as worker:
            for i, words in enumerate(('I prefer local patch over shared helper.', 'Use local patch.',
                                       'I prefer local patch.')):
                with patch('sys.stdin', io.StringIO(words)):
                    result = self.cli('demo', '--capture', *pair, '--turn-id', str(i))
                self.assertEqual(result['reason'], 'capture')
                self.assertEqual(result['choice'], 'local-patch')
                self.assertNotIn('card', result)
            worker.assert_not_called()
        p = self.policy()
        self.assertEqual(p.take(result['id'])['choice'], 'local-patch')
        stats = p.report(pair[0])
        self.assertEqual((stats['captures'], stats['questions'], stats['judged']), (3, 0, 0))
        self.assertEqual(stats['shadow'], dict(judged=2, matched=2))
        self.assertEqual(stats['confirmed_per_100'], 0)
        d = p.choose(*pair)
        self.assertEqual((d['reason'], d['choice']), ('prediction', 'local-patch'))
        self.assertEqual(p.report(pair[0])['confirmed_per_100'], 0)
        p.feedback(d['id'], 'local-patch', 'chat')
        self.assertEqual(p.report(pair[0])['confirmed_per_100'], 25)
        rows = p.db.execute('SELECT data FROM prefs.events').fetchall()
        self.assertNotIn('I prefer', str(rows))

    def test_capture_is_atomic_and_deduplicated_per_chat_turn_and_scope(self):
        p = self.policy()
        args = ('demo', '--capture', *PAIR, '--signal', 'chat', 'local')
        first = self.cli(*args)
        retry = self.cli('demo', '--capture', PAIR[0], 'shared', 'local', '--signal', 'chat', 'local')
        self.assertEqual(retry['reason'], 'duplicate')
        self.assertEqual(p.report(PAIR[0])['decisions'], 1)
        with patch.object(world, 'ask', return_value=('fixture', dict(answer='ok', changes=[]))):
            p.chat.turn('continue', 'fixture', preference=p.take(first['id']))
        self.assertEqual(self.cli(*args)['model']['observations'], 2)
        self.assertEqual(self.cli(*args, '--when', 'library')['model']['observations'], 1)
        self.assertEqual(self.cli(*args, '--profile', 'shared')['model']['observations'], 1)
        self.assertEqual(self.cli('other', '--contexts'), [])
        p.choose(*PAIR, when='default', signal=('rule', 'shared'), turn_id='new')
        before = p.report(PAIR[0])
        with self.assertRaisesRegex(ValueError, 'Explicit rule'):
            p.choose(*PAIR, when='default', signal=('chat', 'local'), turn_id='conflict')
        self.assertEqual(p.report(PAIR[0]), before)
        self.assertEqual(p.choose(*PAIR, when='default', signal=('once', 'local'),
                                  turn_id='conflict')['choice'], 'local')

    def test_capture_rejects_non_signals_and_excludes_rules_and_one_offs_from_scores(self):
        for text in ('go', 'I might prefer local.', 'Do I prefer local?', '"I prefer local."',
                     'I prefer local if it is faster.', 'Use local. Use shared.', 'They prefer local.'):
            with patch('sys.stdin', io.StringIO(text)):
                self.assertEqual(self.cli('demo', '--capture', *PAIR)['reason'], 'unrecognized')
        self.assertEqual(self.cli('demo', '--contexts'), [])
        for args in [('--capture', *PAIR, '--signal', 'worker', 'local'),
                     ('--capture', *PAIR, '--signal', 'chat', 'unknown'),
                     ('--capture', *PAIR, '--preview'), ('--choose', *PAIR, '--signal', 'chat', 'local')]:
            with self.assertRaises(SystemExit):
                self.cli('demo', *args)
        p = self.policy()
        self.teach(p)
        for turn, words in enumerate(('Use shared this time.', 'Always use shared.')):
            with patch('sys.stdin', io.StringIO(words)):
                result = self.cli('demo', '--capture', *PAIR, '--turn-id', str(turn))
            self.assertEqual(p.take(result['id'])['choice'], 'shared')
            self.assertEqual(p.choose(*PAIR, preview=True)['choice'], 'local' if not turn else 'shared')
        self.assertEqual(p.report(PAIR[0])['shadow'], dict(judged=2, matched=2))

    def test_miss_suspends_auto_choice_only_for_its_scope_until_recalibrated(self):
        p = self.policy()
        self.teach(p)
        for _ in range(3):
            p.feedback(p.choose(*PAIR, when='library')['id'], 'local', 'card')
        with patch('sys.stdin', io.StringIO('Actually, use shared.')):
            self.cli('demo', '--capture', *PAIR, '--when', 'library')
        self.assertEqual(p.report(PAIR[0])['shadow'], dict(judged=5, matched=4))
        self.assertEqual(p.choose(*PAIR, when='default')['choice'], 'local')
        for i in range(4):
            d = p.choose(*PAIR, when='library')
            self.assertEqual(d['reason'], 'ask')
            if i == 2:
                self.assertEqual(d['model']['score'], .8)
                self.assertEqual(d['model']['calibration'], dict(judged=3, matched=2))
            p.feedback(d['id'], 'shared', 'card')
        recovered = p.choose(*PAIR, when='library')
        self.assertEqual(recovered['choice'], 'shared')
        self.assertEqual(recovered['model']['calibration'], dict(judged=5, matched=4))
        p.feedback(recovered['id'], '-', 'reset')
        self.assertEqual(p.choose(*PAIR, when='library')['model']['calibration'], dict(judged=0, matched=0))

    def test_match_preserves_display_order_feedback_and_correction(self):
        p = self.policy()
        self.teach(p)
        self.assertEqual(self.cli('demo', '--contexts'),
                         [dict(context=PAIR[0], options=['local', 'shared'], when='default')])
        self.assertEqual(self.cli('another', '--contexts'), [])
        current = ('engineering.bugfix', 'reusable-helper', 'minimal-fix')
        prior = (PAIR[0], 'shared', 'local')
        first = self.cli('demo', '--choose', *current, '--match', *prior)
        self.assertEqual(first['reason'], 'ask')
        self.assertIsNone(first['choice'])
        self.assertNotIn('forecast', first)
        p.feedback(first['id'], 'minimal-fix', 'card')
        # A reversed display order preserves the mapping. A swapped meaning does not.
        reverse = p.choose(current[0], current[2], current[1], match=PAIR, preview=True)
        self.assertEqual(reverse['choice'], 'minimal-fix')
        inverted = p.choose(*current, match=PAIR)
        self.assertEqual(inverted['reason'], 'ask')
        response = p.feedback(inverted['id'], 'minimal-fix', 'card')
        self.assertTrue(response['match_conflict'])
        self.assertEqual(p.take(inverted['id'])['choice'], 'minimal-fix')
        self.assertEqual(p.report(PAIR[0])['shadow'], dict(judged=4, matched=3))
        self.assertEqual(p.choose(*current, match=PAIR, preview=True)['reason'], 'ask')
        chosen = self.cli('demo', '--choose', *current, '--match', *prior)
        self.assertEqual(chosen['choice'], 'minimal-fix')
        self.assertEqual(chosen['alternatives']['minimal-fix']['score'], 5/6)
        self.assertIn('chose local in 4 of 4', chosen['explanation'])
        self.assertEqual(p.take(chosen['id']), dict(context=current[0], choice='minimal-fix',
                                                  explanation=chosen['explanation']))
        with self.assertRaises(ValueError):
            p.feedback(chosen['id'], 'local', 'chat')
        p.feedback(chosen['id'], 'minimal-fix', 'chat')
        changed = p.choose(*current, match=prior)
        p.feedback(changed['id'], 'reusable-helper', 'correction')
        self.assertEqual(p.take(changed['id']), dict(context=current[0], choice='reusable-helper'))
        self.assertEqual(p.choose(*PAIR)['reason'], 'ask')
        stats = p.report(PAIR[0])
        self.assertEqual((stats['matched'], stats['judged']), (1, 2))
        self.assertEqual(stats['models'][0]['history'][0]['choice'], 'shared')

    def test_match_cannot_override_direct_evidence_or_mix_uncertain_feedback(self):
        p = self.policy()
        self.teach(p)
        other = ('engineering.bugfix', 'patch', 'helper')
        for invalid in [('unknown', 'a', 'b'), (PAIR[0], 'local', 'local'), (PAIR[0], 'helper', 'patch')]:
            with self.assertRaises(ValueError):
                p.choose(*other, match=invalid)
        old = p.choose(*other, match=PAIR)
        unclear = p.choose(*other, match=PAIR, uncertain=True)
        self.assertEqual(unclear['card']['options'][:2], list(other[1:]))
        self.assertNotIn('match', unclear)
        p.feedback(unclear['id'], 'helper', 'card')
        with self.assertRaisesRegex(ValueError, 'direct feedback'):
            p.choose(*other, match=PAIR)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            p.take(old['id'])
        with self.assertRaisesRegex(ValueError, 'Stale'):
            p.feedback(old['id'], 'patch', 'chat')
        self.assertEqual(p.choose(*PAIR)['model']['observations'], 3)

    def test_conditions_ask_before_reuse_and_reset_independently(self):
        p = self.policy()
        self.teach(p)
        pending = p.choose(*PAIR)
        for _ in range(3):
            d = self.cli('demo', '--choose', *PAIR, '--when', 'multiple-callers')
            self.assertEqual(d['reason'], 'ask')
            p.feedback(d['id'], 'shared', 'card')
        with self.assertRaisesRegex(ValueError, 'stale'):
            p.take(pending['id'])
        question = p.choose(*PAIR)
        self.assertEqual(question['reason'], 'clarify')
        self.assertIn('multiple-callers', question['card']['options'])
        self.assertNotIn('id', question)
        self.assertEqual(p.report(PAIR[0])['questions'], 7)
        self.assertEqual(p.choose(*PAIR, when='default')['choice'], 'local')
        self.assertEqual(p.choose(*PAIR, when='new')['reason'], 'ask')
        p.choose('engineering.bugfix', 'patch', 'helper', match=PAIR, when='multiple-callers',
                 signal=('chat', 'helper'))
        self.assertEqual(p.choose('engineering.bugfix', 'patch', 'helper', match=PAIR,
                                  when='default', preview=True)['reason'], 'ask')
        d = p.choose('engineering.bugfix', 'patch', 'helper', match=PAIR, when='multiple-callers')
        self.assertIn('when multiple-callers', d['explanation'])
        self.assertEqual(p.take(d['id']), dict(context='engineering.bugfix', choice='helper',
                                              when='multiple-callers', explanation=d['explanation']))
        p.feedback(d['id'], '-', 'reset')
        self.assertEqual(p.choose(*PAIR)['choice'], 'local')
        self.assertEqual(p.choose(*PAIR, when='multiple-callers')['reason'], 'ask')

    def test_rule_carries_over_until_an_explicit_conditional_exception(self):
        p = self.policy()
        p.feedback(p.choose(*PAIR)['id'], 'local', 'rule')
        scoped = p.choose(*PAIR, when='library')
        self.assertEqual(scoped['choice'], 'local')
        with self.assertRaisesRegex(ValueError, 'inherited'):
            p.feedback(scoped['id'], '-', 'reset')
        self.verify(p, 'a', 2)
        self.verify(p, 'b', 3)
        self.assertEqual(p.choose(*PAIR, when='library', checks=['a', 'b'])['reason'], 'blocked')
        separate = p.choose(*PAIR, when='default')
        p.feedback(scoped['id'], 'shared', 'rule')
        self.assertEqual(p.take(separate['id'])['choice'], 'local')
        exception = p.choose(*PAIR, when='library')
        self.assertEqual(exception['choice'], 'shared')
        self.assertIn('when library', exception['explanation'])
        self.assertEqual(p.choose(*PAIR, when='default')['choice'], 'local')
        p.feedback(exception['id'], '-', 'reset')
        self.assertEqual(p.choose(*PAIR, when='library')['choice'], 'local')

    def test_only_applicable_default_rules_invalidate_conditional_decisions(self):
        p = self.policy()
        pending = p.choose(*PAIR, when='library')
        p.feedback(p.choose(*PAIR, when='default')['id'], 'local', 'chat')
        p.feedback(pending['id'], 'shared', 'card')
        p.feedback(p.choose(*PAIR, when='default')['id'], 'local', 'chat')
        self.assertEqual(p.take(pending['id'])['choice'], 'shared')
        before_rule = p.choose(*PAIR, when='library')
        p.feedback(p.choose(*PAIR, when='default')['id'], 'local', 'rule')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            p.feedback(before_rule['id'], 'shared', 'card')
        inherited = p.choose(*PAIR, when='library')
        p.feedback(p.choose(*PAIR, when='default')['id'], '-', 'reset')
        with self.assertRaisesRegex(ValueError, 'stale'):
            p.take(inherited['id'])
        p.feedback(p.choose(*PAIR, when='library')['id'], 'shared', 'rule')
        explicit = p.choose(*PAIR, when='library')
        p.feedback(p.choose(*PAIR, when='default')['id'], 'local', 'rule')
        self.assertEqual(p.take(explicit['id'])['choice'], 'shared')

    def test_correcting_an_exception_applies_once_then_restores_the_default_rule(self):
        p = self.policy()
        p.feedback(p.choose(*PAIR)['id'], 'local', 'rule')
        p.feedback(p.choose(*PAIR, when='library')['id'], 'shared', 'rule')
        pending = p.choose(*PAIR, when='library')
        p.feedback(pending['id'], 'local', 'correction')
        self.assertEqual(p.take(pending['id'])['choice'], 'local')
        inherited = p.choose(*PAIR, when='library')
        self.assertEqual((inherited['reason'], inherited['choice']), ('rule', 'local'))
        p.feedback(p.choose(*PAIR, when='default')['id'], '-', 'reset')
        with self.assertRaisesRegex(ValueError, 'stale'):
            p.take(inherited['id'])

    def test_preview_scores_both_options_without_decisions_or_rewards(self):
        p = self.policy()
        self.teach(p)
        self.verify(p, 'a', 2)
        self.verify(p, 'b', 3)
        before = p.report(PAIR[0])
        order = p.test_order(*PAIR)
        preview = self.cli('demo', '--choose', *PAIR, '--checks', 'a', 'b', '--preview')
        self.assertEqual(preview['alternatives'], {'local': dict(eligible=False, score=.8),
                                                   'shared': dict(eligible=True, score=.2)})
        self.assertEqual(preview['choice'], 'shared')
        self.assertNotIn('id', preview)
        self.assertEqual(p.choose(*PAIR, uncertain=True, preview=True)['reason'], 'ask')
        self.assertEqual(p.report(PAIR[0]), before)
        self.assertEqual(p.test_order(*PAIR), order)
        recorded = p.choose(*PAIR, checks=['a', 'b'])
        recorded.pop('id')
        self.assertEqual(preview, recorded)

    def test_preview_rejects_stale_evidence_without_refreshing(self):
        p = self.policy()
        self.verify(p, 'a', 2)
        self.verify(p, 'b', 3)
        path = self.root / 'b.json'
        plan = json.loads(path.read_text())
        plan['claims'][0]['parameters']['interval']['target'][1] = 2
        path.write_text(json.dumps(plan))
        before = p.db.total_changes
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            p.choose(*PAIR, checks=['a', 'b'], preview=True)
        self.assertEqual(p.db.total_changes, before)
        self.assertEqual(p.choose(*PAIR, checks=['a', 'b'])['reason'], 'blocked')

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
                     ('--source', 'rule'), ('--checks', 'one', 'two'), ('--use', 'x'), ('--preview',),
                     ('--match', *PAIR), ('--when', 'condition'), ('--choose', *PAIR, '--when', 'a@b')]:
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
