"""Pairwise choices for the desktop. Worker replies never enter the feedback channel."""

from collections import Counter
from hashlib import sha256
import json
import math
import re
import secrets

from .inference import change, entropy_bits, score, trial_information


NAME = re.compile(r'[a-z0-9][a-z0-9_.-]{0,59}')
SOURCES = ('card', 'chat', 'correction', 'rule', 'once', 'defer', 'reset')
SIGNALS = ('chat', 'correction', 'rule', 'once')


def validate_names(*values):
    if not all(NAME.fullmatch(v) for v in values):
        raise ValueError('Use short lowercase identifiers for the profile, context and options')


def extract(text, left, right):
    """Conservative CLI fallback for a single explicit user statement."""
    statement = ' '.join(text.lower().split()).removesuffix('.')
    names = {arm: re.sub(r'[-_.]+', ' ', arm) for arm in (left, right)}
    if len(set(names.values())) != 2:
        return None
    for arm, other in ((left, right), (right, left)):
        a, b = names[arm], names[other]
        if statement in (f'i prefer {a}', f'i prefer {a} over {b}', f'use {a}', f'use {a} instead of {b}'):
            return 'chat', arm
        if statement == f'actually, use {a}':
            return 'correction', arm
        if statement == f'always use {a}':
            return 'rule', arm
        if statement in (f'just this time, use {a}', f'use {a} this time'):
            return 'once', arm
    return None


def estimate(labels):
    """Uniform Beta prior, at most 16 recent human observations since a reset."""
    votes, judgments, alignments = [], [], {}
    for label in labels:
        if label['source'] == 'rule':
            return dict(preferred=label['choice'], rule=True, observations=1)
        if label['choice']:
            votes.append(label['choice'])
        if label.get('forecast'):
            hit = label['forecast'] == label['choice']
            judgments.append(hit)
            if label.get('alignment'):
                alignments.setdefault(label['alignment'], hit)
        if label['restart']:
            break
    counts = Counter(votes)
    best, wins = counts.most_common(1)[0] if votes else (None, 0)
    score = (wins + 1) / (len(votes) + 2)
    # Score the predictions made before each answer, independently of vote share.
    recent = judgments[:8]
    accurate = len(recent) >= 2 and sum(recent) / len(recent) >= .8
    confident = accurate and score >= .8 and votes[:3] == [best] * 3
    return dict(preferred=best if confident else None, rule=False,
                calibration=dict(judged=len(recent), matched=sum(recent)),
                confirmed=sorted(key for key, hit in alignments.items() if hit),
                observations=len(votes), wins=wins, score=score, votes=dict(counts))


def _forecast(model, arms):
    return {arm: (model['votes'].get(arm, 0) + 1) / (model['observations'] + 2) for arm in arms}


def explanation(topic, decision):
    choice, model = decision['choice'], decision['model']
    prior = decision.get('match', {}).get(choice, choice)
    scope = decision.get('evidence', topic).replace('@', ' when ')
    if decision['reason'] == 'rule':
        return f'Picked {choice} because you set {prior} as the rule for {scope}.'
    return (f"Picked {choice} because you chose {prior} in {model['wins']} of "
            f"{model['observations']} recent comparisons for {scope}.")


def assess(mapping, model, checks, uncertain):
    """Keep empirical support, user preference and eligibility separate."""
    probabilities = {} if model['rule'] else _forecast(model, mapping.values())
    alternatives = {}
    for arm, prior in mapping.items():
        alternatives[arm] = dict(eligible=not checks or checks[arm]['reward'] == 1,
                                 score=probabilities.get(prior))
    eligible = [arm for arm in alternatives if alternatives[arm]['eligible']]
    choice = next((arm for arm in mapping if mapping[arm] == model['preferred']), None)
    if not eligible or (model['rule'] and choice not in eligible):
        reason, choice = 'blocked', None
    elif len(eligible) == 1:
        reason, choice = 'verified', eligible[0]
    elif uncertain or not choice:
        reason, choice = 'ask', None
    else:
        reason = 'rule' if model['rule'] else 'prediction'
    return reason, choice, alternatives


class Preferences:
    def __init__(self, chat, root, owner, profile=None):
        self.chat, self.db, self.owner = chat, chat.db, owner
        if profile is not None:
            validate_names(profile)
        folder = root / 'preferences'
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / (f'profile-{profile}.sqlite3' if profile else f'chat-{owner}.sqlite3')
        path.touch(mode=0o600, exist_ok=True)
        self.db.execute('ATTACH DATABASE ? AS prefs', (str(path),))
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS prefs.events (
                id INTEGER PRIMARY KEY, at TEXT DEFAULT CURRENT_TIMESTAMP,
                chat TEXT, topic TEXT, a TEXT, b TEXT, kind TEXT, token TEXT, data TEXT,
                UNIQUE(kind, token)
            );
            CREATE INDEX IF NOT EXISTS prefs.by_pair ON events(topic, a, b, kind, id);
            CREATE TABLE IF NOT EXISTS prefs.outcomes (
                topic TEXT, arm TEXT, binding TEXT, reward INTEGER, PRIMARY KEY(topic, arm, binding)
            );
        """)

    def log(self, pair, kind, token, data):
        return self.db.execute('INSERT INTO prefs.events(chat,topic,a,b,kind,token,data) VALUES (?,?,?,?,?,?,?)',
                               (self.owner, *pair, kind, token, json.dumps(data))).lastrowid

    def model(self, pair, history=False):
        rows = self.db.execute("""SELECT id,data FROM prefs.events WHERE topic=? AND a=? AND b=?
                                  AND kind='label' ORDER BY id DESC LIMIT 16""", pair).fetchall()
        model = estimate(json.loads(data) for _, data in rows)
        if history:
            model['history'] = [dict(revision=i, **json.loads(data)) for i, data in rows]
        return (rows[0][0] if rows else 0), model

    def contexts(self):
        """Let the desktop compare meanings without seeing the winners first."""
        rows = self.db.execute("""SELECT topic,a,b FROM prefs.events WHERE kind='label'
                                  GROUP BY topic,a,b ORDER BY MAX(id) DESC LIMIT 100""")
        return [dict(context=t.partition('@')[0], when=t.partition('@')[2] or 'default',
                     options=[a, b]) for t, a, b in rows]

    def scopes(self, topic, a, b):
        # @ cannot occur in an identifier. Old rows remain the default scope.
        return dict(self.db.execute("""SELECT topic,MAX(id) FROM prefs.events
            WHERE a=? AND b=? AND kind='label' AND (topic=? OR topic GLOB ?) GROUP BY topic""",
                                    (a, b, topic, topic + '@*')))

    def applicable(self, pair, decision, scopes=None):
        """Resolve the model and its revision together, including any inherited rule."""
        scope, a, b = pair
        topic, _, when = scope.partition('@')
        if 'match' in decision and self.scopes(decision['context'], *sorted(decision['match'])):
            raise ValueError('Stale match. The current comparison has direct feedback.')
        revision, model = self.model(pair)
        if when and not model['rule']:
            base_revision, base = self.model((topic, a, b))
            if base['rule']:
                return topic, base_revision, base
        if 'when' not in decision:
            # A new exception can turn an unqualified choice into a question.
            if scopes is None:
                scopes = self.scopes(topic, a, b)
            revision = max(scopes.values(), default=0)
        return scope, revision, model

    def test_order(self, topic, left, right, costs=None):
        """Use UCB1 for yield or expected information about each support rate per cost."""
        validate_names(topic, left, right)
        if left == right:
            raise ValueError('Compare distinct options')
        scores = {}
        for arm in (left, right):
            wins, n = self.db.execute("""SELECT COALESCE(SUM(reward),0), COUNT(*) FROM prefs.outcomes
                                         WHERE topic=? AND arm=?""", (topic, arm)).fetchone()
            scores[arm] = dict(tested=n, supported=wins)
        if costs is not None:
            if len(costs) != 2:
                raise ValueError('Provide two costs in the same unit.')
            estimates = {arm: trial_information(**scores[arm], cost=cost)
                         for arm, cost in zip((left, right), costs)}
            first = max(estimates, key=lambda arm: estimates[arm]['bits_per_cost'])
            return dict(test_first=first, scores=scores, information=estimates)
        total = sum(row['tested'] for row in scores.values())

        def priority(arm):
            n = scores[arm]['tested']
            return scores[arm]['supported'] / n + math.sqrt(2 * math.log(total) / n) if n else math.inf

        return dict(test_first=max(scores, key=priority), scores=scores)

    def observe(self, topic, arm, key, seq, *, record=True):
        validate_names(topic, arm)
        if not seq:
            raise ValueError(f'{key} needs a current solver receipt')
        result = self.chat.receipt(seq, current=True)['result']
        if 'experiment' in result:
            raise ValueError('An experiment summary cannot replace an independent claim check')
        statuses = {row['status'] for row in result['evidence']}
        reward = 0 if 'counterexample' in statuses else 1 if statuses == {'supported'} else None
        if record and reward is not None:
            # Renaming a claim or replaying a receipt is not a new experiment.
            binding = {k: v for k, v in result['claim'].items() if k not in ('id', 'statement')}
            if 'investigation' in binding.get('parameters', {}):
                binding['parameters'] = {k: v for k, v in binding['parameters'].items() if k != 'investigation'}
            digest = sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
            self.db.execute('INSERT OR IGNORE INTO prefs.outcomes VALUES (?,?,?,?)', (topic, arm, digest, reward))
        return dict(key=key, receipt=seq, reward=reward)

    def evaluate(self, topic, options, checks, *, record):
        records = self.chat.snapshot()
        return {arm: self.observe(topic, arm, key, records.get(key, {}).get('receipt'), record=record)
                for arm, key in zip(options, checks, strict=True)}

    def choose(self, topic, left, right, checks=None, uncertain=False, *, match=None, when=None, preview=False,
               signal=None, turn_id=None):
        validate_names(topic, left, right)
        if signal is not None:
            if (checks or preview or uncertain or len(signal) != 2 or
                    signal[0] not in SIGNALS or signal[1] not in (left, right)):
                raise ValueError('Capture only an explicit user choice, separately from checks and previews')
            if turn_id is not None:
                validate_names(turn_id)
        if left == right or (checks and checks[0] == checks[1]):
            raise ValueError('Compare distinct options and distinct checks')
        if when is not None:
            validate_names(when)
        options = (left, right)
        context, a, b = match if match and not uncertain else (topic, left, right)
        validate_names(context, a, b)
        if a == b or a == right or b == left:
            raise ValueError('Match each option to its own distinct equivalent')
        mapping = dict(zip(options, (a, b)))
        old = tuple(sorted((a, b)))
        scoped = context if when in (None, 'default') else f'{context}@{when}'
        pair = (scoped, *old)
        if checks and not preview:
            self.chat.refresh(checks)
        with self.db:
            self.db.execute('BEGIN' if preview else 'BEGIN IMMEDIATE')
            if signal is not None:
                # The desktop captures each comparison once before running the worker.
                turn = turn_id or self.db.execute("SELECT MAX(id) FROM main.events WHERE event='finish'").fetchone()[0]
                key = json.dumps([self.owner, turn, pair]).encode()
                token = sha256(key).hexdigest()[:24]
                if self.db.execute("SELECT 1 FROM prefs.events WHERE kind='decision' AND token=?", (token,)).fetchone():
                    return dict(reason='duplicate', choice=None)
            else:
                token = secrets.token_hex(12)
            scopes = self.scopes(context, *old)
            decision = dict(context=topic)
            if (context, a, b) != (topic, left, right):
                if not scopes:
                    raise ValueError('Match an existing comparison')
                decision['match'] = mapping
                decision['alignment'] = sha256(json.dumps([topic, mapping], sort_keys=True).encode()).hexdigest()[:16]
            if when is not None:
                decision['when'] = when
            decision['evidence'], decision['revision'], model = self.applicable(pair, decision, scopes)
            conditions = [s.partition('@')[2] for s in scopes if when is None and s != context
                          and self.model((s, *old))[1]['observations']]
            if conditions:
                card = dict(title=f'Which situation applies for {topic}?', options=[*conditions, 'default'])
                if not preview:
                    self.log(pair, 'clarify', secrets.token_hex(12), card)
                return dict(reason='clarify', choice=None, card=card)
            results = self.evaluate(topic, options, checks, record=not preview) if checks else {}
            untested = 'match' in decision and not model['rule'] and decision['alignment'] not in model['confirmed']
            reason, choice, alternatives = assess(mapping, model, results, uncertain or untested)
            if signal is not None:
                reason, choice = 'capture', None
            decision.update(reason=reason, choice=choice, model=model, checks=results)
            if not model['rule'] and reason not in ('blocked', 'verified'):
                decision['entropy_bits'] = entropy_bits(_forecast(model, old))
            output = dict(decision, alternatives=alternatives)
            if not preview:
                # Commit the pre-answer majority even when the policy abstains.
                # It never goes to the card, the worker, or the choice field.
                if not model['rule'] and reason not in ('blocked', 'verified'):
                    votes = model['votes']
                    decision['forecast'] = next((v for v in votes if votes[v] * 2 > model['observations']), None)
                output['id'] = token
                self.log(pair, 'decision', token, decision)
                if signal is not None:
                    source, actual = signal
                    return dict(reason='capture', **self._feedback(token, actual, source))
            if reason == 'ask':
                output['card'] = dict(title=f'Which approach do you prefer for {topic}?',
                                      options=[left, right, 'It depends', 'Neither'])
            elif reason in ('prediction', 'rule'):
                output['explanation'] = explanation(topic, decision)
            return output

    def decision(self, token):
        row = self.db.execute("""SELECT topic,a,b,data FROM prefs.events
                                 WHERE kind='decision' AND token=? AND chat=?""", (token, self.owner)).fetchone()
        if not row:
            raise ValueError('Unknown decision in this chat and profile')
        decision = json.loads(row[3])
        records = self.chat.snapshot()
        for check in decision['checks'].values():
            if records.get(check['key'], {}).get('receipt') != check['receipt']:
                raise ValueError('Solver evidence changed. Compare again.')
            self.chat.receipt(check['receipt'], current=True)
        return row[:3], decision

    def feedback(self, token, choice, source):
        """Only the desktop can report an actual user response, once per decision."""
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            return self._feedback(token, choice, source)

    def _feedback(self, token, choice, source):
        pair, decision = self.decision(token)
        abstain = source in ('defer', 'reset')
        allowed = ('-',) if abstain else decision.get('match', pair[1:])
        if source not in SOURCES or choice not in allowed:
            raise ValueError('Use an offered option or - for defer and reset')
        if decision['reason'] in ('blocked', 'verified'):
            raise ValueError('A solver outcome is not preference feedback')
        if source == 'card' and decision['reason'] != 'ask':
            raise ValueError('No card was requested for this prediction')
        if self.db.execute("SELECT 1 FROM prefs.events WHERE token=? AND kind IN ('label','once')",
                           (token,)).fetchone():
            raise ValueError('Decision already answered')
        if self.applicable(pair, decision)[1] != decision['revision']:
            raise ValueError('Stale decision. Compare again.')
        rule = decision['model']['rule']
        if decision.get('evidence', pair[0]) != pair[0] and source in ('reset', 'correction'):
            raise ValueError('Edit the inherited rule with --when default or set a conditional rule.')
        if rule and source == 'chat':
            raise ValueError('Explicit rule in force. Clarify a one-off exception or a correction.')
        restart = source in ('rule', 'correction', 'reset')
        canonical = decision.get('match', {}).get(choice, choice)
        answer = dict(choice=None if abstain else canonical, source=source, restart=restart)
        temporary = source in ('once', 'defer') or (rule and source == 'card')
        conflict = False
        if not temporary and source in ('card', 'chat', 'correction') and decision.get('forecast'):
            answer['forecast'] = decision['forecast']
            if 'alignment' in decision:
                answer['alignment'] = decision['alignment']
                # A failed first transfer could mean the options were mapped backwards.
                # Score it, but keep the answer local to this decision.
                conflict = (answer['alignment'] not in decision['model']['confirmed']
                            and canonical != answer['forecast'])
                temporary = conflict
        if not temporary and not rule and source in ('card', 'chat', 'correction'):
            # Use the saved pre-answer model. Preserve the same reset and 16-vote window as model().
            before = _forecast(decision['model'], pair[1:])
            history = self.model(pair, history=True)[1]['history']
            after = _forecast(estimate([answer, *history[:15]]), pair[1:])
            answer['information'] = dict(score(before, canonical), change=change(before, after))
        self.log(pair, 'once' if temporary else 'label', token, answer)
        return dict(id=token, choice=None if abstain else choice, model=self.applicable(pair, decision)[2],
                    match_conflict=conflict, information=answer.get('information'))

    def take(self, token):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            pair, decision = self.decision(token)
            if self.db.execute("SELECT 1 FROM prefs.events WHERE kind='use' AND token=?", (token,)).fetchone():
                raise ValueError('Decision already used')
            row = self.db.execute("""SELECT id,kind,data FROM prefs.events
                                     WHERE token=? AND kind IN ('label','once')""", (token,)).fetchone()
            choice = json.loads(row[2])['choice'] if row else decision['choice']
            scope, current, _ = self.applicable(pair, decision)
            revision = decision['revision']
            if row and row[1] == 'label':
                revision = row[0]
                # Correcting an exception can expose an older default rule.
                # Apply the user's actual answer once, then inherit that rule.
                if scope != pair[0]:
                    current = max(current, self.model(pair)[0])
            if not choice or current != revision:
                raise ValueError('Unanswered, blocked or stale decision')
            if row and 'match' in decision:
                choice = next(k for k, v in decision['match'].items() if v == choice)
            result = dict(context=decision.get('context', pair[0]), choice=choice)
            if 'when' in decision:
                result['when'] = decision['when']
            self.log(pair, 'use', token, result)
            if not row and decision['reason'] in ('prediction', 'rule'):
                result['explanation'] = explanation(pair[0], decision)
            return result

    def report(self, topic):
        validate_names(topic)
        rows = self.db.execute("""SELECT d.topic,d.a,d.b,d.data,f.data,d.token,d.chat,d.kind
            FROM prefs.events d LEFT JOIN prefs.events f ON d.token=f.token AND f.kind IN ('label','once')
            WHERE d.kind IN ('decision','clarify') AND (d.topic=? OR d.topic GLOB ?) ORDER BY d.id""",
                               (topic, topic + '@*'))
        models, counts = {}, Counter()
        for scope, a, b, data, feedback, token, chat, kind in rows:
            if kind == 'clarify':
                counts['questions'] += 1
                continue
            decision = json.loads(data)
            if decision['reason'] in ('verified', 'blocked'):
                continue
            pair = scope, a, b
            if pair not in models:
                revision, model = self.model(pair, history=True)
                models[pair] = dict(options=[a, b], when=scope.partition('@')[2] or 'default',
                                    revision=revision, **model)
            if chat == self.owner:
                models[pair]['latest_id'] = token
            counts['decisions'] += 1
            answer = json.loads(feedback) if feedback else {}
            if 'information' in answer:
                counts['scored'] += 1
                counts['bits'] += answer['information']['surprise_bits']
            counts['captures'] += decision['reason'] == 'capture'
            counts['automatic'] += decision['reason'] == 'prediction'
            counts['questions'] += decision['reason'] == 'ask' and (
                not answer or answer['source'] in ('card', 'once', 'defer'))
            if decision['reason'] in ('ask', 'capture') and answer.get('forecast'):
                counts['shadow_judged'] += 1
                counts['shadow_matched'] += answer['forecast'] == answer['choice']
            if decision['reason'] == 'prediction' and answer.get('source') in ('chat', 'correction'):
                counts['judged'] += 1
                choice = decision['choice']
                counts['matched'] += decision.get('match', {}).get(choice, choice) == answer['choice']
        n = counts['decisions']
        information = dict(scored=counts['scored'], log_loss_bits=counts['bits'],
                           saved_vs_uniform_bits=counts['scored'] - counts['bits'])
        return dict(models=list(models.values()), decisions=counts['decisions'], questions=counts['questions'],
                    information=information,
                    captures=counts['captures'], automatic=counts['automatic'],
                    shadow=dict(judged=counts['shadow_judged'], matched=counts['shadow_matched']),
                    confirmed_per_100=round(100 * counts['matched'] / n, 2) if n else None,
                    judged=counts['judged'], matched=counts['matched'])
