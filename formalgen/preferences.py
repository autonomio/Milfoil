"""Pairwise choices for the desktop. Worker replies never enter the feedback channel."""

from collections import Counter
from hashlib import sha256
import json
import math
import re
import secrets


NAME = re.compile(r'[a-z0-9][a-z0-9_.-]{0,59}')
SOURCES = ('card', 'chat', 'correction', 'rule', 'once', 'defer', 'reset')


def validate_names(*values):
    if not all(NAME.fullmatch(v) for v in values):
        raise ValueError('Use short lowercase identifiers for the profile, context and options')


def estimate(labels):
    """Uniform Beta prior, at most 16 recent human observations since a reset."""
    votes = []
    for label in labels:
        if label['source'] == 'rule':
            return dict(preferred=label['choice'], rule=True, observations=1)
        if label['choice']:
            votes.append(label['choice'])
        if label['restart']:
            break
    counts = Counter(votes)
    best, wins = counts.most_common(1)[0] if votes else (None, 0)
    score = (wins + 1) / (len(votes) + 2)
    # An opposing recent choice suspends automatic selection, even with a long history.
    confident = score >= .8 and votes[:3] == [best] * 3
    return dict(preferred=best if confident else None, rule=False,
                observations=len(votes), wins=wins, score=score)


def explanation(topic, decision):
    choice, model = decision['choice'], decision['model']
    if decision['reason'] == 'rule':
        return f'Picked {choice} because you set it as the rule for {topic}.'
    return (f"Picked {choice} because you chose it in {model['wins']} of "
            f"{model['observations']} recent comparisons for {topic}.")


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

    def test_order(self, topic, left, right):
        """Use UCB1 to pick a test, never to certify a candidate."""
        validate_names(topic, left, right)
        if left == right:
            raise ValueError('Compare distinct options')
        scores = {}
        for arm in (left, right):
            wins, n = self.db.execute("""SELECT COALESCE(SUM(reward),0), COUNT(*) FROM prefs.outcomes
                                         WHERE topic=? AND arm=?""", (topic, arm)).fetchone()
            scores[arm] = dict(tested=n, supported=wins)
        total = sum(row['tested'] for row in scores.values())

        def priority(arm):
            n = scores[arm]['tested']
            return scores[arm]['supported'] / n + math.sqrt(2 * math.log(total) / n) if n else math.inf

        return dict(test_first=max(scores, key=priority), scores=scores)

    def observe(self, topic, arm, key, seq):
        validate_names(topic, arm)
        if not seq:
            raise ValueError(f'{key} needs a current solver receipt')
        result = self.chat.receipt(seq, current=True)['result']
        statuses = {row['status'] for row in result['evidence']}
        reward = 0 if 'counterexample' in statuses else 1 if statuses == {'supported'} else None
        if reward is not None:
            # Renaming a claim or replaying a receipt is not a new experiment.
            binding = {k: v for k, v in result['claim'].items() if k not in ('id', 'statement')}
            digest = sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
            self.db.execute('INSERT OR IGNORE INTO prefs.outcomes VALUES (?,?,?,?)', (topic, arm, digest, reward))
        return dict(key=key, receipt=seq, reward=reward)

    def evaluate(self, topic, options, checks):
        records = self.chat.snapshot()
        return {arm: self.observe(topic, arm, key, records.get(key, {}).get('receipt'))
                for arm, key in zip(options, checks, strict=True)}

    def choose(self, topic, left, right, checks=None, uncertain=False):
        validate_names(topic, left, right)
        if left == right or (checks and checks[0] == checks[1]):
            raise ValueError('Compare distinct options and distinct checks')
        if checks:
            self.chat.refresh(checks)
        pair = (topic, *sorted((left, right)))
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            revision, model = self.model(pair)
            results = self.evaluate(topic, (left, right), checks) if checks else {}
            eligible = [arm for arm in (left, right) if not results or results[arm]['reward'] == 1]
            choice = model['preferred']
            if not eligible or (model['rule'] and choice not in eligible):
                reason, choice = 'blocked', None
            elif len(eligible) == 1:
                reason, choice = 'verified', eligible[0]
            elif uncertain or not choice:
                reason, choice = 'ask', None
            else:
                reason = 'rule' if model['rule'] else 'prediction'
            token = secrets.token_hex(12)
            decision = dict(revision=revision, reason=reason, choice=choice, model=model, checks=results)
            self.log(pair, 'decision', token, decision)
            output = dict(id=token, **decision)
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
            pair, decision = self.decision(token)
            abstain = source in ('defer', 'reset')
            allowed = ('-',) if abstain else pair[1:]
            if source not in SOURCES or choice not in allowed:
                raise ValueError('Use an offered option or - for defer and reset')
            if decision['reason'] in ('blocked', 'verified'):
                raise ValueError('A solver outcome is not preference feedback')
            if source == 'card' and decision['reason'] != 'ask':
                raise ValueError('No card was requested for this prediction')
            if self.db.execute("SELECT 1 FROM prefs.events WHERE token=? AND kind IN ('label','once')",
                               (token,)).fetchone():
                raise ValueError('Decision already answered')
            revision, model = self.model(pair)
            if revision != decision['revision']:
                raise ValueError('Stale decision. Compare again.')
            if model['rule'] and source == 'chat':
                raise ValueError('Explicit rule in force. Clarify a one-off exception or a correction.')
            restart = source in ('rule', 'correction', 'reset')
            answer = dict(choice=None if abstain else choice, source=source, restart=restart)
            temporary = source in ('once', 'defer') or (model['rule'] and source == 'card')
            self.log(pair, 'once' if temporary else 'label', token, answer)
            return dict(id=token, choice=answer['choice'], model=self.model(pair)[1])

    def take(self, token):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            pair, decision = self.decision(token)
            if self.db.execute("SELECT 1 FROM prefs.events WHERE kind='use' AND token=?", (token,)).fetchone():
                raise ValueError('Decision already used')
            row = self.db.execute("""SELECT id,kind,data FROM prefs.events
                                     WHERE token=? AND kind IN ('label','once')""", (token,)).fetchone()
            choice = json.loads(row[2])['choice'] if row else decision['choice']
            revision = row[0] if row and row[1] == 'label' else decision['revision']
            if not choice or self.model(pair)[0] != revision:
                raise ValueError('Unanswered, blocked or stale decision')
            result = dict(context=pair[0], choice=choice)
            self.log(pair, 'use', token, result)
            if not row and decision['reason'] in ('prediction', 'rule'):
                result['explanation'] = explanation(pair[0], decision)
            return result

    def report(self, topic):
        validate_names(topic)
        rows = self.db.execute("""SELECT d.a,d.b,d.data,f.data,d.token,d.chat FROM prefs.events d LEFT JOIN prefs.events f
            ON d.token=f.token AND f.kind IN ('label','once') WHERE d.kind='decision' AND d.topic=?
            ORDER BY d.id""", (topic,))
        models, counts = {}, Counter()
        for a, b, data, feedback, token, chat in rows:
            decision = json.loads(data)
            if decision['reason'] in ('verified', 'blocked'):
                continue
            if (a, b) not in models:
                revision, model = self.model((topic, a, b), history=True)
                models[a, b] = dict(options=[a, b], revision=revision, **model)
            if chat == self.owner:
                models[a, b]['latest_id'] = token
            counts['decisions'] += 1
            answer = json.loads(feedback) if feedback else {}
            counts['questions'] += decision['reason'] == 'ask' and (
                not answer or answer['source'] in ('card', 'once', 'defer'))
            if decision['reason'] == 'prediction' and (actual := answer.get('choice')):
                counts['judged'] += 1
                counts['matched'] += decision['choice'] == actual
        return dict(models=list(models.values()), decisions=counts['decisions'], questions=counts['questions'],
                    judged=counts['judged'], matched=counts['matched'])
