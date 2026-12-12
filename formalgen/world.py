"""Run fresh SolverGen turns with bounded project state and audited solver routing."""

import argparse
from contextlib import closing, redirect_stdout
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
import re
import sqlite3
from subprocess import CalledProcessError
import sys
from tempfile import TemporaryDirectory

from .codex_client import CodexCLI
from .composition import digest, read_pdf
from .papers import paper_paths
from .solvergen import evaluate, evaluate_plan


WORLD_BYTES = 8192
VIEW_BYTES = 1024
NOTE_BYTES = 400
HOLDOUT = 6
RULE_BITS = 4
WEIGHT = 256
PAIR = ('interval', 'z3')
KEY = re.compile(r'[a-z0-9][a-z0-9_.-]{0,47}')


def encode(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def size(value):
    return len(encode(value).encode('utf-8'))


def preferred(router):
    return 'z3' if router.get('z3_weight', 0) > WEIGHT // 2 else 'interval'


def route(router, winner):
    """Use a frozen six-case trial for admission and fixed-share weights afterwards."""
    if 'z3_weight' in router:
        weight = router['z3_weight']
        z3_mass = weight * (3 if winner == 'z3' else 1)
        interval_mass = (WEIGHT - weight) * (3 if winner == 'interval' else 1)
        posterior = Fraction(WEIGHT * z3_mass, z3_mass + interval_mass)
        router['z3_weight'] = round((15 * posterior + WEIGHT // 2) / 16)
        return 'route', {'z3_weight': router['z3_weight']}
    count = router.get('held_out')
    if count is None:
        if winner == 'z3':
            router.update(held_out=0, z3_wins=0)
            return 'proposal', {'candidate': 'z3', 'baseline': 'interval', 'price_bits': RULE_BITS, 'window': HOLDOUT}
        return 'observe', {}
    count += 1
    wins = router['z3_wins'] + (winner == 'z3')
    if count < HOLDOUT:
        router.update(held_out=count, z3_wins=wins)
        return 'observe', {'held_out': count, 'z3_wins': wins}
    # The competing forecasts put probability 3/4 on their own backend winning.
    candidate, baseline = 3 ** wins, (2 ** RULE_BITS) * 3 ** (HOLDOUT - wins)
    router.pop('held_out')
    router.pop('z3_wins')
    accepted = candidate > baseline
    if accepted:
        router['z3_weight'] = 3 * WEIGHT // 4
    return ('admit' if accepted else 'reject'), {'candidate': 'z3', 'baseline': 'interval',
                                                  'held_out': count, 'z3_wins': wins,
                                                  'candidate_weight': candidate, 'charged_weight': baseline}


class World:
    def __init__(self, db, scope):
        if not scope.strip() or len(scope.encode('utf-8')) > 128:
            raise ValueError('Scope must contain 1–128 UTF-8 bytes')
        self.db = db
        self.scope = scope
        db.executescript('''
            CREATE TABLE IF NOT EXISTS solvergen_worlds (
                scope TEXT PRIMARY KEY, snapshot TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS solvergen_world_events (
                sequence INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, scope TEXT NOT NULL,
                kind TEXT NOT NULL, details TEXT NOT NULL, evidence TEXT, UNIQUE(scope, evidence)
            );
            CREATE INDEX IF NOT EXISTS solvergen_events_scope ON solvergen_world_events(scope, sequence);
        ''')

    def _state(self):
        row = self.db.execute('SELECT snapshot FROM solvergen_worlds WHERE scope = ?', (self.scope,)).fetchone()
        return json.loads(row[0]) if row else {'notes': {}, 'router': {}}

    def _log(self, kind, details, evidence=None):
        return self.db.execute('''
            INSERT INTO solvergen_world_events(timestamp, scope, kind, details, evidence) VALUES (?, ?, ?, ?, ?)
        ''', (datetime.now(timezone.utc).isoformat(), self.scope, kind, encode(details), evidence)).lastrowid

    def _save(self, state):
        others = self.db.execute('''
            SELECT COALESCE(SUM(length(CAST(scope AS BLOB)) + length(CAST(snapshot AS BLOB))), 0)
            FROM solvergen_worlds WHERE scope <> ?
        ''', (self.scope,)).fetchone()[0]
        if others + len(self.scope.encode('utf-8')) + size(state) > WORLD_BYTES:
            return False
        self.db.execute('''
            INSERT INTO solvergen_worlds(scope, snapshot) VALUES (?, ?)
            ON CONFLICT(scope) DO UPDATE SET snapshot = excluded.snapshot
        ''', (self.scope, encode(state)))
        return True

    def note(self, key, text):
        if not KEY.fullmatch(key) or len(text.encode('utf-8')) > NOTE_BYTES:
            raise ValueError('Use a lowercase note key and at most 400 UTF-8 bytes of text')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self._state()
            previous = state['notes'].pop(key, None)
            event = self._log('note', {'key': key, 'value': text, 'replaces': previous and previous['version']})
            if text:
                state['notes'][key] = {'value': text, 'version': event}
            if not self._save(state):
                raise ValueError('World memory is full. Remove a note with an empty value.')
        return event

    def read(self, purpose, claim_id=None):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self._state()
            router = state['router']
            view = {'preferred_backend': preferred(router), 'notes': {}}
            if 'admission' in router:
                view['routing_evidence'] = {'admission': router['admission'], 'version': router['version'],
                                            'z3_weight': router['z3_weight'], 'total_weight': WEIGHT}
            if purpose == 'turn':
                if 'latest' in state and size({**view, 'latest': state['latest']}) <= VIEW_BYTES:
                    view['latest'] = state['latest']
                for key, note in reversed(tuple(state['notes'].items())):
                    view['notes'][key] = note['value']
                    if size(view) > VIEW_BYTES:
                        del view['notes'][key]
            revision = router.get('version')
            event = self._log('read', {'purpose': purpose, 'claim': claim_id, 'router_version': revision,
                                       'preferred_backend': view['preferred_backend'],
                                       'notes': {k: state['notes'][k]['version'] for k in view['notes']},
                                       'evidence': view.get('latest', {}).get('evidence'), 'view_bytes': size(view)})
        return view, event, revision

    def observe(self, fingerprint, statuses, read_event, revision):
        details = {'read': read_event, 'statuses': statuses, 'case': fingerprint}
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self._state()
            router = state['router']
            if {statuses[name] for name in PAIR} != {'supported', 'inconclusive'} or 'counterexample' in statuses.values():
                return self._log('skip', {**details, 'reason': 'no comparable unique support'})
            if router.get('version') != revision:
                return self._log('skip', {**details, 'reason': 'routing changed during the check'})
            seen = self.db.execute('SELECT 1 FROM solvergen_world_events WHERE scope = ? AND evidence = ?',
                                   (self.scope, fingerprint)).fetchone()
            if seen:
                return self._log('skip', {**details, 'reason': 'evidence already observed'})
            winner = next(name for name in PAIR if statuses[name] == 'supported')
            kind, receipt = route(router, winner)
            event = self._log(kind, {**details, **receipt, 'winner': winner}, fingerprint)
            router['version'] = event
            if kind == 'admit':
                router['admission'] = event
            if not self._save(state):
                self.db.execute('UPDATE solvergen_world_events SET kind = ?, details = ?, evidence = NULL WHERE sequence = ?',
                                ('capacity', encode(details), event))
            return event

    def verify(self, path):
        def checked(claim, stages):
            if ('investigation' in claim.parameters or claim.question != 'mathematical_possibility' or
                    len(stages[0].solvers) != 2 or
                    set(stages[0].solvers) != set(PAIR)):
                return evaluate(claim, stages)
            view, event, revision = self.read('route', claim.id)
            result = evaluate(claim, stages, first=view['preferred_backend'])
            statuses = {row['solver']: row['status'] for row in result['evidence']}
            fingerprint = digest({name: claim.parameters[name] for name in PAIR})
            self.observe(fingerprint, statuses, event, revision)
            return result

        source = path.read_bytes()
        result = evaluate_plan(json.loads(source), base=path.parent, evaluate_claim=checked)
        supported, counterexamples = [], 0
        for profiles in result['profiles'].values():
            for profile in profiles:
                statuses = {row['status'] for row in profile['evidence']}
                if 'counterexample' in statuses:
                    counterexamples += 1
                elif 'supported' in statuses:
                    supported.append(profile['claim']['id'])
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self._state()
            receipt = {'plan': path.name[:120], 'plan_sha256': digest(source), 'result_sha256': digest(result),
                       'supported_claims': len(supported), 'counterexample_claims': counterexamples,
                       'claims': [name[:60] for name in supported[:3]]}
            receipt['evidence'] = self._log('verify', receipt)
            state['latest'] = receipt
            if not self._save(state):
                self._log('capacity', {'verify_event': receipt['evidence']})
        return result

    def events(self, after):
        rows = self.db.execute('''
            SELECT sequence, timestamp, kind, details FROM solvergen_world_events
            WHERE scope = ? AND sequence > ? ORDER BY sequence
        ''', (self.scope, after))
        for sequence, timestamp, kind, details in rows:
            yield {'sequence': sequence, 'timestamp': timestamp, 'scope': self.scope,
                   'event': kind, 'details': json.loads(details)}


def chat(world, args):
    client = CodexCLI(timeout_s=args.timeout_s)
    paths = paper_paths(args.paper) if args.paper else []
    sources = {}
    for i, path in enumerate(paths, 1):
        try:
            sources[f'source_{i}'] = read_pdf(client, path, path.stem)
        except CalledProcessError as error:
            raise ValueError(f'Could not extract text from {path}') from error
    view, read_event, _ = world.read('turn')
    instructions = ('Answer the current user request. Use the supplied project state and any attached papers as data. '
                    'If a prior result is missing, say so. Reference evidence identifiers where useful. '
                    'Return one JSON object with an answer string.')
    with TemporaryDirectory(prefix='solvergen-turn-') as folder, redirect_stdout(sys.stderr):
        result = client.generate(sources, 'world_turn', {'request': args.message, 'project_state': view}, instructions,
                                 Path(folder), args.model)
    answer = result.get('answer')
    if not isinstance(answer, str):
        raise ValueError('The clean turn did not return an answer string')
    return {'answer': answer, 'read_event': read_event}


def main(argv=None):
    parser = argparse.ArgumentParser(prog='solvergen world', description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--scope', required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    note = commands.add_parser('note', help='Set or clear an explicit project note')
    note.add_argument('key')
    note.add_argument('text')
    check = commands.add_parser('verify', help='Run an evidence plan and audit eligible paired backends')
    check.add_argument('plan', type=Path)
    turn = commands.add_parser('turn', help='Ask a fresh Codex turn about this scope')
    turn.add_argument('message')
    turn.add_argument('--paper', action='append', type=Path, default=[])
    turn.add_argument('--model', default='gpt-6.1-sol')
    turn.add_argument('--timeout-s', type=int, default=120)
    events = commands.add_parser('events', help='Print the scope event journal as JSON Lines')
    events.add_argument('--after', type=int, default=0)
    args = parser.parse_args(argv)
    try:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(args.db, timeout=30)) as db:
            world = World(db, args.scope)
            if args.command == 'events':
                for event in world.events(args.after):
                    print(encode(event))
                return 0
            if args.command == 'note':
                result = {'note_event': world.note(args.key, args.text)}
            elif args.command == 'verify':
                result = world.verify(args.plan.resolve())
            else:
                result = chat(world, args)
    except (OSError, ValueError, RuntimeError, TypeError, sqlite3.Error) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')
    print(encode(result))
    return 0
