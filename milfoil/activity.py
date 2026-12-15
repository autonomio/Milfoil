"""Private, bounded operational history. Never store provider payloads or exception text."""

import json
from secrets import token_hex
import sqlite3
import sys
from threading import Event
from time import monotonic, time


class EventLog:
    """One private log per desk, serialized by the same lock as its inquiry."""

    def __init__(self, db, lock, *, recover=True):
        self.db, self.lock = db, lock
        db.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        last = db.execute("SELECT body FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        if last and recover:
            event = json.loads(last[0])
            if event["status"] not in ("ready", "interrupted", "cancelled", "service_interrupted"):
                self.write(event | dict(status="service_interrupted"))

    def write(self, entry):
        with self.lock:
            try:
                with self.db:
                    row = self.db.execute("INSERT INTO events(body) VALUES (?)",
                                          (json.dumps(entry | dict(at=time())),))
                    self.db.execute("DELETE FROM events WHERE seq <= ?", (row.lastrowid - 1000,))
            except sqlite3.Error as error:
                # A logging failure must never lose a researcher's answer.
                print("Milfoil event log:", type(error).__name__, file=sys.stderr)

    def read(self):
        with self.lock:
            return [json.loads(body) | dict(seq=seq)
                    for seq, body in self.db.execute("SELECT seq,body FROM events ORDER BY seq")]


class Cancelled(RuntimeError):
    def __init__(self):
        super().__init__("Turn cancelled. Retry when you’re ready.")


class Activity:
    """One attempt, including any public reads, checks and structured reply correction."""

    def __init__(self, log, book, selection, action, **setup):
        self.log = log
        self.meta = dict(attempt=token_hex(12), thread=book["id"], turn=len(book["turns"]), **selection)
        self.started = self.last = monotonic()
        self.stopping = Event()
        self.status = None
        self.report(action, **setup)

    def snapshot(self):
        now = monotonic()
        return dict(status=self.status, elapsed=int(now - self.started), idle=int(now - self.last),
                    attempt=self.meta["attempt"], cancelling=self.stopping.is_set())

    def check(self):
        if self.stopping.is_set():
            raise Cancelled()

    def cancel(self):
        self.stopping.set()
        self.report("cancelling")

    def report(self, status, **fields):
        with self.log.lock:
            if self.stopping.is_set() and status not in ("cancelling", "cancelled", "interrupted"):
                return
            self.last = monotonic()
            if self.status == status and not fields and self.last - self.recorded < 30:
                return
            self.recorded = self.last
            self.status = status
            self.log.write(dict(**self.meta, elapsed=round(self.last - self.started, 3), status=status, **fields))
