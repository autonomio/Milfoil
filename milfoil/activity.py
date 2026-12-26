"""Private, bounded operational history. Never store provider payloads or raw exception text.

A refusal keeps only Milfoil's own message, cut short by whoever reports it."""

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
            # A paused attempt ended: its turn waits for the researcher.
            if "attempt" in event and event["status"] not in ("ready", "paused", "interrupted", "cancelled",
                                                              "service_interrupted"):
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


# What the canvas may show of an attempt's steps: counts and flags, never content.
_STEP_FIELDS = ("index", "count", "failed", "complete")
_STEPS = 120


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
        self.steps = []
        self.batch = None
        self.call_id = None
        self.worker = None
        self.report(action, **setup)

    def snapshot(self):
        now = monotonic()
        live = dict(status=self.status, elapsed=int(now - self.started), idle=int(now - self.last),
                    attempt=self.meta["attempt"], cancelling=self.stopping.is_set(), steps=list(self.steps))
        if self.worker:
            live["worker"] = self.worker
        if self.batch is not None:
            live["batch"] = list(self.batch)
        return live

    def plan(self, purposes):
        """The experiments now running, for this desk's canvas only. Never written to the log."""
        with self.log.lock:
            self.batch = None if purposes is None else list(purposes)

    def heartbeat(self, state):
        """A supervisor observation must never advance the last provider activity."""
        with self.log.lock:
            if self.stopping.is_set():
                return
            now = monotonic()
            self.worker = dict(state=state, heartbeat_at=time(), last_activity_at=self.last_at)
            self.log.write(dict(**self.meta, elapsed=round(now - self.started, 3), status="heartbeat",
                                stage=self.status, idle=int(now - self.last), worker=self.worker))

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
            self.last_at = time()
            if status in ("provider_complete", "provider_error", "reply_rejected", "cancelled", "interrupted"):
                self.worker = None
            elif status == "starting":
                self.worker = dict(state="starting", heartbeat_at=self.last_at, last_activity_at=self.last_at)
            elif self.worker:
                self.worker = self.worker | dict(last_activity_at=self.last_at)
                if status == "verified":
                    self.worker["state"] = "responding"
                elif status == "working" and self.meta.get("provider") == "codex" and self.worker["state"] == "starting":
                    self.worker["state"] = "active"
            if self.status == status and not fields and self.last - self.recorded < 30:
                return
            self.recorded = self.last
            self.status = status
            if status in ("checking", "replaying"):
                self.call_id = token_hex(12)
            if status in ("checking", "replaying", "executed", "check_failed", "replayed", "replay_failed"):
                fields["call_id"] = self.call_id
            entry = dict(**self.meta, elapsed=round(self.last - self.started, 3), status=status, **fields)
            if self.worker:
                entry.update(worker=self.worker, idle=0)
            self.log.write(entry)
            step = dict(status=status, elapsed=round(self.last - self.started, 1),
                        **{k: fields[k] for k in _STEP_FIELDS if k in fields})
            # Samples of a continuing status add nothing, so a long turn keeps its first steps.
            if len(step) > 2 or not self.steps or self.steps[-1]["status"] != status:
                self.steps.append(step)
                del self.steps[:-_STEPS]
