"""Member-addressed, immutable inquiry snapshots for hosted workspaces."""

import json
from pathlib import Path
import re
from secrets import token_hex
import sqlite3
from threading import RLock
from time import time

from .inquiry import Layout
from .manifest import canonical, unique
from .portable import pack, unpack


class Unavailable(Exception):
    """Missing and unauthorized snapshots are indistinguishable to the caller."""


def members(data):
    """Only numeric IDs authorize recipients. GitHub handles are display labels."""
    path = Path(data) / "members.json"
    try:
        labels = json.loads(path.read_bytes(), object_pairs_hook=unique)
        if not isinstance(labels, dict) or not all(
            re.fullmatch(r"[1-9][0-9]{0,19}", uid) and isinstance(name, str)
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}", name)
            for uid, name in labels.items()
        ) or len({s.lower() for s in labels.values()}) != len(labels):
            return {}
        return {uid: dict(id=uid, login=name) for uid, name in labels.items()}
    except (OSError, ValueError, RecursionError):
        return {}


class Shares:
    def __init__(self, data):
        self.data = data
        self.lock = RLock()
        self.db = sqlite3.connect(Path(data) / "shares.sqlite", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS shares(
            id TEXT PRIMARY KEY, sender TEXT NOT NULL, recipient TEXT NOT NULL,
            thread TEXT NOT NULL, title TEXT NOT NULL, turns INTEGER NOT NULL,
            created REAL NOT NULL, file_id TEXT NOT NULL, document TEXT NOT NULL,
            UNIQUE(sender, recipient, file_id))""")
        self.db.execute("CREATE INDEX IF NOT EXISTS inbox ON shares(recipient, created)")

    def enabled(self, user):
        return user in members(self.data)

    @staticmethod
    def _summary(row, people):
        return dict(id=row["id"], sender=people[row["sender"]], recipient=people[row["recipient"]],
                    thread=row["thread"], title=row["title"], turns=row["turns"], created=row["created"])

    def listing(self, user):
        people = members(self.data)
        if user not in people:
            raise Unavailable
        result = dict(me=people[user], members=[p for k, p in people.items() if k != user], sent=[], received=[])
        with self.lock:
            for row in self.db.execute("""SELECT id,sender,recipient,thread,title,turns,created
                    FROM shares WHERE sender=? OR recipient=? ORDER BY created DESC""", (user, user)):
                if row["sender"] in people and row["recipient"] in people:
                    key = "sent" if row["sender"] == user else "received"
                    result[key].append(self._summary(row, people))
        return result

    def _read(self, user, key):
        people = members(self.data)
        if user not in people or not isinstance(key, str):
            raise Unavailable
        row = self.db.execute("SELECT * FROM shares WHERE id=? AND recipient=?", (key, user)).fetchone()
        if row is None or row["sender"] not in people:
            raise Unavailable
        try:
            book, _, info = unpack(json.loads(row["document"], object_pairs_hook=unique))
        except (ValueError, TypeError, RecursionError) as error:
            raise Unavailable from error
        if info["file_id"] != row["file_id"] or book["id"] != row["thread"]:
            raise Unavailable
        return self._summary(row, people), book, info["file_id"]

    def preview(self, user, key):
        with self.lock:
            summary, book, _ = self._read(user, key)
            return dict(share=summary, thread=book)

    def withdraw(self, user, thread):
        """A deleted inquiry takes back the snapshots its owner sent. Forks made from them stay with their owners."""
        with self.lock, self.db:
            self.db.execute("DELETE FROM shares WHERE sender=? AND thread=?", (user, thread))

    def update(self, workspace, request):
        from .workbench import Conflict, inquiry_view

        if not isinstance(request, dict):
            raise ValueError("Expected a sharing action.")
        user, desk = workspace.user, workspace.inquiry
        action = request.get("action")
        # A revoke cannot slip between a recipient check and the durable fork.
        with self.lock, desk.lock:
            if action == "revoke" and set(request) == {"action", "id"}:
                if not isinstance(request["id"], str) or not self.enabled(user):
                    raise Unavailable
                with self.db:
                    result = self.db.execute("DELETE FROM shares WHERE sender=? AND id=?", (user, request["id"]))
                    if not result.rowcount:
                        raise Unavailable
                return self.listing(user)
            if request.get("revision") != desk.revision:
                raise Conflict("Your inquiry changed. Review it before continuing.")
            if action == "share" and set(request) == {"action", "revision", "thread", "recipient"}:
                people = members(self.data)
                recipient = request["recipient"]
                if (not isinstance(recipient, str) or user not in people or recipient not in people
                        or recipient == user):
                    raise Unavailable
                book = desk.book
                if book["id"] != request["thread"]:
                    raise Conflict("Reopen the thread you want to share.")
                if book["phase"] not in ("ready", "finished") or not book["turns"]:
                    raise ValueError("Only completed answers can be shared.")
                # Use a neutral canvas. Credentials, desk settings and other threads stay private.
                doc = pack(book, Layout().model_dump())
                unpack(doc)
                with self.db:
                    self.db.execute("""INSERT INTO shares VALUES (?,?,?,?,?,?,?,?,?)
                                    ON CONFLICT(sender,recipient,file_id) DO NOTHING""",
                                    (token_hex(16), user, recipient, book["id"], book["title"],
                                     len(book["turns"]), time(), doc["file_id"], canonical(doc)))
                return self.listing(user)
            if action == "fork" and set(request) == {"action", "revision", "id", "turn"}:
                summary, book, file_id = self._read(user, request["id"])
                result = desk.fork_shared(book, request["turn"], summary["sender"]["login"], file_id)
            else:
                raise ValueError("Invalid sharing action.")
        return inquiry_view(result, events=desk.events)
