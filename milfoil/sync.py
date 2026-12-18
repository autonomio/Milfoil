"""One private GitHub destination per library. SQLite remains the source of truth."""

from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from secrets import token_hex
from time import monotonic

from . import repository
from .artifacts import build_folder
from .inquiry import Inquiry, Layout
from .manifest import canonical, unique
from .portable import pack


def chat_database():
    return Path.home() / ".local/share/milfoil/chats/threads.sqlite"


def pin_path(database):
    key = sha256(str(Path(database).resolve()).encode()).hexdigest()
    return Path.home() / ".local/share/milfoil/repositories" / (key + ".json")


def _save(pin, target):
    pin.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A concurrent connection must never overwrite the selected destination.
    with NamedTemporaryFile(dir=pin.parent, mode="w", encoding="utf-8") as file:
        file.write(canonical(target))
        file.flush()
        pin.hardlink_to(file.name)


def _read(pin):
    try:
        target = json.loads(pin.read_bytes(), object_pairs_hook=unique)
    except FileNotFoundError:
        return None
    if (not isinstance(target, dict) or type(target.get("id")) is not int
            or not isinstance(target.get("name"), str)):
        raise ValueError("Invalid repository binding.")
    return target


def _bound_api(pin, target):
    api = repository.client(target["token"]) if "token" in target else repository._api

    def request(path, method="GET", **body):
        if method != "GET" and _read(pin) != target:
            raise RuntimeError("The repository connection changed. Sync stopped.")
        return api(path, method, **body)

    return request


def publish_chat(desk):
    """The CLI exits after a turn. Flush just this chat, using only its explicit binding."""
    pin = pin_path(chat_database())
    target = _read(pin)
    if target:
        book = desk.book
        folder = build_folder(pack(book, Layout().model_dump()))
        repository.publish(target["name"], target["id"], {book["id"]: folder}, api=_bound_api(pin, target))


def connect(desk, database, name=None):
    if str(database) == ":memory:":
        if name:
            raise ValueError("Repository sync needs a persistent database")
        return
    pin = pin_path(database)
    target = _read(pin)
    if not target:
        if not name:
            return
        try:
            _save(pin, dict(name=name, id=repository.resolve(name)))
        except FileExistsError:
            pass
        target = _read(pin)
    if name and name.lower() != target["name"].lower():
        raise ValueError("This desk already has a repository. Use a separate database.")
    desk.mirror = Mirror(desk, target["name"], target["id"], _bound_api(pin, target))
    desk.mirror.start()


class Mirror:
    """Coalesce saves, read snapshots under the desk lock and do all I/O off that lock."""

    def __init__(self, desk, name, repo_id, api):
        self.api = api
        self.desk = desk
        self.name = name
        self.repo_id = repo_id
        self.wake = Event()
        self.pending = set()
        self.closed = False
        self.phase = "syncing"
        self.error = ""
        self.commit = None

    def start(self):
        self.queue()
        Thread(target=self._run, daemon=True, name="milfoil-sync").start()

    def queue(self, key=None):
        with self.desk.lock:
            if key is None:
                rows = self.desk.db.execute("SELECT id FROM inquiries UNION SELECT id FROM deleted")
                self.pending.update(i for i, in rows)
            else:
                self.pending.add(key)
            self.phase, self.error = "syncing", ""
            self.wake.set()

    def close(self):
        with self.desk.lock:
            self.closed = True
            self.wake.set()

    def status(self, key):
        url = f"https://github.com/{self.name}"
        if key and self.commit and self.phase == "synced":
            url += f"/tree/{self.commit}/threads/{key}"
        return dict(name=self.name, status=self.phase, error=self.error, url=url, commit=self.commit)

    def _run(self):
        retry = None
        while True:
            self.wake.wait(retry)
            try:
                # A restart queues the entire library, including interrupted turns.
                with self.desk.lock:
                    if self.closed:
                        return
                    self.wake.clear()
                    keys = set(islice(self.pending, 32))
                    self.pending.difference_update(keys)
                    if self.pending:
                        self.wake.set()
                    rows = {}
                    for key in sorted(keys):
                        row = self.desk.db.execute("SELECT body FROM inquiries WHERE id=?", (key,)).fetchone()
                        # Only a deletion the desk recorded removes a folder from the repository.
                        if row or self.desk.db.execute("SELECT 1 FROM deleted WHERE id=?", (key,)).fetchone():
                            rows[key] = row and row[0]
                folders = {key: body and build_folder(pack(json.loads(body), Layout().model_dump()))
                           for key, body in rows.items()}
                commit = repository.publish(self.name, self.repo_id, folders, api=self.api)
            except Exception as error:
                with self.desk.lock:
                    if self.closed:
                        return
                    self.pending.update(keys)
                    self.wake.clear()
                    self.phase = "error"
                    self.error = str(error) if isinstance(error, RuntimeError) else "Cannot archive this inquiry."
                retry = min(300, (retry or 15) * 2)
            else:
                with self.desk.lock:
                    removed = [(key,) for key, body in rows.items() if body is None and key not in self.pending]
                    with self.desk.db:
                        self.desk.db.executemany("DELETE FROM deleted WHERE id=?", removed)
                    self.commit = commit
                    self.phase, self.error = ("syncing" if self.pending else "synced"), ""
                retry = None


class Repositories:
    """A settings session for one desk. Only a local owner may also connect desktop chats."""

    def __init__(self, desk, database, member=None):
        self.desk = desk
        self.member = member
        self.lock = Lock()
        self.revision = token_hex(16)
        self.pending = None
        self.chats = None
        if member:
            pin = Path(database).with_name("github.json")
            self.pins = {"workbench": pin}
            if target := _read(pin):
                if not target.get("token"):
                    raise ValueError("Missing member credentials for GitHub.")
                self._start("workbench", target)
        else:
            self.pins = {"workbench": pin_path(database), "chats": pin_path(chat_database())}

    def _start(self, scope, target):
        if scope == "chats" and not self.chats:
            path = chat_database()
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.chats = Inquiry(path, thread_id="backfill")
        desk = self.chats if scope == "chats" else self.desk
        with desk.lock:
            if desk.mirror:
                desk.mirror.close()
            desk.mirror = Mirror(desk, target["name"], target["id"], _bound_api(self.pins[scope], target))
            desk.mirror.start()

    def close(self):
        for desk in (self.desk, self.chats):
            if desk and desk.mirror:
                desk.mirror.close()
        if self.chats:
            self.chats.db.close()

    def status(self):
        scopes = {}
        for key, pin in self.pins.items():
            target = _read(pin)
            desk = self.chats if key == "chats" else self.desk
            status = desk.repository() if desk else None
            if target and (not status or status["name"] != target["name"]):
                status = dict(name=target["name"], status="connected")
            scopes[key] = status if target else None
        return dict(revision=self.revision, scopes=scopes)

    def update(self, data):
        with self.lock:
            if not isinstance(data, dict) or data.get("revision") != self.revision:
                raise ValueError("Reopen GitHub settings before changing this connection.")
            scope, action = data.get("scope"), data.get("action")
            if scope not in self.pins:
                raise ValueError("Choose a library.")
            pin = self.pins[scope]
            target = _read(pin)
            if action in ("disconnect", "retry"):
                if not target or target["name"] != data.get("name"):
                    raise ValueError("The connection changed. Reopen GitHub settings.")
                if action == "retry":
                    self._start(scope, target)
                else:
                    pin.unlink()
                    desk = self.chats if scope == "chats" else self.desk
                    if desk:
                        with desk.lock:
                            if desk.mirror:
                                desk.mirror.close()
                                desk.mirror = None
            elif target:
                raise ValueError("Disconnect the current repository first.")
            elif action == "check":
                self.pending = None
                name = data.get("name")
                api = repository._api
                fingerprint = None
                if self.member:
                    token = data.get("token")
                    api = repository.client(token)
                    if str(api("user")["id"]) != self.member:
                        raise ValueError("Use a token belonging to the signed-in GitHub account.")
                    fingerprint = sha256(token.encode()).digest()
                repo_id = repository.inspect(name, api)
                nonce = token_hex(16)
                self.pending = (scope, nonce, monotonic() + 300, dict(name=name, id=repo_id), fingerprint)
                return dict(confirmation=nonce, name=name, create=repo_id is None)
            elif action in ("connect", "create") and self.pending:
                expected, nonce, expiry, target, fingerprint = self.pending
                self.pending = None
                if (scope != expected or data.get("confirmation") != nonce or expiry < monotonic()
                        or (action == "create") != (target["id"] is None)):
                    raise ValueError("Check the repository again before confirming.")
                api = repository._api
                if self.member:
                    token = data.get("token")
                    if not isinstance(token, str) or sha256(token.encode()).digest() != fingerprint:
                        raise ValueError("Check the repository with the same GitHub account.")
                    api = repository.client(token)
                    target["token"] = token
                if action == "create":
                    target["id"] = repository.create(target["name"], api)
                elif repository.inspect(target["name"], api) != target["id"]:
                    raise ValueError("The repository changed. Check it again.")
                _save(pin, target)
                self._start(scope, target)
            else:
                raise ValueError("Check the repository before confirming.")
            self.pending = None
            self.revision = token_hex(16)
            return self.status()
