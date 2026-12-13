"""One private GitHub destination per local desk. SQLite remains the source of truth."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread

from . import repository
from .artifacts import build_folder
from .inquiry import Layout
from .manifest import canonical, unique
from .portable import pack


def connect(desk, database, name=None):
    """Only a host CLI action can bind a database. Never trust a downloaded file to do so."""
    if str(database) == ":memory:":
        if name:
            raise ValueError("Repository sync needs a persistent database")
        return
    directory = Path.home() / ".local/share/milfoil/repositories"
    key = sha256(str(Path(database).resolve()).encode()).hexdigest()
    pin = directory / (key + ".json")
    if not pin.exists():
        if not name:
            return
        target = dict(name=name, id=repository.resolve(name))
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Publish only a complete file. Concurrent starters must read the winner.
        with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8") as file:
            file.write(canonical(target))
            file.flush()
            try:
                pin.hardlink_to(file.name)
            except FileExistsError:
                pass
    target = json.loads(pin.read_bytes(), object_pairs_hook=unique)
    if (not isinstance(target, dict) or type(target.get("id")) is not int
            or not isinstance(target.get("name"), str)):
        raise ValueError("Invalid local repository binding. Start with --no-sync to work locally.")
    if name and name.lower() != target["name"].lower():
        raise ValueError("This desk already has a repository. Use a separate database.")
    desk.mirror = Mirror(desk, target["name"], target["id"])
    desk.mirror.start()


class Mirror:
    """Coalesce saves, read snapshots under the desk lock and do all I/O off that lock."""

    def __init__(self, desk, name, repo_id):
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
                self.pending.update(i for i, in self.desk.db.execute("SELECT id FROM inquiries"))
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
                    keys, self.pending = self.pending, set()
                    rows = {key: self.desk.db.execute("SELECT body FROM inquiries WHERE id=?", (key,)).fetchone()[0]
                            for key in sorted(keys)}
                folders = {key: build_folder(pack(json.loads(body), Layout().model_dump()))
                           for key, body in rows.items()}
                commit = repository.publish(self.name, self.repo_id, folders)
            except Exception as error:
                with self.desk.lock:
                    self.pending.update(keys)
                    self.phase = "error"
                    self.error = str(error) if isinstance(error, RuntimeError) else "Cannot archive this inquiry."
                retry = min(300, (retry or 15) * 2)
            else:
                with self.desk.lock:
                    self.commit = commit
                    self.phase, self.error = ("syncing" if self.pending else "synced"), ""
                retry = None
