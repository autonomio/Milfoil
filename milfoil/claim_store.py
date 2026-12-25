"""Rebuildable, thread-local retrieval over the existing SQLite ledger."""

from contextlib import closing
import json
import sqlite3
import zlib

from ._claim_reader import ClaimReader, index_terms
from .causal_memory import CausalHistory
from .manifest import canonical
from .resolvent import record_ids
from .world import _entries, _history, claim_data, claim_detail, claim_reader, completed, inherited


def _setup(db):
    # Integer keys keep long thread and receipt IDs out of every word posting.
    # Run inside the save transaction. executescript would commit it prematurely.
    for sql in (
        """CREATE TABLE IF NOT EXISTS claim_views(
           scope INTEGER PRIMARY KEY, thread TEXT UNIQUE, revision TEXT, amount INTEGER, valid INTEGER)""",
        """CREATE TABLE IF NOT EXISTS claim_docs(
           doc INTEGER PRIMARY KEY, scope INTEGER, id TEXT, active INTEGER, statement TEXT, detail BLOB,
           UNIQUE(scope,id))""",
        # Map matching postings to IDs without touching the receipt pages.
        "CREATE INDEX IF NOT EXISTS claim_ids ON claim_docs(scope,doc,id,active)",
        """CREATE TABLE IF NOT EXISTS claim_terms(
           scope INTEGER, term TEXT, doc INTEGER,
           PRIMARY KEY(scope,term,doc)) WITHOUT ROWID""",
        "CREATE TABLE IF NOT EXISTS claim_edges(scope INTEGER, src TEXT, dst TEXT, kind TEXT, via TEXT)",
        "CREATE INDEX IF NOT EXISTS claim_outgoing ON claim_edges(scope,src)",
        "CREATE INDEX IF NOT EXISTS claim_incoming ON claim_edges(scope,dst)",
        # An older writer knows only the ledger. It must invalidate our cache too.
        """CREATE TRIGGER IF NOT EXISTS claim_changed AFTER UPDATE OF body ON inquiries
           BEGIN UPDATE claim_views SET valid=0 WHERE thread=OLD.id; END""",
        """CREATE TRIGGER IF NOT EXISTS claim_replaced AFTER INSERT ON inquiries
           BEGIN UPDATE claim_views SET valid=0 WHERE thread=NEW.id; END""",
        """CREATE TRIGGER IF NOT EXISTS claim_removed AFTER DELETE ON inquiries BEGIN
           DELETE FROM claim_docs WHERE scope=(SELECT scope FROM claim_views WHERE thread=OLD.id);
           DELETE FROM claim_terms WHERE scope=(SELECT scope FROM claim_views WHERE thread=OLD.id);
           DELETE FROM claim_edges WHERE scope=(SELECT scope FROM claim_views WHERE thread=OLD.id);
           DELETE FROM claim_views WHERE thread=OLD.id; END""",
    ):
        db.execute(sql)
    # Older projections indexed only calculations. Invalidate once, including
    # threads whose last completed turn predates the new reader.
    if not _has_models(db):
        db.execute("ALTER TABLE claim_views ADD COLUMN models INTEGER")
        db.execute("UPDATE claim_views SET valid=0,revision=NULL")


def _has_models(db):
    return any(row[1] == "models" for row in db.execute("PRAGMA table_info(claim_views)"))


def _head(db, thread):
    return db.execute("SELECT scope,revision,amount FROM claim_views WHERE thread=? AND valid=1",
                      (thread,)).fetchone()


def update_index(db, book):
    """Called after the guarded ledger write, still in the same transaction."""
    thread = book["id"]
    turns = completed(book)
    revision = turns[-1]["id"] if turns else thread
    _setup(db)
    db.execute("INSERT OR IGNORE INTO claim_views(thread) VALUES (?)", (thread,))
    scope, old, amount = db.execute("SELECT scope,revision,amount FROM claim_views WHERE thread=?",
                                    (thread,)).fetchone()
    if old == revision:
        db.execute("UPDATE claim_views SET valid=1 WHERE scope=?", (scope,))
        return

    # A new claim can rely on an earlier active premise. Validation already
    # established that support. Repeated receipts and corrections can change
    # the visibility of an entire chain, so rederive those from the ledger.
    append = (old and turns and old == (turns[-1].get("previous") or thread)
              and not turns[-1]["answer"].get("supersedes")
              and not turns[-1].get("world", {}).get("withdrawn"))
    if append:
        cited = inherited(turns[-1:])
        entries = {}
        for check, finding in _entries(turns[-1]):
            entries.setdefault(record_ids(check)[0], (turns[-1], check, finding))
        known = {key: row[0] for key in (*entries, *cited) if (row := db.execute(
            "SELECT active FROM claim_docs WHERE scope=? AND id=?", (scope, key)).fetchone())}
        append = not known.keys() & entries.keys() and all(known.values())
    if append:
        cited = {key: text for key, text in cited.items() if key not in known}
        active = entries.keys() | cited.keys()
        amount += len(entries)
    else:
        cited = inherited(turns)
        entries, active = _history(turns)
        amount = len(entries)
        for table in ("claim_docs", "claim_terms", "claim_edges"):
            db.execute(f"DELETE FROM {table} WHERE scope=?", (scope,))

    def store(key, current, statement, edges, detail):
        payload = zlib.compress(canonical(detail).encode(), 1)
        doc = db.execute("INSERT INTO claim_docs VALUES (NULL,?,?,?,?,?)",
                         (scope, key, current, statement, payload)).lastrowid
        db.executemany("INSERT INTO claim_terms VALUES (?,?,?)",
                       ((scope, term, doc) for term in index_terms(statement)))
        db.executemany("INSERT INTO claim_edges VALUES (?,?,?,?,?)",
                       ((scope, key, prior, kind, via) for kind, prior, via in edges))
    for key, entry in entries.items():
        store(key, key in active, *claim_data(*entry))
    for key, text in cited.items():
        store(key, key in active, text, (), dict(statement=text))
    amount += len(cited)
    if not append or turns[-1]["answer"].get("contrast"):
        for row in CausalHistory(turns).rows():
            if not append or row[-1]["source"]["locator"].startswith(revision + "#"):
                store(*row)
                amount += 1
    db.execute("UPDATE claim_views SET revision=?,amount=?,valid=1 WHERE scope=?", (revision, amount, scope))


class _View:
    """One read transaction. Load only selected cards and requested receipts."""

    def __init__(self, db, scope, amount):
        self.db, self.scope, self.amount = db, scope, amount
        self.cards = {}
        self.states = {}

    def __len__(self):
        return self.amount

    def get(self, key):
        if key not in self.cards:
            row = self.db.execute("SELECT active,statement FROM claim_docs WHERE scope=? AND id=?",
                                  (self.scope, key)).fetchone()
            if row is None:
                return None
            self.cards[key] = dict(state="active" if row[0] else "retired", statement=row[1])
        return self.cards[key]

    def __getitem__(self, key):
        return self.get(key)

    def state(self, key):
        if key in self.states:
            return self.states[key]
        card = self.get(key)
        return card["state"] if card else None

    def postings(self, term, history):
        # Keep the term lookup first even on a fresh database without statistics.
        # Otherwise SQLite can walk every document in the scope for each word.
        rows = self.db.execute("""
            SELECT d.id,d.active FROM claim_terms t CROSS JOIN claim_docs d INDEXED BY claim_ids
            ON d.doc=t.doc AND d.scope=t.scope
            WHERE t.scope=? AND t.term=? AND d.active>=?""", (self.scope, term, int(not history)))
        for key, active in rows:
            self.states[key] = "active" if active else "retired"
            yield key

    def neighbors(self, key):
        return self.db.execute("""
            SELECT dst,kind,'outgoing',via FROM claim_edges WHERE scope=? AND src=?
            UNION ALL
            SELECT src,kind,'incoming',via FROM claim_edges WHERE scope=? AND dst=?""",
                               (self.scope, key, self.scope, key))

    def load(self, key):
        row = self.db.execute("SELECT detail FROM claim_docs WHERE scope=? AND id=?",
                              (self.scope, key)).fetchone()
        detail = json.loads(zlib.decompress(row[0]))
        return detail if isinstance(detail, dict) else claim_detail(*detail)


def read(db, thread, operation, query, *, book=None, **options):
    """Use one pinned snapshot. Backfill pre-index databases on first read."""
    with db:
        db.execute("BEGIN")
        indexed = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim_views'").fetchone()
        head = _head(db, thread) if indexed and _has_models(db) else None
        if not head:
            # Release the read snapshot before competing for the writer lock.
            db.rollback()
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inquiries'").fetchone():
                return claim_reader(dict(id=thread, turns=[])).read(operation, query, **options)
            _setup(db)
            head = _head(db, thread)
            if not head:
                row = db.execute("SELECT body FROM inquiries WHERE id=?", (thread,)).fetchone()
                if not row:
                    return claim_reader(dict(id=thread, turns=[])).read(operation, query, **options)
                stored = json.loads(row[0])
                if stored["id"] != thread:
                    raise ValueError("Stored inquiry ID differs from the requested thread")
                update_index(db, stored)
                head = _head(db, thread)
        scope, revision, amount = head
        if book is not None:
            turns = completed(book)
            if revision != (turns[-1]["id"] if turns else thread):
                # Another desk advanced this thread. Stay on the caller's prefix.
                return claim_reader(book).read(operation, query, **options)
        view = _View(db, scope, amount)
        reader = ClaimReader(revision, view, (), view.load,
                             postings=view.postings, neighbors=view.neighbors, state=view.state)
        return reader.read(operation, query, **options)


def read_saved(path, thread, operation, query, **options):
    with closing(sqlite3.connect(path)) as db:
        return read(db, thread, operation, query, **options)
