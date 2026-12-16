"""One event per public calculation, outside the prediction and solver loops."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import os
from pathlib import Path
from secrets import token_hex
import sqlite3
import sys
from threading import Lock
from time import monotonic
from weakref import finalize

from .activity import EventLog
from .manifest import digest


# A desk owns its events, even when several accounts share a server process.
_destination = ContextVar("milfoil_destination", default=("local", {"route": "standalone"}))
_open_lock = Lock()


def _after_fork():
    # The thread opening the parent's writer may no longer exist in the child.
    global _open_lock
    _open_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def destination(log=None, **metadata):
    """No log means the caller (a turn or enclosing computation) already records this call."""
    token = _destination.set((log, metadata) if log is not None else None)
    try:
        yield
    finally:
        _destination.reset(token)


@lru_cache(maxsize=1)
def _local_log(home, pid):
    """Reuse the writer within a process. A fork or a change of home opens a new one."""
    path = home / ".local" / "share" / "milfoil" / "calls.sqlite"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    try:
        log = EventLog(db, Lock(), recover=False)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:
        db.close()
        raise
    finalize(log, db.close)
    return log


def local_events(entry=None):
    # lru_cache may call its factory concurrently on a cold miss. Only one
    # connection may initialize the schema and switch the database to WAL.
    with _open_lock:
        log = _local_log(Path.home(), os.getpid())
    if entry is None:
        return log.read()
    log.write(entry)


def _identity(value):
    try:
        return digest(value)
    except (ValueError, TypeError, RecursionError, OverflowError):
        # A Python caller can supply non-JSON objects such as a Claim or a Path.
        return None


def traced(function, *, operation=None):
    """Only trusted operation names, identifiers and outcomes enter the log."""
    @wraps(function)
    def call(*args, **kwargs):
        target = _destination.get()
        if target is None:
            return function(*args, **kwargs)
        log, metadata = target
        name = operation or function.__name__
        request = [name, args, {k: v for k, v in kwargs.items() if k not in ("trusted_base", "base")}]
        event = dict(call_id=token_hex(12), status="failed", **metadata)
        if operation == "agent":
            request = args[0] if args else kwargs.get("document")
            op = request.get("operation") if isinstance(request, dict) else None
            name = op if op in ("experiment", "evaluate", "phenomenon", "investigate",
                                "equation", "symbolic", "catalog", "behavior") else "invalid"
            if name == "experiment" and request.get("action") in ("run", "replay", "compare", "fork", "compile"):
                event["action"] = request["action"]
        event.update(operation=name, request_id=_identity(request))
        started = monotonic()
        try:
            with destination():
                result = function(*args, **kwargs)
            if operation == "agent":
                event["receipt_id"] = _identity([request, result])
                if not result["ok"]:
                    event["status"] = result["error"]
                    return result
                payload = result["result"]
            else:
                payload = result
            event["status"] = "failed" if type(result) is int and result else "executed"
            if isinstance(payload, dict) and payload.get("version") == "milfoil/receipt/v1":
                event.update(run_id=payload["run_id"], plan_id=payload["plan"]["plan_id"],
                             manifest_id=payload["plan"]["manifest_id"], evaluations=payload["result"]["evaluations"])
            return result
        finally:
            event["elapsed"] = round(monotonic() - started, 6)
            if log == "local":
                try:
                    local_events(event)
                except (sqlite3.Error, OSError, RuntimeError) as error:
                    print("Milfoil event log:", type(error).__name__, file=sys.stderr)
            else:
                log.write(event)

    return call
