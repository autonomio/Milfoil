"""Each claim a hosted desk runs, in a process of its own, with the same computing and memory limits as code beside a model.

The engines count their own work in steps where they can. What they cannot count, such as a symbolic simplification or a
numeric search that never settles, is stopped here, and the desk that sent it goes on answering everyone else. A claim
stopped here was not run: it is reported as an error that names the limit and what to narrow, never as a verdict.

The processes are forked from one that loaded the engines once and holds none of the desk's files, accounts or threads.
"""

from functools import cache
from importlib import import_module
from importlib.metadata import packages_distributions
import multiprocessing
import os
import resource
import signal
import sys

from .fuller_model import MEMORY, SECONDS, _memory


# How often the memory a claim holds is looked at: often enough that it cannot grow far past MEMORY between two looks.
_LOOK = 0.1


class Stopped(ValueError):
    """A claim stopped at a limit, so not run. Its words say which limit and what to narrow."""

    not_run = True


@cache
def _loaded():
    """What the engines a hosted desk runs are made of, from their cards: loaded once in the process each claim is forked
    from, so that no claim waits for them."""
    from .milfoil import CARDS

    names = packages_distributions()
    hosted = [card for card in CARDS.values() if card.hosted]
    made = {package for card in hosted for package in card.packages}
    code = {work.__module__ for card in hosted for work in (card.run, card.model) if work}
    return ["formalgen.milfoil", *sorted(code), *sorted(name for name, of in names.items() if made & set(of))]


def _context():
    # Each process a claim runs in first takes up the desk's main module. Loaded here once, it is there already.
    main = getattr(getattr(sys.modules["__main__"], "__spec__", None), "name", None)
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["__main__", *([main] if main and not main.endswith("__main__") else []), *_loaded()])
    return context


def start():
    """Start the process claims are forked from, so the first claim does not wait for the engines to load."""
    _context()
    from multiprocessing import forkserver

    forkserver.ensure_running()


def _child(conn, module, name, binding, seconds):
    os.setpgrp()  # So that whatever it starts, such as Lean or CalculiX, is stopped with it.
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 5))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        got = ("evidence", getattr(import_module(module), name)(binding))
    except Exception as error:  # Sent back as it reads, for the desk to report as it reports one raised in its own process.
        got = ("raised", type(error).__name__, isinstance(error, ValueError), str(error))
    conn.send(got)
    conn.close()


def _raised(name, request, text):
    """An error the claim's process raised, with the same name and words, so the desk reports it the same way."""
    return type(name, (ValueError if request else Exception,), {})(text)


def fenced(library, solve, binding):
    """What solve gives for binding, worked out in a process of its own. Past SECONDS of computing or MEMORY bytes held,
    the process is stopped and Stopped says which limit stopped it and what to narrow."""
    context = _context()
    mine, theirs = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(theirs, solve.__module__, solve.__name__, binding, SECONDS))
    process.start()
    theirs.close()
    got, heavy = None, False
    try:
        while got is None and not heavy:
            if mine.poll(_LOOK):
                try:
                    got = mine.recv()
                except EOFError:
                    break
            elif not process.is_alive():
                if mine.poll(0):  # It may have sent its answer just before it ended.
                    continue
                break
            else:
                heavy = _memory(process.pid) > MEMORY
        process.join(5 if got is not None else 0)  # A process that sent its answer is ending. One that is not, is ended.
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        if process.is_alive():  # Stopped before it had a group of its own.
            process.kill()
        process.join()
        mine.close()
    if heavy:
        raise Stopped(f"{library} needed more than {MEMORY >> 30} GB of memory, so the claim was not run. "
                      "Narrow the ranges, or split the claim into smaller ones")
    if got is None and process.exitcode in (-signal.SIGXCPU, -signal.SIGKILL):
        raise Stopped(f"{library} was stopped after {SECONDS} seconds of computing, so the claim was not run. "
                      "Narrow the ranges, or split the claim into smaller ones")
    if got is None:
        raise ChildProcessError(f"{library} stopped without an answer")
    if got[0] == "raised":
        raise _raised(*got[1:])
    return got[1]
