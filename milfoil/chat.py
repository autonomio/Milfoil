"""One fresh research turn in the calling chat. Only the current request is read from stdin."""

import argparse
from contextlib import closing
import json
import os
import sqlite3
import sys

from .claim_store import read_saved
from .inquiry import Inquiry, _open_pause, codex_turn
from .manifest import digest
from .project_world import ProjectWorld, turn_runs
from .resolvent import contribution
from .sync import chat_database, publish_chat
from .workbench import Conflict
from .follow_up import pending
from .world import completed, continuation, research_state


def _progress(database, thread):
    """Observe a running CLI from another process without reopening the inquiry."""
    if not database.is_file():
        return None
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT body FROM events WHERE json_extract(body, '$.thread')=?
                            ORDER BY seq DESC LIMIT 1""", (thread,)).fetchone()
    if not row:
        return None
    event = json.loads(row[0])
    return dict(status=event.get("stage", event["status"]), observed_at=event["at"],
                **{k: event[k] for k in ("attempt", "turn", "provider", "model", "effort", "elapsed",
                                         "idle", "worker", "reason") if k in event})


def main(argv=None):
    parser = argparse.ArgumentParser(prog="milfoil chat", description=__doc__)
    parser.add_argument("--thread", default=os.environ.get("CODEX_THREAD_ID"),
                        help="Stable local chat ID, defaults to CODEX_THREAD_ID")
    parser.add_argument("--world", metavar="FILE",
                        help="Build this turn on a project's world model, from its exported research state")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--state", action="store_true", help="Inspect this thread's active world")
    actions.add_argument("--progress", action="store_true", help="Read this thread's latest worker observation")
    actions.add_argument("--contribution", action="store_true", help="Export a Resolvent 1.5 candidate")
    actions.add_argument("--retry", action="store_true", help="Resume an interrupted turn")
    actions.add_argument("--resume", action="store_true",
                         help="Take what a paused turn offers, once the person chooses it: the solver in place of the "
                              "one it paused, or the answer without that one where it offers none")
    actions.add_argument("--find", metavar="WORDS", help="Find earlier claims by keyword, or list with an empty query")
    actions.add_argument("--expand", metavar="ID", help="Follow earlier claim links")
    actions.add_argument("--inspect", metavar="ID", help="Page through a claim, evidence and saved calculation")
    parser.add_argument("--by-turn", action="store_true",
                        help="With --contribution, list one run per turn for a project to admit")
    parser.add_argument("--offset", type=int, default=0, help="Continue a read from its next_offset")
    parser.add_argument("--include-retired", action="store_true", help="Include historical findings in a read")
    args = parser.parse_args(argv)
    read = next((op for op in ("find", "expand", "inspect") if getattr(args, op) is not None), None)
    if not read and (args.offset or args.include_retired):
        parser.error("Use --offset and --include-retired only for claim reads")
    if args.by_turn and not args.contribution:
        parser.error("Use --by-turn only with --contribution")
    if args.world == "":
        parser.error("Name the project's exported research state after --world")
    if args.world and (read or args.state or args.progress or args.contribution):
        parser.error("Use --world only to answer a turn")
    if not args.thread or not args.thread.strip():
        parser.error("Set CODEX_THREAD_ID or supply a unique --thread ID")
    thread = digest(args.thread)[7:31]
    database = chat_database()
    try:
        if args.progress:
            print(json.dumps(_progress(database, thread)))
            return
        database.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if read:
            page = read_saved(database, thread, read, getattr(args, read), offset=args.offset,
                              include_retired=args.include_retired)
            print(json.dumps(page, ensure_ascii=False))
            return
        project = ProjectWorld.load(args.world) if args.world else None
        desk = Inquiry(database, responder=codex_turn, thread_id=thread, project=project)
        with closing(desk.db):
            if args.state or args.contribution:
                result = turn_runs(desk.book) if args.by_turn else continuation(desk.book)
                if args.state:
                    result.update(pending(completed(desk.book)))
                elif not args.by_turn:
                    result = contribution(desk.book, result["research_state"])
                print(json.dumps(result, ensure_ascii=False))
                return
            if not project and any("world" in turn for turn in desk.book["turns"]):
                parser.error("This thread builds on a project's world model. Supply its current state with --world")
            if project and (name := project.other(completed(desk.book))):
                parser.error(f"This thread builds on {name}, but the file is from {project.source['repository']}. "
                             "Use another --thread for that project")
            paused = _open_pause(desk.book)
            if args.retry:
                event = dict(action="retry")
            elif args.resume:
                if not paused:
                    parser.error("No paused turn waits for an answer")
                event = dict(action="resume")
            elif desk.book["phase"] == "interrupted":
                parser.error("An unfinished turn exists. Resume with milfoil chat --retry")
            else:
                event = dict(action="turn", text=sys.stdin.read())
            desk.update(dict(revision=desk.revision, **event))
            if paused := _open_pause(desk.book):
                # The researcher decides: the offered solver in its place, the answer without one where it offers
                # none, or a reply in words on stdin.
                print(json.dumps(dict(paused=paused), ensure_ascii=False))
                parser.exit(2, "Milfoil paused this turn. Ask the person which they want; never resume on your own. "
                               "If they take the offered solver, or answer without the paused one where it offers none, "
                               "run milfoil chat --resume, else send their reply in words on stdin.\n")
            if desk.book["phase"] != "ready":
                parser.exit(1, f'Milfoil turn interrupted. {desk.book["error"]}\n')
            turn = desk.book["turns"][-1]
            # Report only this turn's work. Inherited claims belong to --state.
            current = research_state(thread, [turn], delta=True)
            records = {key: current[key] for key in ("claims", "evidence", "sources", "coverage")}
            for key in ("follow_up", "broken"):
                if turn.get(key):
                    records[key] = turn[key]
            if turn.get("world"):
                records["world"] = turn["world"]
            print(json.dumps(turn["answer"] | records, ensure_ascii=False))
            try:
                publish_chat(desk)
            except (OSError, RuntimeError, ValueError):
                print("Saved locally. GitHub sync failed. Retry in Settings → GitHub.", file=sys.stderr)
    except (Conflict, OSError, sqlite3.Error, ValueError, RuntimeError) as error:
        parser.exit(1, f"milfoil chat: {error}\n")
