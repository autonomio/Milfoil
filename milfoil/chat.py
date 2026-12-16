"""One fresh research turn in the calling chat. Only the current request is read from stdin."""

import argparse
from contextlib import closing
import json
import os
import sqlite3
import sys

from .inquiry import Inquiry, codex_turn
from .manifest import digest
from .resolvent import contribution
from .sync import chat_database, publish_chat
from .workbench import Conflict
from .world import claim_reader, continuation, research_state


def main(argv=None):
    parser = argparse.ArgumentParser(prog="milfoil chat", description=__doc__)
    parser.add_argument("--thread", default=os.environ.get("CODEX_THREAD_ID"),
                        help="Stable local chat ID, defaults to CODEX_THREAD_ID")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--state", action="store_true", help="Inspect this thread's active world")
    actions.add_argument("--contribution", action="store_true", help="Export a Resolvent 1.5 candidate")
    actions.add_argument("--retry", action="store_true", help="Resume an interrupted turn")
    actions.add_argument("--find", metavar="WORDS", help="Find earlier claims by keyword, or list with an empty query")
    actions.add_argument("--expand", metavar="ID", help="Follow earlier claim links")
    actions.add_argument("--inspect", metavar="ID", help="Page through a claim, evidence and saved calculation")
    parser.add_argument("--offset", type=int, default=0, help="Continue a read from its next_offset")
    parser.add_argument("--include-retired", action="store_true", help="Include historical findings in a read")
    args = parser.parse_args(argv)
    read = next((op for op in ("find", "expand", "inspect") if getattr(args, op) is not None), None)
    if not read and (args.offset or args.include_retired):
        parser.error("Use --offset and --include-retired only for claim reads")
    if not args.thread or not args.thread.strip():
        parser.error("Set CODEX_THREAD_ID or supply a unique --thread ID")
    thread = digest(args.thread)[7:31]
    database = chat_database()
    try:
        database.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        desk = Inquiry(database, responder=codex_turn, thread_id=thread)
        with closing(desk.db):
            if read:
                page = claim_reader(desk.book).read(read, getattr(args, read), offset=args.offset,
                                                    include_retired=args.include_retired)
                print(json.dumps(page, ensure_ascii=False))
                return
            if args.state or args.contribution:
                result = continuation(desk.book)
                if args.contribution:
                    result = contribution(desk.book, result["research_state"])
                print(json.dumps(result, ensure_ascii=False))
                return
            if args.retry:
                event = dict(action="retry")
            elif desk.book["phase"] == "interrupted":
                parser.error("An unfinished turn exists. Resume with milfoil chat --retry")
            else:
                event = dict(action="turn", text=sys.stdin.read())
            desk.update(dict(revision=desk.revision, **event))
            if desk.book["phase"] != "ready":
                parser.exit(1, f'Milfoil turn interrupted. {desk.book["error"]}\n')
            turn = desk.book["turns"][-1]
            # Report only this turn's work. Inherited claims belong to --state.
            current = research_state(thread, [turn], delta=True)
            records = {key: current[key] for key in ("claims", "evidence", "sources", "coverage")}
            print(json.dumps(turn["answer"] | records, ensure_ascii=False))
            try:
                publish_chat(desk)
            except (OSError, RuntimeError, ValueError):
                print("Saved locally. GitHub sync failed. Retry in Settings → GitHub.", file=sys.stderr)
    except (Conflict, OSError, sqlite3.Error, ValueError, RuntimeError) as error:
        parser.exit(1, f"milfoil chat: {error}\n")
