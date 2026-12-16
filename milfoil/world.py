"""One Canary-compatible continuation per inquiry. Committed SQLite turns are the only ledger."""

import json

from .artifacts import files_for
from .resolvent import record_for, record_ids, validate

WORLD_BYTES = 512 * 1024


def size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def _claim(check):
    # Supplemental point predictions and test rankings are inputs, not independent claims.
    return check["response"]["ok"] and check["request"]["operation"] in ("experiment", "evaluate")


def _records(turn, *, legacy=False):
    checks = turn["checks"]
    # Older turns predate finding selection. Keep their projections byte-stable.
    findings = turn["answer"].get("findings")
    selected = {}
    if findings is not None:
        experiments = {i for i, c in enumerate(checks)
                       if c["response"]["ok"] and c["request"]["operation"] == "experiment"}
        selected = {f["check"]: f for f in findings}
        if len(selected) != len(findings) or selected.keys() != experiments:
            raise ValueError(f"Give exactly one finding per experiment check: {sorted(experiments)}")
    for i, check in enumerate(checks):
        if _claim(check):
            yield record_for(check, turn.get("replayed"), finding=selected.get(i), legacy=legacy)


def check_update(turn, previous):
    """Validate before committing an answer, including any explicit correction."""
    removed = turn["answer"].get("supersedes", [])
    if removed:
        # A claim can leave the worker's view without being superseded.
        current = set()
        for prior in previous:
            current.difference_update(prior["answer"].get("supersedes", []))
            current.update(record_ids(c)[0] for c in prior["checks"] if _claim(c))
        if len(set(removed)) != len(removed) or not set(removed) <= current:
            raise ValueError("Only supersede distinct active claim IDs from this thread")
    for record in _records(turn):
        validate(record)
        if record["claim"]["id"] in removed:
            raise ValueError("A repeated check cannot supersede itself")


def continuation(book, *, legacy=False):
    turns = book["turns"]
    if turns and turns[-1]["answer"] is None:
        turns = turns[:-1]
    return dict(continue_research=bool(turns), research_state=research_state(book["id"], turns, legacy=legacy))


def research_state(thread, turns, *, legacy=False):
    """Only completed turns from this branch. Keep each claim and its support together."""
    state = dict(kind="milfoil.research-state", protocol="1.5",
                 provenance=dict(thread=thread, revision=turns[-1]["id"] if turns else None),
                 claims=[], sources=[], evidence=[], next_questions=[], focus=None, files=[],
                 coverage=dict(omitted=False))
    remaining = WORLD_BYTES - size(state)
    if turns:
        answer = turns[-1]["answer"]
        focus = dict(synthesis=answer["context"], choices=answer["choices"],
                     proposal=answer["proposal"], selection=turns[-1]["selected"])
        questions = [answer["question"]] if answer["question"] else []
        cost = size(focus) + size(questions) - size(None) - size([])
        if cost <= remaining:
            state.update(focus=focus, next_questions=questions)
            remaining -= cost
        else:
            state["coverage"]["omitted"] = True

    seen, paths = set(), set()
    for index in reversed(range(len(turns))):
        turn = turns[index]
        for record in _records(turn, legacy=legacy):
            key = record["claim"]["id"]
            if key in seen:
                continue
            seen.add(key)
            cost = sum(size(item) + 2 for item in record.values())
            if cost <= remaining:
                state["claims"].append(record["claim"])
                state["evidence"].append(record["evidence"])
                state["sources"].append(record["source"])
                remaining -= cost
            else:
                state["coverage"]["omitted"] = True
        seen.update(turn["answer"].get("supersedes", []))
        for item in files_for(turn["answer"]):
            if item["path"] in paths:
                continue
            paths.add(item["path"])
            file = dict(turn=index + 1, **item)
            cost = size(file) + 2
            if cost <= remaining:
                state["files"].append(file)
                remaining -= cost
            else:
                state["coverage"]["omitted"] = True
    return state
