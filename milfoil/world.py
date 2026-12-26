"""One Canary-compatible continuation per inquiry. Committed SQLite turns are the only ledger."""

from graphlib import CycleError, TopologicalSorter
import json

from ._claim_reader import ClaimReader
from .artifacts import files_for
from .causal_memory import CausalHistory
from .manifest import canonical
from .resolvent import record_for, record_ids, validate

WORLD_BYTES = 512 * 1024
# A worker starts with a small set of recent claims. Archives keep their existing view.
INITIAL_CLAIM_BYTES = 64 * 1024
MAX_READS = 12


def size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def _claim(check):
    # Supplemental point predictions and test rankings are inputs, not independent claims.
    return check["response"]["ok"] and check["request"]["operation"] in ("experiment", "evaluate")


def _entries(turn, *, admit=False):
    """A new answer gives one finding per study, and may give one per solver check. A saved turn is read as stored, as
    older turns without findings are."""
    checks = turn["checks"]
    # Older turns predate finding selection. Keep their projections byte-stable.
    findings = turn["answer"].get("findings")
    selected = {}
    if findings is not None:
        claims = {i for i, c in enumerate(checks) if _claim(c)}
        experiments = {i for i in claims if checks[i]["request"]["operation"] == "experiment"}
        selected = {f["check"]: f for f in findings}
        # An evaluation may have one too: what its solvers found about the question.
        if admit and (len(selected) != len(findings) or not experiments <= selected.keys() <= claims):
            raise ValueError(f"Give exactly one finding per experiment check: {sorted(experiments)}, and at most one "
                             f"per evaluate check: {sorted(claims - experiments)}")
        # A study saved without its finding states its own result.
        selected = {i: f for i, f in selected.items() if i in claims}
    for i, check in enumerate(checks):
        if _claim(check):
            yield check, selected.get(i)


def _supported(premises):
    """Only keep claims whose entire chain of joint premises is present."""
    supported = set()
    try:
        for key in TopologicalSorter(premises).static_order():
            if key in premises and supported.issuperset(premises[key]):
                supported.add(key)
    except CycleError as error:
        raise ValueError("A claim cannot depend on itself, even indirectly") from error
    return supported


def inherited(turns):
    """Project claims these turns rely on, as stated when they were cited."""
    return {key: text for turn in turns for key, text in turn.get("world", {}).get("claims", {}).items()}


def _history(turns, *, remove=(), withdrawn=()):
    """Each finding's latest record, then the IDs that stand: findings and the project claims they rest on."""
    entries, retired = {}, set()
    for turn in turns:
        world = turn.get("world", {})
        # A project can support a claim again. Citing it then puts it back.
        retired.difference_update(world.get("claims", ()))
        retired.update(turn["answer"].get("supersedes", []), world.get("withdrawn", []))
        # Match research_state: newest turn, first check per receipt in that turn.
        for check, finding in reversed(list(_entries(turn))):
            key = record_ids(check)[0]
            retired.discard(key)
            entries[key] = (turn, check, finding)
    retired.update(remove, withdrawn)
    premises = dict.fromkeys(inherited(turns), ())
    premises.update((key, (finding or {}).get("premise_claim_ids", [])) for key, (_, _, finding) in entries.items())
    return entries, _supported({key: rests for key, rests in premises.items() if key not in retired})


def completed(book):
    turns = book["turns"]
    return turns[:-1] if turns and turns[-1]["answer"] is None else turns


def claim_data(turn, check, finding):
    """Project the same statement and directed links for both readers."""
    replayed = turn.get("replayed")
    statement = (finding["statement"].strip() if finding
                 else record_for(check, replayed)["claim"]["statement"])
    links = [("premise", prior, record_ids(check)[1])
             for prior in (finding or {}).get("premise_claim_ids", [])]
    # Corrections apply to the turn, without assuming one-to-one replacements.
    links.extend(("correction_turn", prior, turn["id"])
                 for prior in turn["answer"].get("supersedes", []) if not prior.startswith("C-"))
    return statement, links, (check, replayed, finding)


def claim_detail(check, replayed, finding):
    return dict(**record_for(check, replayed, finding=finding),
                request=check["request"], response=check["response"])


def claim_reader(book, project=None, asked=None):
    """Pin reads to completed checks on this branch. Never expose the transcript."""
    turns = completed(book)
    entries, active = _history(turns, withdrawn=project.withdrawn if project else ())
    history = CausalHistory(turns)
    claims, links = {}, []
    outside = {key: dict(statement=text) for key, text in inherited(turns).items()}
    claims.update((key, dict(record, state="active" if key in active else "retired"))
                  for key, record in outside.items())
    for key, statement, edges, record in project.rows(turns, asked) if project else ():
        outside[key] = record
        claims[key] = dict(statement=statement, state="active")
        links.extend((key, *edge) for edge in edges)

    def detail(key):
        if key in outside:
            return outside[key]
        if key in history.records:
            return json.loads(canonical(history.records[key]))  # Same inspection page offsets as SQLite.
        turn, check, finding = entries[key]
        return claim_detail(check, turn.get("replayed"), finding)

    for key, entry in entries.items():
        statement, edges, _ = claim_data(*entry)
        claims[key] = dict(statement=statement, state="active" if key in active else "retired")
        links.extend((key, *edge) for edge in edges)
    for key, current, statement, edges, _ in history.rows():
        claims[key] = dict(statement=statement, state="active" if current else "retired")
        links.extend((key, *edge) for edge in edges)
    revision = turns[-1]["id"] if turns else book["id"]
    return ClaimReader(revision, claims, links, detail)


def check_update(turn, previous):
    """Validate before committing an answer, including any explicit correction."""
    removed = turn["answer"].get("supersedes", [])
    reports = [key for key in removed if key.startswith("C-")]
    if reports:
        if len(set(reports)) != len(reports) or not CausalHistory(previous).reports.issuperset(reports):
            raise ValueError("Only correct distinct active reports in this thread")
        removed = [key for key in removed if key not in reports]
    prior = (turn["answer"].get("contrast") or {}).get("based_on_reports", [])
    if prior and (len(set(prior)) != len(prior)
                  or not CausalHistory(previous, remove=reports).reports.issuperset(prior)):
        raise ValueError("Base a comparison only on distinct active earlier reports in this thread")
    records = [record_for(check, turn.get("replayed"), finding=finding)
               for check, finding in _entries(turn, admit=True)]
    support = {}
    for record in records:
        validate(record)
        key = record["claim"]["id"]
        premises = record["evidence"]["premise_claim_ids"]
        if support.setdefault(key, premises) != premises:
            raise ValueError("Repeated checks must agree on their premises")
        if key in removed:
            raise ValueError("A repeated check cannot supersede itself")
    lost = turn.get("world", {}).get("withdrawn", [])
    if removed or lost or any(support.values()):
        _, active = _history(previous)
        if not active.issuperset(lost):
            raise ValueError("A project can only withdraw claims that this thread still held")
        if len(set(removed)) != len(removed) or not active.issuperset(removed):
            raise ValueError("Only supersede distinct active claim IDs from this thread")
        # A correction can invalidate other claims which depend on its targets.
        available = _history(previous, remove=removed, withdrawn=lost)[1] if removed or lost else active
        available = available.union(inherited([turn]))
        for premises in support.values():
            if len(set(premises)) != len(premises) or not available.issuperset(premises):
                raise ValueError("Use distinct active premises from earlier turns or the project's world")
        if any(support.values()):
            _history([*previous, turn])  # Reject cycles through repeated receipt IDs.


def continuation(book, *, legacy=False, worker=False, reserved=0, withdrawn=()):
    turns = completed(book)
    state = research_state(book["id"], turns, legacy=legacy, worker=worker, reserved=reserved, withdrawn=withdrawn)
    return dict(continue_research=bool(turns), research_state=state)


def research_state(thread, turns, *, legacy=False, worker=False, reserved=0, delta=False, withdrawn=()):
    """Only completed turns from this branch. Keep each claim and its support together."""
    state = dict(kind="milfoil.research-state", protocol="1.5",
                 provenance=dict(thread=thread, revision=turns[-1]["id"] if turns else None),
                 claims=[], sources=[], evidence=[], next_questions=[], focus=None, files=[],
                 coverage=dict(omitted=False))
    project = inherited(turns)
    if project:
        standing = _history(turns, withdrawn=withdrawn)[1]
        project = {key: text for key, text in project.items() if key in standing}
        state["world"] = turns[-1].get("world", {}) | dict(claims=[dict(id=k, statement=v) for k, v in project.items()])
    remaining = WORLD_BYTES - size(state) - reserved
    claim_budget = INITIAL_CLAIM_BYTES if worker else WORLD_BYTES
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

    seen, paths = set(withdrawn), set()
    for index in reversed(range(len(turns))):
        turn = turns[index]
        for check, finding in _entries(turn):
            key = record_ids(check)[0]
            if key in seen:
                continue
            seen.add(key)
            if claim_budget <= 0:
                state["coverage"]["omitted"] = True
                continue
            record = record_for(check, turn.get("replayed"), finding=finding, legacy=legacy)
            cost = sum(size(item) + 2 for item in record.values())
            if cost <= min(remaining, claim_budget):
                claim_budget -= cost
                state["claims"].append(record["claim"])
                state["evidence"].append(record["evidence"])
                state["sources"].append(record["source"])
                remaining -= cost
            else:
                state["coverage"]["omitted"] = True
                if worker:
                    claim_budget = 0  # No need to render every older receipt to start a turn.
        seen.update(turn["answer"].get("supersedes", []), turn.get("world", {}).get("withdrawn", []))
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
    # A delta may legitimately cite another turn. A standalone snapshot must
    # never export dangling references or silently drop a joint premise.
    if not delta and any(row["premise_claim_ids"] for row in state["evidence"]):
        keys = [c["id"] for c in state["claims"]]
        premises = {key: row["premise_claim_ids"] for key, row in zip(keys, state["evidence"])}
        included = _supported(dict.fromkeys(project, ()) | premises)
        if not included.issuperset(keys):
            state["coverage"]["omitted"] = True
            for field in ("claims", "evidence", "sources"):
                state[field] = [row for key, row in zip(keys, state[field]) if key in included]
    return state
