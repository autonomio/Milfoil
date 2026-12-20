"""Connect reported outcomes to unanswered causal tests on this branch."""

from typing import Literal

from .experiments import fork, run_experiment, _code_id
from .manifest import Record, canonical
from .resolvent import record_ids
from .world import _history, size


class FollowUp(Record):
    turn: int
    check: int | None
    test: str | None
    quote: str
    outcome: Literal["success", "failure", "explanation", "alternative", "inconclusive"]


def _pending(turns):
    used = set()
    active = None
    for n in range(len(turns), 0, -1):
        turn = turns[n - 1]
        if report := turn.get("follow_up"):
            used.add((report["turn"], report["check"]))
        if (contrast := turn["answer"].get("contrast")) and (n, None) not in used:
            yield dict(turn=n, check=None, test=None, contrast=contrast)
        for i, check in enumerate(turn["checks"]):
            if check["request"]["operation"] != "experiment" or not check["response"]["ok"]:
                continue
            receipt = check["response"]["result"]
            spec = receipt["plan"]["manifest"]
            if not spec.get("worlds") or spec["worlds"]["basis"] != "observed":
                continue
            used.add(spec.get("parent"))
            design = spec.get("design")
            study = receipt["result"].get("design", {})
            decision = receipt["result"].get("worlds", {}).get("decision")
            if (not design or not study.get("next_test") or study.get("conflict") or not decision
                    or spec["claims"] or design["policy"] or design["preference"] or design["holdout"]
                    or receipt["run_id"] in used or (n, i) in used):
                continue
            if active is None:
                active = _history(turns)[1]
            if record_ids(check)[0] not in active:
                continue
            used.add(receipt["run_id"])
            yield dict(turn=n, check=i, test=study["next_test"], outcome=spec["worlds"]["outcome"],
                       objective=design.get("objective", "information"), best_expected=decision["best_expected"])


def pending(turns):
    """Bound the extra context. Expose the test, never a prior transcript."""
    items = []
    remaining = 16 * 1024
    for item in _pending(turns):
        remaining -= size(item) + 2
        if remaining < 0:
            return dict(open_tests=items, open_tests_omitted=True)
        items.append(item)
    return dict(open_tests=items) if items else {}


def match(previous, turn, report):
    if not report.quote.strip() or report.quote not in turn["input"]:
        raise ValueError("Quote the actual observation verbatim from the current input")
    item = next((p for p in pending(previous).get("open_tests", [])
                 if (p["turn"], p["check"], p["test"]) == (report.turn, report.check, report.test)), None)
    if item is None:
        raise ValueError("Use an open test on this branch or clarify which intervention was tried")
    if (report.check is not None) != (report.outcome in ("success", "failure")):
        raise ValueError("Use success or failure only for a measured binary test")
    if any(t.get("follow_up") and t["input"].strip().casefold() == turn["input"].strip().casefold()
           for t in previous):
        raise ValueError("Already reported. Ask what is new before updating again.")
    return item


def source(previous, report):
    return previous[report.turn - 1]["checks"][report.check]


def request(previous, turn, report, *, saved=None):
    receipt = source(previous, report)["response"]["result"]
    observation = dict(test=report.test, value=int(report.outcome == "success"))
    child = fork(receipt, observation=observation)
    child["question"] = turn["input"]
    # A release changes the engine hash even for an unchanged causal model.
    # Opening an archive must never execute a study.
    plan = receipt["plan"]
    code = saved["engine"]["code"] if saved is not None else _code_id()
    if plan["engine"]["code"] != code:
        if saved is None:
            prior = plan["manifest"]
            repeated = run_experiment(prior | dict(design=prior["design"] | dict(basis=None)))
            if canonical(repeated["result"]) != canonical(receipt["result"]):
                raise ValueError("The previous study no longer reproduces. Discuss the change before updating.")
            saved = repeated["plan"]
        child["design"]["basis"] = saved["measurement_basis"]
    return dict(version="milfoil/v1", operation="experiment", action="run", document=child)


def validate_saved(previous, turn, report):
    match(previous, turn, report)
    if report.check is None:
        if not (turn.get("no_run") and turn["answer"] and turn["answer"].get("contrast")):
            raise ValueError("A qualitative follow-up needs a revised contrast")
        return
    if not turn["checks"] or turn["checks"][0]["request"]["operation"] != "experiment":
        raise ValueError("Missing updated causal study")
    check = turn["checks"][0]
    saved = check["response"]["result"]["plan"]
    if canonical(check["request"]) != canonical(request(previous, turn, report, saved=saved)):
        raise ValueError("The study does not match the reported observation")
    if turn["answer"]:
        prior = record_ids(source(previous, report))[0]
        if not any(f["check"] == 0 and prior in f.get("premise_claim_ids", [])
                   for f in turn["answer"].get("findings", [])):
            raise ValueError("Missing premise from the previous causal study")
