"""Connect reported outcomes to open causal tests on this branch."""

from copy import deepcopy
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from .causal_memory import CausalHistory
from .experiments import fork, open_tests, run_experiment, _code_id
from .manifest import MAX_COUNT, Record, canonical
from .resolvent import record_ids
from .world import _history, size


class Trials(Record):
    """Only the new, independent trials in this report. The study already holds the earlier ones."""
    successes: int = Field(ge=0)
    total: int = Field(ge=1, le=MAX_COUNT)

    @model_validator(mode="after")
    def _check(self):
        if self.successes > self.total:
            raise ValueError("Successes cannot exceed the total number of trials")
        return self


Outcome = Literal["success", "failure", "explanation", "alternative", "inconclusive"]


class FollowUp(Record):
    """Give the outcome of a single report, or the counts of several trials of a measured test."""
    turn: int
    check: int | None
    test: str | None
    quote: str
    outcome: Outcome | None = None
    trials: Trials | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Retain the bytes of single reports.
        data = handler(self)
        if self.trials is None:
            data.pop("trials", None)
        return data

    def observations(self):
        """Group identical results. The order of independent results does not change the update."""
        trials = self.trials or Trials(successes=int(self.outcome == "success"), total=1)
        return [dict(test=self.test, value=value, count=count)
                for value, count in ((1, trials.successes), (0, trials.total - trials.successes)) if count]

    def summary(self):
        return f"{self.trials.successes} of {self.trials.total} succeeded" if self.trials else self.outcome


def _reports(turns, n, check):
    """Reports already counted in a study, newest first. An update is always the first check of its turn."""
    while check == 0 and (report := turns[n - 1].get("follow_up")) and report["check"] is not None:
        yield report
        n, check = report["turn"], report["check"]


def _tried(design, reports):
    """Tally each observed test beside the words that reported it, so a retelling is not a new trial."""
    tally = {row["test"]: dict(successes=0, total=0) for row in design["observations"]}
    for row in design["observations"]:
        if row["value"] is not None:
            tally[row["test"]]["successes"] += int(row["value"]) * row.get("count", 1)
            tally[row["test"]]["total"] += row.get("count", 1)
    for report in reports:
        quotes = tally[report["test"]].setdefault("reported", [])
        if len(quotes) < 3:
            quotes.append(report["quote"][:240])
    return tally


def _pending(turns, models, withdrawn):
    used = set()
    active = None
    for n in range(len(turns), 0, -1):
        turn = turns[n - 1]
        if n in models and "report" not in models[n]:
            contrast = turn["answer"]["contrast"]
            # Explicit null means no feasible test. Earlier answers omit the field.
            if "predictions" not in contrast or contrast["predictions"] is not None:
                yield dict(turn=n, check=None, test=None, contrast=contrast)
        for i, check in enumerate(turn["checks"]):
            if check["request"]["operation"] != "experiment" or not check["response"]["ok"]:
                continue
            receipt = check["response"]["result"]
            spec = receipt["plan"]["manifest"]
            if not spec.get("worlds") or spec["worlds"]["basis"] != "observed":
                continue
            if active is None:
                active = _history(turns, withdrawn=withdrawn)[1]
            # The newest study takes further results. Withdrawing it reopens the one it came from.
            if record_ids(check)[0] not in active:
                continue
            used.add(spec.get("parent"))
            design = spec.get("design")
            study = receipt["result"].get("design", {})
            decision = receipt["result"].get("worlds", {}).get("decision")
            if (not design or study.get("conflict") or not decision
                    or spec["claims"] or design["policy"] or design["preference"] or design["holdout"]
                    or receipt["run_id"] in used):
                continue
            used.add(receipt["run_id"])
            tried = _tried(design, _reports(turns, n, i))
            for test in open_tests(design, study):
                item = dict(turn=n, check=i, test=test,
                            recommended=test == (study["next_test"] or study.get("batch_test")),
                            outcome=spec["worlds"]["outcome"], objective=design.get("objective", "information"),
                            best_expected=decision["best_expected"])
                yield item | dict(tried=tried[test]) if test in tried else item


def pending(turns, *, remove=(), withdrawn=()):
    """Keep proposals and observations together without sending the transcript."""
    models = CausalHistory(turns, remove=remove).active()
    view = {}
    remaining = 24 * 1024
    for model in reversed(models.values()):
        remaining -= size(model) + 2
        if remaining < 0:
            view["causal_models_omitted"] = True
            break
        view.setdefault("causal_models", []).append(model)
    items = []
    remaining = 16 * 1024
    for item in _pending(turns, models, withdrawn):
        remaining -= size(item) + 2
        if remaining < 0:
            return dict(view, open_tests=items, open_tests_omitted=True)
        items.append(item)
    return dict(view, open_tests=items) if items else view


def _same(left, right):
    return left.strip().casefold() == right.strip().casefold()


def match(previous, turn, report, *, remove=()):
    if not report.quote.strip() or report.quote not in turn["input"]:
        raise ValueError("Quote the actual observation verbatim from the current input")
    withdrawn = turn.get("world", {}).get("withdrawn", ())
    item = next((p for p in pending(previous, remove=remove, withdrawn=withdrawn).get("open_tests", [])
                 if (p["turn"], p["check"], p["test"]) == (report.turn, report.check, report.test)), None)
    if item is None:
        raise ValueError("Use an open test on this branch or clarify which intervention was tried")
    if (report.outcome is None) != (report.trials is not None):
        raise ValueError("Give either the outcome of one report or the counts of several trials")
    if (report.check is not None) != (report.trials is not None or report.outcome in ("success", "failure")):
        raise ValueError("Use success, failure or trials only for a measured binary test")
    if (any(t.get("follow_up") and _same(t["input"], turn["input"]) for t in previous)
            or any(r["test"] == report.test and _same(r["quote"], report.quote)
                   for r in _reports(previous, report.turn, report.check))):
        raise ValueError("Already reported. Ask what is new before updating again.")
    return item


def source(previous, report):
    return previous[report.turn - 1]["checks"][report.check]


def _findings(result):
    """What a study established. A release may improve its advice on the next test without changing the model."""
    result = deepcopy(result)
    design, worlds = result.get("design", {}), result.get("worlds", {})
    for part in (design, worlds, worlds.get("decision") or {}):
        for advice in ("ranking", "next_test", "batch_test", "untried_test", "information_next_test",
                       "next_intervention"):
            part.pop(advice, None)
    return canonical(result)


def request(previous, turn, report, *, saved=None):
    receipt = source(previous, report)["response"]["result"]
    child = fork(receipt, observation=report.observations())
    child["question"] = turn["input"]
    # A release changes the engine hash even for an unchanged causal model.
    # Opening an archive must never execute a study.
    plan = receipt["plan"]
    code = saved["engine"]["code"] if saved is not None else _code_id()
    if plan["engine"]["code"] != code:
        if saved is None:
            prior = plan["manifest"]
            repeated = run_experiment(prior | dict(design=prior["design"] | dict(basis=None)))
            if _findings(repeated["result"]) != _findings(receipt["result"]):
                raise ValueError("The previous study no longer reproduces. Discuss the change before updating.")
            saved = repeated["plan"]
        child["design"]["basis"] = saved["measurement_basis"]
    return dict(version="milfoil/v1", operation="experiment", action="run", document=child)


def study(turn):
    """The updated study a measured follow-up stands on. A failed one is an incomplete update."""
    if not turn["checks"] or turn["checks"][0]["request"]["operation"] != "experiment":
        raise ValueError("Missing updated causal study")
    if not turn["checks"][0]["response"]["ok"]:
        raise ValueError("The updated causal study did not complete")
    return turn["checks"][0]


def validate_saved(previous, turn, report):
    match(previous, turn, report, remove=(turn["answer"] or {}).get("supersedes", []))
    if report.check is None:
        if not (turn.get("no_run") and turn["answer"] and turn["answer"].get("contrast")):
            raise ValueError("A qualitative follow-up needs a revised contrast")
        return
    check = study(turn)
    saved = check["response"]["result"]["plan"]
    if canonical(check["request"]) != canonical(request(previous, turn, report, saved=saved)):
        raise ValueError("The study does not match the reported observation")
    if turn["answer"]:
        prior = record_ids(source(previous, report))[0]
        if not any(f["check"] == 0 and prior in f.get("premise_claim_ids", [])
                   for f in turn["answer"].get("findings", [])):
            raise ValueError("Missing premise from the previous causal study")
