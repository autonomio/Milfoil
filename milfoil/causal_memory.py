"""Private Resolvent records derived from completed qualitative tests on one branch."""

from collections import defaultdict

from ._answers import admitted_set, validate_answers
from .manifest import digest


SIDES = ("explanation", "alternative")


def _id(turn, role):
    return digest([turn["id"], role])[7:39]


def _record(turn, role, kind, statement, premises=(), *, question=None, value=None, quote=None):
    """Keep testimony, proposed mechanisms and interpretation separately inspectable."""
    suffix = _id(turn, role)
    key, ev, src = "C-" + suffix, "E-" + suffix, "S-" + suffix
    claim = {"id": key, "class": kind, "statement": statement, "state": "active",
             "uncertainty": "high", "evidence_ids": [ev]}
    source = dict(id=src, kind="conversation" if quote else "model", title="Milfoil inquiry",
                  locator=turn["id"] + "#" + role, excerpt=quote or statement,
                  uri=None, date=None, access="inspected")
    evidence = dict(id=ev, kind="statement" if quote else "derivation" if premises else "assumption",
                    summary=statement, independent=False, source_ids=[src], claim_ids=[key],
                    premise_claim_ids=list(premises),
                    limitations=["Self-report only." if quote else "Provisional model interpretation."])
    record = dict(claim=claim, source=source, evidence=evidence)
    if question:
        record["question"] = question
        if value is not None:
            claim["answers"] = [dict(question_id=question["id"], evidence_ids=[ev], values=[value])]
            validate_answers(claim, {question["id"]: question})
    return record


class CausalHistory:
    """Replay the branch in order. A correction invalidates only the dependent path."""

    def __init__(self, turns, *, remove=()):
        self.records = {}
        self.models = {}
        self.reports = set()
        self._assessments = {}
        self._removed = set(remove)
        for turn in turns:
            self._removed.update(turn["answer"].get("supersedes", ()))
        comparisons = defaultdict(set)
        for n, turn in enumerate(turns, 1):
            contrast = turn["answer"].get("contrast")
            if not contrast:
                continue
            report = turn.get("follow_up")
            premises = [self._assessments[key] for key in contrast.get("based_on_reports", [])]
            root = n
            if report and report["check"] is None:
                parent = self.models[report["turn"]]
                root = parent["root"]
                premises.append(self._observe(turn, n, parent, report, comparisons))
            self.models[n] = self._propose(turn, n, root, contrast, premises)

        # A reversal is evidence of tension, never a majority vote. Only the same
        # scoped proposition in the same chain inherits earlier comparisons.
        for model in self.models.values():
            for side in SIDES:
                item = model[side]
                signals = comparisons[model["root"], item["statement"]]
                item["standing"] = ("mixed" if len(signals) > 1 else next(iter(signals), "unresolved"))

    def _add(self, record):
        claim = record["claim"]
        key = claim["id"]
        if key in self._removed or any(p in self._removed for p in record["evidence"]["premise_claim_ids"]):
            claim["state"] = "retired"
            self._removed.add(key)
        self.records[key] = record
        return key

    def _propose(self, turn, n, root, contrast, premises):
        predictions = contrast.get("predictions")
        question = dict(id="Q-" + _id(turn, "test"), state="open", question=contrast["test"], claim_ids=[])
        if predictions:
            question["space"] = dict(kind="categorical", values=[predictions[k] for k in SIDES])
        model = dict(turn=n, root=root, question=question)
        if contrast.get("based_on_reports"):
            model["based_on_reports"] = contrast["based_on_reports"]
        for side in SIDES:
            key = self._add(_record(turn, side, "hypothesis", contrast[side], premises, question=question))
            question["claim_ids"].append(key)
            model[side] = dict(id=key, statement=contrast[side])
            if predictions:
                result = predictions[side]
                forecast = self._add(_record(turn, side + ".prediction", "forecast", result, [key],
                                             question=question, value=result))
                question["claim_ids"].append(forecast)
                model[side].update(prediction=result, forecast_id=forecast)
        return model

    def _observe(self, turn, n, parent, report, comparisons):
        quote, outcome = report["quote"], report["outcome"]
        if parent["explanation"]["id"] in self._removed:
            # A report tied to a withdrawn test stays inspectable in history.
            self._removed.add("C-" + _id(turn, "report"))
        observed = self._add(_record(turn, "report", "observed_fact", f"User reported “{quote}”", quote=quote))
        question = parent["question"]
        predictions = [parent[k].get("forecast_id", parent[k]["id"]) for k in SIDES]
        # The user's words are testimony. Assigning them to an expected outcome
        # is a separate, fallible inference made against the frozen question.
        value = parent[outcome].get("prediction") if outcome in SIDES else None
        reading = ("Inconclusive for both hypotheses." if outcome == "inconclusive" else
                   "Report favors " + parent[outcome]["statement"])
        assessment = self._add(_record(turn, "assessment", "derived_inference", reading,
                                       [observed, *predictions], question=question, value=value))
        self._assessments[observed] = assessment
        if assessment in self._removed:
            return assessment
        self.reports.add(observed)
        parent["report"] = dict(id=observed, turn=n, quote=quote, outcome=outcome, assessment=assessment)
        if outcome != "inconclusive":
            def admitted(key):
                return admitted_set(question["space"], self.records[key]["claim"]["answers"][0])

            for side, prediction in zip(SIDES, predictions):
                # Legacy turns have a contrast but no forecasts. Preserve the
                # recorded interpretation without inventing a prediction.
                fits = bool(admitted(assessment) & admitted(prediction)) if value else side == outcome
                comparisons[parent["root"], parent[side]["statement"]].add("favored" if fits else "challenged")
        return assessment

    def active(self):
        return {n: model for n, model in self.models.items() if model["explanation"]["id"] not in self._removed}

    def rows(self):
        for key, record in self.records.items():
            claim, evidence = record["claim"], record["evidence"]
            links = [("premise", prior, evidence["id"]) for prior in evidence["premise_claim_ids"]]
            yield key, claim["state"] == "active", claim["statement"], links, record
