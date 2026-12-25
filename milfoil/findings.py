"""Fit complete observations into the model context. The saved receipt stays intact."""

from collections import Counter
from fractions import Fraction
from itertools import islice

from formalgen import phenomena
from formalgen.solver_evidence import STATUSES
from .manifest import canonical

LIMIT = 12_000
_SERIES = {"ranking", "history", "target_excluded_points", "regions", "boundaries", "robustness", "expected",
           "interactions", "matches", "ranges", "levels"}


def evidence_rows(result):
    if "plan" not in result and "profiles" not in result and {"prediction", "ranking", "estimates"} & result.keys():
        return
    profiles = result["result"].get("evidence", {"profiles": {}}) if "plan" in result else result
    for question, group in profiles["profiles"].items():
        for claim in group:
            for item in claim["evidence"]:
                if (item["status"] not in STATUSES or not isinstance(item["details"], dict)
                        or item["claim_id"] != claim["claim"]["id"] or question != claim["claim"]["question"]):
                    raise ValueError("Invalid recorded evidence")
                yield item


def _evidence(report):
    # The request already carries the claim statements and their assumptions.
    checks = [item for group in report["profiles"].values()
              for claim in group for item in claim["evidence"]]
    out = dict(status_counts=dict(Counter(c["status"] for c in checks)), checks=[])
    budget = 4000
    for item in sorted(checks, key=lambda c: c["status"] == "supported"):
        if budget < 64:
            break
        size = len(canonical(item)) + 1
        if size > budget:
            says = item["details"].get("says")
            item = {k: item[k] for k in ("claim_id", "solver", "status", "limitations", "counterexample")
                    if k in item} | ({"details": {"says": says}} if says else {})
            item["details_omitted"] = True
            size = len(canonical(item)) + 1
        if size <= budget:
            out["checks"].append(item)
            budget -= size
    out["omitted_checks"] = len(checks) - len(out["checks"])
    return out


def _sample(mapping, width):
    """Keep whole examples. Never slice e.g. the axes of a pairwise interaction."""
    out = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            value = _sample(value, width)
        elif key in _SERIES and isinstance(value, list) and len(value) > width:
            out[key + "_omitted"] = len(value) - width
            value = value[:width]
        out[key] = value
    return out


def give_or_take(manifest, case, controls, display, value):
    """The range around one forecast, if it has one. A linked lens also carries the error of its source, which nobody measured.
    A stated system is no forecast: its answer follows from the inputs as given."""
    if manifest.get("stated"):
        return None
    model = manifest["model"]
    inputs = phenomena.neutral(model) | manifest["fixed"] | manifest["hypotheses"].get(case, {}) | controls
    for name, line in manifest["projections"].items():
        parts = (Fraction(step) * Fraction(controls[k]) for k, step in line["terms"].items())
        inputs[name] = float(sum(parts, Fraction(line["offset"])))
    return phenomena.give_or_take(model, inputs, display, value)


def ranges(response):
    """The range around the lowest, highest and last forecast of every case, beside the excerpt."""
    result = response.get("result", {})
    if result.get("version") != "milfoil/receipt/v1":
        return {}
    manifest, values, found = result["plan"]["manifest"], result["result"], {}
    for case, surface in islice(values["surfaces"].items(), 12):
        for display, ends in surface["ranges"].items():
            told = dict(lowest=ends["min"], highest=ends["max"])
            if values["rows"]:
                told["last"] = dict(values["rows"][-1], value=values["rows"][-1]["predictions"][case][display])
            for name, point in told.items():
                if span := give_or_take(manifest, case, point["controls"], display, point["value"]):
                    found.setdefault(case, {}).setdefault(display, dict(judged_on=span["on"]))[name] = dict(
                        at=point["controls"], **{"from": float(f"{span['low']:.4g}"), "to": float(f"{span['high']:.4g}")})
    return found


def _unshown(report):
    """Evidence as the agent reads it, without what each solver returned for its form on the page (details.shows). Only
    the page draws that, and it can be far larger than all the rest."""
    def plain(item):
        return dict(item, details={key: value for key, value in item["details"].items() if key != "shows"})
    return dict(report, profiles={question: [dict(claim, evidence=[plain(item) for item in claim["evidence"]]) for claim in group]
                                  for question, group in report["profiles"].items()})


def excerpt(response) -> str:
    result = response.get("result", {})
    if result.get("version") != "milfoil/receipt/v1":
        if "profiles" in result:
            result = _unshown(result)
            response = dict(response, result=result)
        text = canonical(response)
        if len(text) <= LIMIT:
            return text
        if "profiles" in result:
            return canonical(dict(ok=response["ok"], evidence=_evidence(result), omitted=["claim details"]))
        return canonical(dict(ok=response["ok"], error=response.get("error"),
                              message=response.get("message", "")[:800], omitted=["response details"]))

    plan, values = result["plan"], result["result"]
    if "evidence" in values:
        values = dict(values, evidence=_unshown(values["evidence"]))
    rows = values["rows"]
    fields = ("covered_points", "evaluations", "model_calls", "omitted_rows", "surfaces", "targets",
              "cutoffs", "patterns", "design", "comparison", "evidence", "crossing", "worlds")
    out = dict(run_id=result["run_id"], displays=plan["displays"], coverage=plan["profile"],
               roles=plan.get("roles"), **{k: values[k] for k in fields if k in values})
    # Reserve room for row counts and a representative setting.
    budget = LIMIT - 512
    if len(canonical(out)) > budget:
        if "evidence" in out:
            out["evidence"] = _evidence(out["evidence"])
        if out.get("design"):
            study = out["design"]
            chosen, tests = study.get("next_test"), study.get("tests", {})
            out["design"] = dict(study, tests={chosen: tests[chosen]} if chosen else {}, test_count=len(tests))
        # Restrict repeated witnesses before dropping entire summaries.
        sections = ("design", "surfaces", "patterns", "cutoffs")
        for width in (3, 1):
            candidate = {k: _sample(v, width) if k in sections else v for k, v in out.items()}
            candidate["abridged"] = [k for k in (*sections, "evidence") if candidate.get(k) != values.get(k)]
            if len(canonical(candidate)) <= budget:
                break
        out = candidate
        if "worlds" in out and len(canonical(out["worlds"])) > budget:
            out["worlds"] = _sample(out["worlds"], 1)
            out["abridged"].append("worlds")
        if len(canonical(out)) > budget:
            for name in ("surfaces", "patterns", "cutoffs"):
                if len(out.get(name, {})) > 2:
                    out[name + "_omitted"] = len(out[name]) - 2
                    out[name] = dict(islice(out[name].items(), 2))
        out["omitted"] = []
        for name in ("cutoffs", "patterns", "surfaces", "targets", "roles", "displays", "comparison", "design", "coverage", "worlds"):
            if len(canonical(out)) <= budget:
                break
            if name in out:
                del out[name]
                out.pop(name + "_omitted", None)
                out["omitted"].append(name)
        out["abridged"] = [name for name in out["abridged"] if name in out]

    out.update(rows=[], remaining_rows=len(rows))
    available = LIMIT - len(canonical(out))
    for row in rows[:24]:
        available -= len(canonical(row)) + 1
        if available < 0:
            break
        out["rows"].append(row)
        out["remaining_rows"] -= 1
    return canonical(out)
