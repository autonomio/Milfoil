"""Inspect relationship study summaries or replay their descriptive comparisons."""

import argparse
import csv
from fractions import Fraction
from importlib.resources import files
import json
from pathlib import Path
from zipfile import BadZipFile

from .relationship_data import mean_plan, summarize
from .solver_bounds import _closed_interval
from .solvergen import evaluate_plan


def references():
    directory = files("formalgen").joinpath("data/relationships")
    studies = json.loads(directory.joinpath("studies.json").read_text(encoding="utf-8"))
    aggregates = json.loads(directory.joinpath("aggregates.json").read_text(encoding="utf-8"))
    aggregates["sampling"] = json.loads(directory.joinpath("sampling.json").read_text(encoding="utf-8"))
    for name, rows in aggregates.items():
        studies[name]["observations"] = rows
    return studies


def _comparison(study, identifier, statement, differences, minimum=0):
    # Every observation is a vertex of the simplex. A violation can name a single row.
    terms = {key: str(value) for key, value in differences.items()}
    assumptions = [{"coefficients": {key: 1}, "op": ">=", "rhs": 0} for key in terms]
    assumptions.append({"coefficients": dict.fromkeys(terms, 1), "op": "==", "rhs": 1})
    return {
        "id": identifier, "statement": statement, "question": "empirical_validity",
        "domain": {"source": study["source"], "data": study.get("data", study["source"]),
                   "locator": study["locator"],
                   "differences": terms, "minimum": minimum},
        "assumptions": [study["scope"], "Check reported values under every convex weighting. "
                        "This does not test statistical significance or causality."],
        "parameters": {"z3": {"variables": dict.fromkeys(terms, "real"), "assumptions": assumptions,
                              "target": {"coefficients": terms, "op": ">=", "rhs": minimum}}},
        "stages": [{"solvers": ["z3"]}],
    }


def _claims(name, study):
    rows = study["observations"]
    if name == "trust-learning":
        yield _comparison(study, name, "Initial learning rates are nondecreasing across age groups.",
                          {f"step_{i}": Fraction(b["rate"]) - Fraction(a["rate"])
                           for i, (a, b) in enumerate(zip(rows, rows[1:]), 1)})
    elif name == "trust-meta":
        yield _comparison(study, name, "The reported reciprocation slope interval is nonnegative.",
                          dict(zip(("lower", "upper"), rows["ci95"], strict=True)))
    elif name == "reciprocity":
        fixed, shuffled = rows["fixed"], rows["shuffled"]
        for context, rate in fixed["rates"].items():
            condition = "over all rounds" if context == "all" else f"after {context}"
            yield _comparison(study, f"cooperation-{context}",
                              f"Fixed-partner cooperation is at least as frequent as shuffled {condition}.",
                              {"fixed_minus_shuffled": Fraction(rate) - Fraction(shuffled["rates"][context])})
        # The smallest gap over independent session mixtures occurs at a session pair.
        gaps = {f"{a}_{b}": Fraction(x) - Fraction(y) for a, x in fixed["sessions"].items()
                for b, y in shuffled["sessions"].items()}
        yield _comparison(study, "session-weighting",
                          "Fixed exceeds shuffled cooperation by at least seven percentage points "
                          "under any session weighting (threshold chosen after inspection).", gaps, "0.07")
    elif name == "conversation":
        yield _comparison(study, name, "Partner response-time slopes are no greater than self slopes.",
                          {key: Fraction(r["actor"]) - Fraction(r["partner"]) for key, r in rows.items()})
    elif name == "couples":
        for scoring, estimates in rows.items():
            yield _comparison(study, f"couples-{scoring}",
                              f"Both within-couple slopes are nonnegative with {scoring} scoring.",
                              estimates["within"])
    elif name == "recall":
        for outcome in ("retrospective", "csi"):
            slopes = rows[outcome]
            yield _comparison(study, f"recall-{outcome}",
                              f"The full-period mean slope is at least as high as other {outcome} slopes.",
                              {key: Fraction(slopes["mean"]) - Fraction(value)
                               for key, value in slopes.items() if key != "mean"})
    elif name == "sampling":
        methods = ("pooled", "within_person")
        yield _comparison(study, "paired-satisfaction",
                          "Partners' same-prompt satisfaction correlations are nonnegative before and after centering.",
                          {key: rows["matched"][key]["other"] for key in methods})
        ratings = rows["behavior_ratings"]
        yield _comparison(study, "behavior-ratings",
                          "Satisfaction correlates at least as strongly with ratings of partner behavior as own behavior.",
                          {key: Fraction(ratings[key]["partner"]) - Fraction(ratings[key]["own"]) for key in methods})
        recall = rows["retrospective"]
        yield _comparison(study, "recall-correlation",
                          "The retrospective correlation is at least as high for the person mean as the median.",
                          {"mean_minus_median": Fraction(recall["mean"]) - Fraction(recall["median"])})
        weeks = rows["weeks"]
        yield _comparison(study, "weekly-satisfaction",
                          "The mean across completed prompts never decreases from one study week to the next.",
                          {f"step_{i}": Fraction(b["mean"]) - Fraction(a["mean"])
                           for i, (a, b) in enumerate(zip(weeks, weeks[1:]), 1)})
    elif name == "communal-behavior":
        yield _comparison(study, "incongruence-curvature",
                          "Curvature b3 - b4 + b5 along opposite deviations is nonpositive in every fit.",
                          {key: Fraction(r["b4"]) - Fraction(r["b3"]) - Fraction(r["b5"])
                           for key, r in rows.items()})
    elif name == "friendship":
        closer = rows["closer"]
        for group in ("apart", "stable"):
            other = rows[group]
            gaps = {}
            for key, total in closer.items():
                if key != "pairs":
                    difference = Fraction(total) / closer["pairs"] - Fraction(other[key]) / other["pairs"]
                    gaps[key.removeprefix("7Networks_")] = difference
            yield _comparison(study, f"closer-vs-{group}",
                              f"Mean similarity is at least as high for closer pairs as for {group} pairs "
                              "in every included region.", gaps)


def main(argv=None):
    studies = references()
    parser = argparse.ArgumentParser(prog="solvergen relationships", description=__doc__)
    parser.add_argument("topic", nargs="?", choices=sorted({s["topic"] for s in studies.values()}))
    parser.add_argument("--local", type=Path, help="Local CSV, TSV or study ZIP, scored on this machine")
    parser.add_argument("--member", help="Table basename inside a ZIP (default zrce18mo99_fd4.tsv)")
    parser.add_argument("--column", help="Single numeric field instead of the study's RS1, RS3 and RS4 scale")
    parser.add_argument("--target", nargs=2, metavar=("LOW", "HIGH"), help="Bounds for the local mean")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check packaged comparisons or a local mean")
    mode.add_argument("--plan", action="store_true", help="Print a reusable SolverGen plan")
    args = parser.parse_args(argv)
    if args.local:
        if args.topic or bool(args.target) != (args.check or args.plan):
            parser.error("Use --local without a topic, with --target LOW HIGH only for --check or --plan")
        try:
            if args.target:
                _closed_interval(args.target)
            result = summarize(args.local, args.column, args.member)
            if args.target:
                plan = mean_plan(result, args.target)
                result = evaluate_plan(plan) if args.check else plan
        except (OSError, ValueError, BadZipFile, csv.Error, RuntimeError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return
    if args.member or args.column or args.target:
        parser.error("--member, --column and --target require --local")
    selected = {k: s for k, s in studies.items() if not args.topic or s["topic"] == args.topic}
    if args.check or args.plan:
        plan = {"claims": [claim for name, study in selected.items() for claim in _claims(name, study)]}
        result = evaluate_plan(plan) if args.check else plan
    else:
        result = selected
    print(json.dumps(result, indent=2))
