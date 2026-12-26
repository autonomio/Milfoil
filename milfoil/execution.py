"""Reconstruct execution from saved receipts. Never dispatch a check or trust an agent's counts."""

from collections import Counter
from fractions import Fraction
import json
from math import isfinite
import re
from typing import Literal

from .findings import evidence_rows
from .manifest import Record, digest


class Operation(Record):
    """Agent-reported work outside the engine. Check references are local to the turn."""

    kind: Literal["comparison", "external"]
    checks: list[int]
    method: str

    def validate_sources(self, checks):
        if not self.method.strip():
            raise ValueError("Specify the method for outside work")
        if self.kind == "comparison" and not self.checks:
            raise ValueError("A comparison needs at least one source check")
        if len(set(self.checks)) != len(self.checks) or any(
            i < 0 or i >= len(checks) or not checks[i]["response"]["ok"] for i in self.checks
        ):
            raise ValueError("Use distinct successful check indices for each derivation")


class Justification(Operation):
    alternative: str
    evidence: str
    reason: str

    def validate_sources(self, checks):
        super().validate_sources(checks)
        if not all(s.strip() for s in (self.alternative, self.evidence, self.reason)):
            raise ValueError("Give a Milfoil alternative, evidence of its limitation and a reason")


class Derivation(Operation):
    result: str

    def validate_sources(self, checks):
        if not checks or not self.result.strip():
            raise ValueError("Report a method and result only on a computational turn")
        super().validate_sources(checks)


def match_work(derivations, justifications):
    if derivations is None:
        raise ValueError("Disclose outside calculations in derivations. Use [] if there were none.")
    fields = set(Operation.model_fields)
    if [d.model_dump(include=fields) for d in derivations] != [
            {k: j[k] for k in fields} for j in justifications]:
        raise ValueError("Justify each calculation before doing it. Match kind, checks and method in order.")


def _number(value, node):
    """Keep interval endpoints exact until the receiving field needs a JSON number."""
    places = node.get("places", 0)
    if type(places) is not int or not 0 <= places <= 64:
        raise ValueError("Use 0 to 64 fixed-point places")
    if isinstance(value, str) and re.fullmatch(r"-?(?:0|[1-9][0-9]*)", value):
        value = int(value)
    elif (isinstance(value, str) and node["path"][-3:-1] == ["details", "enclosure"]
          and re.fullmatch(r"-?[0-9]+/[1-9][0-9]*", value)):
        value = Fraction(value)
    if "places" in node:
        if type(value) is not int:
            raise ValueError("Fixed-point places require an integer receipt value")
        value = Fraction(value, 10**places)
    if type(value) not in (int, float, Fraction):
        raise ValueError("Select a numeric receipt value")
    if node.get("decimal"):
        return str(value)
    if isinstance(value, Fraction):
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError("Receipt value exceeds the numeric range") from error
        if not isfinite(number) or (value and not number):
            raise ValueError("Receipt value exceeds the numeric range")
        return number
    return value


_KEYS = 24


def _unknown(index, before, key, value):
    """Why a path stops in a saved result: the step that is not there, and what is there instead."""
    where = f"the result of check {index}" + (f" at {json.dumps(before)}" if before else "")
    step = json.dumps(key)
    if isinstance(value, dict):
        keys = [json.dumps(name) for name in value]
        if not keys:
            return f"Unknown result path in check {index}: {where} is empty, so it has no key {step}"
        shown = keys[:_KEYS] + ([f"{len(keys) - _KEYS} more"] if len(keys) > _KEYS else [])
        return (f"Unknown result path in check {index}: {where} has no key {step}. Its keys are "
                f"{', '.join(shown[:-1])} and {shown[-1]}" if len(shown) > 1 else
                f"Unknown result path in check {index}: {where} has no key {step}. Its one key is {shown[0]}")
    if isinstance(value, list):
        if not value:
            return f"Unknown result path in check {index}: {where} is an empty list, so it has no item {step}"
        return (f"Unknown result path in check {index}: {where} is a list of {len(value)}, so the next step is an "
                f"index from 0 to {len(value) - 1}, not {step}")
    kind = ("null" if value is None else "true or false" if isinstance(value, bool) else
            "a number" if isinstance(value, (int, float)) else "a text")
    return f"Unknown result path in check {index}: {where} is {kind}, so the path ends there and has no step {step}"


def resolve(template, checks):
    """Bind only numbers from successful earlier checks. No expressions or dispatch."""
    sources = {}

    def visit(node):
        if isinstance(node, list):
            return [visit(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$check" not in node:
            return {key: visit(value) for key, value in node.items()}
        index, path = node["$check"], node.get("path")
        if (node.keys() - {"$check", "path", "decimal", "places"} or type(node.get("decimal", False)) is not bool
                or type(index) is not int or not 0 <= index < len(checks)
                or not checks[index]["response"]["ok"] or not isinstance(path, list)):
            raise ValueError("Reference a successful earlier check by zero-based index and path")
        source = checks[index]
        value = source["response"]["result"]
        for depth, key in enumerate(path):
            if isinstance(value, dict) and isinstance(key, str) and key in value:
                value = value[key]
            elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
                value = value[key]
            else:
                raise ValueError(_unknown(index, path[:depth], key, value))
        sources[index] = source["receipt_id"]
        return _number(value, node)

    request = visit(template)
    links = dict(template=template, source_receipt_ids=[sources[i] for i in sorted(sources)]) if sources else {}
    return request, links


def setup(turn):
    """Only catalog identifiers and digests enter the operational log."""
    design = turn.get("formulation") or turn["design"]
    origins = {k: "researcher" if turn["design"][k] else "agent" if turn.get("formulation") else "unset"
               for k in ("lenses", "solvers", "rubric")}
    # A solver the researcher took in place of a paused one runs on the turn too.
    taken = [p["alternative"] for p in turn.get("pauses", ())
             if p.get("accepted") and p["alternative"] and p["alternative"] not in design["solvers"]]
    return dict(setup_id=digest(design), origins=origins, lenses=design["lenses"], solvers=[*design["solvers"], *taken],
                conditions_id=digest(design["rubric"]) if design["rubric"] else None)


def _analyses(plan, values, outcomes):
    """Use recorded outputs, including empty search results. Never infer a run from a request."""
    surfaces = list(values["surfaces"].values())
    sampled = plan["profile"]["coverage"] == "sampled"
    compressed = values["evaluations"] != values["covered_points"]
    unavailable = "sampled_grid" if sampled else "compressed_grid" if compressed else "no_varying_axis"
    levels = [v for s in surfaces for v in s.get("observed_cutoffs", {}).values()]
    incomplete = any(status in ("unavailable", "skipped", "error") for _, status in outcomes)
    scans = dict(
        extrema="ran" if all(s.get("ranges") for s in surfaces) else "unrecorded",
        hypothesis_comparison="ran" if "comparison" in values else
            ("single_case" if len(surfaces) < 2 else "unrecorded"),
        observed_cutoffs=("unrecorded" if not levels else
                          "limit_reached" if any("reason" in v for v in levels) else "ran"),
        cutoff_grid="ran" if "cutoffs" in values else "not_requested",
        targets="ran" if "targets" in values else "no_targets",
        regions=("no_targets" if "targets" not in values else
                 "ran" if any(s.get("region_count") is not None for s in surfaces) else unavailable),
        sensitivity="ran" if any(s.get("sensitivity") for s in surfaces) else unavailable,
        interactions=("partial" if any(s.get("omitted_pairs") for s in surfaces) else
                      "ran" if any(s.get("interactions") for s in surfaces) else
                      unavailable if sampled or compressed else "fewer_than_two_axes"),
        trends=("unrecorded" if any("trends" not in s for s in surfaces) else
                "ran" if any(s.get("trends") for s in surfaces) else unavailable),
        patterns="ran" if "patterns" in values else "not_requested",
        measurement_ranking="ran" if "design" in values else "no_measurement_design",
        solver_checks="incomplete" if incomplete else "ran" if outcomes else "no_claims",
    )
    if "worlds" in values:
        scans["causal_worlds"] = "ran"
        if choice := values["worlds"].get("decision"):
            scans["causal_decision"] = "ran"
            if choice.get("sensitivity"):
                scans["assumption_sensitivity"] = "ran"
    if "design" in values:
        study = values["design"]
        if study.get("conflict"):
            scans["measurement_ranking"] = "conflicting_observations"
        scans.update(observations="ran" if study.get("history") else "none_recorded",
                     holdout=("not_requested" if "holdout" not in study else
                              "conflicting_observations" if study["holdout"] is None else "ran"),
                     policy="ran" if "policy" in study else "no_policy_replay",
                     preference="ran" if "preference" in study else "not_requested")
    return scans


def check_record(check):
    """A bounded summary suitable for logging, without claims, input values or model prose."""
    request, response = check["request"], check["response"]
    record = dict(operation=request["operation"], request_id=digest(request),
                  receipt_id=check["receipt_id"], ok=response["ok"])
    if "source_receipt_ids" in check:
        record["source_receipt_ids"] = check["source_receipt_ids"]
    if not response["ok"]:
        return record
    result = response["result"]
    outcomes = Counter((row["solver"], row["status"]) for row in evidence_rows(result))
    record["solvers"] = [dict(solver=k, status=s, count=n) for (k, s), n in sorted(outcomes.items())]
    if request["operation"] == "investigate":
        record["analyses"] = dict(measurement_ranking="conflicting_observations" if result["conflict"] else "ran")
    elif request["operation"] == "phenomenon":
        record.update(models=[request["name"]], model_calls=1)
    elif request["operation"] == "behavior":
        record["analyses"] = {request["study"]: "ran"}
    elif request["operation"] == "experiment":
        plan, values = result["plan"], result["result"]
        manifest = plan["manifest"]
        cutoffs = [row for group in values.get("cutoffs", {}).values() for row in group.values()]
        record.update(manifest_id=plan["manifest_id"], plan_id=plan["plan_id"], run_id=result["run_id"],
                      models=[manifest["model"], *(s["model"] for s in manifest.get("steps", []))],
                      coverage=plan["profile"]["coverage"], logical_points=plan["profile"].get("logical_points"),
                      settings=values["covered_points"], retained_rows=len(values["rows"]),
                      evaluations=values["evaluations"], model_calls=values.get("model_calls"),
                      cases=len(values["surfaces"]), analyses=_analyses(plan, values, outcomes),
                      near_targets=sum(len(s.get("near_target", {})) for s in values["surfaces"].values()),
                      near_cutoffs=sum(len(row.get("near_cutoffs", [])) for row in cutoffs),
                      more_near_cutoffs=any(row.get("more_near_cutoffs") for row in cutoffs))
        if "kernels" in plan["engine"]:
            kernel = plan["engine"]["kernels"]
            record["kernel_backend"] = kernel["backend"]
            if "batches" in kernel:
                record["kernel_batches"] = kernel["batches"]
            if "batch_points" in kernel:
                record["batch_points"] = kernel["batch_points"]
        if "crossing" in values:
            record["analyses"]["crossing"] = values["crossing"]["status"]
            record["crossing_probes"] = values["crossing"]["probes"]
        if "targets" in values:
            record["target_outcomes"] = dict(Counter(
                case["status"] for case in values["targets"]["cases"].values()))
        if study := values.get("design"):
            # Test names can contain user-defined step names. Link the selected
            # test without copying its label into operational events.
            test = study.get("next_test")
            record["measurement"] = dict(next_test_id=digest(test) if test else None,
                                         basis=study.get("decision_basis"))
    return record


def conclusion(turn):
    """Resolve indices against actual receipts. An omitted declaration is different from an empty one."""
    work = (turn.get("answer") or {}).get("derivations")
    checks = turn["checks"]
    justifications = turn.get("justifications", [])
    return dict(turn_id=turn.get("id"), no_run=(turn.get("no_run") or {}).get("kind"),
                recorded_replay=turn.get("replayed"), replay_scope="checks_only",
                receipt_ids=[c["receipt_id"] for c in checks],
                derivations=None if work is None else [
                    dict(kind=d["kind"], declaration_id=digest(d),
                         **(dict(justification_id=digest(justifications[n])) if justifications else {}),
                         receipt_ids=[checks[i]["receipt_id"] for i in d["checks"]])
                    for n, d in enumerate(work)])


def turn_record(turn):
    design = turn.get("formulation") or turn["design"]
    record = dict(**setup(turn), **conclusion(turn), checks=[check_record(c) for c in turn["checks"]],
                  conditions=design["rubric"], basis=design.get("basis"), limits=turn.get("limits", []),
                  no_run_reason=(turn.get("no_run") or {}).get("reason"))
    for link, work in zip(record["derivations"] or [], (turn.get("answer") or {}).get("derivations") or []):
        link.update(method=work["method"], result=work["result"], source="agent_reported")
    for link, plan in zip(record["derivations"] or [], turn.get("justifications", [])):
        link.update(alternative=plan["alternative"], evidence=plan["evidence"], reason=plan["reason"])
    return record
