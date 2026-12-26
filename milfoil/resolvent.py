"""Offline Resolvent 1.5 contributions. A calculation is never an independent observation."""

from datetime import datetime, timezone
from decimal import Decimal
from functools import cache
from importlib.resources import files
import json

from .findings import evidence_rows, excerpt
from .manifest import canonical, digest


@cache
def _validator(*, complete=False):
    from jsonschema import Draft202012Validator

    schema = files("milfoil").joinpath("data/resolvent-1.5.json")
    document = json.loads(schema.read_bytes())
    if not complete:
        items = {name: document["properties"][group]["items"]
                 for name, group in (("claim", "claims"), ("source", "sources"), ("evidence", "evidence"))}
        document = {"$defs": document["$defs"], "type": "object", "properties": items,
                    "required": list(items), "additionalProperties": False}
    return Draft202012Validator(document)


def validate(record):
    """Check the upstream schemas and the links and numeric spans produced here."""
    if error := next(_validator().iter_errors(record), None):
        raise ValueError(f"Invalid Resolvent record at {error.json_path}")
    claim, evidence, source = (record[k] for k in ("claim", "evidence", "source"))
    envelope = claim["envelope"]
    provenance = envelope["provenance"]
    if not (claim["evidence_ids"] == provenance["evidence_ids"] == [evidence["id"]]
            and evidence["source_ids"] == provenance["source_ids"] == [source["id"]]):
        raise ValueError("Unresolved claim provenance")
    if evidence["independent"] or claim["uncertainty"] == "low":
        raise ValueError("Model outputs cannot establish independent support")
    value = envelope["assertion"]["value"]
    if value["type"] == "quantitative" and "decimal" in value["number"]:
        number = value["number"]
        span = number.get("span")
        # These are generated predictions. Bind the complete result, never a
        # matching digit sequence inside the inputs, a fraction or an exponent.
        statement, decimal = claim["statement"], number["decimal"]
        suffix = (decimal + " " + envelope["outcome"].get("unit", "")).strip()
        start = len(statement) - len(suffix)
        if (not statement.endswith(" = " + suffix)
                or span != dict(start=start, end=start + len(decimal), text=decimal)):
            raise ValueError("Claim value differs from its statement")


def _stated(finding):
    statement = finding["statement"].strip()
    if not statement or len(statement) > 1024:
        raise ValueError("Give each finding a nonempty statement of at most 1024 characters")
    return statement


def _prediction(result, legacy, finding):
    plan, values = result["plan"], result["result"]
    manifest = plan["manifest"]
    model = manifest["model"]
    inputs = {k: manifest[k] for k in ("fixed", "controls", "hypotheses", "steps", "projections", "targets")
              if manifest.get(k)}
    conditions = [f"{k}={canonical(v)}" for k, v in inputs.items()] or ["Default model inputs"]
    statement = f"{model} simulation under {', '.join(conditions)}"
    outcome = dict(name=model)
    rows = values["rows"]
    if finding is not None:
        statement = _stated(finding)
        reading = finding["reading"]
        if reading is None:
            return statement, outcome, dict(type="qualitative", text=statement), conditions
        index, case, name = reading["row"], reading["case"], reading["display"]
        if (not 0 <= index < len(rows) or name not in manifest["displays"]
                or name not in rows[index]["predictions"].get(case, {})):
            raise ValueError("Choose a retained finding row, case and display from this experiment")
        prediction = rows[index]["predictions"][case][name]
        conditions.append("reading=" + canonical(reading))
    # Historical answers have no finding selection. Preserve their original spans.
    elif (plan["profile"].get("logical_points") == 1 and values["covered_points"] == 1 and plan["profile"]["coverage"] == "exact"
            and rows and len(rows[0]["predictions"]) == 1 and manifest["displays"]):
        name = manifest["displays"][0]
        prediction = next(iter(rows[0]["predictions"].values()))[name]
    else:
        prediction = None
    if prediction is not None:
        decimal = format(Decimal(str(prediction)), "f")
        if len(decimal) <= 40 or not legacy:
            # Canary claim_envelopes.number strips precision that a calculation
            # never reported. Normalize before writing the statement and span.
            if not legacy and "." in decimal and len(decimal) <= 40:
                decimal = decimal.rstrip("0").rstrip(".")
                if decimal == "-0":
                    decimal = "0"
            prefix = f"{statement} · {name} = " if finding else f"{statement} predicts {name} = "
            unit = plan["displays"][name]
            outcome = dict(name=name, **({"unit": unit} if unit else {}))
            if len(decimal) > 40:
                number = dict(state="unknown", note=f'Recorded as "{decimal}", which is not a plain decimal.')
            else:
                number = dict(decimal=decimal, span=dict(start=len(prefix), end=len(prefix) + len(decimal), text=decimal))
            value = dict(type="quantitative", number=number)
            return (prefix + decimal + " " + unit).strip(), outcome, value, conditions
    summary = f'{plan["profile"]["coverage"]} coverage of {values["covered_points"]} settings'
    if "targets" in values:
        summary += ", targets " + canonical({k: v.get("status", "unknown") for k, v in values["targets"]["cases"].items()})
    return f"{statement} reported {summary}.", outcome, dict(type="qualitative", text=summary), conditions


def record_ids(check):
    """Derive the three linked IDs without rendering the receipt."""
    suffix = check["receipt_id"].removeprefix("sha256:")[:32]
    return "c-" + suffix, "e-" + suffix, "s-" + suffix


def record_for(check, replayed, *, finding=None, legacy=False):
    """Keep the worker's interpretation separate from the recorded calculation."""
    result = check["response"]["result"]
    receipt = check["receipt_id"]
    claim_id, ev, src = record_ids(check)
    simulation = check["request"]["operation"] == "experiment"
    reported = None
    if simulation:
        statement, outcome, value, conditions = _prediction(result, legacy, finding)
        method = result["plan"]["manifest"]["model"]
        inputs = [c.replace("=", " = ", 1) if "=" in c else "inputs = defaults" for c in conditions]
    else:
        # A solver that reads a model says what it found, which a status alone would lose.
        rows = list(evidence_rows(result))
        found = [f'{e["solver"]}: {e["details"]["says"]}' for e in rows if e["details"].get("says")]
        statuses = [f'{e["claim_id"]} {e["solver"]}={e["status"]}' for e in rows if not e["details"].get("says")]
        method = "Milfoil solver evaluation"
        claims = check["request"]["claims"]
        # Milfoil words a claim that carries a model, so its statement is in the result.
        said = {row["claim"]["id"]: row["claim"]["statement"] for group in result["profiles"].values() for row in group}
        conditions = [c.get("statement") or said.get(c["id"]) or c["id"] or "Unnamed claim" for c in claims]
        inputs = [f'{claim["id"]} = {text}' for claim, text in zip(claims, conditions)]
        summary = " ".join(filter(None, [*found, ", ".join(statuses)])) or "No solver verdict"
        statement = f"{method} under {', '.join(conditions)} reported {summary.removesuffix('.')}."
        outcome, value = dict(name=method), dict(type="qualitative", text=summary)
        if finding is not None:
            # What the solvers found about the question, as the agent states it, is the claim. Their report is its
            # evidence.
            if finding["reading"] is not None:
                raise ValueError("A solver check keeps no rows to read. Set the reading of its finding to null")
            reported, statement = statement, _stated(finding)
            value = dict(type="qualitative", text=statement)
    scope = dict(asserted=dict(conditions=list(dict.fromkeys(conditions))))
    if legacy:
        inputs = conditions
    else:
        scope["observed"] = {}  # No observed population or study arms in a calculation.
    provenance = dict(evidence_ids=[ev], source_ids=[src],
                      derivation=dict(kind="calculated", method=method, inputs=list(dict.fromkeys(inputs))))
    envelope = dict(scope=scope,
                    outcome=outcome, assertion=dict(relation="predictive" if value["type"] == "quantitative"
                                                    else "descriptive", value=value), provenance=provenance)
    claim = {"id": claim_id, "class": "derived_inference", "statement": statement,
             "uncertainty": "medium" if replayed else "high", "evidence_ids": [ev], "envelope": envelope}
    limits = ["Model-dependent result. No independent observation."]
    if not replayed:
        limits.append("Complete replay not recorded.")
    summary = statement
    if finding:
        limits.append("Replay checks the calculation, not the interpretation.")
        summary = reported or f'{method} simulation of {", ".join(result["plan"]["manifest"]["displays"])}'
    evidence = dict(id=ev, kind="simulation" if simulation else "derivation", summary=summary,
                    source_ids=[src], independent=False, limitations=limits,
                    premise_claim_ids=(finding or {}).get("premise_claim_ids", []))
    source = dict(id=src, kind="simulation" if simulation else "reasoning", title=method, uri=None, date=None,
                  locator=receipt, excerpt=excerpt(check["response"]), access="inspected")
    return dict(claim=claim, evidence=evidence, source=source)


def contribution(book, state, *, run=None, parent=None):
    """Export a candidate for a frozen thread revision. No admission, review or network calls."""
    revision = state["provenance"]["revision"]
    if not revision:
        raise ValueError("Complete a turn before exporting a contribution")
    turns = [t for t in book["turns"] if t["answer"]]
    active = {s["locator"] for s in state["sources"]}
    parameters = {c["receipt_id"]: c["request"] for t in turns for c in t["checks"] if c["receipt_id"] in active}
    limits = ["Local model results only. Review the saved receipts and assumptions before reuse."]
    if state["coverage"]["omitted"]:
        limits.append("The active research state excludes records that exceeded its size limit.")
    summary = f'Milfoil thread snapshot with {len(active)} active checks.'
    payload = dict(schema_version="1.5", input_method="simulation",
                   created_at=datetime.fromtimestamp(turns[-1]["at"], timezone.utc).isoformat(),
                   researcher="Milfoil", title=book["title"], scope=book["title"],
                   origin=dict(mode="retrospective", coverage="partial", limitations=limits),
                   parent_run_id=parent, brief=None,
                   result=dict(summary=summary, acceptance_outcomes=[], limitations=limits, artifacts=[]),
                   claims=state["claims"], evidence=state["evidence"], sources=state["sources"],
                   connectors=[], questions=[dict(id="next", question=q, claim_ids=[]) for q in state["next_questions"]],
                   handoff=dict(summary=summary, no_claims_reason=None if active else "No active calculation.",
                                suggested_follow_up=state["next_questions"]),
                   method_metadata=dict(spec_id="milfoil/inquiry", spec_version="v1", run_id=revision,
                                        parameters=parameters, thread=book["id"]))
    if world := turns[-1].get("world"):
        # The revision this work built on. Its premises are claims already admitted there.
        payload["method_metadata"]["world"] = {key: world[key] for key in ("repository", "revision", "state_id")}
    payload["id"] = run or "RUN-" + digest(payload)[7:39]
    if error := next(_validator(complete=True).iter_errors(payload), None):
        raise ValueError(f"Invalid Resolvent contribution at {error.json_path}")
    return payload
