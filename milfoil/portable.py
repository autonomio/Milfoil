"""Portable Milfoil inquiries. Opening validates recorded data without executing it."""

from typing import Literal

from pydantic import Field, ValidationError

from formalgen.inference import distribution

from . import __version__, agent, follow_up
from .follow_up import FollowUp
from .execution import Justification, match_work, resolve, turn_record
from .experiments import _checked
from .findings import evidence_rows
from .inquiry import (Answer, Design, Formulation, KeptPull, KeptRerun, Layout, Limit, NoRun, Paused,
                      _coverage, _design, _excused, _played, _reference, _request, check_kept, validate_answer)
from .manifest import Manifest, Record, canonical, digest, require_json
from .project_world import Pin
from . import library
from .public_data import MAX_SOURCES, Source
from .ticket import Ticket
from .tracing import destination
from .world import check_update

VERSION = "milfoil/inquiry-file/v1"


class _Origin(Record):
    kind: Literal["import", "fork"]
    thread: str = Field(pattern=r"^[a-f0-9]{24}$")
    turn: int = Field(ge=1)
    shared_by: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9-]{0,38}$")
    file_id: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")


class _Check(Record):
    purpose: str
    request: dict
    response: agent.Success | agent.Failure
    receipt_id: str
    template: dict | None = None
    source_receipt_ids: list[str] = []


class _Turn(Record):
    world: Pin | None = None
    follow_up: FollowUp | None = None
    input: str = Field(max_length=16000)
    selected: str
    design: Design
    formulation: Formulation | None = None
    limits: list[Limit] = []
    broken: list[Ticket] = []
    partial: bool = False
    replayed: bool | None = None
    no_run: NoRun | None = None
    # Omitted until a chosen solver is paused, so turns from before keep their bytes.
    pauses: list[Paused] = Field(default_factory=list, min_length=1)
    at: float
    previous: str | None
    checks: list[_Check] = Field(max_length=12)
    justifications: list[Justification] = []
    sources: list[Source] = Field(default_factory=list, max_length=MAX_SOURCES + library.MAX_READS)
    inspected: dict | None = None
    answer: Answer | None
    id: str | None = None


class _Thread(Record):
    id: str = Field(pattern=r"^[a-f0-9]{24}$")
    title: str = Field(min_length=1)
    phase: Literal["ready", "finished", "thinking", "checking", "waiting", "interrupted"]
    design: Design
    error: str
    turns: list[_Turn] = Field(min_length=1)
    origin: _Origin | None = None
    # Omitted when nothing is kept, so a thread without kept reruns keeps its earlier bytes.
    kept: list[KeptRerun | KeptPull] = Field(default_factory=list, min_length=1)


def pack(thread, layout):
    """Snapshot the shared canvas at its current position, without local UI preferences."""
    if not thread["turns"]:
        raise ValueError("Ask a question before downloading an inquiry")
    view = {key: layout[key] for key in ("page", "focus", "inspect")}
    # The board shows the whole library, not this inquiry, so a file opens on the canvas instead.
    if view["page"] == "board":
        view["page"] = "current"
    inspected = view["inspect"]
    if "started" in inspected:
        # A file opens paused where the timeline stood, on the same item and settings.
        view["inspect"] = {k: v for k, v in inspected.items() if k != "started"} | dict(progress=_played(inspected))
    body = dict(version=VERSION, milfoil_version=__version__, thread=thread, view=view)
    return body | dict(file_id=digest(body))


def _check_rows(plan, data):
    """Validate all selectable surfaces before saving, even if a different turn is open."""
    manifest = plan["manifest"]
    hypotheses = manifest["hypotheses"] or {"baseline": {}}
    varying = next(iter(hypotheses.values())).keys()
    displays = set(manifest["displays"])
    rows = data["rows"]
    if (any(h.keys() != varying for h in hypotheses.values()) or not varying <= plan["inputs"].keys()
            or data["surfaces"].keys() != hypotheses.keys() or plan["displays"].keys() != displays
            or not all(isinstance(unit, str) for unit in plan["displays"].values())
            or plan["profile"]["coverage"] not in ("exact", "sampled")
            or data["evaluations"] != plan["profile"]["evaluations"]
            or data["covered_points"] != plan["profile"]["covered_points"]
            or not isinstance(rows, list) or len(rows) != min(data["evaluations"], manifest["sweep"]["retain"])):
        raise ValueError("Invalid experiment results")

    def numeric(values, keys):
        return values.keys() == keys and all(type(v) in (int, float) for v in values.values())

    def valid_index(index):
        return type(index) is int and 0 <= index < data["evaluations"]

    controls = manifest["controls"].keys()
    design = data.get("design", {})
    for advice in ("next_test", "batch_test", "untried_test"):
        if design.get(advice):
            test = design["tests"][design[advice]]
            if test["readout"] not in displays or not numeric(test["controls"], controls):
                raise ValueError("Invalid next measurement")
    for case, surface in data["surfaces"].items():
        if "targets" in data:
            verdict = data["targets"]["cases"][case]
            if (not isinstance(verdict, dict) or type(surface["hits"]) is not int
                    or not 0 <= surface["hits"] <= surface["count"]
                    or ("display" in verdict and not valid_index(verdict["witness"]["index"]))):
                raise ValueError("Invalid target result")
        for display in displays:
            for side in ("min", "max"):
                point = surface["ranges"][display][side]
                if (type(point["value"]) not in (int, float) or not valid_index(point["index"])
                        or not numeric(point["controls"], controls)):
                    raise ValueError("Invalid experiment range")
    for i, row in enumerate(rows):
        if (type(row["index"]) is not int or row["index"] != i or not numeric(row["controls"], controls)
                or row["predictions"].keys() != hypotheses.keys()):
            raise ValueError("Invalid retained experiment row")
        for values in row["predictions"].values():
            if not numeric(values, displays):
                raise ValueError("Invalid experiment prediction")


def _check_receipt(check, design, previous):
    request, response = check["request"], check["response"]
    if "version" not in response or check["receipt_id"] != digest([request, response]):
        raise ValueError("Check receipt integrity failed")
    # Apply the same lens and solver limits as a live turn. No dispatch on open.
    if "template" in check or "source_receipt_ids" in check:
        bound, links = resolve(check.get("template"), previous)
        if not links or links["source_receipt_ids"] != check.get("source_receipt_ids") or canonical(bound) != canonical(request):
            raise ValueError("Invalid receipt binding")
    _request(request, design)
    if not response["ok"]:
        return
    result = response["result"]
    if request["operation"] == "experiment":
        agent.Experiment.model_validate(request)
        plan = _checked(result)
        manifest = Manifest.model_validate(request["document"]).model_dump()
        study = manifest["design"]
        if study and not study["basis"] and any(study[k] for k in ("observations", "holdout", "policy", "preference")):
            study["basis"] = plan["measurement_basis"]
        if digest(manifest) != plan["manifest_id"]:
            raise ValueError("Experiment receipt belongs to a different request")
        _check_rows(plan, result["result"])
        claims = manifest["claims"]
    elif request["operation"] == "phenomenon":
        prediction = result.get("prediction", {})
        if (result.get("id") != request["name"] or not isinstance(prediction.get("outputs"), dict)
                or not request["inputs"].items() <= prediction["inputs"].items()
                or {"plan", "profiles"} & result.keys()):
            raise ValueError("Expected a matching prediction")
        return
    elif request["operation"] == "behavior":
        if (result.get("study") != request["study"] or result.get("data_id") != digest(request["data"])
                or result.get("example") is not False or not isinstance(result.get("estimates"), dict)
                or {"plan", "profiles"} & result.keys()):
            raise ValueError("Expected a matching behavior study")
        return
    elif request["operation"] == "investigate":
        if (result.get("prior") != distribution(request["prior"]) or result.get("cost_unit") != request["cost_unit"]
                or not isinstance(result.get("ranking"), list) or not isinstance(result["conflict"], (str, type(None)))
                or {"plan", "profiles"} & result.keys()):
            raise ValueError("Expected a matching test ranking")
        return
    else:
        agent.Evaluate.model_validate(request)
        # A receipt made before evaluations named their engine has none.
        if set(result) - {"engine"} != {"profiles"} or not isinstance(result.get("engine", {}), dict):
            raise ValueError("Expected an evaluation result")
        claims = request["claims"]
    expected = [(c["id"], s) for c in claims for stage in c["stages"] for s in stage["solvers"]]
    if (len({c["id"] for c in claims}) != len(claims)
            or sorted(expected) != sorted((e["claim_id"], e["solver"]) for e in evidence_rows(result))):
        raise ValueError("Evidence does not match the requested claims and solvers")


def _check_reference(previous, ref):
    """An inspected point, concept or frame must exist on the preceding canvas."""
    if "pulled" in ref:
        selection = dict(check=ref.get("check"), claim=ref.get("claim"), fixed=ref["pulled"])
        Layout(inspect=selection).check([previous])
        if canonical(_reference(previous, selection)) != canonical(ref):
            raise ValueError("Invalid reference to the previous canvas")
        return
    selection = {k: ref[k] for k in ("element", "progress", "case", "index", "selected", "parameters") if k in ref}
    if "rerun" in ref:
        # A rerun names the givens the reader changed. The canvas check below keeps them to held inputs.
        if not isinstance(ref["rerun"], dict) or ref["rerun"].keys() != {"fixed", "written_for"}:
            raise ValueError("Invalid rerun reference")
        selection["fixed"] = ref["rerun"]["fixed"]
    if "reading" in ref:
        # The reference below is rebuilt from these three, so its controls and fits must agree with them.
        if not isinstance(ref["reading"], dict) or not {"index", "value", "tolerance"} <= ref["reading"].keys():
            raise ValueError("Invalid reading reference")
        selection["reading"] = {k: ref["reading"][k] for k in ("index", "value", "tolerance")}
    if "node" in ref:
        element = previous["answer"]["elements"][ref["element"]]
        selection["node"] = element["nodes"].index(ref["node"])
    Layout(inspect=selection).check([previous])
    if canonical(_reference(previous, selection)) != canonical(ref):
        raise ValueError("Invalid reference to the previous canvas")


def _check_thread(thread):
    book = _Thread.model_validate(thread)
    book.design.check()
    if book.origin and (book.origin.thread == book.id or book.origin.turn > len(book.turns)):
        raise ValueError("Invalid inquiry origin")
    if book.title != book.turns[0].input:
        raise ValueError("The opening question does not match the inquiry")
    previous = None
    for n, (turn, raw) in enumerate(zip(book.turns, thread["turns"]), 1):
        if turn.previous != (previous["id"] if previous else None):
            raise ValueError(f"Broken turn link at turn {n}")
        if not (turn.input.strip() or turn.selected) or (turn.selected and
                (not previous or turn.selected not in previous["answer"]["choices"])):
            raise ValueError(f"Invalid input or selection at turn {n}")
        if "inspected" in raw:
            _check_reference(previous, turn.inspected)
        turn.design.check()
        design = _design(raw)
        if turn.partial and (turn.answer or turn.limits or not 0 < len(turn.checks) < 12):
            raise ValueError("Only unfinished turns can have partial checks")
        # Only the last pause can wait, and only while its turn does: the researcher answered every other one.
        for i, pause in enumerate(turn.pauses):
            if (pause.solver not in design["solvers"] or pause.check is not None and pause.check >= len(turn.checks)
                    or pause.open and (i < len(turn.pauses) - 1 or turn.answer or book.phase != "waiting")):
                raise ValueError(f"Invalid pause at turn {n}")
        for i, check in enumerate(raw["checks"]):
            _check_receipt(check, design, raw["checks"][:i])
        if turn.follow_up:
            follow_up.validate_saved(thread["turns"][:n - 1], raw, turn.follow_up)
        if ("limits" in raw or turn.replayed is not None or (turn.formulation and turn.checks)
                or any(c.template or c.request["operation"] in ("investigate", "phenomenon", "behavior") for c in turn.checks)):
            _coverage(design, [c.request for c in turn.checks], turn.limits, partial=turn.partial,
                      broken={item.lens for item in turn.broken}, excused=_excused(raw))
            if any(not c.response.ok for c in turn.checks):
                raise ValueError("A failed request cannot establish a completed run")
        if turn.no_run and (turn.checks or not turn.answer or not turn.no_run.reason.strip()):
            raise ValueError("Invalid non-computational answer")
        for plan in turn.justifications:
            plan.validate_sources(raw["checks"])
        if turn.answer is None:
            if n != len(book.turns) or book.phase in ("ready", "finished") or "id" in raw:
                raise ValueError(f"Incomplete turn {n}")
        else:
            if turn.id != digest({k: v for k, v in raw.items() if k != "id"}):
                raise ValueError(f"Turn {n} integrity check failed")
            validate_answer(turn.answer, raw["checks"], sources=raw.get("sources", []))
            if turn.world and not turn.world.claims.keys() <= {
                    key for finding in turn.answer.findings or [] for key in finding.premise_claim_ids}:
                raise ValueError(f"Turn {n} names a project claim that no finding relies on")
            if turn.world or turn.answer.supersedes or "findings" in raw["answer"] or turn.answer.contrast:
                check_update(raw, thread["turns"][:n - 1])
            if turn.checks and "justifications" in raw:
                match_work(turn.answer.derivations, raw["justifications"])
        # Reject malformed analysis summaries before a copy can break the desk view.
        turn_record(raw)
        previous = raw
    if previous["answer"] is not None and book.phase not in ("ready", "finished"):
        raise ValueError("Inconsistent inquiry phase")
    if "kept" in thread:
        check_kept(thread["turns"], thread["kept"])


def unpack(document):
    """Validate original JSON values, retaining their exact types and recorded IDs."""
    try:
        require_json(document)
        if not isinstance(document, dict):
            raise ValueError("Expected a Milfoil inquiry file")
        legacy = "version" not in document
        if legacy:
            thread = document
            view = dict(page="current", focus=None, inspect={})
        else:
            if document["version"] != VERSION or set(document) != {
                    "version", "milfoil_version", "thread", "view", "file_id"}:
                raise ValueError("Unsupported inquiry file format")
            if document["file_id"] != digest({k: v for k, v in document.items() if k != "file_id"}):
                raise ValueError("Inquiry file integrity check failed")
            if not isinstance(document["milfoil_version"], str) or not document["milfoil_version"]:
                raise ValueError("Missing Milfoil version")
            thread, view = document["thread"], document["view"]
        _check_thread(thread)
        if set(view) != {"page", "focus", "inspect"} or "started" in view["inspect"]:
            raise ValueError("Invalid saved canvas view")
        Layout.model_validate(view).check(thread["turns"])
        report = dict(valid=True, legacy=legacy, turns=len(thread["turns"]), title=thread["title"],
                      checks=sum(len(t["checks"]) for t in thread["turns"]),
                      file_id=document.get("file_id"), milfoil_version=document.get("milfoil_version"))
        return thread, view, report
    except ValidationError as error:
        issue = error.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, issue["loc"]))
        raise ValueError(f"Invalid inquiry field {field}: {issue['msg']}") from error
    except (TypeError, KeyError, IndexError, AttributeError, ArithmeticError, RecursionError) as error:
        raise ValueError("Invalid inquiry data") from error


def _engine_change(old, new):
    """What differs between the engine that made a receipt and this one, in plain words."""
    if old.get("milfoil") != new.get("milfoil"):
        said = [f"It was made by Milfoil {old.get('milfoil')} and this is Milfoil {new.get('milfoil')}"]
    elif old.get("code") != new.get("code"):
        said = [f"It was made by Milfoil {old.get('milfoil')} with different code from this copy"]
    else:
        said = []
    if old.get("python") != new.get("python"):
        said.append(f"Python {old.get('python')} then and {new.get('python')} now")
    old_deps, new_deps = old.get("dependencies") or {}, new.get("dependencies") or {}
    if moved := [f"{name} {old_deps[name] or 'missing'} then and {new_deps[name] or 'missing'} now"
                 for name in old_deps.keys() & new_deps.keys() if old_deps[name] != new_deps[name]]:
        said.append(", ".join(sorted(moved)))
    if new_deps.keys() - old_deps.keys():
        said.append("this engine also records " + ", ".join(sorted(new_deps.keys() - old_deps.keys())))
    if old.get("kernels") != new.get("kernels"):
        said.append("its numeric kernels differ")
    return "; ".join(said) or "Its engine record differs"


def _verdicts(result):
    return sorted((e["claim_id"], e["solver"], e["status"]) for e in evidence_rows(result))


def compare_receipt(recorded, fresh):
    """Why a fresh response differs from a recorded one, and whether its results still agree.

    A receipt names the engine that ran it, so one made by another Milfoil never matches byte for byte.
    That is not a mismatch: what decides is whether the plan and the results come out the same.
    """
    old, new = recorded.get("result", {}), fresh["result"]
    if isinstance(old.get("engine"), dict) and isinstance(new.get("engine"), dict) and old["engine"] != new["engine"]:
        change = _engine_change(old["engine"], new["engine"])
        differs = sorted(k for k in (old.keys() | new.keys()) - {"engine"} if canonical(old.get(k)) != canonical(new.get(k)))
        if not differs:
            return "older_engine", (f"{change}. A receipt names the engine that ran it, so it cannot match byte for "
                                    "byte, but every result comes out the same.")
        return "older_engine_changed", (f"{change}. A receipt names the engine that ran it, so it cannot match byte "
                                        f"for byte, and here the results differ in {', '.join(differs)}.")
    if isinstance(old.get("plan"), dict) and isinstance(new.get("plan"), dict) and \
            old["plan"].get("engine") != new["plan"].get("engine"):
        change = _engine_change(old["plan"]["engine"] or {}, new["plan"]["engine"] or {})
        plan_same = canonical({k: v for k, v in old["plan"].items() if k not in ("engine", "plan_id")}) == \
            canonical({k: v for k, v in new["plan"].items() if k not in ("engine", "plan_id")})
        differs = sorted(k for k in (old.get("result") or {}).keys() | (new.get("result") or {}).keys()
                         if canonical((old.get("result") or {}).get(k)) != canonical((new.get("result") or {}).get(k)))
        if plan_same and not differs:
            return "older_engine", (f"{change}. A receipt names the engine that ran it, so it cannot match byte for "
                                    "byte, but every planned point and every result comes out the same.")
        what = ", ".join(differs) if differs else "its plan"
        return "older_engine_changed", (f"{change}. A receipt names the engine that ran it, so it cannot match byte "
                                        f"for byte, and here the results differ in {what}.")
    if "plan" in old or "plan" in new:  # The same engine gave another answer: that is a mismatch.
        return "mismatch", "The same engine returns a different response for the same request."
    try:
        same_verdicts = _verdicts(old) == _verdicts(new) and bool(_verdicts(new))
    except (KeyError, TypeError, ValueError):
        same_verdicts = False
    if same_verdicts:
        return "details_changed", ("Every solver reaches the verdict it recorded, but what it wrote about it differs. "
                                   "This receipt does not name the Milfoil that made it, and a newer Milfoil writes "
                                   "its solvers' findings out in more detail.")
    return "mismatch", "The recorded response differs from what this engine returns for the same request."


def _without_engine(response):
    """A fresh evaluation as a receipt made before evaluations named their engine would hold it."""
    if not response.get("ok") or not isinstance(response.get("result"), dict) or "engine" not in response["result"]:
        return None
    return response | {"result": {k: v for k, v in response["result"].items() if k != "engine"}}


def judge(check, response):
    """Whether a fresh response reproduces a check's receipt: (matched, outcome, reason)."""
    request = check["request"]
    if not response["ok"]:
        return False, "unavailable", response["message"]
    if failures := [e for e in evidence_rows(response["result"]) if e["status"] in ("error", "unavailable", "skipped")]:
        return False, "unavailable", ", ".join(f"{e['solver']} {e['status']}" for e in failures)
    if digest([request, response]) == check["receipt_id"]:
        return True, "matched", "Exact receipt match"
    recorded = check["response"]
    if "engine" not in recorded.get("result", {}) and (bare := _without_engine(response)) is not None:
        # The receipt predates engine records: its bytes are what this engine returns, less the engine.
        if digest([request, bare]) == check["receipt_id"]:
            return True, "matched", "Exact receipt match"
        response = bare
    return False, *compare_receipt(recorded, response)


def replay(thread, *, events="local"):
    """Explicit local verification of check receipts. Never call the language model.

    Each report says whether the receipt matched byte for byte, whether its results were reproduced
    (exactly, or by a newer engine that comes to the same plan and results) and why, in plain words.
    """
    unpack(thread)
    reports = []
    for n, turn in enumerate(thread["turns"], 1):
        for i, check in enumerate(turn["checks"], 1):
            request = check["request"]
            with destination(events, route="verification", thread=thread["id"], turn=n, index=i):
                response = agent.run(request)
            matched, outcome, reason = judge(check, response)
            reports.append(dict(turn=n, check=i, matched=matched, reproduced=outcome in ("matched", "older_engine"),
                                outcome=outcome, reason=reason))
    return reports
