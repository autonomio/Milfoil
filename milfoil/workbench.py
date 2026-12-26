"""A shared local research workspace for people and agents."""

import argparse
from fractions import Fraction
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from secrets import token_hex
import sqlite3
from threading import Lock
from time import perf_counter, time
from typing import Literal
from urllib.parse import parse_qs
from weakref import WeakKeyDictionary

from pydantic import Field

from formalgen.phenomena import FAMILIES, standing
from formalgen.milfoil import BACKENDS, CARDS
from . import __version__, agent, library, looking, presentation, rerun as reruns
from .artifacts import build_folder, files_for
from .visuals import CATALOG
from .sharing import Unavailable
from .tracing import destination
from .experiment_cli import dispatch
from .experiments import RECEIPT
from .execution import turn_record
from .findings import give_or_take
from .follow_up import pending
from .world import completed
from .inquiry import Action, Inquiry, Layout, Recall, SOLVERS, codex_turn, lens_spec, solver_bindings, solver_guide
from .manifest import Manifest, Record, VERSION, canonical, digest, read_document, template, unique

API = "/api/v1"
INQUIRY = API + "/inquiry"
SYNC = INQUIRY + "/sync"
REPOSITORIES = API + "/settings/repository"
SHARES = API + "/shares"
FILE_ACTIONS = (INQUIRY + "/verify", INQUIRY + "/replay", INQUIRY + "/import")
RERUN = INQUIRY + "/rerun"
RECALL = INQUIRY + "/recall"
BOARD = INQUIRY + "/board"
SHEET = "milfoil/sheet/v1"
WEB = Path(__file__).with_name("web")
ASSETS = {"index.html": "text/html", "experiment.html": "text/html", "desk.css": "text/css",
          "story.js": "text/javascript", "story.css": "text/css",
          "reading.js": "text/javascript", "reading.css": "text/css",
          "notebook.js": "text/javascript", "notebook.css": "text/css", "pause.js": "text/javascript",
          "rerun.js": "text/javascript", "rerun.css": "text/css", "explore.js": "text/javascript",
          "futures.js": "text/javascript", "futures.css": "text/css",
          "board.js": "text/javascript", "board.css": "text/css",
          "sharing.js": "text/javascript", "sharing.css": "text/css",
          "settings.js": "text/javascript", "settings.css": "text/css",
          "visuals.js": "text/javascript", "visual-kit.js": "text/javascript", "visual-data.js": "text/javascript",
          "visual-diagrams.js": "text/javascript", "visual-lab.js": "text/javascript",
          "figures.css": "text/css", "figures.js": "text/javascript",
          "boot.js": "text/javascript", "renew.js": "text/javascript", "renew.css": "text/css",
          "desk.js": "text/javascript", "field.js": "text/javascript", "app.js": "text/javascript", "plot.js": "text/javascript",
          "causation.js": "text/javascript", "solver-forms.js": "text/javascript",
          "thread.js": "text/javascript", "thread.css": "text/css", "rule.js": "text/javascript", "writes.js": "text/javascript",
          "used.js": "text/javascript",
          "style.css": "text/css", "finlandica.woff2": "font/woff2", "OFL.txt": "text/plain",
          "favicon.svg": "image/svg+xml", "apple-touch-icon.png": "image/png"}


def forms(folder):
    """The living forms solvers ship in a folder, as served paths. Only files named after a solver count."""
    return {f"solvers/{name}{suffix}": mime for name in CARDS for suffix, mime in ((".js", "text/javascript"), (".css", "text/css"))
            if (folder / f"{name}{suffix}").is_file()}


ASSETS |= forms(WEB / "solvers")
# A page left open compares this with every reply and, when it changes, reloads itself for the new version.
# It covers the package and each file a page loads, so any change a reader could see changes it.
BUILD = sha256(__version__.encode() + b"".join(
    (WEB / name).read_bytes() for name in sorted(ASSETS) if (WEB / name).is_file())).hexdigest()[:16]


def experiments():
    folder = WEB.with_name("studies")
    if not folder.is_dir():
        folder = WEB.parents[1] / "examples" / "experiments"
    return {"Resonance sweep": opening(), "Tank capacity": read_document(folder / "tank.yaml"),
            "Heat transfer": read_document(folder / "heat.yaml"),
            "Thermostat": read_document(folder / "controller.yaml"),
            "Urge and response": read_document(folder / "behavior.yaml"),
            "Noticing an urge": read_document(folder / "noticing.yaml"),
            "Starting and continuing": read_document(folder / "practice.yaml"),
            "Repetition without reward": read_document(folder / "repetition.yaml"),
            "Return after a lapse": read_document(folder / "return.yaml"),
            "Who gets a reminder": read_document(folder / "reminder.yaml"),
            "What helps both partners": read_document(folder / "couple.yaml")}


def opening():
    return dict(version=VERSION, model="oscillation", kind="control",
                question="How does stiffness shift the resonance peak?",
                fixed=dict(mass_kg=1.5, force_N=1, damping=0.28),
                controls=dict(drive=dict(start=0.4, step=0.02, count=141)),
                hypotheses={f"{k/2:g} N/m": dict(stiffness=k/2) for k in range(3, 20)},
                displays=["amplitude_m", "lag_rad", "speed_m_s"],
                targets={"amplitude_m": {"min": 1.5}}, sweep={"retain": 141})


# Coordinates use model units. Tokens bind to an evaluated row or the edge of the frame.
class Mark(Record):
    kind: Literal["path", "points", "label", "witness", "band", "proof", "probability"]
    points: list[list[float | Literal["x", "y", "min", "max"]]] = Field(min_length=1, max_length=2048)
    pen: Literal[1, 2, 3, 4, 5, 6] = 2
    case: str | None = None
    at: Literal["series", "cursor", "low", "high"] | int = "cursor"
    text: str = Field(default="", max_length=240)
    dashed: bool = False


class Scene(Record):
    """Leave marks null for an automatic drawing, or compose a new one in data space."""
    note: str = Field(default="", max_length=2000)
    marks: list[Mark] | None = Field(default=None, max_length=256)
    frame: list[float] | None = Field(default=None, min_length=4, max_length=4)
    axes: bool = True


class View(Record):
    left: bool = False
    right: bool = False
    status: bool = True
    theme: Literal["dark", "light"] = "dark"
    page: Literal["canvas", "data", "evidence"] = "canvas"
    display: str = ""
    case: str = ""
    index: int = Field(default=0, ge=0)
    playing: bool = False


class Change(Record):
    revision: str
    document: dict | None = None
    lens: str | None = None
    view: dict = {}
    scene: Scene | None = None
    fixed: dict[str, int | float] = {}
    controls: dict = {}
    question: str | None = None
    targets: dict | None = None
    request: str | None = Field(default=None, max_length=2000)
    replay: bool = False


def _projected(line, controls):
    return float(sum((Fraction(step) * Fraction(controls[k]) for k, step in line["terms"].items()),
                     Fraction(line.get("offset", 0))))


def _along(manifest, rows):
    """What a figure runs along: the one control its rows vary, else a projection that adds up the
    controls they vary and rises from row to row. A control held at one value is a given, not an axis."""
    controls = list(manifest["controls"])
    varying = [k for k in controls if len({r["controls"][k] for r in rows}) > 1]
    if len(varying) == 1:
        return varying[0]
    if not varying:
        return controls[0] if len(controls) == 1 else None
    for name, line in manifest["projections"].items():
        if set(varying) <= set(line["terms"]):
            values = [_projected(line, r["controls"]) for r in rows]
            if all(a < b for a, b in zip(values, values[1:])):
                return name
    return None


def _figure(receipt, view, scene, prefer=None, present=False, terms={}):
    """Present shows values in the asker's terms. The experiment sheet keeps model units.

    terms names what the quantities of a lens are in the topic, where a reading of the turn rests on this run."""
    plan, result = receipt["plan"], receipt["result"]
    rows, cases = result["rows"], result["surfaces"]
    if not rows:
        raise ValueError("The canvas needs retained rows. Set sweep.retain to at least 1.")
    if view.case not in cases or view.display not in plan["displays"] or view.index >= len(rows):
        raise ValueError("Select an existing case, display and retained row")
    x = _along(plan["manifest"], rows)
    projection = plan["manifest"]["projections"].get(x) if x not in plan["manifest"]["controls"] else None

    def at(point):
        """Where a row or an extreme sits along the figure."""
        return _projected(projection, point["controls"]) if projection else point["controls"][x]

    def _label(key):
        return presentation.label(key, terms.get(key))
    y = view.display
    surface = cases[view.case]
    low, high = (surface["ranges"][y][key] for key in ("min", "max"))
    unit = plan["displays"][y]
    hypotheses = plan["manifest"]["hypotheses"]
    shown = dict(y=presentation.axis(unit, [s["ranges"][y][k]["value"] for s in cases.values() for k in ("min", "max")],
                                prefer, terms.get(y)),
                 x=x and presentation.axis(plan["inputs"].get(x, ""), [at(r) for r in rows], prefer, terms.get(x)))
    names = presentation.case_names(hypotheses, plan["inputs"], prefer, terms) if present else {k: k for k in cases}

    def say(value, key, values=None):
        if present:
            axis = shown[key] if key in ("x", "y") else presentation.axis(plan["inputs"].get(key, ""), values, prefer, terms.get(key))
            return presentation.text(value, axis)
        return f"{value:.5g} {unit if key == 'y' else plan['inputs'].get(x if key == 'x' else key, '')}".strip()

    label = _label(y)[:1].upper() + _label(y)[1:]
    summary = f"{label} ranges from {say(low['value'], 'y')} to {say(high['value'], 'y')}."
    ends = []
    # The value the summary leads to. Its range follows.
    told = high if high["value"] != low["value"] else dict(value=high["value"], controls=rows[-1]["controls"])
    if x and high["value"] != low["value"]:
        xs = [at(r) for r in rows] + [at(high), at(low)]
        start, end, peak, trough = min(xs), max(xs), at(high), at(low)
        span = (f"over {say(end, 'x')}" if start == 0 and plan["inputs"].get(x) == "s"
                else f"as {_label(x)} goes from {say(start, 'x')} to {say(end, 'x')}")
        # An extreme at the edge of the sweep is where it starts or ends, not a peak.
        if {peak, trough} == {start, end}:
            move = "falls" if peak == start else "rises"
            first, last = (high, low) if peak == start else (low, high)
            told = last
            summary = f"{label} {move} from {say(first['value'], 'y')} to {say(last['value'], 'y')} {span}."
        elif peak not in (start, end):
            summary = f"{label} peaks at {say(high['value'], 'y')} when {_label(x)} is {say(peak, 'x')}."
        else:
            told = low
            summary = f"{label} bottoms out at {say(low['value'], 'y')} when {_label(x)} is {say(trough, 'x')}."
        if len(cases) > 1 and len(hypotheses[view.case]) == 1:
            key = next(iter(hypotheses[view.case]))
            ordered = sorted(cases, key=lambda k: hypotheses[k][key])
            first, last = ordered[0], ordered[-1]
            a, b = (at(cases[k]["ranges"][y]["max"]) for k in (first, last))
            if a != b:
                ends = [first, last]
                levels = [hypotheses[k][key] for k in ordered]
                # What a quantity is in the topic may bring its own article: the calm one's temper.
                top = f"the peak of {_label(y)}" if terms.get(y) else f"the {_label(y)} peak"
                summary = (f"As {_label(key)} rises from {say(levels[0], key, levels)} to "
                           f"{say(levels[-1], key, levels)}, {top} "
                           f"moves from {say(a, 'x')} to {say(b, 'x')}.")
    # Where the cases end apart, even when the case on show is flat.
    if present and x and len(cases) > 1:
        final = rows[-1]
        spread = sorted(cases, key=lambda k: final["predictions"][k][y])
        lo, hi = (say(final["predictions"][k][y], "y") for k in (spread[0], spread[-1]))
        count = presentation.count(len(cases))
        when = f" At {say(at(final), 'x')}"
        summary += (f"{when}, {'both' if len(cases) == 2 else 'all ' + count} cases read {lo}." if lo == hi else
                    f"{when}, the {count} cases range from {lo} ({names[spread[0]]}) to {hi} ({names[spread[-1]]}).")
    prefix = f"{'For' if present else 'At'} {names[view.case]}, " if len(cases) > 1 else ""
    connected = (x and plan["profile"]["coverage"] == "exact"
                 and result["evaluations"] == result["covered_points"] and len(rows) > 1)
    manifest = plan["manifest"]
    span = give_or_take(manifest, view.case, told["controls"], y, told["value"])
    banded = span and connected and scene.marks is None
    if banded:
        # A sweep through different equations has no single calibrated band, even if its endpoints both have ranges.
        varying = {x, *manifest["projections"]}
        banded = not any(varying.intersection(r.get("when", {})) for r in standing(manifest["model"])["ranges"]
                         if r["output"] == y)
    if span:
        where = (f" when {_label(x)} is {say(at(told), 'x')}" if x
                 else " for the highest" if high["value"] != low["value"] else "")
        least = say(span["low"], "y").removesuffix(f" {shown['y']['unit'] if present else unit}")
        summary += (f" {prefix}{'expect' if prefix else 'Expect'} {least} to {say(span['high'], 'y')}{where}. "
                    f"A range this wide{', drawn as the band,' if banded else ''} held in nine of ten forecasts on "
                    f"{span['on']} the lens had not seen.")
    if result.get("targets"):
        summary += f" {prefix}{surface['hits']:,} of {surface['count']:,} settings meet the targets."
    design = result.get("design", {})
    if design.get("next_test"):
        test = design["tests"][design["next_test"]]
        setting = ", ".join(f"{_label(k)} {say(v, k, [v])}" for k, v in test["controls"].items())
        summary += f" Next measurement · {_label(test['readout'])}" + (f" at {setting}." if setting else ".")
    if scene.frame:
        a, b, c, d = scene.frame
        if not (a < b and c < d):
            raise ValueError("Expected increasing x and y limits")
    marks, reach = scene.marks, None
    if marks is None:
        marks = []
        # Draw other cases first and retain an unobstructed view of the selected case.
        others = [k for k in cases if k != view.case]
        if len(others) > 48:
            summary += f" Showing 49 of {len(cases)} cases."
        if banded:
            # Only the case on show has its band. The chart leaves room for all of them, so stepping never rescales it.
            some = sorted((rows[i] for i in {*range(0, len(rows), len(rows) // 1000 + 1), len(rows) - 1}), key=at)
            spans = {k: [give_or_take(manifest, k, r["controls"], y, r["predictions"][k][y]) for r in some]
                     for k in (*others[:48], view.case)}
            edge = [[[at(r), s[end]] for r, s in zip(some, spans[view.case])] for end in ("high", "low")]
            marks.append(Mark(kind="band", at=0, case=view.case, pen=4, points=edge[0] + edge[1][::-1]))
            reach = [f(s[end] for found in spans.values() for s in found if s) for f, end in ((min, "low"), (max, "high"))]
        for case in others[:48] + [view.case]:
            pen = 3 if case == view.case else 5
            if connected:
                marks.append(Mark(kind="path", at="series", case=case, pen=pen, points=[["x", "y"]]))
            if not connected or len(rows) <= 24:
                marks.append(Mark(kind="points", at="series", case=case, pen=pen, points=[["x", "y"]]))
            if case in ends and connected and cases[case]["ranges"][y]["max"]["index"] < len(rows):
                marks.append(Mark(kind="label", at="high", case=case, text=names[case], points=[["x", "y"]]))
        for side, value in (plan["manifest"]["targets"].get(y) or {}).items():
            if value is not None:
                limit = say(value, "y") if present else f"{value:g} {unit}"
                bound = {"min": "at least", "max": "at most"}[side]
                marks += [Mark(kind="path", dashed=True, points=[["min", value], ["max", value]]),
                          Mark(kind="label", points=[["max", value]], text=f"{bound} {limit}")]
        verdict = result.get("targets", {}).get("cases", {}).get(view.case, {})
        if verdict.get("display") == y and verdict["witness"]["index"] < len(rows):
            marks.append(Mark(kind="witness", at=verdict["witness"]["index"], points=[["x", "y"]]))
        marks += [Mark(kind="path", pen=6, points=[["x", "min"], ["x", "y"]]),
                  Mark(kind="points", pen=6, points=[["x", "y"]]),
                  Mark(kind="label", points=[["x", "y"]], text="{y} " + (shown["y"]["unit"] if present else unit))]
    total = 0
    for mark in marks:
        if mark.case is not None and mark.case not in cases:
            raise ValueError("Unknown drawing case")
        if mark.at in ("low", "high"):
            side = "min" if mark.at == "low" else "max"
            if cases[mark.case or view.case]["ranges"][y][side]["index"] >= len(rows):
                raise ValueError("This extremum was not retained. Increase sweep.retain.")
        if any(len(pair) != 2 for pair in mark.points):
            raise ValueError("Marks require coordinate pairs")
        if isinstance(mark.at, int) and not 0 <= mark.at < len(rows):
            raise ValueError("Unknown drawing row")
        total += len(mark.points) * (len(rows) if mark.at == "series" else 1)
    if total > 200_000:
        raise ValueError("Reduce the number of drawing points or retained rows")
    figure = dict(x=x, y=y, note=scene.note or summary, marks=[mark.model_dump() for mark in marks],
                  frame=scene.frame, axes=scene.axes, reach=reach)
    return figure | dict(display=shown, cases=names, terms=terms) if present else figure


def _previews(turn, prefer):
    """One line and the curves of each experiment, for the notebook of how a turn formed."""
    previews = {}
    for i, check in enumerate(turn["checks"]):
        receipt = check["response"].get("result") or {}
        if receipt.get("version") != RECEIPT or not receipt["result"]["rows"]:
            continue
        display = next(iter(receipt["plan"]["manifest"]["displays"]), None)
        case = next(iter(receipt["result"]["surfaces"]), None)
        if display is None or case is None:
            continue
        if receipt["plan"]["manifest"].get("worlds"):
            previews[str(i)] = dict(case=case, x=None, y=display, note=looking.compared(receipt))
            continue
        try:
            figure = _figure(receipt, View(case=case, display=display), Scene(), prefer, present=True)
        except ValueError:
            continue
        previews[str(i)] = dict(case=case, x=figure["x"], y=figure["y"], note=figure["note"])
    return previews


def _terms(turn, check):
    """What the quantities of a check are in the topic, by the readings of its turn."""
    return looking.terms(turn["answer"] or {}, check, turn["checks"][check]["response"]["result"]["plan"]["manifest"])


def _opening(receipt, display, terms):
    """The case a figure opens on. A reading compares its cases, so its figure opens on the one that moves most."""
    surfaces = receipt["result"]["surfaces"]

    def moves(case):
        low, high = (surfaces[case]["ranges"][display][end]["value"] for end in ("min", "max"))
        return high - low if isinstance(high, (int, float)) and isinstance(low, (int, float)) else 0
    return max(surfaces, key=moves) if terms else next(iter(surfaces))


def _rerun(turn, i, fixed, case=None, index=0, prefer=None):
    """What the engine says with other givens. The saved turn, its receipts and its answer stay as they are."""
    element = turn["answer"]["elements"][i]
    if element["kind"] != "plot":
        raise ValueError("Only a plotted experiment can be rerun")
    check, terms = turn["checks"][element["check"]], _terms(turn, element["check"])
    request = reruns.request(check["request"], fixed)
    started = perf_counter()
    response = agent.run(request)
    ms = round((perf_counter() - started) * 1000, 1)
    if not response.get("ok"):
        raise ValueError(reruns.refusal(response.get("message"), check["response"]["result"], prefer, fixed, terms))
    receipt = response["result"]
    surfaces, rows = receipt["result"]["surfaces"], receipt["result"]["rows"]
    case = case if case in surfaces else next(iter(surfaces))
    view = View(case=case, display=element["display"], index=min(index, max(0, len(rows) - 1)))
    return dict(fixed=fixed, case=case, figure=_figure(receipt, view, Scene(), prefer, present=True, terms=terms),
                receipt=receipt, ms=ms)


def _prefer(book):
    turns = book.get("turns") or []
    return presentation.preference(" ".join([book.get("title") or "", (book.get("design") or {}).get("rubric") or "",
                                             *(t.get("input") or "" for t in turns)]))


class Conflict(Exception):
    pass


class Workbench:
    def __init__(self, document=None, *, events=None):
        self.lock = Lock()
        self.state = dict(revision="", view=View().model_dump(), scene={})
        # The automatically loaded illustration has no user request.
        self.events = events if document is not None else None
        self.update(dict(revision="", document=opening() if document is None else document))
        self.events = events

    def update(self, payload):
        change = Change.model_validate(payload)
        with self.lock:
            old = self.state
            if old["revision"] != change.revision:
                raise Conflict("The sheet changed. Read the current revision and retry.")
            pending = old.get("request", "") if change.request is None else change.request
            doc = change.document
            edit = bool(change.fixed or change.controls) or change.question is not None or change.targets is not None
            if sum([doc is not None, change.lens is not None, change.replay, edit]) > 1:
                raise ValueError("Use one experiment source per update")
            if change.lens is not None:
                doc = template(change.lens)
            if change.replay:
                doc = old["receipt"]
            if edit:
                # Preserve the exact measurement basis, including integer vs float
                # and the original rational grid spelling, for every unedited field.
                source = old["receipt"]["plan"]["manifest"]
                doc = source.copy()
                for key in ("fixed", "controls"):
                    patch = getattr(change, key)
                    if patch.keys() - source[key].keys():
                        raise ValueError(f"Only existing {key} can be edited in place")
                    doc[key] = source[key] | patch
                if change.question is not None:
                    doc["question"] = change.question
                if change.targets is not None:
                    doc["targets"] = change.targets
            view, scene = old["view"], Scene.model_validate(old["scene"])
            if doc is not None:
                sheet = doc.get("version") == SHEET
                if sheet:
                    keys = {"version", "receipt", "scene", "view", "request"}
                    if set(doc) != keys | {"sheet_id"} or doc["sheet_id"] != digest({k: doc[k] for k in keys}):
                        raise ValueError("Sheet integrity check failed")
                    view, scene = View.model_validate(doc["view"]).model_dump(), Scene.model_validate(doc["scene"])
                    if not isinstance(doc["request"], str) or len(doc["request"]) > 2000:
                        raise ValueError("Invalid sheet request")
                    pending = doc["request"]
                    doc = doc["receipt"]
                    if not isinstance(doc, dict) or doc.get("version") != RECEIPT:
                        raise ValueError("Sheets require a receipt")
                if not isinstance(doc, dict):
                    raise ValueError("Expected an experiment document")
                action = "replay" if doc.get("version") == RECEIPT else "run"
                with destination(self.events, route="sheet"):
                    receipt = dispatch(action, doc, limit=100_000)
                if change.controls and view["index"] >= len(receipt["result"]["rows"]):
                    view = view | dict(index=0)
                if not sheet and (change.document is not None or change.lens is not None):
                    cases = list(receipt["result"]["surfaces"])
                    case = cases[len(cases)//2]
                    display = receipt["plan"]["manifest"]["displays"][0]
                    peak = receipt["result"]["surfaces"][case]["ranges"][display]["max"]["index"]
                    view = view | dict(case=case, display=display, index=peak if peak < len(receipt["result"]["rows"]) else 0,
                                       playing=False, page="canvas")
                    scene = Scene()
            else:
                receipt = old["receipt"]
            view = View.model_validate(view | change.view)
            scene = change.scene or scene
            figure = _figure(receipt, view, scene)
            continuing = old["view"]["playing"] and "index" not in change.view and change.document is None
            started = old["started"] if continuing else time()
            state = dict(version=SHEET, request=pending, revision=token_hex(12), view=view.model_dump(), scene=scene.model_dump(),
                         receipt=receipt, figure=figure, started=started if view.playing else None)
            self.state = state
            return state

    def export(self):
        state = self.state
        sheet = {k: state[k] for k in ("version", "receipt", "scene", "view", "request")}
        return sheet | dict(sheet_id=digest(sheet))


def _looked(turn, look):
    """What a page says beside a reading: what stands for what in one lens, or how the lenses feed each other."""
    if "lens" in look:
        return dict(kind="lens", title=FAMILIES[look["lens"]]["name"], blind=look["blind"],
                    stands=[item | dict(quantity=presentation.label(item["quantity"])) for item in look["stands"]])
    manifest = turn["checks"][look["check"]]["response"]["result"]["plan"]["manifest"]
    stages, joins = {"": manifest["model"]}, {}
    for step in manifest["steps"]:
        for link in step["links"].values():
            output = link if isinstance(link, str) else link["output"]
            pair = FAMILIES[stages[output.rpartition(".")[0]]]["name"], FAMILIES[step["model"]]["name"]
            joins.setdefault(pair, []).append("" if isinstance(link, str) else link["reason"])
        stages[step["name"]] = step["model"]
    return dict(kind="together", title="All together",
                joins=[{"from": a, "to": b, "reason": " ".join(filter(None, reasons))} for (a, b), reasons in joins.items()])


def _sections(turn, review, has_files):
    """Address the original elements so presentation never rewrites a saved turn."""
    answer = turn["answer"]
    elements = answer["elements"]
    readings = [*(answer.get("through") or []), *filter(None, [answer.get("together")])]
    figures = [looking.pictured(look, elements, turn["checks"]) for look in readings]
    lead = next((i for i, item in enumerate(elements) if item["kind"] != "text" and i not in figures), None)
    yield dict(kind="lead", title=answer["title"], element=lead)
    # The readings come first, each with its own figure. Then the tickets of any broken lenses, then all of them together.
    looks = [dict(element=element, sees=look["sees"], **_looked(turn, look)) for look, element in zip(readings, figures)]
    looks += [dict(kind="broken", title=FAMILIES[item["lens"]]["name"], element=None, fault=item["fault"], url=item["url"],
                   number=item["number"]) for item in turn.get("broken", [])]
    yield from sorted(looks, key=lambda look: ("lens", "broken", "together").index(look["kind"]))
    for i, item in enumerate(elements):
        if i != lead and i not in figures:
            yield dict(kind=item["kind"], title=item["title"], element=i)
    if has_files:
        yield dict(kind="files", title="Files")
    if turn["checks"] or answer.get("contrast"):
        yield dict(kind="evidence", title="Evidence")
    # Solvers the agent suggests for the next turn sit with the setup it proposes.
    if any(answer["proposal"].values()) or answer.get("suggestions"):
        yield dict(kind="setup", title="Research setup")
    if review:
        yield dict(kind="review", title="Your input")


# A thumbnail keeps the shape of a curve, so a few dozen points and cases are enough.
_THUMB_POINTS, _THUMB_CASES = 40, 8


def _lead(answer):
    return next((i for i, e in enumerate((answer or {}).get("elements", [])) if e["kind"] != "text"), None)


def _thumb(turn, prefer):
    """What a board card draws for a turn: the curves of its lead plot, the links of a map, or the kind of figure."""
    i = _lead(turn["answer"])
    if i is None:
        return None
    element = turn["answer"]["elements"][i]
    found = {k: element[k] for k in ("kind", "form", "basis") if k in element}
    if element["kind"] == "map":
        return found | dict(nodes=[[j for j in n["related"] if j < 24] for n in element["nodes"][:24]])
    if element["kind"] != "plot":
        return found
    check = turn["checks"][element["check"]]
    receipt = check["response"]["result"]
    rows, cases, y = receipt["result"]["rows"], list(receipt["result"]["surfaces"]), element["display"]
    if not rows or y not in receipt["plan"]["displays"]:
        return found | dict(error=True)
    controls = list(receipt["plan"]["manifest"]["controls"])
    x = controls[0] if len(controls) == 1 else None
    step = -(-len(rows) // _THUMB_POINTS)
    picked = [*range(0, len(rows), step), *([len(rows) - 1] if (len(rows) - 1) % step else [])]
    # Many futures read as a fan: the lead case and an even spread of the rest keep its edges.
    shown = cases
    if len(cases) > _THUMB_CASES:
        rest = sorted(cases[1:], key=lambda k: rows[-1]["predictions"][k][y])
        shown = [cases[0], *dict.fromkeys(rest[round(j * (len(rest) - 1) / (_THUMB_CASES - 2))]
                                          for j in range(_THUMB_CASES - 1))]
    series = [[[float(f"{rows[n]['controls'][x] if x else n:.5g}"), float(f"{rows[n]['predictions'][k][y]:.5g}")]
               for n in picked] for k in shown]
    return found | dict(series=series, cases=len(cases),
                        givens=bool(reruns.givens(check["request"], receipt, prefer)))


def _summary(book, updated):
    """One inquiry as the board draws it. Turns never change once answered, so this is kept until the next save."""
    kept, prefer = [k["turn"] for k in book.get("kept", [])], _prefer(book)
    return dict(id=book["id"], title=book["title"], origin=book.get("origin"), phase=book["phase"], updated=updated,
                turns=[dict(at=t["at"], input=t["input"], selected=t["selected"], kept=kept.count(n),
                            answer=t["answer"] and {k: t["answer"].get(k) for k in ("title", "insight", "question", "choices")},
                            lead=_thumb(t, prefer) if t["answer"] else None)
                       for n, t in enumerate(book["turns"])])


_BOARDS, _BOARD_LOCK = WeakKeyDictionary(), Lock()


def board_view(desk):
    """Every saved inquiry, newest first, with its turns, their choices and a thumbnail of each lead figure."""
    with _BOARD_LOCK:
        cache = _BOARDS.setdefault(desk, {})
        inquiries = []
        for key, updated, book in desk.saved(cache):
            if book is not None:
                cache[key, updated] = _summary(book, updated)
            inquiries.append(cache[key, updated])
        for stale in cache.keys() - {(i["id"], i["updated"]) for i in inquiries}:
            del cache[stale]
    # The open inquiry's phase is live; a saved one may still say it is thinking after its process stopped.
    return dict(inquiries=inquiries, open=desk.book["id"], phase=desk.book["phase"])


def board_turn(desk, query):
    """The lead figure of one saved turn, drawn as the canvas draws it, for the board's side panel."""
    asked = {k: v[0] for k, v in parse_qs(query).items()}
    if not asked.get("turn", "").isdigit():
        raise ValueError("Unknown turn")
    book, n = desk.saved_book(asked.get("thread", "")), int(asked["turn"])
    if book is None or n >= len(book["turns"]) or not book["turns"][n]["answer"]:
        raise ValueError("Unknown turn")
    turn = book["turns"][n]
    i = _lead(turn["answer"])
    if i is None:
        return dict(element=None)
    element = turn["answer"]["elements"][i]
    found = dict(element=element, index=i, replayed=bool(turn.get("replayed")))
    if element["kind"] == "plot":
        receipt = turn["checks"][element["check"]]["response"]["result"]
        terms = _terms(turn, element["check"])
        case = asked.get("case", _opening(receipt, element["display"], terms))
        index = int(asked["index"]) if asked.get("index", "").isdigit() else 0
        try:
            figure = _figure(receipt, View(case=case, display=element["display"], index=index), Scene(),
                             _prefer(book), present=True, terms=terms)
            found |= dict(drawing=dict(case=case, index=index, figure=figure), receipt=receipt)
        except ValueError as error:
            found |= dict(drawing=dict(error=str(error)[:800]))
    return found


def inquiry_view(state, *, events=None):
    """Derive the sections, plots and older files without modifying saved turns."""
    turns, layout = state["thread"]["turns"], state["layout"]
    artifacts = {str(i): files for i, t in enumerate(turns)
                 if t["answer"] and "files" not in t["answer"] and (files := files_for(t["answer"]))}
    drawings, sections, previews, givens = {}, [], {}, {}
    book = state["thread"]
    prefer = _prefer(book)
    if turns and layout["page"] == "current":
        active = layout["focus"] if layout["focus"] is not None else len(turns) - 1
        turn = turns[active]
        previews = _previews(turn, prefer)
        if turn["answer"]:
            review = layout["focus"] is not None or state["thread"]["phase"] == "finished"
            sections = list(_sections(turn, review, turn["answer"].get("files") or str(active) in artifacts))
        for i, element in enumerate((turn["answer"] or {}).get("elements", [])):
            if element["kind"] != "plot":
                continue
            receipt = turn["checks"][element["check"]]["response"]["result"]
            values = receipt["result"]
            selected = layout["inspect"] if layout["inspect"].get("element") == i else {}
            terms = _terms(turn, element["check"])
            case = selected.get("case", _opening(receipt, element["display"], terms))
            index = selected.get("index", 0)
            view = View(case=case, display=element["display"], index=index)
            try:
                drawings[str(i)] = dict(case=case, index=index,
                                        figure=_figure(receipt, view, Scene(), prefer, present=True, terms=terms))
            except ValueError as error:
                drawings[str(i)] = dict(error=str(error))
                continue
            # Every future's note, so the figure keeps room for the longest whichever future is on show.
            if len(values["surfaces"]) > 1:
                notes = []
                for other in values["surfaces"]:
                    try:
                        notes.append(_figure(receipt, View(case=other, display=element["display"], index=index), Scene(), prefer,
                                             present=True, terms=terms)["note"])
                    except ValueError:
                        pass
                drawings[str(i)]["notes"] = notes
            if found := reruns.givens(turn["checks"][element["check"]]["request"], receipt, prefer, terms):
                givens[str(i)] = found
            # A rerun the reader left on this figure. The engine answers again; nothing is saved.
            if fixed := selected.get("fixed"):
                try:
                    with destination(events, route="rerun", thread=book["id"], turn=active + 1):
                        drawings[str(i)]["rerun"] = _rerun(turn, i, fixed, case, index, prefer)
                except ValueError as error:
                    drawings[str(i)]["rerun"] = dict(fixed=fixed, error=str(error)[:800])
    return state | pending(completed(book)) | dict(
        drawings=drawings, artifacts=artifacts, sections=sections, previews=previews,
        givens=givens, execution=[turn_record(t) for t in turns])


class Handler(BaseHTTPRequestHandler):
    def send(self, value, status=200, *, mime="application/json", revision=None):
        data = value if isinstance(value, bytes) else canonical(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        if revision:
            self.send_header("ETag", f'"{revision}"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The tab closed while a refresh was in flight.

    def end_headers(self):
        self.send_header("X-Milfoil-Build", BUILD)
        super().end_headers()

    def local(self):
        self.workspace = self.server
        host = self.headers.get("Host")
        return (host in (f"{name}:{self.server.server_port}" for name in ("127.0.0.1", "localhost"))
                and self.headers.get("Origin", f"http://{host}") == f"http://{host}")

    def do_GET(self):
        if not self.local():
            return self.send({"error": "Access denied"}, 403)
        if (self.path == SHARES or self.path.startswith(SHARES + "/")) and hasattr(self.workspace, "shares"):
            shares, user = self.workspace.shares, self.workspace.user
            try:
                if self.path == SHARES:
                    return self.send(shares.listing(user))
                return self.send(shares.preview(user, self.path[len(SHARES) + 1:]))
            except Unavailable:
                return self.send({"error": "This share is unavailable."}, 404)
            except (ValueError, sqlite3.Error):
                return self.send({"error": "Could not read the shared inquiry."}, 500)
        if self.path == REPOSITORIES:
            repos = getattr(self.workspace, "repositories", None)
            return self.send(repos.status() if repos else None)
        if self.path == API + "/settings" and self.workspace.inquiry.research:
            return self.send(self.workspace.inquiry.research.settings())
        if self.path in (INQUIRY + "/research-state", INQUIRY + "/contribution"):
            from .resolvent import contribution
            from .world import continuation

            desk = self.workspace.inquiry
            with desk.lock:
                book, revision = desk.book, desk.revision
            try:
                result = continuation(book)
                if self.path.endswith("/contribution"):
                    result = contribution(book, result["research_state"])
                else:
                    result.update(pending(completed(book)))
                return self.send(result, revision=revision)
            except ValueError as error:
                return self.send({"error": str(error)}, 400)
        if self.path == INQUIRY + "/progress":
            return self.send(self.workspace.inquiry.progress())
        if self.path == INQUIRY + "/events":
            return self.send(dict(events=self.workspace.inquiry.events.read()))
        if self.path == INQUIRY + "/export":
            return self.send(self.workspace.inquiry.state()["thread"])
        if self.path == INQUIRY + "/repository":
            return self.send(self.workspace.inquiry.repository())
        path, _, query = self.path.partition("?")
        if path == BOARD:
            return self.send(board_view(self.workspace.inquiry))
        if path == BOARD + "/turn":
            try:
                return self.send(board_turn(self.workspace.inquiry, query))
            except ValueError as error:
                return self.send({"error": str(error)[:800]}, 400)
        if path == INQUIRY + "/file":
            from .portable import pack

            state = self.workspace.inquiry.state()
            if query and query != "revision=" + state["revision"]:
                return self.send({"error": "The inquiry changed. Download again."}, 409)
            if not state["thread"]["turns"]:
                return self.send({"error": "Ask a question before downloading."}, 400)
            return self.send(pack(state["thread"], state["layout"]), revision=state["revision"])
        if self.path in (API, INQUIRY):
            desk = self.workspace.inquiry
            state = self.workspace.workbench.state
            revision = desk.revision if self.path == INQUIRY else state["revision"]
            if self.headers.get("If-None-Match") == f'"{revision}"':
                self.send_response(304)
                self.end_headers()
                return
            if self.path == INQUIRY:
                state = inquiry_view(desk.state(), events=desk.events)
            return self.send(state, revision=state["revision"])
        if self.path == API + "/export":
            return self.send(self.workspace.workbench.export())
        if self.path == API + "/manifest":
            state = self.workspace.workbench.state
            return self.send(json.dumps(state["receipt"]["plan"]["manifest"], indent=2).encode(),
                             revision=state["revision"])
        if self.path == API + "/inquiry/catalog":
            return self.send(dict(most=looking.MOST, lenses={k: dict(name=v["name"], **lens_spec(k))
                                          for k, v in FAMILIES.items()}, solvers=SOLVERS, guide=solver_guide(), bindings=solver_bindings(SOLVERS),
                                  cards={name: dict(asks=card.asks, library=card.library, order=card.order,
                                                    form=f"solvers/{name}.js" in ASSETS, style=f"solvers/{name}.css" in ASSETS)
                                         for name, card in CARDS.items() if name in SOLVERS},
                                  visuals=CATALOG, hosted=getattr(self.workspace, "hosted", False),
                                  settings=self.workspace.inquiry.research is not None,
                                  sharing=hasattr(self.workspace, "shares") and self.workspace.shares.enabled(self.workspace.user)))
        if self.path == API + "/catalog":
            lenses = {k: dict(name=v["name"], number=v["number"], standing=standing(k)["lines"], template=template(k))
                      for k, v in FAMILIES.items()}
            return self.send(dict(version=__version__, lenses=lenses, experiments=experiments(),
                                  solvers={k: kind for k, (_, kind) in BACKENDS.items()},
                                  trusted=[name for name, card in CARDS.items() if card.files]))
        if self.path == API + "/schema":
            return self.send(dict(inquiry=Action.model_json_schema(), layout=Layout.model_json_schema(),
                                  change=Change.model_json_schema(), view=View.model_json_schema(),
                                  manifest=Manifest.model_json_schema()))
        name = self.workspace.home if self.path == "/" else self.path[1:]
        if name in ASSETS:
            return self.send((WEB / name).read_bytes(), mime=ASSETS[name])
        self.send({"error": "Unknown resource"}, 404)

    def do_POST(self):
        if not self.local():
            return self.send({"error": "Access denied"}, 403)
        settings = self.path == API + "/settings" and self.workspace.inquiry.research
        repos = self.path == REPOSITORIES and getattr(self.workspace, "repositories", None)
        sharing = self.path == SHARES and hasattr(self.workspace, "shares")
        if not settings and not repos and not sharing and self.path not in (API, INQUIRY, SYNC, RERUN, RECALL, *FILE_ACTIONS):
            return self.send({"error": "Unknown endpoint"}, 404)
        if self.headers.get_content_type() != "application/json":
            return self.send({"error": "Expected application/json"}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = 128 if self.path in FILE_ACTIONS else 16
            if sharing and not 0 < length <= 4096:
                return self.send({"error": "Expected a small sharing request."}, 413)
            if (settings or repos) and not 0 < length <= 32768:
                return self.send({"error": "Expected up to 32 KiB of settings."}, 413)
            if not 0 < length <= limit * 1024**2:
                return self.send({"error": f"Expected 1 byte to {limit} MiB"}, 413)
            request = json.loads(self.rfile.read(length), object_pairs_hook=unique)
            if repos:
                try:
                    return self.send(repos.update(request))
                except OSError:
                    return self.send({"error": "Could not save this repository connection. Reload settings."}, 400)
            if settings:
                return self.send(settings.apply(request))
            if sharing:
                return self.send(self.workspace.shares.update(self.workspace, request))
            if self.path == SYNC:
                desk = self.workspace.inquiry
                with desk.lock:
                    if request != {"revision": desk.revision}:
                        raise Conflict("Sync requires the current inquiry revision.")
                    if not desk.mirror:
                        raise ValueError("This desk has no connected repository.")
                    desk.mirror.queue()
                    state = desk.state()
                state = inquiry_view(state, events=desk.events)
            elif self.path == INQUIRY + "/import":
                desk = self.workspace.inquiry
                revision = desk.revision
                if self.headers.get("If-Match") != f'"{revision}"':
                    raise Conflict("Import requires the latest quoted inquiry revision in If-Match.")
                state = inquiry_view(desk.import_file(request, revision), events=desk.events)
            elif self.path in FILE_ACTIONS:
                return self.send(verify(request, replay=self.path.endswith("/replay"), events=self.workspace.inquiry.events))
            elif self.path == RECALL:
                desk = self.workspace.inquiry
                with desk.lock:
                    if not isinstance(request, dict) or request.pop("revision", None) != desk.revision:
                        raise Conflict("Read from the current inquiry revision.")
                    revision = desk.revision
                    page = desk.recall(Recall.model_validate(request))
                return self.send(page, revision=revision)
            elif self.path == RERUN:
                return self.send(self._rerun(request))
            elif self.path == INQUIRY:
                desk = self.workspace.inquiry
                state = inquiry_view(desk.update(request), events=desk.events)
                if request.get("action") == "delete" and hasattr(self.workspace, "shares"):
                    self.workspace.shares.withdraw(self.workspace.user, request["thread"])
            else:
                state = self.workspace.workbench.update(request)
        except Unavailable:
            return self.send({"error": "This share is unavailable."}, 404)
        except Conflict as error:
            return self.send({"error": str(error)}, 409)
        except sqlite3.Error:
            return self.send({"error": "Could not save this inquiry. Check local storage."}, 500)
        # A missing solver binary or module is an execution error like any other, never a dropped connection.
        except (ValueError, KeyError, TypeError, ArithmeticError, RecursionError, RuntimeError, OSError, ImportError) as error:
            message = "Check your settings and connection, then try again." if settings else str(error)[:800]
            return self.send({"error": message}, 400)
        self.send(state, revision=state["revision"])

    def _rerun(self, request):
        """Rerun one figure of a saved turn while the reader adjusts its givens. Nothing changes state."""
        if not isinstance(request, dict) or request.keys() - {"thread", "turn", "element", "fixed", "case", "index"}:
            raise ValueError("Expected thread, turn, element and fixed givens")
        book = self.workspace.inquiry.state()["thread"]
        if request.get("thread") != book["id"]:
            raise Conflict("The inquiry changed. Rerun from the current canvas.")
        turn, element, index = (request.get(k, 0) for k in ("turn", "element", "index"))
        if not all(type(n) is int and n >= 0 for n in (turn, element, index)) or turn >= len(book["turns"]):
            raise ValueError("Unknown turn")
        answer = book["turns"][turn]["answer"]
        if not answer or element >= len(answer["elements"]):
            raise ValueError("Unknown figure")
        case, fixed = request.get("case"), request.get("fixed")
        if not isinstance(fixed, dict) or (case is not None and not isinstance(case, str)):
            raise ValueError("Expected fixed givens")
        try:
            with destination(self.workspace.inquiry.events, route="rerun", thread=book["id"], turn=turn + 1):
                return dict(ok=True) | _rerun(book["turns"][turn], element, fixed, case, index, _prefer(book))
        except ValueError as error:
            return dict(ok=False, fixed=fixed, message=str(error)[:800])

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    def server_close(self):
        super().server_close()
        if hasattr(self, "inquiry"):
            if self.inquiry.research:
                self.inquiry.research.providers.cancel()
            if getattr(self, "repositories", None):
                self.repositories.close()
            elif self.inquiry.mirror:
                self.inquiry.mirror.close()
            self.inquiry.db.close()


def serve(port, document=None, *, database=":memory:", responder=None, no_sync=False, repository=None):
    library.lenses()  # A library folder without files stops the desk here, before a question meets it.
    server = Server(("127.0.0.1", port), Handler)
    try:
        # Local databases can be shared, so leave other processes' attempts open.
        server.inquiry = Inquiry(database, responder, monitored=responder is codex_turn, recover=False)
        if isinstance(document, dict) and ("thread" in document or "turns" in document):
            server.inquiry.import_file(document, server.inquiry.revision)
            document = None
        server.workbench = Workbench(document, events=server.inquiry.events)
        server.home = "index.html" if document is None else "experiment.html"
        if not no_sync and str(database) != ":memory:":
            from .sync import Repositories, connect

            connect(server.inquiry, database, repository)
            server.repositories = Repositories(server.inquiry, database)
        return server
    except Exception:
        server.server_close()
        raise


def verify(document, *, replay=False, evidence=False, events="local"):
    from . import portable

    thread, _, report = portable.unpack(document)
    if evidence:
        report["execution"] = [turn_record(t) for t in thread["turns"]]
    if replay:
        report["replay"] = portable.replay(thread, events=events)
    return report


def _read_saved(path):
    if not path.is_dir():
        return read_document(path)
    from .portable import unpack

    document = read_document(path / "inquiry.milfoil")
    if unpack(document)[2]["legacy"]:
        raise ValueError("Expected a portable Milfoil thread folder")
    legacy = read_document(path / "manifest.json").get("version") == "milfoil/thread-folder/v1"
    for relative, expected in build_folder(document, legacy=legacy).items():
        if (path / relative).read_bytes() != expected:
            raise ValueError(f"Thread folder integrity check failed for {relative}")
    return document


def verify_main(argv):
    parser = argparse.ArgumentParser(prog="milfoil verify", description="Verify a saved inquiry without importing it.")
    parser.add_argument("file", type=Path, help="Milfoil inquiry, repository thread folder or legacy inquiry JSON")
    parser.add_argument("--replay", action="store_true", help="Rerun the recorded local calculations and compare receipts")
    parser.add_argument("--evidence", action="store_true", help="List recorded analyses, solver outcomes and derivation sources")
    args = parser.parse_args(argv)
    try:
        report = verify(_read_saved(args.file), replay=args.replay, evidence=args.evidence)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as error:
        parser.exit(2, f"{parser.prog}: {str(error)[:800]}\n")
    print(json.dumps(report, indent=2))
    # A receipt made by another Milfoil that comes out the same is reproduced, though not byte for byte.
    return 0 if all(row["reproduced"] for row in report.get("replay", [])) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="milfoil workbench", description=__doc__)
    parser.add_argument("document", nargs="?", type=Path, help="Saved inquiry, manifest, receipt or sheet")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--attached", action="store_true", help="Leave turns for an attached agent instead of Codex")
    parser.add_argument("--database", type=Path, help="Local SQLite inquiry history")
    sync = parser.add_mutually_exclusive_group()
    sync.add_argument("--repository", metavar="OWNER/REPO", help="Connect this desk to a private GitHub repository")
    sync.add_argument("--no-sync", action="store_true", help="Keep this session local even on a connected desk")
    args = parser.parse_args(argv)
    try:
        db = args.database or Path.home() / ".local" / "share" / "milfoil" / f"desk-{args.port}.sqlite"
        db.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        with serve(args.port, _read_saved(args.document) if args.document else None,
                   database=db, responder=None if args.attached else codex_turn,
                   no_sync=args.no_sync, repository=args.repository) as server:
            print(f"Milfoil · http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
