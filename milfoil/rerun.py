"""Rerun a saved experiment with other givens. The turn, its receipts and its answer never change."""

from copy import deepcopy
from math import floor, isfinite, log10
import re

from formalgen import phenomena
from formalgen.phenomena import FAMILIES

from . import presentation

# Values a lens counts in whole numbers. Anything else steps continuously.
_COUNTS = re.compile(r"\b(count|individuals|people|cycles|iterations|nodes?|lineages|generations|symbols|edges?"
                     r"|adopters|neighbou?rs|times|seeds|steps|states|number|degree|integer|offspring|agents"
                     r"|servers|seats|items)\b")
_SHARES = re.compile(r"\b(probability|fraction)\b|^share of")
_GIVENS = 24
_POINT = re.compile(r"Point (\d+), case [^,]+, model (\w+): (.+)", re.S)


def _number(v):
    return type(v) in (int, float) and isfinite(v)


def request(saved, fixed):
    """The saved request with some fixed inputs changed and its solver claims left out."""
    document = saved.get("document") or {}
    held = document.get("fixed") or {}
    if saved.get("operation") != "experiment" or not fixed or len(fixed) > len(held):
        raise ValueError("Nothing to rerun")
    changed = {}
    for key, v in fixed.items():
        if key not in held or not _number(held[key]):
            raise ValueError(f"This experiment does not hold {key} fixed")
        if not _number(v):
            raise ValueError(f"Give {presentation.label(key)} as a finite number")
        # Whole-number inputs stay whole, so a count reruns as a count.
        changed[key] = int(v) if type(held[key]) is int and float(v).is_integer() else v
    rerun = deepcopy(saved)
    rerun["document"]["fixed"] = held | changed
    # A rerun is a quick calculation. Solver verdicts belong to saved turns.
    rerun["document"]["claims"] = []
    return rerun


def _inline(unit):
    """The part of a unit to print beside a value: L/s, N s/m or m/s, but not 'share of the stock lost'."""
    if " " not in unit:
        return unit
    kept = []
    for token in unit.split():
        if re.search(r"[A-Za-z]{4,}", token):
            break
        kept.append(token)
    return " ".join(kept)


def _nice(x):
    power = 10 ** floor(log10(x))
    return next(m * power for m in (1, 2, 5, 10) if x <= m * power * (1 + 1e-9))


def _examples(plan):
    """Each lens's own example value for the inputs an experiment feeds it."""
    found = {}
    for node in plan.get("nodes", []):
        example = phenomena.model(node["model"]).SPEC.get("example", {})
        for name, key in node["external"].items():
            if _number(example.get(name)):
                found.setdefault(key, example[name])
    return found


def _adjust(v, unit, shown, example=None):
    """A step of about a twentieth of the value, on round numbers of the unit the reader sees."""
    share = bool(_SHARES.search(unit)) and "/" not in unit
    # A value of zero takes its scale from the lens's example instead.
    size = abs(presentation.value(v or example or 0, shown))
    step = 1 if unit == "K" else _nice(size / 20) if size else .05 if share else 1
    step /= shown["scale"]
    whole = type(v) is int and bool(_COUNTS.search(unit))
    if whole:
        step = max(1, round(step))
    low = 0 if v >= 0 and "signed" not in unit else None
    high = 1 if share else None
    return dict(step=step, min=low, max=high, whole=whole)


def refusal(message, receipt, prefer=None):
    """An engine refusal in the reader's words: where the sweep left the lens, then the lens's own domain."""
    found = _POINT.fullmatch(message or "")
    if not found:
        return message or "The engine could not run these givens."
    point, lens, domain = found.groups()
    units = receipt["plan"]["inputs"]
    row = next((r for r in receipt["result"]["rows"] if r["index"] == int(point)), None)
    where = "" if row is None else " at " + ", ".join(
        presentation.label(k).replace(".", " ") + " " +
        presentation.text(v, presentation.axis(units.get(k, ""), [v], prefer), compact=True)
        for k, v in row["controls"].items())
    return f"Outside the {FAMILIES[lens]['name'] if lens in FAMILIES else lens} lens{where}. {domain}"


def adjustable(saved):
    """The givens a reader can change: the numbers an experiment held fixed, as many as the figure lists."""
    held = (saved.get("document") or {}).get("fixed") or {}
    return [key for key, v in held.items() if _number(v)][:_GIVENS]


def givens(saved, receipt, prefer=None):
    """What an experiment held fixed, in the reader's units, and how to adjust each value."""
    units, examples = receipt["plan"]["inputs"], _examples(receipt["plan"])
    held, found = (saved.get("document") or {}).get("fixed") or {}, []
    for key in adjustable(saved):
        v = held[key]
        unit = units.get(key, "")
        shown = presentation.axis(unit, [v], prefer)
        found.append(dict(key=key, label=presentation.label(key).replace(".", " "), value=v, unit=unit,
                          shown=shown | dict(unit=_inline(shown["unit"])), **_adjust(v, unit, shown, examples.get(key))))
    return found
