"""Rerun a saved experiment with other givens. The turn, its receipts and its answer never change."""

from copy import deepcopy
from fractions import Fraction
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


def _single(spec):
    """The value of a control that takes only one, as a number, else None."""
    if isinstance(spec, list) and len(spec) == 1:
        value = spec[0]
    elif isinstance(spec, dict) and spec.get("count") == 1:
        value = spec.get("start")
    else:
        return None
    if type(value) is str:
        try:
            value = float(Fraction(value.strip()))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    return value if _number(value) else None


def held(saved):
    """Every input an experiment holds at one value: each control that takes one value, then each fixed number.
    The question's own rates are often written as such controls, so they rerun like fixed inputs."""
    document = saved.get("document") or {}
    found = {}
    for key, spec in (document.get("controls") or {}).items():
        if (value := _single(spec)) is not None:
            found[key] = value
    for key, value in (document.get("fixed") or {}).items():
        if _number(value):
            found.setdefault(key, value)
    return found


def request(saved, fixed):
    """The saved request with some held inputs changed and its solver claims left out."""
    document = saved.get("document") or {}
    values = held(saved)
    if saved.get("operation") != "experiment" or not fixed or len(fixed) > len(values):
        raise ValueError("Nothing to rerun")
    changed = {}
    for key, v in fixed.items():
        if key not in values:
            raise ValueError(f"This experiment does not hold {key} fixed")
        if not _number(v):
            raise ValueError(f"Give {presentation.label(key)} as a finite number")
        # Whole-number inputs stay whole, so a count reruns as a count.
        changed[key] = int(v) if type(values[key]) is int and float(v).is_integer() else v
    rerun = deepcopy(saved)
    kept = document.get("fixed") or {}
    rerun["document"]["fixed"] = kept | {k: v for k, v in changed.items() if k in kept}
    for key, v in changed.items():
        if key not in kept:
            rerun["document"]["controls"][key] = [v]
    # A rerun is a quick calculation. Solver verdicts belong to saved turns.
    rerun["document"]["claims"] = []
    return rerun


def _inline(unit):
    """The part of a unit to print beside a value: L/s, N s/m or m/s, but not 'share of the stock lost'.
    A bare rate such as 1/s prints as per s, because 0 1/s reads as 01/s."""
    kept = []
    for token in unit.split():
        if re.search(r"[A-Za-z]{4,}", token):
            break
        kept.append(token)
    text = " ".join(kept) if " " in unit else unit
    return "per " + text[2:] if re.fullmatch(r"1/[^\s/]+", text) else text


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


def refusal(message, receipt, prefer=None, fixed=None, terms={}):
    """An engine refusal in the reader's words: where the sweep left the lens, then the lens's own domain.
    The place is the setting along the sweep. Givens held at one value, changed or not, are the same everywhere."""
    found = _POINT.fullmatch(message or "")
    if not found:
        return message or "The engine could not run these givens."
    point, lens, domain = found.groups()
    units, rows = receipt["plan"]["inputs"], receipt["result"]["rows"]
    row = next((r for r in rows if r["index"] == int(point)), None)
    where = ""
    if row is not None:
        controls = row["controls"] | {k: v for k, v in (fixed or {}).items() if k in row["controls"]}
        moving = [k for k in controls if len({r["controls"][k] for r in rows}) > 1] or list(controls)
        where = " at " + ", ".join(
            presentation.label(k, terms.get(k)).replace(".", " ") + " " +
            presentation.text(controls[k], presentation.axis(units.get(k, ""), [controls[k]], prefer, terms.get(k)), compact=True)
            for k in moving)
    return f"Outside the {FAMILIES[lens]['name'] if lens in FAMILIES else lens} lens{where}. {domain}"


def adjustable(saved):
    """The givens a reader can change: the numbers an experiment held at one value, as many as the figure lists."""
    return list(held(saved))[:_GIVENS]


def givens(saved, receipt, prefer=None, terms={}):
    """What an experiment held fixed, in the reader's units, and how to adjust each value."""
    units, examples = receipt["plan"]["inputs"], _examples(receipt["plan"])
    values, found = held(saved), []
    for key in adjustable(saved):
        v = values[key]
        unit = units.get(key, "")
        term = terms.get(key)
        # A figure in the topic's words leaves out what was set to nothing and has no meaning there.
        if terms and not term and not v:
            continue
        shown = presentation.axis(unit, [v], prefer, term)
        found.append(dict(key=key, label=presentation.label(key, term).replace(".", " "), value=v, unit=unit,
                          shown=shown if term else shown | dict(unit=_inline(shown["unit"])),
                          **_adjust(v, unit, shown, examples.get(key))))
    return found
