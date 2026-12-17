"""The one test every lens is held to, and what each has passed.

A lens is great if nine in ten of its forecasts stay within a tighter range than those of every simpler guess, on sources
it has not seen, and luck cannot explain the gap. A fixed hash of its name decides whether a source is held back, which
is about half of them. Everything is chosen on the other half, the strongest guess included, and the half held back is
judged once. A forecast carries the range measured for its equation.
"""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from math import isclose
from operator import gt, lt
from pathlib import Path
from random import Random
from statistics import median

MANY = 10  # Fewer independent sources than this cannot settle anything.
LUCK = .05  # How often luck alone may open a gap that counts.
BASES = {
    "law": "Law of nature",
    "theorem": "Proved, where its assumptions hold",
    "model": "Model",
    "rule": "Rule",
}
_RELATIONS = {"=": lambda a, b: isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), "<": lt, ">": gt}


def shows(outcome, value, relation, other):
    """State one outcome of a lens's own test together with the number that has to bear it out."""
    return dict(name=outcome, value=value, relation=relation, other=other,
                passed=bool(_RELATIONS[relation](value, other)))


def holds(statement, draw, sides, *, settings=48, rtol=1e-9):
    """Compare both sides of an invariant at random settings. The statement seeds them, so runs repeat."""
    source, worst = Random(statement), 0.0
    for _ in range(settings):
        left, right = map(float, sides(draw(source)))
        worst = max(worst, abs(left - right) / max(1, abs(left), abs(right)))
    return dict(name=statement, settings=settings, worst=worst, rtol=rtol, passed=worst <= rtol)


def table(name):
    """Read one small derived data table, keeping its source, locator and retrieval date."""
    record = json.loads(files(__package__).joinpath(f"data/{name}.json").read_text(encoding="utf-8"))
    return record | dict(rows=[dict(zip(record["columns"], row, strict=True)) for row in record["rows"]])


@lru_cache(maxsize=None)
def held_back(source):
    return sha256(str(source).encode()).digest()[0] % 2 == 1


def usual(values, source, average=median):
    """What is usual elsewhere: the average over all other sources that are not held back."""
    return average([value for name, value in values.items() if name != source and not held_back(name)])


def versus(errors, *, rivals, unit, error, source, locator, scope, gives=None, times=None, variants=None):
    """Hold a lens against simpler guesses.

    `errors` maps each independent source to its forecasts. Each forecast lists how far off the lens was and then every
    rival, in one unit. `gives` names the output that was compared, and `times` the factors, numbers or inputs, that turn
    a miss into its unit. Without `times` a miss is a percentage of the value found. When several versions of an
    equation face each other, `variants` maps each measured column to one or more sets of inputs that select it.
    """
    parts = {True: [], False: []}
    for name in errors:
        parts[held_back(name)].append(name)
    single = all(len(cases) == 1 for cases in errors.values())
    study = dict(unit=unit, error=error, source=source, locator=locator, scope=scope, sources=len(errors),
                 cases=unit if single else "forecasts", gives=gives, times=times)
    if variants:
        study["variants"] = variants
    # Even a clean sweep of five could be luck, one time in sixteen.
    if len(errors) < MANY or not parts[False] or 2 ** (1 - len(parts[True])) >= LUCK:
        return study | dict(held_back=dict(sources=len(parts[True])), verdict="untested")
    return study | _judge(errors, rivals, parts[False], parts[True])


def _judge(errors, rivals, chosen_on, judged_on):
    """One set of sources names the strongest rival, the other settles whether the lens beats it."""
    import numpy as np

    def short(value):
        """Three digits, as shown. A gain nobody can see is none."""
        return float(f"{value:.3g}")

    def average(names):
        return np.array([np.mean(errors[name], axis=0) for name in names])

    def within(column):
        """How far off nine in ten forecasts are at most, each source counting the same."""
        misses = sorted((case[column], 1 / len(errors[name])) for name in judged_on for case in errors[name])
        reach = np.cumsum([share for _, share in misses])
        return short(misses[np.searchsorted(reach, .9 * len(judged_on) - 1e-9)][0])

    tried, seen = average(chosen_on).mean(0), average(judged_on)
    best = 1 + int(tried[1:].argmin())
    gaps = seen[:, 0] - seen[:, best]
    # Were both equally good, each source could as well have favored the other by as much.
    flips = np.random.default_rng(0).integers(2, size=(4000, len(gaps))) * 2 - 1
    luck = np.mean(abs(flips @ gaps) >= abs(gaps.sum()) * (1 - 1e-9))
    ranges = dict(zip(("lens", *rivals), map(within, range(len(rivals) + 1))))
    tighter = ranges["lens"] < min(ranges[rival] for rival in rivals)
    verdict = "level" if luck >= LUCK else "behind" if gaps.sum() > 0 else "great" if tighter else "level"
    return dict(rival=rivals[best - 1], tried=dict(zip(("lens", *rivals), map(short, tried))), verdict=verdict,
                held_back=dict(sources=len(judged_on), average=[short(seen[:, i].mean()) for i in (0, best)],
                               luck=short(luck), within=ranges))


def _sentence(study):
    part, unit = study["held_back"], study["unit"]
    if study["verdict"] == "untested":
        return f"Only {part['sources']} of {study['sources']} {unit} are held back, too few to rule out luck."
    start = dict(great="Beats", level="No clear gain over", behind="Does worse than")[study["verdict"]]
    lens, rival = part["within"]["lens"], part["within"][study["rival"]]
    sample = f"held-back {unit}" if "reconstruction" in study or "calibrated" in study else f"{unit} it had not seen"
    text = (f"{start} {study['rival']} on {part['sources']} {sample}. In nine of ten {study['cases']} it was "
            f"at most {lens:.3g} {study['error']}, against {rival:.3g}.")
    if study["verdict"] == "behind" and lens <= rival:
        own, other = part["average"]
        text += f" Its average miss was larger, {own:.3g} against {other:.3g}."
    tightest = min(part["within"], key=part["within"].get)
    if study["verdict"] == "level" and tightest not in ("lens", study["rival"]):
        text += f" With {tightest} it would be {part['within'][tightest]:.3g}."
    if "reconstruction" in study:
        text = f"Reconstruction from {study['reconstruction']}. " + text
        if "forecast" in study:
            text += f" The original forecast alone scored {study['forecast']['verdict']}."
    if "calibrated" in study:
        text = f"One choice ahead using {study['calibrated']}. " + text
        text += f" The opening forecast alone scored {study['opening']['verdict']}."
    return text


def _grade(studies):
    verdicts = {study["verdict"] for study in studies} - {"untested"}
    if not verdicts:
        return "untested"
    return "behind" if "behind" in verdicts else "great" if verdicts == {"great"} else "level"


def _ranges(studies):
    for study in studies:
        if not study["gives"] or study["verdict"] == "untested":
            continue
        result = study["held_back"]
        for column, inputs in study.get("variants", {"lens": {}}).items():
            within = result["within"][column]
            # A miss as large as the value itself sets no upper end.
            if study["times"] or within < 100:
                span = dict(output=study["gives"], within=within, times=study["times"],
                            on=f"{result['sources']} {study['unit']}")
                for condition in inputs if isinstance(inputs, list) else [inputs]:
                    yield span | {"when": condition} if condition else span


def measure(name):
    """Compare a lens with its data again and keep the grade, what it rests on and the ranges for its forecasts."""
    from . import model

    module = model(name)
    studies = module.evidence() if hasattr(module, "evidence") else []
    return dict(grade=_grade(studies),
                lines=[f"{BASES[module.SPEC['basis']]}.",
                       *(map(_sentence, studies) if studies else [f"Not yet compared with measurements. {module.UNTESTED}"])],
                ranges=list(_ranges(studies)))


@lru_cache(maxsize=1)
def _standings():
    return json.loads(files(__package__).joinpath("standing.json").read_text(encoding="utf-8"))


def standing(name):
    """What a lens has passed, as last measured. A test repeats the measurement."""
    return _standings()[name]


def main():
    """Measure every lens again and rewrite the stored standings."""
    from . import MODELS

    path = Path(__file__).with_name("standing.json")
    path.write_text(json.dumps({name: measure(name) for name in MODELS}, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
