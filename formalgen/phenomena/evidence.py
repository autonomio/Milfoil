"""The bar every lens is held to, and what each has passed.

Own test: the equation can return both outcomes of the lens's distinguishing test.
Invariants: both sides of each stated invariant agree at random settings.
Evidence: one error per independent source, for the lens and for its simplest rival. A fixed hash of the
source name holds back half of them. Choices use the other half, and only the held-back half is judged.
"""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from math import isclose
from operator import gt, lt
from pathlib import Path
from random import Random

MANY = 10  # Fewer independent sources than this cannot settle anything.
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


def held_back(source):
    return sha256(str(source).encode()).digest()[0] % 2 == 1


def versus(errors, *, rival, unit, error, source, locator, scope):
    """Judge whether a lens comes closer to the data than its simplest rival.

    `errors` maps each independent source to its two errors, (lens, rival), in the same unit.
    """
    import numpy as np

    def short(value):
        return float(f"{value:.6g}")

    def score(names):
        lens, other = np.array([errors[n] for n in names], float).T
        picks = np.random.default_rng(0).integers(len(names), size=(4000, len(names)))
        low, high = np.quantile((lens - other)[picks].mean(1), (0.025, 0.975))
        return dict(sources=len(names), lens=short(lens.mean()), rival=short(other.mean()),
                    closer=short(np.mean(lens < other)), gap_95=[short(low), short(high)])

    parts = {True: [], False: []}
    for name in errors:
        parts[held_back(name)].append(name)
    record = dict(rival=rival, unit=unit, error=error, source=source, locator=locator, scope=scope,
                  sources=len(errors), chosen_on=None, held_back=None, agree=None, verdict="too few")
    if len(errors) < MANY or min(map(len, parts.values())) < 2:
        return record
    record.update(chosen_on=score(parts[False]), held_back=score(parts[True]))
    record["verdict"] = _verdict(*record["held_back"]["gap_95"])
    # Which half is held back is an accident. Draw other halves and see how often they say the same.
    rng, size = np.random.default_rng(1), len(parts[True])
    gaps = np.array([lens - other for lens, other in errors.values()], float)
    halves = rng.permuted(np.tile(gaps, (400, 1)), axis=1)[:, :size]
    weights = rng.multinomial(size, np.full(size, 1 / size), size=2000) / size
    ranges = np.quantile(halves @ weights.T, (0.025, 0.975), axis=1).T
    record["agree"] = short(np.mean([_verdict(*pair) == record["verdict"] for pair in ranges]))
    return record


def _verdict(low, high):
    return "better" if high < 0 else "worse" if low > 0 else "unclear"


def _sentence(study):
    n, unit, rival = study["sources"], study["unit"], study["rival"]
    if study["verdict"] == "too few":
        return f"Only {n} {unit} so far, too few to judge."
    part = study["held_back"]
    start = {"better": "Beats", "worse": "Worse than", "unclear": "Not clearly better than"}[study["verdict"]]
    against = 100 * (1 - study["agree"])
    close = f" A close call, {against:.0f} % of other halves would have said otherwise." if against > 100 / 3 else ""
    return (f"{start} {rival}, on {part['sources']} {unit} held back: "
            f"{part['lens']:.3g} against {part['rival']:.3g} {study['error']}.{close}")


def _grade(studies):
    verdicts = {study["verdict"] for study in studies} - {"too few"}
    if not verdicts:
        return "untested"
    if "better" in verdicts:
        return "holds up" if len(verdicts) == 1 else "mixed"
    return "falls short" if "worse" in verdicts else "unclear"


def measure(name):
    """Run everything a lens states about itself and keep the outcome."""
    from . import model

    module = model(name)
    tests, laws = module.own_test(), module.invariants()
    studies = module.evidence() if hasattr(module, "evidence") else []
    held = sum(law["passed"] for law in laws)
    shown = all(test["passed"] for test in tests)
    basis = module.SPEC["basis"]
    return dict(grade=_grade(studies), basis=basis, own_test=shown, invariants=dict(hold=held, stated=len(laws)),
                lines=[f"{BASES[basis]}. {'Passes' if shown else 'Fails'} its own test, {held} of {len(laws)} invariants hold.",
                       *(map(_sentence, studies) if studies else [f"Not yet compared with measurements. {module.UNTESTED}"])])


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
