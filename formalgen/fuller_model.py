"""Code an agent writes beside the small model, for what one formula cannot hold, or input in a solver's own plain shape
that is parsed and never evaluated. A solver's card says how to write it and how to read its answer.

It works out the same result as the small model and runs in a process of its own. Its answer comes first.
When the small model does not allow that answer, the two are shown as undecided until one of them is corrected.
"""

import ast
from dataclasses import replace
from functools import cache
import json
import math
import os
from pathlib import Path
import signal
import site
import subprocess
import sys
import tempfile

import numpy as np

from .fuller_run import check
from .small_model import DRAWS, SEED, Model, _name, _object, _quantity, between, label, show
from .solver_minimums import _odds, _steered, _tidied
from .solvers import card


# Reaching either limit is an error, so it never changes an answer.
SECONDS, MEMORY = 240, 3 << 30
# The process loads this package from where this one does, and nothing else of this process.
_START = f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); from formalgen.fuller_run import main; main()"


def _extra(spec, m):
    """What the code needs beside the small model's quantities, in the same format."""
    rows, extra = spec.get("quantities", {}), {}
    if not isinstance(rows, dict) or len(rows) > 12:
        raise ValueError("Add up to 12 quantities to the code")
    for name in sorted(rows):  # A file that sorts its keys must repeat the same draws.
        row = _quantity(_name(name), _object(rows[name], name, ("low", "high"), ("unit", "best")))
        known = m.quantities.get(name)
        if name == m.result or known and (known["low"], known["high"]) != (row["low"], row["high"]):
            raise ValueError(f"{name} is already in the model. Leave it out of the code's quantities")
        if not known:
            extra[name] = row
    return extra


def sent(solver, spec):
    """What was sent beside the model: the solver's plain input, which is never evaluated, or code."""
    plain = card(solver).code.plain
    return plain.field if plain and isinstance(spec, dict) and plain.field in spec else "code"


def _job(solver, spec, m):
    """Check what was sent against the small model and write down what its process needs. Nothing runs yet."""
    code, field = card(solver).code, sent(solver, spec)
    _object(spec, f"fuller.{solver}", (field,), code.fields)
    quantities = m.quantities | _extra(spec, m)
    if field == "code":
        nodes = list(ast.walk(check(spec["code"], solver, quantities, m.result)))
        names = [node for node in nodes if isinstance(node, ast.Name)]
        read, given = ({node.id for node in names if isinstance(node.ctx, kind)} for kind in (ast.Load, ast.Store))
    else:
        nodes, read, given = [], set(code.plain.reads(spec[field], quantities)), set()
    for name, row in quantities.items():
        if row["each_time"] and name in read - given:
            raise ValueError(f"{name} differs each time, but a quantity keeps one value through the code. Draw it where it is used"
                             if field == "code" else f"{name} differs each time, but a quantity keeps one value through a run. Leave it out of {field}")
    used = {name: row for name, row in quantities.items() if name in read and not row["each_time"]}
    fixed = {name: row["low"] for name, row in used.items() if row["low"] == row["high"]}
    job = {"solver": solver, field: spec[field], "known": list(quantities), "result": m.result, "fixed": fixed}
    return code.prepare(spec, m, job, nodes, {name: row for name, row in used.items() if name not in fixed})


def describe(fuller, m):
    """Check every solver's code. Give what it adds to the small model: quantities, and the results it learns from."""
    extra, notes = {}, []
    for solver, spec in fuller.items():
        _job(solver, spec, m)
        extra |= _extra(spec, m)
        for name, values in spec.get("data", {}).items():
            flat = np.ravel(values).tolist()
            shown = ", ".join(map(show, flat)) if len(flat) <= 12 else f"{len(flat):,} values from {show(min(flat))} to {show(max(flat))}"
            notes.append(f"Reported {label(name)}: {shown}")
    return extra, notes


@cache
def _compiled():
    """One folder for compiled models, shared by the code this process starts and gone when it ends."""
    return tempfile.TemporaryDirectory(prefix="milfoil-")


def _memory(pid):
    """What a process holds now, in bytes."""
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        shown = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return int(shown or 0) * 1024


def _isolated(job):
    """Run a job in a process of its own, with none of this one's settings, keys or files."""
    what = sent(job["solver"], job)  # The job keeps what was sent under its own name: code, or the solver's plain input.
    with tempfile.TemporaryDirectory(prefix="milfoil-") as box:
        # A repeat uses models compiled earlier. Fast maths would round those differently, so it stays off.
        env = dict(PATH="/usr/bin:/bin", HOME=box, TMPDIR=box, LANG="C.UTF-8", PYTHONUSERBASE=site.getuserbase(),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTENSOR_FLAGS=f"base_compiledir={_compiled().name},numba__fastmath=False,openmp=False")
        process = subprocess.Popen([sys.executable, "-B", "-P", "-c", _START], cwd=box, env=env, text=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        given, heavy = json.dumps(job | dict(seconds=SECONDS)), False
        try:
            while True:
                try:
                    out, problem = process.communicate(given, timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    given, heavy = None, heavy or _memory(process.pid) > MEMORY
                    if heavy:
                        os.killpg(process.pid, signal.SIGKILL)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    if heavy:
        raise ValueError(f"The {what} needed more than {MEMORY >> 30} GB of memory. Keep fewer or shorter lists")
    if process.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
        raise ValueError(f"The {what} was stopped after {SECONDS} seconds of computing. Cover less time, or learn fewer unknowns")
    if process.returncode:
        raise ValueError(f"The {what} could not run. {problem.strip()[-300:]}")
    got = json.loads(out)
    if "error" in got:
        raise ValueError(got["error"])
    return got


def _chance(m, results):
    """Whether each run only says yes or no, so that the average is the chance the claim is about."""
    whole = 100.0 if m.given_unit in ("%", "percent") else 1.0
    return 0 < m.limit < whole and set(np.unique(results)) <= {0.0, whole}


def _luck(results, count=None):
    """How far luck alone could move an average or middle of this many results. Past about 1e154 the squares in a spread
    overflow, so there it is the spread of the results over their largest size, times that size. A spread that is still
    not a number, as from a result with no end, is infinite: luck alone could move it anywhere."""
    with np.errstate(over="ignore", invalid="ignore"):
        spread = float(results.std())
    if not math.isfinite(spread):
        size = float(np.max(np.abs(results))) if np.size(results) else 0.0
        spread = size * float((results / size).std()) if 0 < size < math.inf else math.inf
        spread = spread if math.isfinite(spread) else math.inf
    return 3 * 1.25 * spread / math.sqrt(max(1, count or len(results)))


def _settled_chance(m, results, parts, count=None):
    """The verdict on a chance. It must hold on average, clear of luck, and in every part of the runs."""
    average = float(results.mean())
    if abs(average - m.limit) <= _luck(results, count):
        return "inconclusive"
    held = [bool(m.holds(part)) for part in (average, *parts)]
    return "supported" if all(held) else "inconclusive" if any(held) else "counterexample"


def _allowed(m, results, chance):
    """What the small model allows, and whether the code's typical result lies outside it."""
    small = m.average(m.draws, np.random.default_rng(SEED)) if m.occasions > 1 else np.broadcast_to(m.at(m.draws), DRAWS)
    low, high = map(float, np.nanquantile(small, [0.025, 0.975]))
    typical = float(results.mean() if chance else np.median(results))
    slack = _luck(results) + 0.01 * m.scale
    # Where luck could move the code's result anywhere, nothing says it agrees with the formula.
    outside = not math.isfinite(slack) or not low - slack <= typical <= high + slack
    if outside and low == high and not chance:  # A small model without any range is one number. The code's own range need only include it.
        first, last = np.quantile(results, [0.025, 0.975])
        outside = not math.isfinite(slack) or not first - slack <= low <= last + slack
    return dict(allowed=[low, high], typical=typical, outside=bool(outside)), float(np.nanmean(small))


def work_out(solver, claim):
    """Run the code for a solver and read its answer."""
    model = Model(claim.parameters["model"])
    m = model.decided()
    spec = claim.parameters["fuller"][solver]
    job, what = _job(solver, spec, m), sent(solver, spec)
    try:
        return model, m, *card(solver).code.read(model, m, job, _isolated(job))
    except ValueError as error:
        raise ValueError(f"The {solver} {what} failed. {str(error).rstrip('.')}. Correct it, or leave it out if it failed before") from None


def beside(small, found):
    """Put what the code found before what the small model found."""
    (model, m, status, says, details, results, chance), code = found, card(small.solver).code
    alone = next((small.details[key] for key in code.odds if key in small.details), None)
    if results is not None:
        compared, average = _allowed(m, results, chance)
        details |= compared
        says += f" The formula alone gives {show(average, 3) + m.suffix if chance else _odds(alone)}"
        if compared["outside"]:
            low, high = compared["allowed"]
            says += f", from {between(low, high, 'to') if low < high else show(low)}{m.suffix}. The two disagree, so this counts as undecided"
            status = "inconclusive"
        says += "."
        if code.remark:
            says += code.remark(m, details)
        if "choices" in small.details and not compared["outside"]:
            says += " " + _steered(model, small.details["choices"], "By the formula")
    # The form draws what the code found. The small model keeps its numbers here: a drawing of its own would only double
    # what every answer carries.
    kept = {key: value for key, value in small.details.items() if key != "shows"}
    return replace(small, status=status, details=dict(says=says, **_tidied(details), small=dict(status=small.status, **kept)),
                   limitations=code.limits)
