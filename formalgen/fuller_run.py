"""Runs one fuller model in a process of its own. The job comes in as JSON on standard input, the answer leaves on standard output.

The code may use only the modelling words below, and all of it is checked before any of it runs. Limits count steps,
never seconds, so a repeat gives the same answer. The desk imports this file to check code, so solvers load only when used.
"""

import ast
from functools import reduce
import json
import math
import operator
import sys


SEED = 2027
STEPS = 200_000  # For one run. A SimPy event counts as ten, which is about what it costs.
EVENT = 10

_PYTHON = {"abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range", "reversed", "round",
           "set", "sorted", "sum", "tuple", "zip"}
_MATHS = {"ceil", "cos", "exp", "floor", "log", "mean", "pi", "sin", "sqrt"}
_RESOURCES = {"Container", "Interrupt", "PreemptiveResource", "PriorityResource", "Resource", "Store"}
_UNKNOWNS = {"Bernoulli", "Beta", "BetaBinomial", "Binomial", "Deterministic", "Exponential", "Gamma", "HalfCauchy", "HalfNormal",
             "LogNormal", "NegativeBinomial", "Normal", "Poisson", "StudentT", "Uniform"}
WORDS = {
    "simpy": _PYTHON | _MATHS | _RESOURCES | {"binomial", "chance", "choice", "env", "exponential", "gamma", "lognormal", "normal",
                                              "poisson", "uniform"},
    "pymc": _PYTHON | _MATHS | _UNKNOWNS | {"arange", "cumsum", "data", "dot", "logit", "ones", "sigmoid", "stack", "where", "zeros"},
}
_LISTS = {"append", "clear", "copy", "count", "extend", "get", "index", "insert", "items", "keys", "pop", "remove", "reverse", "sort", "values"}
PARTS = {  # What may follow a dot.
    "simpy": _LISTS | {"all_of", "any_of", "capacity", "cause", "event", "interrupt", "is_alive", "level", "now", "process", "processed",
                       "put", "queue", "release", "request", "run", "succeed", "timeout", "triggered", "users", "value"},
    "pymc": _LISTS | {"T", "max", "mean", "min", "shape", "size", "std", "sum"},
}
KEYS = {  # Arguments that may be named.
    "simpy": {"capacity", "default", "init", "preempt", "priority", "reverse", "start", "until"},
    "pymc": {"alpha", "axis", "beta", "lam", "logit_p", "lower", "mu", "n", "nu", "observed", "p", "scale", "shape", "sigma", "start", "upper"},
}
_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Expr, ast.Break,
    ast.Continue, ast.Pass, ast.Global, ast.Nonlocal, ast.BoolOp, ast.And, ast.Or, ast.Not, ast.UnaryOp, ast.USub, ast.UAdd, ast.BinOp, ast.Add,
    ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.In, ast.NotIn,
    ast.Is, ast.IsNot, ast.IfExp, ast.Call, ast.keyword, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.Attribute, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension)
_ONLY = {"simpy": (ast.With, ast.withitem, ast.Yield, ast.YieldFrom, ast.BitOr, ast.BitAnd, ast.Try, ast.ExceptHandler), "pymc": ()}


class Stopped(BaseException):
    """The step limit. Not an Exception, so a model cannot catch it."""


def _names(node):
    """The names one part of the code uses or gives."""
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return node.names
    name = {ast.Name: "id", ast.arg: "arg", ast.FunctionDef: "name", ast.ExceptHandler: "name"}.get(type(node))
    return [getattr(node, name)] if name and getattr(node, name) else []


def _problem(node, solver, words, own):
    """What is wrong with one part of the code, if anything."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return "leave imports out. What you need is ready under its plain name"
    if not isinstance(node, _NODES + _ONLY[solver]):
        return f"{type(node).__name__} is not available"
    for name in _names(node):
        if name.startswith("_") or name not in words | own:
            return f"{name} is not available. Ready are {', '.join(sorted(words, key=str.lower))}"
    if isinstance(node, ast.FunctionDef) and node.decorator_list:
        return "decorators are not available"
    if isinstance(node, ast.ExceptHandler) and (not isinstance(node.type, ast.Name) or node.type.id != "Interrupt" or "Interrupt" in own):
        return "except works with Interrupt only"
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id not in words | own:
            whole = f"{node.value.id}.{node.attr}"
            return f"write {node.attr} instead of {whole}" if node.attr in words else f"{whole} is not available"
        if node.attr not in PARTS[solver] or not isinstance(node.ctx, ast.Load):
            return f".{node.attr} is not available"
    if isinstance(node, ast.Call):
        if not isinstance(node.func, (ast.Name, ast.Attribute)):
            return "call a function by its name"
        for key in node.keywords:
            if key.arg not in KEYS[solver] | own:
                return f"{key.arg or '**'} is not an argument that can be named"
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float, bool, str, type(None)):
            return "that kind of value is not available"
        if type(node.value) in (int, float) and not abs(node.value) < 1e15:
            return "numbers stop at 1e15. Choose a larger unit"
        if isinstance(node.value, str) and not (len(node.value) <= 60 and all(c.isalnum() or c in " _-.,'()/&+:" for c in node.value)):
            return "text can only be a short name in plain letters"
    return None


def _depth(root):
    """How deeply the code is nested. Python 3.12 and 3.13 crash while compiling about 20 of these blocks inside each other."""
    blocks = ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.With, ast.Try
    deepest, todo = 0, [(root, 1)]
    while todo:
        node, depth = todo.pop()
        deepest = max(deepest, depth)
        todo += ((child, depth + (6 if isinstance(child, blocks) else 1)) for child in ast.iter_child_nodes(node))
    return deepest


def check(code, solver, known, result):
    """Refuse everything but the modelling words. Nothing in the code is executed. Returns it as a tree."""
    if not isinstance(code, str) or not code.strip() or len(code) > 8000:
        raise ValueError("Write code of 1 to 8,000 characters")
    try:
        root = ast.parse(code, "the code")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise ValueError(f"Python cannot read the code: {error}") from None
    if _depth(root) > 60:
        raise ValueError("The code is nested too deeply. Use more lines or a function")
    # A line of plain text is a note to the reader, and does nothing.
    notes = {id(node.value) for node in ast.walk(root) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    nodes = [node for node in ast.walk(root) if id(node) not in notes]
    own = {name for node in nodes if not isinstance(node, ast.Name) or isinstance(node.ctx, ast.Store) for name in _names(node)}
    words = WORDS[solver] | set(known)
    for node in nodes:
        if problem := _problem(node, solver, words, own):
            raise ValueError(f"Line {getattr(node, 'lineno', 1)}: {problem}")
    if result not in own:
        raise ValueError(f"The code never sets {result}, which the claim is about. Set it on the last line")
    try:
        compile(root, "the code", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise ValueError(f"Python cannot read the code: {error}") from None
    return root


class _Rewrite(ast.NodeTransformer):
    """Count a step for every call and every pass, and compare numbers the way people do."""

    def __init__(self, solver):
        self.solver = solver

    @staticmethod
    def _call(name, node, *arguments):
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), list(arguments), []), node)

    def _counted(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.copy_location(ast.Expr(self._call("_step", node.body[0])), node.body[0]))
        return node

    visit_FunctionDef = visit_For = visit_While = _counted

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.ifs.insert(0, self._call("_step", node.target))
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if self.solver == "pymc":  # There a comparison is part of the model.
            return node
        kinds = ast.Tuple([ast.Constant(type(kind).__name__) for kind in node.ops], ast.Load())
        return self._call("_compare", node, kinds, node.left, *node.comparators)


_ORDER = {"Lt": operator.lt, "LtE": operator.le, "Gt": operator.gt, "GtE": operator.ge, "Eq": operator.eq, "NotEq": operator.ne}
_OTHER = {"Is": operator.is_, "IsNot": operator.is_not, "In": lambda a, b: a in b, "NotIn": lambda a, b: a not in b}


def compare(kinds, *parts):
    """Compare as people do. A gap below a billionth is rounding, so 2.60 less four cuts of 0.05 equals 2.40."""
    for kind, a, b in zip(kinds, parts, parts[1:]):
        if kind in _OTHER:
            held = _OTHER[kind](a, b)
        elif type(a) in (int, float) and type(b) in (int, float) and (a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b)) + 1e-12):
            held = kind in ("LtE", "GtE", "Eq")
        else:
            held = _ORDER[kind](a, b)
        if not held:
            return False
    return True


def _compiled(job):
    root = check(job["code"], job["solver"], job["known"], job["result"])
    return compile(ast.fix_missing_locations(_Rewrite(job["solver"]).visit(root)), "model", "exec", dont_inherit=True)


def _counter():
    left = STEPS

    def step(cost=1):
        nonlocal left
        left -= cost
        if left < 0:
            raise Stopped
        return True
    return step


def _reason(error):
    """What went wrong and on which line of the model."""
    while error.__cause__ is not None:  # SimPy raises a copy of what went wrong inside a process.
        error = error.__cause__
    line, trace = None, error.__traceback__
    while trace:
        line, trace = trace.tb_lineno if trace.tb_frame.f_code.co_filename == "model" else line, trace.tb_next
    return f"{f'Line {line}: ' if line else ''}{type(error).__name__}: {str(error)[:300]}"


def _mean(values):
    """An average. A run in which nothing happened has none."""
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def _luck(r):
    """Random draws, all from one run's own generator."""
    return dict(
        exponential=lambda mean: float(r.exponential(mean)), uniform=lambda low, high: float(r.uniform(low, high)),
        normal=lambda mean, sd: float(r.normal(mean, sd)), lognormal=lambda mean, sd: float(r.lognormal(mean, sd)),
        gamma=lambda shape, scale: float(r.gamma(shape, scale)), poisson=lambda mean: int(r.poisson(mean)),
        binomial=lambda n, p: int(r.binomial(n, p)), chance=lambda p: bool(r.random() < p), choice=lambda items: items[int(r.integers(len(items)))])


def play(job):
    """Play the code out once for each set of drawn values."""
    import builtins
    import numpy as np
    import simpy

    class World(simpy.Environment):
        def step(self):
            step(EVENT)
            super().step()

    code, results = _compiled(job), []
    ready = {name: getattr(module, name) for module, names in ((builtins, _PYTHON), (math, _MATHS - {"mean"}), (simpy, _RESOURCES)) for name in names}
    for run, seed in enumerate(np.random.SeedSequence(SEED).spawn(job["runs"])):
        step = _counter()
        space = {"__builtins__": {}, "_step": step, "_compare": compare, "mean": _mean, "env": World()} | ready | _luck(np.random.default_rng(seed))
        space |= job["fixed"] | {name: values[run] for name, values in job["drawn"].items()}
        try:
            exec(code, space)
        except Stopped:
            return dict(error=f"Stopped after {STEPS:,} steps in run {run + 1:,}. Cover less time, or look for a loop that never waits or ends")
        value = space.get(job["result"])
        if type(value) not in (int, float, bool):
            return dict(error=f"{job['result']} must end as one number, set outside any function")
        results.append(float(value) if math.isfinite(value) else None)
    return dict(results=results)


def learn(job):
    """Learn the unknowns from the reported results, and draw what was not seen yet from what they leave."""
    import builtins
    import logging
    import arviz as az
    import numpy as np
    import pymc as pm
    from pymc.model.transform.basic import prune_vars_detached_from_observed
    import pytensor.tensor as pt

    logging.disable(logging.CRITICAL)

    def whole(values):
        return pt.stack(values) if isinstance(values, (list, tuple)) else values

    def extreme(pair, every):
        return lambda first, *rest: reduce(pair, rest, first) if rest else every(whole(first))

    def normal(name, mu=0.0, sigma=1.0, observed=None, shape=None):
        """A bell curve. With an unknown spread it is written as an offset, which means the same and samples far better."""
        if observed is not None or pt.as_tensor(sigma).owner is None:
            return pm.Normal(name, mu, sigma, observed=observed, shape=shape)
        size = shape if shape is not None else pt.broadcast_arrays(pt.as_tensor(mu), pt.as_tensor(sigma))[0].shape
        return pm.Deterministic(name, mu + sigma * pm.Normal(f"{name} offset", 0, 1, shape=size))

    data = {name: np.array(values) for name, values in job["data"].items()}
    for values in data.values():
        values.setflags(write=False)
    ready = {name: getattr(module, name) for module, names in (
        (builtins, _PYTHON), (math, {"pi"}), (pm, _UNKNOWNS), (pm.math, {"logit", "sigmoid"}), (np, {"arange", "ones", "zeros"}),
        (pt, {"abs", "ceil", "cos", "cumsum", "dot", "exp", "floor", "log", "sin", "sqrt", "stack", "where"})) for name in names}
    ready |= dict(Normal=normal, data=data, min=extreme(pt.minimum, pt.min), max=extreme(pt.maximum, pt.max), mean=lambda values: pt.mean(whole(values)),
                  sum=lambda values: pt.sum(values) if hasattr(values, "ndim") else sum(values))
    quiet = dict(random_seed=SEED, progressbar=False)
    with pm.Model() as model:
        space = {"__builtins__": {}, "_step": _counter()} | ready | job["fixed"]
        space |= {name: pm.Uniform(name, *ends) for name, ends in job["ranges"].items()}
        try:
            exec(_compiled(job), space)
        except Stopped:
            return dict(error=f"Stopped after {STEPS:,} steps. Look for a loop that never ends")
        if job["result"] not in space:
            return dict(error=f"Set {job['result']} outside any function")
        result = pt.as_tensor(space[job["result"]])
        if result.ndim:
            return dict(error=f"{job['result']} must end as one number, not a list")
        if not model.observed_RVs:
            return dict(error="The code never uses the results. Pass each list with observed=data[...]")
        pm.Deterministic("the result", result)
        before = pm.draw(result, draws=4000, random_seed=SEED)
    # What was not seen yet teaches nothing, so it is left out here and drawn afterwards.
    with prune_vars_detached_from_observed(model):
        trace = pm.sample(1000, tune=1000, chains=4, cores=1, nuts={"target_accept": 0.95, "max_treedepth": 8},
                          compute_convergence_checks=False, **quiet)
    names = [seen.name for seen in model.observed_RVs]
    with model:
        again = pm.sample_posterior_predictive(trace, var_names=["the result", *names], **quiet).posterior_predictive

    def facts(rows):
        """What a wrong model often fails to repeat: the average, spread, ends and order of a list."""
        rows = rows.reshape(len(rows), -1).astype(float)
        order = np.arange(rows.shape[1]) - (rows.shape[1] - 1) / 2
        return np.stack([rows.mean(1), rows.std(1), rows.min(1), rows.max(1), rows @ order / np.maximum(rows.std(1), 1e-12)])

    odd = {}
    for seen in model.observed_RVs:
        real, made = facts(np.asarray(model.rvs_to_values[seen].eval())[None]), facts(np.asarray(again[seen.name]).reshape(4000, -1))
        slack = 1e-9 * (1 + abs(real))
        odd[seen.name] = np.minimum((made <= real + slack).mean(1), (made >= real - slack).mean(1)).tolist()
    learned = {}
    for name in model.named_vars:
        if name in trace.posterior and name != "the result" and not name.endswith(" offset"):
            draws = np.asarray(trace.posterior[name])
            if draws.ndim == 2:
                learned[name] = [float(draws.mean()), *map(float, np.quantile(draws, [0.025, 0.975]))]
    after = np.asarray(again["the result"]).reshape(4, -1)
    return dict(before=before.tolist(), after=after.ravel().tolist(), r_hat=float(az.rhat(after)), effective_draws=float(az.ess(after)),
                odd=odd, learned=learned)


def main():
    import resource

    out, sys.stdout = sys.stdout, sys.stderr  # Libraries may print. Only the answer leaves here.
    job = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU, (job["seconds"], job["seconds"] + 5))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        answer = dict(simpy=play, pymc=learn)[job["solver"]](job)
    except Exception as error:
        answer = dict(error=_reason(error))
    json.dump(answer, out)


if __name__ == "__main__":
    main()
