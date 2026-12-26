"""Runs the code an agent wrote beside a small model, in a process of its own. The job comes in as JSON on standard input,
the answer leaves on standard output.

The code may use only the modelling words its solver's card lists, and all of it is checked before any of it runs. Limits
count steps, never seconds, so a repeat gives the same answer. The desk imports this file to check code, so solvers load
only when used.
"""

import ast
from itertools import islice
import json
import operator
import sys

from .solvers import card


STEPS = 200_000  # For one run.
# The built-ins that walk what they are given, the methods of a list that walk the list itself, and extend, which walks
# what it is given. Each item walked is a step, as each pass of a loop is: sum(range(n)) takes n steps, so the step limit,
# not a machine's speed, stops it.
_WALKERS = {"all", "any", "dict", "list", "max", "min", "set", "sorted", "sum", "tuple"}
_WALKED = {"copy", "count", "index", "remove", "reverse", "sort"}

_PYTHON = {"abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range", "reversed", "round",
           "set", "sorted", "sum", "tuple", "zip"}
_MATHS = {"ceil", "cos", "exp", "floor", "log", "mean", "pi", "sin", "sqrt"}
_LISTS = {"append", "clear", "copy", "count", "extend", "get", "index", "insert", "items", "keys", "pop", "remove", "reverse", "sort", "values"}
_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Expr, ast.Break,
    ast.Continue, ast.Pass, ast.Global, ast.Nonlocal, ast.BoolOp, ast.And, ast.Or, ast.Not, ast.UnaryOp, ast.USub, ast.UAdd, ast.BinOp, ast.Add,
    ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.In, ast.NotIn,
    ast.Is, ast.IsNot, ast.IfExp, ast.Call, ast.keyword, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.Attribute, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension)


class Stopped(BaseException):
    """The step limit. Not an Exception, so a model cannot catch it."""


def _names(node):
    """The names one part of the code uses or gives."""
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return node.names
    name = {ast.Name: "id", ast.arg: "arg", ast.FunctionDef: "name", ast.ExceptHandler: "name"}.get(type(node))
    return [getattr(node, name)] if name and getattr(node, name) else []


def _problem(node, allowed, words, own):
    """What is wrong with one part of the code, if anything."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return "leave imports out. What you need is ready under its plain name"
    if not isinstance(node, _NODES + allowed.nodes):
        return f"{type(node).__name__} is not available"
    for name in _names(node):
        if name.startswith("_") or name not in words | own:
            return f"{name} is not available. Ready are {', '.join(sorted(words, key=str.lower))}"
    if isinstance(node, ast.FunctionDef) and node.decorator_list:
        return "decorators are not available"
    if isinstance(node, ast.ExceptHandler) and (not isinstance(node.type, ast.Name) or node.type.id not in allowed.catches
                                                or node.type.id in own):
        return f"except works with {' or '.join(sorted(allowed.catches))} only"
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id not in words | own:
            whole = f"{node.value.id}.{node.attr}"
            return f"write {node.attr} instead of {whole}" if node.attr in words else f"{whole} is not available"
        if node.attr not in allowed.parts or not isinstance(node.ctx, ast.Load):
            return f".{node.attr} is not available"
    if isinstance(node, ast.Call):
        if not isinstance(node.func, (ast.Name, ast.Attribute)):
            return "call a function by its name"
        for key in node.keywords:
            if key.arg not in allowed.keys | own:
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
    """Refuse everything but the modelling words of the solver. Nothing in the code is executed. Returns it as a tree."""
    allowed = card(solver).code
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
    words = allowed.words | set(known)
    for node in nodes:
        if problem := _problem(node, allowed, words, own):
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

    def __init__(self, compares):
        self.compares = compares

    @staticmethod
    def _call(name, node, *arguments):
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), list(arguments), []), node)

    def _counted(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.copy_location(ast.Expr(self._call("_step", node.body[0])), node.body[0]))
        return node

    visit_FunctionDef = visit_For = visit_While = _counted

    def visit_Call(self, node):
        """A built-in that walks what it is given takes a step for each item: each value it is given, and the list a
        walking method is called on, goes through _step first, which counts its items."""
        self.generic_visit(node)
        method = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if method in _WALKED:
            node.func.value = self._call("_step", node.func.value, ast.Constant(0), node.func.value)
        if isinstance(node.func, ast.Name) and node.func.id in _WALKERS or method == "extend":
            node.args = [self._call("_step", given, ast.Constant(0), given) for given in node.args]
        return node

    def visit_comprehension(self, node):
        self.generic_visit(node)
        node.ifs.insert(0, self._call("_step", node.target))
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if not self.compares:  # There a comparison is part of the model.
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
    return compile(ast.fix_missing_locations(_Rewrite(card(job["solver"]).code.compares).visit(root)), "model", "exec", dont_inherit=True)


def walked(left, value):
    """What a step that walks value leaves of left, and the value to walk. Its items count once each: at once where it has
    a length or knows how many it has left, as reversed does, and otherwise, as zip or enumerate, by taking them, one past
    what is left at most. A loop or a comprehension counts its own items, and something that cannot be counted, as a
    symbol, is a step of its own and nothing more."""
    if isinstance(value, (zip, enumerate)):
        items = list(islice(value, max(0, left) + 1))
        return left - len(items), iter(items)
    try:
        size = len(value) if hasattr(value, "__len__") else operator.length_hint(value)
    except OverflowError:  # More than a length can hold, as range(10 ** 20).
        size = max(0, left) + 1
    except Exception:
        size = 0
    return left - min(size, max(0, left) + 1), value


def _counter():
    left = STEPS

    def step(cost=1, *given):
        """Take cost steps, and one for each item of what a built-in is about to walk, which it hands back."""
        nonlocal left
        left -= cost
        for value in given:
            left, value = walked(left, value)
        if left < 0:
            raise Stopped
        return value if given else True
    return step


def _reason(error):
    """What went wrong and on which line of the model."""
    while error.__cause__ is not None:  # An engine may raise a copy of what went wrong inside it.
        error = error.__cause__
    line, trace = None, error.__traceback__
    while trace:
        line, trace = trace.tb_lineno if trace.tb_frame.f_code.co_filename == "model" else line, trace.tb_next
    return f"{f'Line {line}: ' if line else ''}{type(error).__name__}: {str(error)[:300]}"


def main():
    import resource

    out, sys.stdout = sys.stdout, sys.stderr  # Libraries may print. Only the answer leaves here.
    job = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU, (job["seconds"], job["seconds"] + 5))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        answer = card(job["solver"]).code.work(job)
    except Exception as error:
        answer = dict(error=_reason(error))
    json.dump(answer, out)
