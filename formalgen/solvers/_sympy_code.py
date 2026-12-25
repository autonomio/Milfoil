"""SymPy code an agent writes beside the small model: what the field knows about the question, from which SymPy works the
law out. The code runs in a process of its own (formalgen/fuller_run.py), with only the words below. The law comes back
as a formula of the small model, which this process parses and never runs."""

import ast
import math
import re

from ..fuller_run import _LISTS, _PYTHON

# SymPy reads text as code, so text in the code may only name symbols and functions.
NAMES = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}(?:[ ,]+[A-Za-z][A-Za-z0-9_]{0,39}){0,11}")
MAKERS = ("Function", "Symbol", "symbols")
SYMPY = ("Abs", "E", "Eq", "Function", "Matrix", "Max", "Min", "Rational", "Symbol", "binomial", "cancel", "cos", "diff", "dsolve",
         "exp", "expand", "factor", "factorial", "floor", "integrate", "limit", "log", "oo", "pi", "simplify", "sin", "solve",
         "sqrt", "summation", "symbols", "tan", "together")
WORDS = frozenset(_PYTHON | set(SYMPY))
PARTS = frozenset(_LISTS | {"T", "args", "coeff", "det", "diff", "doit", "eigenvals", "expand", "factor", "free_symbols",
                            "integrate", "inv", "jacobian", "lhs", "limit", "rhs", "simplify", "subs", "trace"})
KEYS = frozenset({"dict", "ics", "integer", "nonnegative", "positive", "real"})
LONG = 2000  # The longest formula of the small model.
# SymPy multiplies out, cancels, factors and simplifies a law only within these counts, read from the law before any of
# those steps. Past them the law stays as it was written, so the same claim always gives the same words, however fast the
# computer.
POWER = 12  # The highest power of anything with a quantity in it.
TERMS = 1000  # The most terms the law may have once multiplied out.
OPERATIONS = 120  # The most operations SymPy simplifies at once.
ATOMS = 8  # The most functions and roots SymPy takes as unknowns of their own when it cancels or factors.
_MANY = 2**53

FORMAT = (
    '{"code":"...","quantities":{...}}. code is SymPy that writes down what the field knows about the question, such as a '
    'balance, a rate of change, a conservation law or two sides answering each other, and lets SymPy work the law out. It ends '
    'by setting the result of the model to that law, an expression of the quantities alone. The quantities of the model are '
    'ready as SymPy symbols, positive where their range is, so use them by name. quantities adds unknowns the formula left out, '
    'in the same format. Make other symbols with symbols("t k"), or symbols("n", positive=True), and unknown functions with '
    'Function("C"). Text may only name these. Ready are Eq, solve, dsolve, diff, integrate, limit, summation, oo, Matrix, '
    'simplify, factor, expand, cancel, together, Rational, exp, log, sqrt, sin, cos, tan, pi, E, Abs, Min, Max, floor, binomial '
    'and factorial, and on what they give .subs, .diff, .rhs, .lhs, .jacobian, .det, .trace, .T, .doit, .coeff and .args. '
    'Functions, loops, if, lists and dicts work as in Python. Leave out imports and print. Write fractions as Rational(9, 10) '
    'where they are exact. For example, for caffeine left at 11pm from a coffee at 3pm:\n'
    'C = Function("C")\nt = symbols("t", positive=True)\n'
    'decay = dsolve(Eq(C(t).diff(t), -log(2) / half_life * C(t)), C(t), ics={C(0): 120})\n'
    'caffeine_left_at_11pm = decay.rhs.subs(t, 8)')


def _terms(e):
    """Bounds on the terms in e's top and bottom once e is one fraction and multiplied out, read from the tree."""
    if e.is_Add or e.is_Mul:
        parts = [_terms(part) for part in e.args]
        bottom = min(math.prod(b for _, b in parts), _MANY)
        top = math.prod(t for t, _ in parts) if e.is_Mul else sum(t * (bottom // b) for t, b in parts)
        return min(top, _MANY), bottom
    if e.is_Pow and e.exp.is_Integer:
        n, (t, b) = abs(int(e.exp)), _terms(e.base)
        # A sum of k terms to the n has at most as many terms as there are ways to pick n of them, repeats allowed.
        t, b = (1 if k == 1 else _MANY if n > 64 else min(math.comb(k + n - 1, n), _MANY) for k in (t, b))
        return (t, b) if e.exp > 0 else (b, t)
    return 1, 1


def heavy(sp, e, operations=OPERATIONS):
    """Whether multiplying out, cancelling, factoring or simplifying e would go past what SymPy may do: more operations than
    given, a power above POWER of anything with a quantity in it, or more than TERMS terms once multiplied out."""
    if sp.count_ops(e) > operations:
        return True
    if any(power.exp.is_Number and abs(power.exp) > POWER and power.base.free_symbols for power in e.atoms(sp.Pow)):
        return True
    return max(_terms(e)) > TERMS


def checked(nodes):
    """Refuse text that does not name a symbol or a function. A line of plain text stays a note and does nothing."""
    notes = {id(node.value) for node in nodes if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    named = set()
    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in MAKERS and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                if not NAMES.fullmatch(first.value):
                    raise ValueError(f'Line {first.lineno}: name symbols with letters, digits and _, as in symbols("t k")')
                named.add(id(first))
    for node in nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in named | notes:
            raise ValueError(f'Line {node.lineno}: text can only name a symbol or a function, as in symbols("t") or Function("C")')


_PRINTER = []


def opaque(sp, e, kinds=None):
    """e with each outermost part of the given kinds that holds a quantity written as one new symbol, and the dict that puts
    them back. By default the kinds are every function, root and power by a quantity. SymPy's own steps would take an
    exponential of a sum as one unknown for every term in it, and factoring in that many can take minutes: with one
    symbol each, the steps work on what the formula shows. A quantity's name starts with a letter, so no new one meets it."""
    kinds = kinds or (lambda part: part.is_Function or part.is_Pow and not part.exp.is_Integer)
    found, stack = set(), [e]
    while stack:
        part = stack.pop()
        if part.free_symbols and kinds(part):
            found.add(part)
        else:
            stack.extend(part.args)
    names = {part: sp.Symbol(f"_{i}") for i, part in enumerate(sorted(found, key=sp.default_sort_key))}
    return e.xreplace(names), {name: part for part, name in names.items()}


def simplified(sp, e):
    """e as SymPy simplifies it, with each sine, cosine and their kin as one symbol of its own. SymPy tries its identities
    on every product of them, and four squared sines of sums already take minutes."""
    elementary = sp.functions.elementary
    angles = (elementary.trigonometric.TrigonometricFunction, elementary.hyperbolic.HyperbolicFunction)
    plain, back = opaque(sp, e, lambda part: isinstance(part, angles))
    return sp.simplify(plain).xreplace(back)


def termwise(sp, e):
    """e with each of its terms cancelled on its own, each function and root as one unknown, so that a - b*c/(b*d) reads
    a - c/d. With more than ATOMS such parts, e as it came."""
    plain, back = opaque(sp, e)
    if len(back) > ATOMS:
        return e
    return sp.Add(*[sp.factor(sp.cancel(term)) for term in sp.Add.make_args(plain)]).xreplace(back)


def said(sp, e):
    """An expression as a reader writes it: what adds before what takes away, and a minus sign moved inside a bracket where
    that leaves none in front, as in 5*speed*(2 - reaction_time)/18."""
    if not _PRINTER:
        class Printer(sp.printing.str.StrPrinter):
            def _as_ordered_terms(self, expr, order=None):
                terms = super()._as_ordered_terms(expr, order=order)
                return sorted(terms, key=lambda term: bool(term.as_coeff_Mul()[0] < 0)) if expr.is_Add else terms

        _PRINTER.append(Printer(dict(full_prec=False)))
    coeff, rest = e.as_coeff_Mul()
    factors = sp.Mul.make_args(rest)
    adds = [factor for factor in factors if factor.is_Add]
    if coeff < 0 and len(adds) == 1:
        e = sp.Mul(-coeff, *[factor for factor in factors if factor is not adds[0]], -adds[0])
    return _PRINTER[0].doprint(e)


def numbers(code):
    """The numbers the code writes, a Rational(22, 10) as 2.2, so that a number of the law can be told as the code's own."""
    found = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            found.add(abs(float(node.value)))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Rational" and len(node.args) == 2
              and all(isinstance(a, ast.Constant) and type(a.value) in (int, float) for a in node.args) and node.args[1].value):
            found.add(abs(node.args[0].value / node.args[1].value))
    return found


def _symbol(sp, name, low, high):
    """A quantity as SymPy reads it, positive or not as its range is."""
    if low > 0:
        return sp.Symbol(name, positive=True)
    if low >= 0:
        return sp.Symbol(name, nonnegative=True)
    return sp.Symbol(name, negative=True) if high < 0 else sp.Symbol(name, real=True)


def formula(sp, law):
    """The law as a formula of the small model, with + - * / **, numbers, pi, exp, log, sqrt, sin, cos, abs, floor, min and
    max. Anything else cannot be written there, and the agent is told how to write it instead."""
    count = [0]
    ones = {sp.exp: "exp", sp.log: "log", sp.sin: "sin", sp.cos: "cos", sp.Abs: "abs", sp.floor: "floor"}

    def number(value):
        return f"({value!r})" if value < 0 else repr(value)

    def walk(e):
        count[0] += 1
        if count[0] > 400:
            raise ValueError("The law has more than 400 parts, more than a formula can hold. Simplify it first")
        if e.is_Integer:
            return number(int(e)) if abs(e) < 10**15 else number(float(e))
        if e.is_Rational:
            return f"({e.p}/{e.q})" if abs(e.p) < 10**15 and e.q < 10**15 else number(float(e))
        if e.is_Float:
            return number(float(e))
        if e is sp.pi:
            return "pi"
        if e is sp.E:
            return "exp(1)"
        if e.is_Symbol:
            return e.name
        if e.is_Add:
            return "(" + " + ".join(map(walk, e.args)) + ")"
        if e.is_Mul:
            return "(" + "*".join(map(walk, e.args)) + ")"
        if e.is_Pow:
            base, power = e.args
            return f"sqrt({walk(base)})" if power == sp.Rational(1, 2) else f"({walk(base)})**({walk(power)})"
        if e.func in ones and len(e.args) == 1:
            return f"{ones[e.func]}({walk(e.args[0])})"
        if e.func is sp.tan:
            inside = walk(e.args[0])
            return f"(sin({inside})/cos({inside}))"
        if e.func in (sp.Min, sp.Max):
            name, (first, *rest) = ("min" if e.func is sp.Min else "max"), e.args
            text = walk(first)
            for part in rest:
                text = f"{name}({text}, {walk(part)})"
            return text
        raise ValueError(f"The law uses {e.func.__name__}, which a formula cannot write. Write it with + - * / **, exp, log, "
                         "sqrt, sin and cos")

    text = walk(law)
    if len(text) > LONG:
        raise ValueError(f"The law is longer than {LONG:,} characters, more than a formula can hold. Simplify it first")
    return text


def work(job):
    """Run the code once and bring back the law it ends with. In a process of its own, so SymPy is imported here."""
    import builtins

    import sympy as sp

    from ..fuller_run import STEPS, Stopped, _compiled, _counter

    rows = job["rows"]
    symbols = {name: _symbol(sp, name, row["low"], row["high"]) for name, row in rows.items()}
    ready = {name: getattr(builtins, name) for name in _PYTHON} | {name: getattr(sp, name) for name in SYMPY}
    space = {"__builtins__": {}, "_step": _counter()} | ready | symbols
    try:
        exec(_compiled(job), space)
    except Stopped:
        return dict(error=f"Stopped after {STEPS:,} steps. Look for a loop that never ends")
    try:
        law = sp.sympify(space.get(job["result"]), strict=True)  # Numbers and SymPy's own objects only, never text.
    except (sp.SympifyError, TypeError, ValueError):
        return dict(error=f"{job['result']} must end as one expression of the quantities")
    if isinstance(law, (sp.Equality, sp.Rel)) or not isinstance(law, sp.Expr):
        return dict(error=f"Set {job['result']} to the law itself, such as decay.rhs, not to an equation or a list")
    try:
        law, cases = _case(sp, law, symbols, rows)
    except ValueError as error:
        return dict(error=str(error))
    if law.has(sp.Integral, sp.Derivative, sp.Sum, sp.Limit):
        return dict(error="SymPy could not finish an integral, derivative, sum or limit in the law. Simplify it, or give the "
                          "symbols signs, as in symbols(\"t\", positive=True)")
    if law.has(sp.I, sp.oo, -sp.oo, sp.zoo, sp.nan):
        return dict(error="The law has no real, finite value. Check the signs and the limits")
    unknown = sorted({f.func.__name__ for f in law.atoms(sp.core.function.AppliedUndef)} |
                     {s.name for s in law.free_symbols if s.name not in rows})
    if unknown:
        return dict(error=f"The law still has {', '.join(unknown)} in it. Solve for {'it' if len(unknown) == 1 else 'them'}, "
                          "or add it to quantities")
    simplest = _simplest(sp, law)
    try:
        text, _ = _tame(sp, [simplest, law, *_scaled(sp, law)], rows)
        written = [f"{formula(sp, case.lhs)} {case.rel_op} {formula(sp, case.rhs)}" for case in cases]
    except ValueError as error:
        return dict(error=str(error))
    named = {s.name for s in law.free_symbols}
    uses = [name for name in rows if name in named]
    shown = min((said(sp, form) for form in (simplest, _numeric(sp, simplest))), key=len)  # A tie keeps sqrt(2) exact.
    return dict(law=text, shown=shown[:1000], uses=uses, cases=written,
                cases_shown=[sp.sstr(case, full_prec=False)[:200] for case in cases])


def _case(sp, law, symbols, rows):
    """A law SymPy gave in cases, such as a sum that converges only where the load is below one: the case that holds at the
    best guess, and where it holds, so that the law applies only there."""
    if not law.has(sp.Piecewise):
        return law, []
    folded = sp.piecewise_fold(law)
    best = {symbols[name]: sp.Rational(repr(float(row["best"]))) for name, row in rows.items()}
    for piece, condition in getattr(folded, "args", ()) if isinstance(folded, sp.Piecewise) else ():
        if condition == sp.true or condition.subs(best) == sp.true:
            break
    else:
        raise ValueError("The law still has cases in it, and none holds at your best guess. Give the symbols signs, as in "
                         "symbols(\"t\", positive=True), so SymPy can tell which case holds")
    if piece.has(sp.Piecewise):
        raise ValueError("The law still has cases in it. Give the symbols signs, as in symbols(\"t\", positive=True), so "
                         "SymPy can tell which case holds")
    if condition == sp.true:
        return piece, []
    parts = condition.args if isinstance(condition, sp.And) else (condition,)
    if len(parts) > 6 or not all(isinstance(part, (sp.StrictLessThan, sp.LessThan, sp.StrictGreaterThan, sp.GreaterThan))
                                 for part in parts):
        raise ValueError(f"The law holds only where {sp.sstr(condition)[:80]}, which a formula cannot write. Give the "
                         "symbols signs so SymPy can tell which case holds")
    return piece, list(parts)


def _scaled(sp, law):
    """The law with its top and bottom divided by a power in the bottom, so that two huge numbers that cancel, such as
    (12 + rate)**(12*years) and 12**(12*years), become one ratio that does not overflow."""
    if heavy(sp, law):
        return []
    top, bottom = sp.fraction(sp.together(law))
    found = []
    for power in sorted(bottom.atoms(sp.Pow), key=sp.default_sort_key):
        if power.exp.free_symbols:
            try:
                found.append(sp.powsimp(sp.expand(top / power)) / sp.powsimp(sp.expand(bottom / power)))
            except (TypeError, ValueError, NotImplementedError):
                continue
    return found


def _tame(sp, forms, rows):
    """Of the ways the law can be written, the first that floating point works out at the most points of the ranges: the
    small model and the page both work in floating point."""
    import numpy as np

    from ..small_model import _NUMERIC, evaluate, read

    names = list(rows)
    grid = np.random.default_rng(2027).uniform([rows[n]["low"] for n in names], [rows[n]["high"] for n in names], (64, len(names)))
    corners = np.array(np.meshgrid(*[[rows[n]["low"], rows[n]["high"]] for n in names])).reshape(len(names), -1).T \
        if len(names) <= 6 else np.empty((0, len(names)))
    points = np.concatenate([[[rows[n]["best"] for n in names]], grid, corners])
    values = {name: points[:, i] for i, name in enumerate(names)}
    best, kept, chosen = -1, None, None
    for form in forms:
        try:
            text = formula(sp, form)
            with np.errstate(all="ignore"):
                found = np.broadcast_to(evaluate(read(text, rows), values, _NUMERIC), len(points)).astype(float)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            continue
        finite = int(np.isfinite(found).sum())
        if finite > best:
            best, kept, chosen = finite, text, form
        if finite == len(points):
            break
    if kept is None:
        formula(sp, forms[-1])  # Says why it cannot be written.
        raise ValueError("The law cannot be written as a formula")
    return kept, chosen


def _simplest(sp, law):
    """The law in its shortest form, for a reader. A long law stays as the code wrote it."""
    if heavy(sp, law):
        return law
    try:
        if law.is_rational_function(*law.free_symbols):
            simpler = sp.factor(sp.cancel(law))
        else:
            simpler = min((simplified(sp, law), termwise(sp, law)), key=lambda form: len(sp.sstr(form)))
    except (TypeError, ValueError, NotImplementedError, sp.PolynomialError):
        return law
    return simpler if len(sp.sstr(simpler)) < len(sp.sstr(law)) else law


def _numeric(sp, law):
    """The law with roots of plain numbers worked out, so that 240*sqrt(5053587)/153139 reads 3.5231. Only to show it."""
    return law.xreplace({part: part.evalf(6) for part in law.atoms(sp.Pow) if part.is_number and not part.is_Rational})
