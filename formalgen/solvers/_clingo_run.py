"""Runs one clingo program in a process of its own: what follows in every case the unknowns leave open.

The job comes in as JSON on standard input, the answer leaves on standard output. Once the job is read, this process
can open no file at all, so an #include has nothing to read and cannot wait on a pipe. clingo's own parser then reads
each fact, unknown and rule, and every statement it finds is checked against a short list before anything is grounded.
Limits count steps, never seconds, so a repeat gives the same answer: the ground statements clingo makes, with each
combination of values a rule goes through counted as one of them, the conflicts of the search, the models it goes
through, and the atoms read from them or, with each of their terms, for their numbers. Only the standard library
loads with this file, so it can be found without loading clingo.
"""

import array
import itertools
import json
import re
import resource
import sys


GROUND = 200_000  # ground statements in one program, each combination of values a rule goes through counted as one
CONFLICTS = 400_000  # for the whole job
MODELS = 300_000_000  # models for the whole job, each counted as many as there are atoms that could go either way
NAMED = 4_000_000  # atoms read for the whole job: from the models the searches end on, and with their terms, for numbers
SECONDS = 120  # a backstop on computing. Reaching it is an error, never an answer
ANSWER = 16 << 20  # bytes of answer, as many as the parent reads
GIVE_UP = 8  # smallest ways to give up rules, for one combination
RULED = 32  # combinations ruled out that are worked through
CLASHES = 8  # of those, the ones whose clash is worked out
SILENT = 64  # facts nobody stated that are tried, one at a time
TRIES = 512  # a fact tried in one combination of the unknowns, counted for all of them together
LARGEST = 10**8  # for a number written in the input
WRAP = 10**9  # a number this large means clingo's own numbers may have wrapped round past 2,147,483,647
ORDERS = 1_000_000_000  # steps of clingo's ordering of terms the rules nest deep, for the whole job: about 5 s of its work
POOLED = 5_000_000  # parts of the rules once clingo writes out each ; in them, in one program, with those of the statement
# that holds the most counted twice (_pools): about 800 MB
CONDITIONED = 5_000_000  # steps of clingo's work to ground the conditional literals of a program (_crowd): about 2 s
SHIFTED = 16_500_000  # atoms each atom of a ground disjunction reads, as clasp writes it out, over a program: about 800 MB
READINGS = 20  # so many of those readings count as one atom that can go either way, in each model the search goes through
CYCLED = 7  # times a ground disjunction's readings count where what it makes reaches what it reads through plain atoms
UNPOOLED = 64  # copies of a looped rule written out in Python, one for each combination of the parts of its ;

C = A = None  # clingo and clingo.ast, loaded before the files close


class Refused(Exception):
    """The input cannot run as it is. The message says what to change."""


class Stopped(Exception):
    """A limit was reached. Reaching one is never an answer."""


class Grew(Stopped):
    """The rules grew past the statements, or the values, that are counted before the search begins."""


class TooLong(Stopped):
    """The atoms read, written out, would run past the answer the parent reads. No part of the job can go on without
    them, so this ends the job, wherever it is reached."""


_NOT_HERE = {
    "Script": "scripts are not available. Write the rule in clingo itself",
    "Definition": "#const is not available. Write the value into the rule, or state it as a fact",
    "ShowSignature": "leave #show out. ask says what to report",
    "ShowTerm": "leave #show out. ask says what to report",
    "Minimize": "#minimize and weak constraints are not available. This works out what follows, not what is best",
    "External": "#external is not available. Declare what nobody knows in unknowns",
    "Program": "#program is not available. Write one program",
    "Heuristic": "#heuristic is not available",
    "Edge": "#edge is not available",
    "ProjectAtom": "#project is not available",
    "ProjectSignature": "#project is not available",
    "Defined": "#defined is not available. Declare what nobody knows in unknowns",
    "HeadAggregate": "write a choice such as { a; b } in place of an aggregate in the head",
}
_ALLOWED = {"Rule", "Literal", "SymbolicAtom", "BooleanConstant", "Comparison", "Guard", "Aggregate", "ConditionalLiteral",
            "BodyAggregate", "BodyAggregateElement", "Disjunction", "Function", "Variable", "SymbolicTerm", "UnaryOperation",
            "BinaryOperation", "Interval", "Pool"}
_OPERATORS = {"Power": "powers are not available. Multiply it out",
              "XOr": "^ means exclusive or in clingo, not a power. Multiply it out",
              "Or": "bitwise operators (? and &) are not available", "And": "bitwise operators (? and &) are not available"}
def _unstated(signature):
    """What to do with a kind of atom nothing states: declare it an unknown, or state it. An unknown is an atom, so a
    classical negation, such as -late(P), cannot be one, and { late(...) } would declare another atom."""
    name, arity, positive = signature
    atom = f"{'' if positive else '-'}{name}{'(' + ','.join('...' for _ in range(arity)) + ')' if arity else ''}"
    if positive:
        return f"If nobody knows whether it holds, declare it in unknowns, such as {{ {atom} }}. If it is so, state it as a fact"
    return f"If it is so, state it as a fact, such as {atom}, or write a rule that makes it so. An unknown cannot be a negation"


# Reading and checking. Nothing here grounds or solves.

def _nodes(node):
    """Every node of a statement, without recursion, so a deep term cannot overflow the stack."""
    todo = [node]
    while todo:
        node = todo.pop()
        yield node
        for key in node.child_keys:
            child = getattr(node, key)
            if child is None:
                continue
            if isinstance(child, A.AST):
                todo.append(child)
            else:
                todo.extend(child)


def _symbol_problem(symbol):
    """What is wrong with a value clingo has already read, if anything."""
    kind = symbol.type
    if kind == C.SymbolType.Number:
        if abs(symbol.number) >= LARGEST:
            return f"numbers stop below {LARGEST:,}. Choose a larger unit, such as thousands"
    elif kind == C.SymbolType.String:
        text = symbol.string
        if len(text) > 60 or not all(" " <= c <= "~" for c in text):
            return "text in quotes can only be up to 60 plain characters"
    elif kind == C.SymbolType.Function:
        if symbol.name.startswith("_"):
            return f"{symbol.name} cannot start with _, which is kept for Milfoil"
        for argument in symbol.arguments:
            if problem := _symbol_problem(argument):
                return problem
    return None


def _problem(node):
    """What is wrong with one part of a statement, if anything."""
    kind = node.ast_type.name
    if kind == "Comment":
        return None
    if kind in _NOT_HERE:
        return _NOT_HERE[kind]
    if kind.startswith("Theory"):
        return "theory atoms (&...) are not available"
    if kind not in _ALLOWED:
        return f"{kind} is not available"
    if kind == "Function":
        if node.external:
            return f"@{node.name} calls a function written in Python or Lua, and nothing here runs code"
        if node.name.startswith("_"):
            return f"{node.name} cannot start with _, which is kept for Milfoil"
    if kind == "Variable" and node.name.startswith("_") and node.name != "_":
        return f"{node.name} cannot start with _, which is kept for Milfoil"
    if kind == "SymbolicTerm":
        return _symbol_problem(node.symbol)
    if kind == "BinaryOperation":
        return _OPERATORS.get(A.BinaryOperator(node.operator_type).name)
    if kind == "UnaryOperation" and A.UnaryOperator(node.operator_type).name == "Negation":
        return "~ is a bitwise operator, and those are not available"
    if kind == "Pool":
        functions = [part for part in node.arguments if part.ast_type.name == "Function"]
        if (len(functions) == len(node.arguments) and len({part.name for part in functions}) == 1
                and len({len(part.arguments) for part in functions}) > 1):
            name, parts = functions[0].name, [len(part.arguments) for part in functions]
            return (f"{name}(...) gives atoms with {_listed_numbers(sorted(set(parts)))} arguments. In clingo a ; inside the brackets splits "
                    "the whole list, so child(aunt,son;daughter) means child(aunt,son) and child(daughter). Put the choices in brackets "
                    "of their own, as in child(aunt,(son;daughter))")
    return None


def _listed_numbers(numbers):
    return " and ".join(str(number) for number in numbers)


def _explain(said, offset):
    """clingo's own message, pointed at the entry's own lines."""
    for message in said:
        if "could not be opened" in message or "#include" in message:
            return "#include reads another file, and nothing here reads files. Write the facts and rules here instead"
    message = " ".join(" ".join(said).split()) or "clingo cannot read it"
    if message.startswith("<string>:"):
        place, _, rest = message.partition(": ")
        try:
            message = f"line {int(place.split(':')[1]) - offset}: {rest.removeprefix('error: ')}"
        except (IndexError, ValueError):
            pass
    return message[:300]


def _covered(text, statements):
    """Where clingo read nothing although something is written. A directive that leaves no statement shows up here."""
    lines = text.split("\n")
    marks = [[False] * (len(line) + 1) for line in lines]
    for statement in statements:
        begin, end = statement.location.begin, statement.location.end
        for line in range(begin.line, end.line + 1):
            row = line - 1
            if not 0 <= row < len(marks):
                continue
            first = begin.column - 1 if line == begin.line else 0
            last = end.column - 1 if line == end.line else len(marks[row])
            for column in range(max(0, first), min(last, len(marks[row]))):
                marks[row][column] = True
    first_line = next((row for row, line in enumerate(lines) if line.strip()), 0)
    for row, line in enumerate(lines):
        for column, character in enumerate(line):
            if not character.isspace() and not marks[row][column]:
                left = line[column:].strip()
                if left.startswith("#include"):
                    return "#include reads another file, and nothing here reads files. Write the facts and rules here instead"
                return f"line {row - first_line + 1}: clingo reads {left[:40]!r} as no fact or rule. Leave it out"
    return None


def read(text, offset, where):
    """clingo's own reading of one entry, with every statement checked. Nothing is grounded."""
    found, said = [], []
    padded = "\n" * offset + text
    try:
        A.parse_string(padded, found.append, logger=lambda code, message: said.append(message), message_limit=4)
    except RuntimeError:
        raise Refused(f"{where}: {_explain(said, offset)}") from None
    statements = []
    for statement in found:
        begin, end = statement.location.begin, statement.location.end
        if statement.ast_type.name == "Program" and (begin.line, begin.column) == (end.line, end.column):
            continue  # clingo starts every text with an empty #program base.
        if begin.filename != "<string>" or end.filename != "<string>":
            raise Refused(f"{where}: #include reads another file, and nothing here reads files. Write the facts and rules here instead")
        for node in _nodes(statement):
            if problem := _problem(node):
                line = (node.location if "location" in node.keys() else statement.location).begin.line - offset
                raise Refused(f"{where}, line {line}: {problem}")
        statements.append(statement)
    if problem := _covered(padded, statements):
        raise Refused(f"{where}: {problem}")
    return [statement for statement in statements if statement.ast_type.name != "Comment"]


def _signatures(term):
    """The predicates a head or body atom names: name, number of arguments, and whether it is classically negated."""
    kind = term.ast_type.name
    if kind == "Function":
        return {(term.name, len(term.arguments), True)}
    if kind == "Pool":
        return set().union(*(_signatures(part) for part in term.arguments))
    if kind == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus":
        return {(name, arity, not positive) for name, arity, positive in _signatures(term.argument)}
    if kind == "SymbolicTerm" and term.symbol.type == C.SymbolType.Function:
        return {(term.symbol.name, len(term.symbol.arguments), term.symbol.positive)}
    return set()


def _atoms(node):
    """Every predicate named anywhere below a node."""
    found = set()
    for part in _nodes(node):
        if part.ast_type.name == "SymbolicAtom":
            found |= _signatures(part.symbol)
    return found


def _head(rule):
    """What a rule makes true, and what its head only reads, as in the condition of a choice."""
    return _made(rule)[:2]


def _made(rule):
    """The kinds of atom a rule makes true, the kinds its head only reads, and the atoms of its head as written."""
    head = rule.head
    if head.ast_type.name == "Literal":
        if head.atom.ast_type.name == "SymbolicAtom":
            if head.sign != A.Sign.NoSign:
                raise Refused("a head cannot start with not. Write the rule the other way round, or as a rule without a head")
            return _signatures(head.atom.symbol), set(), [head.atom.symbol]
        return set(), set(), []
    made, read, terms = set(), set(), []
    for element in head.elements:
        literal = element.literal
        if literal.atom.ast_type.name != "SymbolicAtom" or literal.sign != A.Sign.NoSign:
            raise Refused("each part of a choice or of an either-or head must be an atom")
        made |= _signatures(literal.atom.symbol)
        terms.append(literal.atom.symbol)
        for condition in element.condition:
            read |= _atoms(condition)
    return made, read, terms


def _unifies(term, symbol):
    """Whether an atom as written could ever be this ground atom. Anything worked out counts as could."""
    todo = [(term, symbol)]
    while todo:
        term, symbol = todo.pop()
        kind = term.ast_type.name
        if kind == "Variable":
            continue
        if kind == "SymbolicTerm":
            if term.symbol != symbol:
                return False
        elif kind == "Function":
            if (symbol.type != C.SymbolType.Function or symbol.name != term.name or symbol.negative
                    or len(symbol.arguments) != len(term.arguments)):
                return False
            todo.extend(zip(term.arguments, symbol.arguments))
        elif kind == "Pool":
            if not any(_unifies(part, symbol) for part in term.arguments):
                return False
        elif kind == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus" \
                and term.argument.ast_type.name in ("Function", "Pool"):
            return False  # A classically negated atom is never an unknown, which is always positive.
        elif symbol.type != C.SymbolType.Number:
            return False  # Arithmetic and ranges only ever give numbers.
    return True


def _ground(node):
    return not any(part.ast_type.name in ("Variable", "Interval", "Pool") for part in _nodes(node))


def _sig(signature):
    name, arity, positive = signature
    return f"{'' if positive else '-'}{name}/{arity}"


class Program:
    """The facts, unknowns and rules, read and checked, with what each one defines and reads."""

    def __init__(self, job):
        self.entries, self.unknowns, offset = [], [], 0
        for section in ("facts", "unknowns", "rules"):
            for number, entry in enumerate(job[section], 1):
                where = f"{section[:-1].capitalize()} {number}"
                statements = read(entry["text"], offset, where)
                if not statements:
                    one = {"facts": "a fact", "unknowns": "an unknown", "rules": "a rule"}[section]
                    raise Refused(f"{where}: write {one}, not only a comment")
                item = dict(section=section, number=number, where=where, statements=statements, fixed=bool(entry.get("fixed")),
                            id=f"{section[0]}{number}", first=offset + 1, last=offset + entry["text"].count("\n") + 1)
                getattr(self, f"_{section}")(item)
                (self.unknowns if section == "unknowns" else self.entries).append(item)
                offset += entry["text"].count("\n") + 2
        self.items = [*self.entries, *self.unknowns]
        self.ask = [(name.lstrip("-"), int(arity), not name.startswith("-")) for name, arity in
                    (signature.rsplit("/", 1) for signature in job["ask"])]
        self.claim = self._claim(job.get("claim"))
        self._check()
        # Each ordering of terms the rules can nest deep goes through Milfoil's own count as clingo grounds it, in every
        # copy Milfoil makes of its rule. Where no rule orders anything, nothing is read for it.
        rules = [item for item in self.entries if item["section"] == "rules"]
        if any(_orders(statement) for item in rules for statement in item["statements"]):
            bounds, steady = _bounds(self.items), _steady(self.items)
            for item in rules:
                sure = item["read"] <= steady
                item["statements"] = [_measured(statement, item["where"], bounds, sure) for statement in item["statements"]]

    def _facts(self, item):
        for statement in item["statements"]:
            if (statement.ast_type.name != "Rule" or statement.body or statement.head.ast_type.name != "Literal"
                    or statement.head.atom.ast_type.name != "SymbolicAtom" or statement.head.sign != A.Sign.NoSign):
                raise Refused(f"{item['where']}: a fact is an atom with a full stop, such as married(husband). Put rules in rules")
            if any(part.ast_type.name == "Variable" for part in _nodes(statement)):
                raise Refused(f"{item['where']}: a fact cannot hold a variable. Put rules in rules")
        item["made"] = set().union(*(_head(statement)[0] for statement in item["statements"]))
        item["heads"] = [term for statement in item["statements"] for term in _made(statement)[2]]
        item["read"] = set()

    def _unknowns(self, item):
        statements = item["statements"]
        head = statements[0].head if len(statements) == 1 and statements[0].ast_type.name == "Rule" else None
        element = head.elements[0] if head is not None and head.ast_type.name == "Aggregate" and len(head.elements) == 1 else None
        where = item["where"]
        if element is not None and (head.left_guard or head.right_guard):
            raise Refused(f"{where}: an unknown may be so or not, so leave out the numbers around its braces, as in {{ court_separation }}.")
        if element is not None and element.condition:
            raise Refused(f"{where}: put the condition after :- , as in {{ adopted(aunt,son) }} :- step(aunt,son).")
        if element is not None and element.literal.atom.ast_type.name == "SymbolicAtom" and not _ground(element.literal):
            raise Refused(f"{where}: an unknown is one atom without variables, ranges or ;, so write each out, such as "
                          "{ busy(1) }. and { busy(2) }. Declare up to 10")
        if element is not None and statements[0].body and not _ground(statements[0]):
            raise Refused(f"{where}: an unknown's condition cannot hold a variable. Write it out, as in {{ adopted(aunt,son) }} :- step(aunt,son).")
        if (element is None or element.literal.sign != A.Sign.NoSign or element.literal.atom.ast_type.name != "SymbolicAtom"
                or element.literal.atom.symbol.ast_type.name not in ("Function", "SymbolicTerm")):
            raise Refused(f"{where}: declare one unknown atom as a choice, such as {{ court_separation }}. "
                          "or, when it only arises sometimes, { adopted(aunt,son) } :- step(aunt,son).")
        atom = C.parse_term(str(element.literal.atom.symbol))
        if atom.type != C.SymbolType.Function or atom.negative:
            raise Refused(f"{item['where']}: an unknown is an atom, such as court_separation")
        item["atom"] = atom
        item["made"] = _signatures(element.literal.atom.symbol)
        item["read"] = set().union(*(_atoms(literal) for literal in statements[0].body))

    def _rules(self, item):
        statements = item["statements"]
        if len(statements) != 1 or statements[0].ast_type.name != "Rule":
            raise Refused(f"{item['where']}: write exactly one rule in each entry, so that each has its own source")
        rule = statements[0]
        try:
            made, read, item["heads"] = _made(rule)
        except Refused as error:
            raise Refused(f"{item['where']}: {error}") from None
        item["made"] = made
        item["read"] = read | set().union(*(_atoms(literal) for literal in rule.body))
        # A head that may not hold makes a rule forbid, as a rule without a head does: #false, or a comparison, as in X < 5.
        item["constraint"] = rule.head.ast_type.name == "Literal" and rule.head.atom.ast_type.name in ("BooleanConstant", "Comparison")

    def _claim(self, text):
        if text is None:
            return None
        statements = read(text + ".", 0, "claim")
        if (len(statements) != 1 or statements[0].body or statements[0].head.ast_type.name != "Literal"
                or statements[0].head.atom.ast_type.name != "SymbolicAtom" or not _ground(statements[0].head)):
            raise Refused("claim: name one atom without variables, such as most(husband)")
        return C.parse_term(str(statements[0].head.atom.symbol))

    def _check(self):
        """Every predicate is stated, derived or declared unknown, and no unknown is also made true."""
        made, unknown = {}, {}
        for item in self.entries:
            for signature in sorted(item["made"]):
                made.setdefault(signature, item)
        for item in self.unknowns:
            for other in self.entries:
                if any(_unifies(term, item["atom"]) for term in other["heads"]):
                    raise Refused(f"{item['where']} ({item['atom']}) could also be made true by {other['where']}. An unknown is "
                                  "what nobody knows, so no fact or rule may make it true. Give one of them another name")
            for signature in sorted(item["made"]):
                unknown.setdefault(signature, item)
        atoms = [str(item["atom"]) for item in self.unknowns]
        for atom in atoms:
            if atoms.count(atom) > 1:
                raise Refused(f"Each unknown needs its own atom, and {atom} is declared twice")
        for item in self.items:
            for signature in sorted(item["read"] - made.keys() - unknown.keys()):
                raise Refused(f"{item['where']} reads {_sig(signature)}, but no fact states it, no rule makes it true and no unknown "
                              f"declares it. {_unstated(signature)}")
        for signature in self.ask:
            if signature in unknown and signature not in made:
                raise Refused(f"ask names {_sig(signature)}, which is an unknown. Ask for what follows from it")
            if signature not in made:
                raise Refused(f"ask names {_sig(signature)}, but no fact or rule makes it true")
        shown = set(self.ask)
        if self.claim is not None:
            signature = (self.claim.name, len(self.claim.arguments), self.claim.positive)
            if signature not in made:
                raise Refused(f"claim names {_sig(signature)}, but no fact or rule makes it true")
            shown.add(signature)
        self.shown = sorted(shown)


# Terms the rules build on themselves. clingo orders two terms argument by argument, and where the first is not the
# smaller it goes down both again the other way round, so ordering two terms nested D deep that differ near the bottom
# costs it about D * D steps of about 5 ns: half a second for two terms 9,120 deep, while every count stays far inside
# its limit. A #min or a #max over terms that may or may not be so orders each against the others, three times over. So
# each comparison with <, <=, > or >= of two terms the rules can nest deeper than SHALLOW, and each #min or #max over
# such terms, goes through a function of Milfoil's own as clingo grounds it (_held_order, _weighed). The function reads
# how deep the terms clingo built are, counts the work before clingo does it, and stops the job past ORDERS steps. So
# what was built decides, not what the rules could build: terms that stop shallow are ordered as written, however the
# rules build them. How deep a term can be is read from the rules alone (_bounds), only to leave the comparisons of
# shallow terms as clingo has them: each place an argument of an atom stands in, the places its values come from, and
# how much deeper a rule nests them.

_ORDERS = {"LessThan": "<", "LessEqual": "<=", "GreaterThan": ">", "GreaterEqual": ">="}
_CODES = ("LessThan", "LessEqual", "GreaterThan", "GreaterEqual", "Equal", "NotEqual")  # in a call of Milfoil's own
_HOLDS = (lambda a, b: a < b, lambda a, b: a <= b, lambda a, b: a > b, lambda a, b: a >= b, lambda a, b: a == b,
          lambda a, b: a != b)  # clingo's own order of its values, as the Python API gives it
SHALLOW = 16  # terms only this deep cost clingo at most 17 * 17 steps to order, so they are ordered as written
CALL, READ = 600, 300  # the steps a call of Milfoil's own costs, as many as clingo takes in that time, and a term read
_FLAT, _ANY = ("#value",), ("#any",)  # where a value written out comes from, and a value that can be as deep as any
_INFINITE = float("inf")


def _leaves(term):
    """Each variable in a term, with how many compound terms hold it, and how deep the deepest value written in it
    sits, or -1 where it holds none: in f(g(X),a), X at 2 and a at 1. A number worked out, as in N+1, or a range, is a
    value of its own, for whatever it is worked out from, it comes out a number."""
    found, deepest, todo = [], -1, [(term, 0)]
    while todo:
        node, at = todo.pop()
        kind = node.ast_type.name
        if kind == "Variable":
            if node.name != "_":
                found.append((node.name, at))
        elif kind == "Function" and node.arguments:
            todo += [(argument, at + 1) for argument in node.arguments]
        elif kind == "Pool":
            todo += [(argument, at) for argument in node.arguments]
        elif kind == "UnaryOperation" and A.UnaryOperator(node.operator_type).name == "Minus":
            todo.append((node.argument, at))  # -f(X) is f(X) classically negated, and -N a number
        elif kind == "SymbolicTerm":
            deepest = max(deepest, at + _depth(node.symbol))
        else:  # a constant, or a number worked out
            deepest = max(deepest, at)
    return found, deepest


def _places(atom):
    """The places of an atom's arguments, each with the term in it: (name, arity, positive, index)."""
    found, todo = [], [(atom.symbol, True)]
    while todo:
        term, positive = todo.pop()
        kind = term.ast_type.name
        if kind == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus":
            todo.append((term.argument, not positive))
        elif kind == "Pool":
            todo += [(part, positive) for part in term.arguments]
        elif kind == "Function":
            found += [((term.name, len(term.arguments), positive, at), argument) for at, argument in enumerate(term.arguments)]
    return found


def _sources(literals, outer=None):
    """Where each variable of these literals takes its values from: for each place, how many more compound terms hold
    the value than hold the term in that place, the most it can be. X in t(f(X)) is one less deep than t's argument, and
    Y in Y = f(X) one deeper than X. A value written out, as in Y = f(a), comes from _FLAT, as deep as it is written,
    and a number counted or summed, as in N = #count { ... }, at 0. One that a #min or a #max gives comes from what its
    first terms come from. Where = or an aggregate gives a value from variables with none, it comes from _ANY."""
    found = {name: dict(places) for name, places in (outer or {}).items()}

    def add(name, place, over):
        places = found.setdefault(name, {})
        if over > places.get(place, -_DEEPEST):
            places[place] = min(_DEEPEST, over)
            return True
        return False

    givers = []  # what gives values otherwise: each target term, with the terms and the sources its values come from
    for literal in literals:
        if literal.ast_type.name != "Literal" or literal.sign != A.Sign.NoSign:
            continue
        atom = literal.atom
        kind = atom.ast_type.name
        if kind == "SymbolicAtom":
            for place, term in _places(atom):
                for name, at in _leaves(term)[0]:
                    add(name, place, -at)
        elif kind == "Comparison" and len(atom.guards) == 1 and A.ComparisonOperator(atom.guards[0].comparison).name == "Equal":
            givers += [(atom.term, [atom.guards[0].term], None), (atom.guards[0].term, [atom.term], None)]
        elif kind in ("BodyAggregate", "Aggregate"):
            ranged = kind == "BodyAggregate" and A.AggregateFunction(atom.function).name in ("Min", "Max")
            for guard in (atom.left_guard, atom.right_guard):
                if guard is not None and A.ComparisonOperator(guard.comparison).name == "Equal":
                    if not ranged:
                        givers.append((guard.term, [], None))
                    else:
                        givers += [(guard.term, [element.terms[0]], element) for element in atom.elements if element.terms]
    rounds = 0
    while givers and rounds < 3:  # each round passes values on one step; a longer chain is read as coming from _ANY
        rounds += 1
        moved = False
        for target, values, element in givers:
            inner = found if element is None else _sources(element.condition, found)
            for value in values or [None]:
                variables, deepest = _leaves(value) if value is not None else ([], 0)
                for name, at in _leaves(target)[0]:
                    if deepest >= 0:
                        moved |= add(name, _FLAT, deepest - at)
                    for source, over in variables:
                        for place, depth in list(inner.get(source, {}).items()):
                            moved |= add(name, place, depth + over - at)
        if not moved:
            break
    for target, values, element in givers:
        inner = found if element is None else _sources(element.condition, found)
        if rounds >= 3 and moved or any(source not in inner for value in values for source, _ in _leaves(value)[0]):
            for name, at in _leaves(target)[0]:
                add(name, _ANY, 0)
    return found


_DEEPEST = 1 << 20  # deeper than any term written in a rule, so an offset never needs to be more


def _making(statement, outer=None):
    """The atoms a statement makes, each with the sources of its variables: the head, or each element of a choice or a
    disjunction, with its condition."""
    outer = _sources(list(statement.body)) if outer is None else outer
    head = statement.head
    if head.ast_type.name == "Literal":
        return [(head, outer)] if head.atom.ast_type.name == "SymbolicAtom" else []
    if head.ast_type.name in ("Aggregate", "Disjunction"):
        return [(element.literal, _sources(element.condition, outer)) for element in head.elements
                if element.literal.atom.ast_type.name == "SymbolicAtom"]
    return []


def _bounds(items):
    """How deep the terms in each place can be, at most: inf where a cycle of places nests them deeper each time round,
    as t(f(X),N+1) :- t(X,N) does, and otherwise the deepest a fact, an unknown or a rule writes there, with the nesting
    each rule adds on the way. Read in one pass over the places, a strongly connected part of them at a time, in an
    order where each part comes after every part it takes values from: a part one of whose own rules nests a term deeper
    is read as nesting it without end, though its other rules may take as much off again, and every place in a part is
    given the deepest that comes into it, for nothing in it nests deeper. So it never says shallow of a term that is
    deep, only, now and then, deep of one that is shallow, which then only goes through Milfoil's count."""
    edges = []
    for item in items:
        for statement in item["statements"]:
            if statement.ast_type.name != "Rule":
                continue
            for literal, sources in _making(statement):
                for place, term in _places(literal.atom):
                    variables, deepest = _leaves(term)
                    if deepest >= 0:
                        edges.append((_FLAT, place, deepest))
                    for name, at in variables:
                        edges += [(source, place, over + at) for source, over in sources.get(name, {_ANY: 0}).items()]
    following = {_FLAT: [], _ANY: []}
    for source, place, _ in edges:
        following.setdefault(source, []).append(place)
        following.setdefault(place, [])
    part = _components(following)
    members, entering, nesting = {}, {}, set()
    for node, root in part.items():  # the parts in the order _components closed them: each after every part it leads to
        members.setdefault(root, []).append(node)
    for source, place, over in edges:
        if part[source] == part[place]:
            if over > 0:
                nesting.add(part[place])
        else:
            entering.setdefault(part[place], []).append((source, over))
    bounds = {}
    for root in reversed(list(members)):
        if root in nesting or _ANY in members[root]:
            value = _INFINITE
        else:
            value = max([0, *(bounds[source] + over for source, over in entering.get(root, ()))])
        for node in members[root]:
            bounds[node] = value
    return bounds


def _orders(statement):
    """Whether a statement orders terms: with <, <=, > or >=, or with a #min or a #max."""
    return any(node.ast_type.name == "Guard" and A.ComparisonOperator(node.comparison).name in _ORDERS
               or node.ast_type.name == "BodyAggregate" and A.AggregateFunction(node.function).name in ("Min", "Max")
               for node in _nodes(statement))


def _deepest(term, sources, bounds):
    """How deep a term can be, at most, with its variables' values from where sources says, as deep as bounds says."""
    variables, deepest = _leaves(term)
    for name, at in variables:
        deepest = max(deepest, at + max(bounds.get(place, 0) + over for place, over in sources.get(name, {_ANY: 0}).items()))
    return deepest


def _steady(items):
    """The kinds of atom no unknown, choice or disjunction can change, nor a loop through not: what clingo works out
    whole while it grounds, as facts are. A kind no rule makes is steady, as it never holds. Read by kinds of atom, so
    it never says steady of what may go either way, only, now and then, not of what is."""
    rules = [item for item in items if item["section"] == "rules"]
    loose = set().union(*(item["made"] for item in items if item["section"] == "unknowns"))
    edges = {}
    for item in rules:
        for kind in item["read"]:
            edges.setdefault(kind, set()).update(item["made"])
    part = _components(edges)
    for item in rules:
        for rule in item["statements"]:
            turned = set().union(*(_atoms(literal) for literal in rule.body if not (
                literal.ast_type.name == "Literal" and literal.sign == A.Sign.NoSign and literal.atom.ast_type.name == "SymbolicAtom")))
            if rule.head.ast_type.name in ("Aggregate", "Disjunction") or any(
                    part.get(kind) == part.get(made) for kind in turned for made in item["made"]):
                loose |= item["made"]
    grew = True
    while grew:
        grew = False
        for item in rules:
            if item["read"] & loose and not item["made"] <= loose:
                loose |= item["made"]
                grew = True
    return set().union(*(item["made"] | item.get("read", set()) for item in items)) - loose


def _measured(statement, where, bounds, sure=False):
    """A rule with each ordering of terms the rules can nest deeper than SHALLOW sent through Milfoil's own count as
    clingo grounds it: a comparison as @__order(where, left, code, right, ...) > 0, which holds where it does, and the
    first term of an element of a #min or a #max as @__weigh(where, index, kind, term, shared...), the same term, its
    kind saying which it takes and, where sure, that the rule reads only what is steady (_steady). A
    comparison of more than two terms in a body or a condition, as in A < B < C, is split into its pairs, as clingo
    reads it, so a = in it gives its value as before. Everything else is as written."""
    if statement.ast_type.name != "Rule":
        return statement
    body = list(statement.body)
    outer = _sources([literal for literal in body if literal.ast_type.name == "Literal"])
    compare = lambda literals, sources, split=True: [part for literal in literals
                                                    for part in _compared(literal, sources, bounds, where, split)]

    def conditional(element):
        inner = _sources(element.condition, outer)
        return element.update(literal=compare([element.literal], inner, False)[0], condition=compare(element.condition, inner))

    changed, ranged = [], 0
    for at, literal in enumerate(body):
        if literal.ast_type.name == "ConditionalLiteral":
            changed.append(conditional(literal))
            continue
        atom = literal.atom
        if atom.ast_type.name == "Comparison":
            changed += compare([literal], outer, literal.sign == A.Sign.NoSign)
        elif atom.ast_type.name == "Aggregate":
            changed.append(literal.update(atom=atom.update(elements=[conditional(element) for element in atom.elements])))
        elif atom.ast_type.name == "BodyAggregate":
            function = A.AggregateFunction(atom.function).name
            shared = _binds(body[:at] + body[at + 1:]) - {"_"}  # the variables it shares with the rest of the rule
            elements = []
            for element in atom.elements:
                inner = _sources(element.condition, outer)
                terms = list(element.terms)
                if function in ("Min", "Max") and terms and _deepest(terms[0], inner, bounds) > SHALLOW:
                    here = literal.location
                    terms[0] = A.Function(here, "__weigh", [
                        A.SymbolicTerm(here, C.String(where)), A.SymbolicTerm(here, C.Number(ranged)),
                        A.SymbolicTerm(here, C.Number((function == "Max") + 2 * sure)), terms[0],
                        *(A.Variable(here, name) for name in sorted(_variables(element) & shared))], 1)
                elements.append(element.update(terms=terms, condition=compare(element.condition, inner)))
            ranged += function in ("Min", "Max")
            changed.append(literal.update(atom=atom.update(elements=elements)))
        else:
            changed.append(literal)
    head = statement.head
    if head.ast_type.name == "Literal":
        head = compare([head], outer, False)[0]
    elif head.ast_type.name in ("Aggregate", "Disjunction"):
        head = head.update(elements=[conditional(element) for element in head.elements])
    return statement.update(head=head, body=changed)


def _compared(literal, sources, bounds, where, split):
    """A literal, or the literals it stands for, with a comparison of two terms the rules can nest deeper than SHALLOW
    sent through _held_order. Where split, as for a comparison in a body or a condition that is not under not, each
    pair of a longer comparison stands on its own."""
    if literal.ast_type.name != "Literal" or literal.atom.ast_type.name != "Comparison":
        return [literal]
    atom = literal.atom
    sides = [atom.term, *(guard.term for guard in atom.guards)]
    names = [A.ComparisonOperator(guard.comparison).name for guard in atom.guards]
    deep = [_deepest(side, sources, bounds) for side in sides]
    if not any(name in _ORDERS and min(deep[k], deep[k + 1]) > SHALLOW for k, name in enumerate(names)):
        return [literal]
    if split and len(names) > 1:
        return [part for k, guard in enumerate(atom.guards)
                for part in _compared(literal.update(atom=atom.update(term=sides[k], guards=[guard])), sources, bounds, where, False)]
    here = literal.location
    arguments = [A.SymbolicTerm(here, C.String(where)), sides[0]]
    for name, side in zip(names, sides[1:]):
        arguments += [A.SymbolicTerm(here, C.Number(_CODES.index(name))), side]
    held = A.Guard(A.ComparisonOperator.GreaterThan, A.SymbolicTerm(here, C.Number(0)))
    return [literal.update(atom=A.Comparison(A.Function(here, "__order", arguments, 1), [held]))]


_DEPTHS = {}  # how deep each term read is, worked out once
_WORK = [0]  # the steps of ordering the job has taken so far
_WEIGHED = {}  # for each #min or #max and each value of the variables it shares with its rule, the terms it has taken


def _depth(symbol):
    """How many compound terms deep a value goes: 0 for a number, a constant or a string, 1 for f(a). Worked out once
    for each distinct term, whose arguments are read once, without recursion, so a deep term cannot overflow the stack."""
    todo = [(symbol, None)]
    while todo:
        top, arguments = todo[-1]
        if top in _DEPTHS:
            todo.pop()
            continue
        if arguments is None:
            arguments = top.arguments if top.type == C.SymbolType.Function else ()
            missing = [argument for argument in arguments if argument not in _DEPTHS]
            if missing:
                todo[-1] = (top, arguments)
                todo.extend((argument, None) for argument in missing)
                continue
        _DEPTHS[top] = 1 + max(_DEPTHS[argument] for argument in arguments) if arguments else 0
        todo.pop()
    return _DEPTHS[symbol]


def _measure(symbol):
    """How deep a term is, and how many terms Milfoil read for the first time to find out."""
    before = len(_DEPTHS)
    depth = _depth(symbol)
    return depth, len(_DEPTHS) - before


def _charge(steps, where, does, depth, instead):
    """Count steps of ordering against what the whole job may take, and stop it past that, before clingo takes them."""
    _WORK[0] += steps
    if _WORK[0] > ORDERS:
        raise Stopped(f"{where} {does} terms nested {depth:,} deep, as the rules built them. clingo's work to order two "
                      f"terms grows with the square of how deep they are, and the orderings the rules ask for would take it "
                      f"past {ORDERS:,} steps before the search began, counting each pair of levels it goes down as one. "
                      f"{instead}, such as the step each term was built at, or test the terms with = or !=")


def _held_order(where, first, *rest):
    """A comparison of terms the rules may nest deep, as clingo grounds it: 1 where it holds, 0 where it does not. Two
    terms ordered cost the square of the shallower one's depth, plus one, counted before clingo orders them; two that
    are the same term cost nothing, as clingo tells them apart at once."""
    names = [_CODES[code.number] for code in rest[::2]]
    does = f"orders with {next(_ORDERS[name] for name in names if name in _ORDERS)}"
    left, holds = first, True
    for name, right in zip(names, rest[1::2]):
        (one, read), (other, more) = _measure(left), _measure(right)
        steps = CALL + READ * (read + more) + ((min(one, other) + 1) ** 2 if name in _ORDERS and left != right else 0)
        _charge(steps, where.string, does, min(one, other), "Compare numbers instead")
        if not _HOLDS[_CODES.index(name)](left, right):
            holds = False
            break
        left = right
    return C.Number(int(holds))


def _weighed(where, index, kind, term, *shared):
    """The first term of an element of a #min or a #max, as clingo grounds it, the same term. clingo orders each such
    term against every other of its aggregate, three times over where the aggregate gives its rule a value: so the k-th
    term for the same values of the variables it shares costs 7 * k times the square of its depth, plus one. Where the
    rule reads only what is steady, clingo works the aggregate out as it grounds, each term against the one it holds so
    far: t(f(X),N+1) :- t(X,N), N < 30 over r(1..1000), with m(M) :- M = #max { X : d(X) }, grounds in 0.02 s. So such a
    term costs the square of its depth once."""
    key = (where, index, shared)
    taken = _WEIGHED[key] = _WEIGHED.get(key, 0) + 1
    depth, read = _measure(term)
    largest, sure = kind.number & 1, kind.number & 2
    _charge(CALL + READ * read + (1 if sure else 7 * taken) * (depth + 1) ** 2, where.string,
            f"takes the {'largest' if largest else 'smallest'} of", depth, f"Take the #{'max' if largest else 'min'} of numbers instead")
    return term


class _Ordering:
    """The functions of Milfoil's own that clingo calls as it grounds, by the names the rules call them by. The input
    can call none: it may not hold @ at all."""


_CONTEXT = _Ordering()
setattr(_CONTEXT, "__order", _held_order)
setattr(_CONTEXT, "__weigh", _weighed)


def _grounded(ctl):
    """Ground what a control holds, with Milfoil's own functions at hand, each #min and #max counted afresh."""
    _WEIGHED.clear()
    ctl.ground([("base", [])], context=_CONTEXT)


# Building what is grounded. Every statement the input holds reaches clingo as the node clingo's parser made of it.

_HERE = None


def _place():
    """Where Milfoil's own statements are, so that clingo's messages about them are never taken for the input's."""
    global _HERE
    if _HERE is None:
        spot = A.Position("<milfoil>", 1, 1)
        _HERE = A.Location(spot, spot)
    return _HERE


def _moved(node):
    """The same node, placed in Milfoil's own text."""
    changes = {}
    for key in node.child_keys:
        child = getattr(node, key)
        if child is None:
            continue
        changes[key] = _moved(child) if isinstance(child, A.AST) else [_moved(part) for part in child]
    if "location" in node.keys():
        changes["location"] = _place()
    return node.update(**changes)


def _term(value):
    return A.SymbolicTerm(_place(), C.Number(value) if isinstance(value, int) else value)


def _atom(name, *arguments):
    """An atom of Milfoil's own, which no input can name, because its name starts with _."""
    return A.Literal(_place(), A.Sign.NoSign, A.SymbolicAtom(A.Function(_place(), name, [
        argument if isinstance(argument, A.AST) else _term(argument) for argument in arguments], 0)))


def _rule(head, body):
    return A.Rule(_place(), head, [_moved(literal) for literal in body])


def _chosen(atoms):
    """A choice of each atom, { atom }., made from the atom itself and placed in Milfoil's own text. Its terms stay
    shared, as clingo keeps them, so an atom whose terms double at each step costs no more than clingo made of it,
    however long it is written out."""
    here = _place()
    return [A.Rule(here, A.Aggregate(here, None, [A.ConditionalLiteral(here, A.Literal(here, A.Sign.NoSign, A.SymbolicAtom(
        A.SymbolicTerm(here, atom))), [])], None), []) for atom in atoms]


def _own(text):
    """Statements Milfoil writes itself, read by the same parser and placed in Milfoil's own text."""
    found = []
    A.parse_string(text, found.append)
    return [_moved(statement) for statement in found[1:]]


def _pure(literal):
    """A positive atom with nothing worked out in it, which gives each of its variables a value."""
    if literal.ast_type.name != "Literal" or literal.sign != A.Sign.NoSign or literal.atom.ast_type.name != "SymbolicAtom":
        return False
    term = literal.atom.symbol
    if term.ast_type.name == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus":
        term = term.argument
    todo = [term]
    while todo:
        term = todo.pop()
        kind = term.ast_type.name
        if kind == "Function":
            todo.extend(term.arguments)
        elif kind not in ("Variable", "SymbolicTerm"):
            return False
    return True


def _variables(node):
    return {part.name for part in _nodes(node) if part.ast_type.name == "Variable"}


def _matched(term):
    """The variables clingo gives a value by matching this term against a value it already has: a variable, one under a
    function or in brackets, and one with a number added, taken away or multiplied by, as in f(X), X+1 or 2*X. clingo
    works out anything else from values it already has, and matches nothing in it."""
    kind = term.ast_type.name
    if kind == "Variable":
        return {term.name}
    if kind == "Function":
        return set().union(*(_matched(argument) for argument in term.arguments))
    if kind == "Pool":
        return set.intersection(*(_matched(part) for part in term.arguments)) if term.arguments else set()
    if kind == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus":
        return _matched(term.argument)
    if kind == "BinaryOperation" and A.BinaryOperator(term.operator_type).name in ("Plus", "Minus", "Multiplication"):
        if _variables(term.left) and _variables(term.right):
            return set()
        inside = _matched(term.right if _variables(term.right) else term.left)
        return inside if len(inside) == 1 and sum(part.ast_type.name == "Variable" for part in _nodes(term)) == 1 else set()
    return set()


def _gives(literal, bound):
    """The variables a literal gives a value, once those in bound have theirs: an atom that is so, = with one side known,
    or an aggregate such as S = #sum { ... } with everything in it known. None where it gives nothing yet, or only tests."""
    if literal.ast_type.name != "Literal" or literal.sign != A.Sign.NoSign:
        return None
    atom, kind = literal.atom, literal.atom.ast_type.name
    if kind == "SymbolicAtom":
        term = atom.symbol
        if term.ast_type.name == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus":
            term = term.argument  # an atom that is classically negated, such as -a(X)
        new = _matched(term) - bound
        return new if _variables(atom) <= bound | new else None  # An atom is joined over even where it gives nothing new.
    if kind == "Comparison":
        if len(atom.guards) != 1 or A.ComparisonOperator(atom.guards[0].comparison).name != "Equal":
            return None
        for known, other in ((atom.term, atom.guards[0].term), (atom.guards[0].term, atom.term)):
            # A side with _ in it has no value to give, as in X = f(_), which only tests an X given elsewhere.
            if "_" not in _variables(known) and _variables(known) <= bound and not _variables(other) <= bound:
                new = _matched(other) - bound
                return new if new and _variables(other) <= bound | new else None
        return None
    if kind in ("BodyAggregate", "Aggregate"):
        guards = [atom.left_guard, atom.right_guard]
        for at, guard in enumerate(guards):
            other = guards[1 - at]
            if guard is None or A.ComparisonOperator(guard.comparison).name != "Equal" or _variables(guard.term) <= bound:
                continue
            if other is not None and not _variables(other.term) <= bound:
                return None
            new = _matched(guard.term) - bound
            if new and _variables(guard.term) <= bound | new and all(_inside(element, bound) for element in atom.elements):
                return new
        return None
    return None


def _inside(element, bound):
    """Whether everything in an element of an aggregate has a value, from its condition or from outside."""
    if element.ast_type.name == "ConditionalLiteral":
        parts, condition = [element.literal, *element.condition], [element.literal, *element.condition]
    else:
        parts, condition = [*element.terms, *element.condition], list(element.condition)
    _, inner = _binding(condition, bound)
    return set().union(*(_variables(part) for part in parts)) <= inner


def _binding(literals, bound=()):
    """The literals that give variables their values, in an order in which each can, each with the variables it gives,
    and every variable they give."""
    bound, given, left = {"_", *bound}, [], list(literals)
    while True:
        for at, literal in enumerate(left):
            new = _gives(literal, bound)
            if new is not None:
                given.append((literal, new))
                bound |= new
                del left[at]
                break
        else:
            return given, bound


def _binds(literals, bound=()):
    """Variables these literals give a value for certain."""
    return _binding(literals, bound)[1]


def _safe(literals, bound=()):
    """The literals that keep their meaning on their own: those that give variables values, and anything over the
    variables they give."""
    given, bound = _binding(literals, bound)
    giving = {id(literal) for literal, _ in given}
    return [literal for literal in literals if id(literal) in giving or _variables(literal) <= bound], bound


def _silent_probes(number, rule, stated):
    """Rules that note which atoms a rule reads and finds missing. They change nothing else.

    A rule reads a fact as missing where it says not, or where it needs a stated kind of fact, with its variables
    already given. Only the kinds a fact or an unknown states count: a missing case of something the rules work out
    for themselves is what the rules say, not a fact anybody left unstated."""
    found, body = [], list(rule.body)

    def missing(literal):
        if (literal.ast_type.name != "Literal" or literal.atom.ast_type.name != "SymbolicAtom"
                or literal.atom.symbol.ast_type.name == "Pool" or "_" in _variables(literal)):
            return False
        kinds = _signatures(literal.atom.symbol)
        if literal.sign == A.Sign.Negation:
            return kinds <= stated
        return literal.sign == A.Sign.NoSign and _pure(literal) and kinds <= stated

    for at, literal in enumerate(body):
        rest = body[:at] + body[at + 1:]
        if literal.ast_type.name == "Literal" and literal.atom.ast_type.name == "SymbolicAtom":
            if missing(literal) and _variables(literal) <= _binds(rest):
                found.append((literal.atom.symbol, rest))
        elif literal.ast_type.name == "ConditionalLiteral":
            if missing(literal.literal):
                where, bound = _safe([*literal.condition, *rest])
                if _variables(literal.literal) <= bound:
                    found.append((literal.literal.atom.symbol, where))
        elif literal.atom.ast_type.name == "BodyAggregate":
            for element in literal.atom.elements:
                condition = list(element.condition)
                for inside, part in enumerate(condition):
                    if missing(part):
                        where, bound = _safe([*condition[:inside], *condition[inside + 1:], *rest])
                        if _variables(part) <= bound:
                            found.append((part.atom.symbol, where))
    return [_rule(_atom("__read", number, _moved(term)), where) for term, where in found]


_CHECKS = {  # how each operation shows that clingo's numbers wrapped round, read from the values it worked out
    "Plus": ["__wrap({n}) :- __op({n},{i},_L,_R,_V), _L > 0, _R > 0, _V < 0.", "__wrap({n}) :- __op({n},{i},_L,_R,_V), _L < 0, _R < 0, _V >= 0."],
    "Minus": ["__wrap({n}) :- __op({n},{i},_L,_R,_V), _L >= 0, _R < 0, _V < 0.", "__wrap({n}) :- __op({n},{i},_L,_R,_V), _L < 0, _R > 0, _V >= 0."],
    "Multiplication": ["__div({n},{i},_R,_V/_L) :- __op({n},{i},_L,_R,_V), _L != 0.", "__wrap({n}) :- __div({n},{i},_R,_B), _B != _R."],
    "Division": ["__rem({n}) :- __op({n},{i},_L,_R,_M), _M != 0."],
}


def _number_probes(number, rule):
    """Rules that note where a sum, difference or product passes what clingo's numbers hold, and where a division drops
    a remainder. Each changes nothing else.

    Each operation's parts and result are first put into an atom of Milfoil's own, so clingo works them out as plain
    numbers, and only then compared. clingo reasons about a comparison with arithmetic in it as a whole, which can hide
    a number that wrapped round. Every operation is checked: where the values it works with do not all come from what
    this analysis follows, its check reads the literals around it as written, as clingo reads them."""
    places = []  # each operation, with the literals that give its variables values (None for the rule's whole body),
    # and the comparison it sits in where clingo may match a value against it rather than work it out

    def collect(node, context, own=None):
        places.extend((part, context, own) for part in _nodes(node) if part.ast_type.name == "BinaryOperation")

    def one(literal, others):
        """A literal of a body or a condition, with the others to give its variables values. An atom that is so may give
        its own as well: a number that wrapped round can only make it match a fact it should not, and its check then
        holds too, for no fact holds a number past what clingo's numbers hold. Anything else never gives its own: a
        comparison that wrapped round could hide its own check."""
        if literal.ast_type.name == "Literal" and literal.sign == A.Sign.NoSign and literal.atom.ast_type.name == "SymbolicAtom":
            collect(literal, [literal, *others])
        elif (literal.ast_type.name == "Literal" and literal.sign == A.Sign.NoSign and literal.atom.ast_type.name == "Comparison"
              and len(literal.atom.guards) == 1 and A.ComparisonOperator(literal.atom.guards[0].comparison).name == "Equal"):
            collect(literal, others, literal)
        else:
            collect(literal, others)

    def parts(condition, rest):
        for at, part in enumerate(condition):
            one(part, [*condition[:at], *condition[at + 1:], *rest])

    def element(item, rest):
        if item.ast_type.name == "ConditionalLiteral":
            collect(item.literal, [*item.condition, *rest])
        else:
            for term in item.terms:
                collect(term, [*item.condition, *rest])
        parts(list(item.condition), rest)

    body = list(rule.body)
    head = rule.head
    if head.ast_type.name == "Literal":
        collect(head, None)
    else:
        for guard in (getattr(head, "left_guard", None), getattr(head, "right_guard", None)):
            if guard is not None:
                collect(guard, None)
        for item in head.elements:
            element(item, body)
    for at, literal in enumerate(body):
        rest = body[:at] + body[at + 1:]
        if literal.ast_type.name == "ConditionalLiteral":
            element(literal, rest)
        elif literal.atom.ast_type.name in ("BodyAggregate", "Aggregate"):
            for guard in (literal.atom.left_guard, literal.atom.right_guard):
                if guard is not None:
                    collect(guard, rest)
            for item in literal.atom.elements:
                element(item, rest)
        else:
            one(literal, rest)
    probes = []
    for node, context, own in places:
        kind = A.BinaryOperator(node.operator_type).name
        if kind not in _CHECKS:
            continue
        if context is None:
            where = body
        else:
            where, bound = _safe(context)
            if not _variables(node) <= bound:
                # Not every value it works with comes from what this analysis follows, as where clingo matches a value
                # against it, as in Y+1 = X. Then the check reads the literals as written, as clingo reads them, with the
                # comparison that matches, so whatever clingo works out, the check works out too. A comparison that
                # only tests is never read by its own check, and clingo gives its variables values from the rest.
                where = [*([own] if own is not None else []), *context]
        left, right = _moved(node.left), _moved(node.right)
        operator = A.BinaryOperator.Modulo if kind == "Division" else A.BinaryOperator(node.operator_type)
        index = len(probes)
        probes.append(_rule(_atom("__op", number, index, left, right, A.BinaryOperation(_place(), operator, left, right)), where))
        probes += _own(" ".join(check.format(n=number, i=index) for check in _CHECKS[kind]))
    return probes


def _sum_probes(number, rule):
    """Rules that note, for each sum in a rule, how many terms it adds and the largest of them, so that whether the sum
    could pass what clingo's numbers hold is worked out here, outside clingo's own arithmetic."""
    probes, body = [], list(rule.body)
    for at, literal in enumerate(body):
        if literal.ast_type.name != "Literal" or literal.atom.ast_type.name != "BodyAggregate":
            continue
        if A.AggregateFunction(literal.atom.function).name not in ("Sum", "SumPlus"):
            continue
        where, _ = _safe(body[:at] + body[at + 1:])
        # Names of Milfoil's own: the rule's own N or M must never turn the count or the largest term into a test.
        size, top = A.Variable(_place(), "_N"), A.Variable(_place(), "_M")
        counted = [A.BodyAggregateElement([_moved(term) for term in element.terms], [_moved(part) for part in element.condition])
                   for element in literal.atom.elements]
        largest = [A.BodyAggregateElement([A.UnaryOperation(_place(), A.UnaryOperator.Absolute, _moved(element.terms[0])),
                                           *(_moved(term) for term in element.terms)], [_moved(part) for part in element.condition])
                   for element in literal.atom.elements if element.terms]
        aggregate = lambda function, elements, variable: A.Literal(_place(), A.Sign.NoSign, A.BodyAggregate(
            _place(), A.Guard(A.ComparisonOperator.Equal, variable), getattr(A.AggregateFunction, function), elements, None))
        probes.append(A.Rule(_place(), _atom("__sum", number, at, size, top),
                             [*(_moved(part) for part in where), aggregate("Count", counted, size), aggregate("Max", largest, top)]))
    return probes


def _alone(literal):
    """Whether a literal holds one range and no choice of values, so the values it goes through are the range's own and
    _pooled counts them all. Two in one term, as in X = (1..1000,1..1000), go through every pair of their values, a million,
    where _pooled adds 2,000, so such a literal is counted as clingo goes through it."""
    kinds = [node.ast_type.name for node in _nodes(literal)]
    return kinds.count("Interval") == 1 and "Pool" not in kinds


def _ranged(literal):
    """Whether = gives a variable a range or a choice of values, as in X = 1..N or X = (1;2), each one more to go through."""
    return literal.atom.ast_type.name == "Comparison" and any(part.ast_type.name in ("Interval", "Pool") for part in _nodes(literal))


class Counts:
    """Rules of Milfoil's own that count each combination of values a statement's atoms go through, before clingo goes
    through them.

    clingo counts what it makes, and a rule whose comparisons throw away every combination makes nothing, however many it
    went through. So each join that can grow past what clingo counts anyway gets a rule of Milfoil's own, which makes an
    atom __try for each combination of values the join's atoms go through, in the order they are written, with nothing
    that tests them, so it makes at least as many statements as the join goes through, and the limit on statements stops
    it. The statement then reads __counted, which only that rule's atoms make, so clingo must work the count out before
    the statement itself. __counted is also a fact, so reading it never leaves anything out, and clingo goes through the
    statement just as it would have, saying the same about it. What clingo says about the count itself is Milfoil's own."""

    def __init__(self, number):
        self.number, self.rules, self.seen, self.spread = number, [], {}, itertools.count()

    def literal(self, given):
        """The atom that makes a join counted first, or None where the join cannot grow past what clingo counts anyway:
        a join over one atom goes through no more combinations than clingo made of that atom, and a range alone, with
        numbers for its bounds, goes through the values _pooled counts before clingo starts. The count goes over the
        atoms that give a value, and an assignment one of them needs a value from, as in a(X), Y = X+1, b(Y,Z). An atom
        or a test that gives nothing new only throws combinations away, so it is left out, as is an assignment that only
        works out a value from them."""
        growing = {id(literal) for literal, new in given if new and (literal.atom.ast_type.name == "SymbolicAtom" or _ranged(literal))}
        ranged = any(_ranged(literal) for literal, _ in given if id(literal) in growing)
        if len(growing) < 2 and not ranged:
            return None
        if len(growing) == 1 and all(_bounded(literal) and _alone(literal) for literal, _ in given if id(literal) in growing):
            return None  # _pooled counts it before clingo starts, and a count of its own would only go through it again
        kept, needs = [], set()
        for literal, new in reversed(given):
            if id(literal) in growing or new & needs:
                kept.insert(0, literal)
                needs |= _variables(literal) - new
        key = tuple(str(literal) for literal in kept)
        if key not in self.seen:
            index, names = len(self.seen), itertools.count()
            body = [_moved(_unnamed(literal, names)) for literal in kept]  # each _ gets a name, so each value it stands for counts
            variables = sorted(_outside(body) - {"_"})  # an aggregate's own variables stay inside it
            made = _atom("__try", self.number, index, *(A.Variable(_place(), name) for name in variables))
            read = _atom("__try", self.number, index, *(A.Variable(_place(), "_") for _ in variables))
            self.rules += [A.Rule(_place(), made, body), _rule(_atom("__counted", self.number, index), [read]),
                           _rule(_atom("__counted", self.number, index), [])]
            self.seen[key] = index
        return _atom("__counted", self.number, self.seen[key])

    def rule(self, statement):
        """The statement, with each of its joins counted before clingo goes through it."""
        if statement.ast_type.name != "Rule":
            return statement
        body = list(statement.body)
        given, _ = _binding(body)
        order = [id(literal) for literal, _ in given]
        # Aggregates that give a value go first, in the order they give it, so each is counted with what it reads counted.
        for at in sorted(range(len(body)), key=lambda at: (order.index(id(body[at])) if id(body[at]) in order else len(body) + at)):
            literal = body[at]
            if literal.ast_type.name == "ConditionalLiteral":
                body[at] = self._element(literal, body[:at] + body[at + 1:])
            elif literal.atom.ast_type.name in ("BodyAggregate", "Aggregate"):
                rest = body[:at] + body[at + 1:]
                body[at] = literal.update(atom=literal.atom.update(
                    elements=[self._element(item, rest) for item in literal.atom.elements]))
        head = statement.head
        if head.ast_type.name in ("Aggregate", "Disjunction"):
            head = head.update(elements=[self._element(item, body) for item in head.elements])
        count = self.literal(_binding(body)[0])
        return statement.update(head=head, body=[*body, *([count] if count is not None else [])])

    def _element(self, item, rest):
        """An element with a condition, which clingo goes through again for each value of what it reads from outside:
        counted with the literals outside that give those values. A range in what the element makes or counts, as in
        1 { p(1..N) } 1 or #count { 1..N : n(N) }, makes an element for each value, all in one statement, so each range
        is counted as an assignment of a name of Milfoil's own, as in _V0 = 1..N."""
        condition = list(item.condition)
        outer, bound = _binding(rest)
        inner, _ = _binding(condition, bound)
        spread = [(A.Literal(_place(), A.Sign.NoSign, A.Comparison(A.Variable(_place(), name), [A.Guard(A.ComparisonOperator.Equal, node)])),
                   {name}) for part in _parts_of(item) for node in _nodes(part) if node.ast_type.name == "Interval"
                  for name in [f"_V{next(self.spread)}"]]
        inner += spread
        if not inner:
            return item
        outside = set().union(*(_variables(part) for part in [*condition, *_parts_of(item)])) & bound
        needed = []
        for literal, new in reversed(outer):  # only what gives the element its values from outside
            if new & outside:
                needed.insert(0, (literal, new))
                outside |= _variables(literal) - new
        count = self.literal([*needed, *inner])
        return item.update(condition=[*condition, count]) if count is not None else item


def _parts_of(item):
    """What an element works with besides its condition: the atom of a choice or a condition, or the terms of a tuple."""
    return [item.literal] if item.ast_type.name == "ConditionalLiteral" else list(item.terms)


def _unnamed(node, names):
    """The same node with each anonymous variable given a name of its own, which no input can use, for it starts with _."""
    if node.ast_type.name == "Variable":
        return node.update(name=f"_U{next(names)}") if node.name == "_" else node
    changes = {}
    for key in node.child_keys:
        child = getattr(node, key)
        if child is not None:
            changes[key] = _unnamed(child, names) if isinstance(child, A.AST) else [_unnamed(part, names) for part in child]
    return node.update(**changes) if changes else node


class Counter:
    """Counts ground statements as clingo makes them, and what clasp makes of each disjunction, and stops it at the
    limit."""

    def __init__(self, program=None):
        self.count, self.weights, self.shifted, self.program = 0, 0, 0, program
        self.disjunctions = []  # each ground disjunction's atoms, at most GROUND of them, to tell after grounding which go round

    def _tick(self):
        self.count += 1
        if self.count > GROUND:
            endless = _endless(self.program) if self.program is not None else None
            raise Grew(f"The rules, with Milfoil's own checks of them, grew past {GROUND:,} ground statements before the search "
                       "began, counting each combination of values a rule went through. "
                       f"{endless or 'Narrow the ranges, such as 1..1000'}, or split the question")

    def rule(self, choice, head, body):
        self._tick()
        if not choice and len(head) > 1:
            # clasp writes a disjunction out as a rule for each of its atoms, which reads every other one, so 5,000 atoms in
            # one disjunction take 1 GB, and each model the search goes through reads them all again (Solver.size).
            self.shifted += len(head) * (len(head) - 1)
            self.disjunctions.append(tuple(head))
            if self.shifted > SHIFTED:
                raise Grew(f"A disjunction in the rules holds {len(head):,} atoms once clingo grounds it. clingo makes a rule "
                           "of each atom of a disjunction that reads every other one, and the disjunctions come to more than "
                           f"{SHIFTED:,} such readings before the search began. Where exactly one atom is to hold, write a "
                           "choice, such as 1 { p(X) : q(X) } 1, or narrow the ranges, such as 1..1000")

    def weight_rule(self, choice, head, lower_bound, body):
        self._tick()
        self.weights = max(self.weights, abs(lower_bound), sum(abs(weight) for _, weight in body))

    def minimize(self, priority, literals):
        self._tick()


def _endless(program):
    """What to change where a rule builds a new value at each step of its own recursion, as n(X+1) :- n(X) does, and
    reads under not something that depends on what it makes, as not done(X) with done(X) :- n(X), X >= 3 does. clingo
    grounds every step such a loop can take before it can tell which of them the not leaves out, so the loop goes on
    without end, however soon the not would stop it. None where no rule does so."""
    following = {}
    for item in program.entries:
        for kind in item["read"]:
            following.setdefault(kind, set()).update(item["made"])
    ruled = set().union(*(item["made"] for item in program.entries if item["section"] == "rules"))
    for item in program.entries:
        for rule in item["statements"] if item["section"] == "rules" else ():
            if not _builds(rule, ruled) or not any(literal.ast_type.name == "Literal" and literal.sign == A.Sign.NoSign
                                            and _atoms(literal) & item["made"] for literal in rule.body):
                continue
            reached, todo = set(item["made"]), list(item["made"])
            while todo:
                for kind in following.get(todo.pop(), ()):
                    if kind not in reached:
                        reached.add(kind)
                        todo.append(kind)
            for literal in rule.body:
                if literal.ast_type.name == "Literal" and literal.sign == A.Sign.Negation and _atoms(literal) & reached:
                    return (f"{item['where']} builds a new value at each step of its own recursion and reads {literal}, "
                            "which depends on what the rule makes: clingo grounds every step such a loop can take before it "
                            "can tell which of them the not leaves out, so it goes on without end. Bound the steps in the "
                            "rule itself, such as with X < 100")
    return None


def _builds(rule, ruled):
    """Whether the atom a rule makes holds a value the rule works out, with nothing in the rule to bound it: arithmetic,
    or a function of a variable, written in it or given to one of its variables by =, as in n(X+1) or p(Y) with
    Y = f(X), where no comparison other than = tests a variable of the rule, as X < 100 would, and not every variable of
    the value stands in an atom of a kind no rule makes, as X does in m(X) where only facts state m: such an atom holds
    only the values the facts or an unknown give it, so the steps stop with them. ruled: every kind a rule makes."""
    head = rule.head
    if head.ast_type.name != "Literal" or head.atom.ast_type.name != "SymbolicAtom":
        return False
    if any(node.ast_type.name == "Comparison" and _variables(node) and any(
            A.ComparisonOperator(guard.comparison).name != "Equal" for guard in node.guards)
           for literal in rule.body for node in _nodes(literal)):
        return False
    bounded = {name for literal in rule.body if literal.ast_type.name == "Literal" and literal.sign == A.Sign.NoSign
               and literal.atom.ast_type.name == "SymbolicAtom" and not _atoms(literal) & ruled
               for _, term in _places(literal.atom) for name in _bare(term)}
    worked = lambda term: any(node.ast_type.name in ("BinaryOperation", "UnaryOperation")
                              or node.ast_type.name == "Function" and node.arguments and _variables(node)
                              for node in _nodes(term)) and not (_variables(term) and _variables(term) <= bounded)
    if any(worked(term) for _, term in _places(head.atom)):
        return True
    made = _variables(head)
    for literal in rule.body:
        if literal.ast_type.name != "Literal" or literal.sign != A.Sign.NoSign or literal.atom.ast_type.name != "Comparison":
            continue
        comparison = literal.atom
        if len(comparison.guards) != 1 or A.ComparisonOperator(comparison.guards[0].comparison).name != "Equal":
            continue
        sides = (comparison.term, comparison.guards[0].term)
        if any(one.ast_type.name == "Variable" and one.name in made and one.name not in bounded and worked(other)
               for one, other in (sides, sides[::-1])):
            return True
    return False


def _bare(term):
    """The variables a term holds as they are, or within functions or tuples, as X does in X, f(X) and (X,Y): an atom
    that holds the term gives each of them only values it holds. Not those it works on, as X in X+1."""
    if term.ast_type.name == "Variable":
        return {term.name} - {"_"}
    if term.ast_type.name == "Function":
        return set().union(*(_bare(argument) for argument in term.arguments))
    return set()


_ELEMENTS = ("ConditionalLiteral", "BodyAggregateElement", "HeadAggregateElement")
_MANY = 10 ** 15  # more than any limit, so a count past it is said as it, however many more clingo would make


def _joined(found, start=(1, 0, 1)):
    """Parts that go every way together, each given as how many ways it goes, and the values and nodes all of them hold,
    with start for the node that holds them: as many ways as the product of theirs, and each value and node of a part
    once for every way the others go."""
    ways, values, nodes = start
    for more, inside, held in found:
        ways, values, nodes = ways * more, values * more + inside * ways, nodes * more + held * ways
    return ways, values, nodes


def _spread(node):
    """How many ways a part of a statement goes once clingo writes out the pools in it, how many values its ranges with
    numbers for bounds go through in all of them, and how many nodes they hold in all: a pool goes each way its parts
    go, and the parts of anything else go every way together. An element of a condition or an aggregate is written out
    on its own, so it is left to its own count. Without recursion, so a deep term cannot overflow the stack."""

    def opened(node):
        """A leaf's count, or the frame that gathers a node's parts: whether it is a pool, the parts left, those done."""
        if node.ast_type.name == "Interval" and not _variables(node):
            low, high = _number(node.left), _number(node.right)
            if low is not None and high is not None:
                return (1, max(0, high - low + 1), sum(1 for _ in _nodes(node))), None
        parts = [part for key in node.child_keys for child in [getattr(node, key)] if child is not None
                 for part in ([child] if isinstance(child, A.AST) else child) if part.ast_type.name not in _ELEMENTS]
        return None, (node.ast_type.name == "Pool", parts, [])

    def closed(frame):
        pool, _, found = frame
        if pool:
            return tuple(sum(column) for column in zip(*found)) if found else (0, 0, 0)
        return _joined(found)

    found, frame = opened(node)
    if frame is None:
        return found
    stack = [frame]
    while True:
        frame = stack[-1]
        if frame[1]:
            found, inner = opened(frame[1].pop())
            if inner is None:
                frame[2].append(found)
            else:
                stack.append(inner)
            continue
        stack.pop()
        if not stack:
            return tuple(min(_MANY, count) for count in closed(frame))
        stack[-1][2].append(tuple(min(_MANY, count) for count in closed(frame)))


def _pooled(statement):
    """What clingo makes of a statement when it writes out the pools in it, before anything is grounded: how many rules,
    how many nodes they hold in all, how many values the ranges with numbers for bounds go through in them, and how many
    conditional literals each rule's body holds. clingo narrows the comparisons over such ranges in a body, a condition
    or a choice's elements before it grounds anything, a step for each value at worst, and makes all of a choice's
    elements in one statement, so their values are counted before it starts. A range in the one atom a rule makes is
    made one statement for each value, and counted as clingo makes them. A pool in the atom a rule makes, in a literal
    of its body or in an aggregate's bound copies the whole rule, once for each of its parts, and pools in different
    places multiply. A pool in an element of a choice or an aggregate, or in a condition, copies only that element or
    conditional literal, and then a pool in the atom of a conditional literal, in a body or a disjunction, copies the
    rule again for each copy of it, as in x :- b(1;2) : c(3;4), which clingo writes as four rules."""
    if statement.ast_type.name != "Rule":
        copies, values, nodes = _spread(statement)
        return copies, nodes, values, 0
    head, body = statement.head, list(statement.body)
    parts = [_spread(literal) for literal in body if literal.ast_type.name != "ConditionalLiteral"]
    made = _spread(head)
    if head.ast_type.name == "Literal":
        made = (made[0], 0, made[2])  # a range in the atom a rule makes is counted as clingo makes each statement
    copies, values, nodes = _joined([made, *parts])
    held = [0, 0]  # the values and nodes each copy of the rule holds in its elements
    conditions = 0

    def element(item):
        """An element whose pools copy only itself, inside each copy of the rule."""
        _, inside, count = _spread(item)
        held[0], held[1] = held[0] + inside, held[1] + count

    def conditional(item):
        """A conditional literal whose condition's pools copy it, and whose atom's pools then copy the rule for each copy
        of it: each copy of the rule takes one of the atom's ways for each copy of the conditional literal."""
        nonlocal copies, values, nodes
        times, inside, count = _joined([_spread(literal) for literal in item.condition])
        held[0], held[1] = held[0] + inside, held[1] + count
        ways, inside, count = _spread(item.literal)
        if ways == 1:
            held[0], held[1] = held[0] + times * inside, held[1] + times * count
            return times
        power = ways ** min(times, 64)  # past 64, two ways already give more than _MANY
        each = copies * times * (power // ways)
        copies, values, nodes = copies * power, values * power + each * inside, nodes * power + each * count
        copies, values, nodes = (min(_MANY, count) for count in (copies, values, nodes))
        return times

    if head.ast_type.name == "Disjunction":
        for item in head.elements:
            conditional(item)
    elif head.ast_type.name == "Aggregate":
        for item in head.elements:
            element(item)
    for literal in body:
        if literal.ast_type.name == "ConditionalLiteral":
            conditions += conditional(literal)
        elif literal.atom.ast_type.name in ("BodyAggregate", "Aggregate"):
            for item in literal.atom.elements:
                element(item)
    return (copies, min(_MANY, nodes + copies * held[1]), min(_MANY, values + copies * held[0]), min(_MANY, conditions))


def _pools(program, counted):
    """Why clingo would write out more of these statements than is counted, each with what _pooled makes of it, or None.
    Each ; in a rule's head or body copies the whole rule once for each of its parts, before anything is grounded, and
    the copies multiply: 16 literals such as p(0;1) make 65,536 rules, which take 1.2 GB. The parts of the statement that
    holds the most count twice, for one statement written out takes clingo more memory than as many parts spread over
    many: 80 rules of 1,024 copies each, 3.6M parts, took 660 MB, and one rule of 78,732 copies, 3.5M parts, about 1 GB,
    half again as much. Counted twice, one statement may hold 2.5M parts: 15 such literals in one rule took 614 MB. A ;
    in a condition copies only the conditional literal, and conditional literals cost clingo
    far more than they look (_crowd). Milfoil's own checks of a rule are counted with it. A rule that reads what it makes,
    as ok :- not ok, p0(0;1), …, p11(0;1) does, costs clingo about the square of its copies, as each copy is grounded
    again with every other: 4,096 such copies took 793 MB, and with ok in place of not ok 2.6 GB, where 4,096 copies of a
    rule that reads nothing it makes took 87 MB. The copies of every rule that makes and reads one kind of atom are
    grounded again with each other, as one rule's are: two such rules of 2,048 copies each took 785 MB, as one of 4,096
    did. So for each kind of atom, half the square of all those copies is counted as parts, beside their own."""
    nodes = sum(count[1] for _, count in counted)
    copies = {}
    for statement, count in counted:
        for kind in _rereads(statement) if count[0] > 1 else ():
            copies[kind] = copies.get(kind, 0) + count[0]
    again = sum(total ** 2 // 2 for total in copies.values())
    most = max((count[1] for _, count in counted), default=0)
    if nodes + again + most > POOLED:
        return (f"The ; in the rules write them out as {sum(count[0] for _, count in counted):,} rules before anything is "
                f"grounded, with {nodes:,} parts in all, Milfoil's own checks of them among them, and those of the statement "
                f"that holds the most, {most:,}, count twice, as one statement written out takes clingo more memory "
                f"than the same parts spread over many"
                + (f", and {again:,} more for the copies of a rule that reads what it makes, which clingo grounds again with "
                   "each other copy" if again else "")
                + f": past the {POOLED:,} counted. Each ; in a rule's head or "
                "body copies the whole rule once for each of its parts, and the copies multiply. Put the values in facts, "
                "such as v(0;1)., and read them from there, or split the question")
    total, steps = _crowd([count for _, count in counted])
    return _crowded(program, total) if steps > CONDITIONED else None


def _rereads(statement):
    """The kinds of atom a rule makes that it also reads, anywhere in its body."""
    if statement.ast_type.name != "Rule":
        return set()
    head = statement.head
    literals = [head] if head.ast_type.name == "Literal" else [element.literal for element in getattr(head, "elements", ())]
    made = set().union(*(_signatures(literal.atom.symbol) for literal in literals if literal.atom.ast_type.name == "SymbolicAtom"))
    return made & set().union(*(_atoms(literal) for literal in statement.body)) if made else set()


def _crowd(counts):
    """How many conditional literals in a body clingo grounds in a program, each statement given as _pooled counts it,
    and its work to ground them, in steps: the square of how many the program holds, and a hundredth of the cube of how
    many each rule holds. 7,000 of them written in 100 rules took clingo 16 s to ground, where 7,000 conditions of a
    choice took 0.04 s, and 1,024 in one rule took 3.4 s. Each step is about 335 ns of its work."""
    total = sum(count[0] * count[3] for count in counts)
    return total, total * total + sum(count[0] * count[3] ** 3 for count in counts) // 100


def _crowded(program, total, more=False):
    """Why the conditional literals of the rules are too many to ground, with the rule that holds the most of them. more:
    whether statements not yet counted hold more of them, where the count stopped at the first rule past the limit."""
    most, where = max(((_pooled(statement)[3], item["where"]) for item in program.entries if item["section"] == "rules"
                       for statement in item["statements"]), key=lambda pair: pair[0], default=(0, "A rule"))
    return (f"The rules hold {'more than ' if more else ''}{total:,} conditional literals once clingo writes out the ; in them, "
            f"with Milfoil's own checks of them, each of which repeats the rest of its rule; {where} holds {most:,}. clingo's "
            "work to ground them grows "
            "with the square of how many the rules hold, and with the cube of how many one rule holds, and would come to "
            f"more than {CONDITIONED:,} steps before the search began. Write one conditional literal over the values, such "
            "as b(X) : v(X), in place of one for each value, or split the question")


def _bounded(literal):
    """Whether every range in a literal has numbers for its bounds, so _pooled counts each value it goes through."""
    return all(not _variables(node) and _number(node.left) is not None and _number(node.right) is not None
               for node in _nodes(literal) if node.ast_type.name == "Interval")


def _mine(statement):
    """Whether a statement is one of Milfoil's own, as its checks and counts are, rather than one the input holds."""
    return statement.location.begin.filename == "<milfoil>"


def _number(term):
    """The number a term without variables works out to, or None where it is not a number."""
    try:
        value = C.parse_term(str(term))
    except RuntimeError:
        return None
    return value.number if value.type == C.SymbolType.Number else None


_TOO_MANY_NAMED = ("The search read more than {named:,} atoms from its answers, across the combinations of the unknowns, before "
                   "it had read every case. Ask about fewer predicates, or declare fewer unknowns")
_TOO_MANY_MODELS = ("The search went through as many models as it may, before it had gone through every case. Each model counts "
                    "as many as there are atoms that could go either way, so ask about fewer atoms, or narrow the ranges")
# Where the disjunctions add to what each model counts (Solver.size).
_TOO_MANY_READ = ("The search went through as many models as it may, before it had gone through every case. Each model counts "
                  "as many as there are atoms that could go either way, and an atom of a disjunction once more for each "
                  f"{READINGS} other atoms of it, which it reads in every model, so ask about fewer atoms, write a choice in "
                  "place of a long disjunction, or narrow the ranges")


class Solver:
    """One grounded program, and the conflicts, models, atoms read and bytes of atoms written the whole job may still
    spend."""

    budget, models, named, text = CONFLICTS, MODELS, NAMED, ANSWER

    def __init__(self, program, statements, own="", strict=True):
        said, negated = [], set()
        statements = [_positive(statement, negated) for statement in [*statements, *_own(own)]]
        statements += _own(_clashes(negated, strict))
        counted = [(statement, _pooled(statement)) for statement in statements]
        written = sum(count[2] for statement, count in counted if not _mine(statement))
        # A choice's copy without its bounds goes through the choice's own ranges again, and is charged to the choice: a
        # bounded choice holds as many values as an unbounded one, as the limit was set for the rules as written. So do
        # a loop's copies and its shadow, which the first look holds in place of the rule (_loose).
        checks = sum(count[2] for statement, count in counted if _mine(statement) and not _loose(statement))
        if written + checks > GROUND:
            raise Grew(f"The ranges written in the rules go through {written:,} values before the search begins, more than the "
                       f"{GROUND:,} counted. Narrow the ranges, such as 1..1000, or split the question" if not checks else
                       f"The ranges in the rules go through {written + checks:,} values before the search begins, more than the "
                       f"{GROUND:,} counted: {written:,} as written, and {checks:,} in Milfoil's own checks of them. Narrow the "
                       "ranges, such as 1..1000, or split the question")
        pooled = _pools(program, counted)
        if pooled is not None:
            raise Grew(pooled)
        self.ctl = C.Control(["--seed=1", "--parallel-mode=1"], logger=lambda code, message: said.append((code, message)),
                             message_limit=1000)
        counter = Counter(program)
        self.ctl.register_observer(counter)
        try:
            with A.ProgramBuilder(self.ctl) as builder:
                for statement in statements:
                    builder.add(statement)
            _grounded(self.ctl)
        except RuntimeError:
            raise Refused(_grounding(program, said)) from None
        self.ground, self.weights, shifted = counter.count, counter.weights, counter.shifted
        if cycled := _head_cycles(program):
            # clasp checks each model of a disjunction whose atoms reach each other through plain atoms for a smaller one,
            # before it gives the first: at 2,000 atoms that took 20 s, with no conflict, and it grows about as the fourth
            # power of the atoms. Such a disjunction's readings count CYCLED times.
            going = {atom.literal for name, arity, positive in cycled
                     for atom in self.ctl.symbolic_atoms.by_signature(name, arity, positive)}
            round_ = [len(head) for head in counter.disjunctions if not going.isdisjoint(head)]
            if shifted + (CYCLED - 1) * sum(n * (n - 1) for n in round_) > SHIFTED:
                raise Grew(f"A disjunction in the rules makes what it reads, through plain atoms, and holds "
                           f"{max(round_):,} atoms once clingo grounds it. "
                           "clingo then checks each answer of it for a smaller one before it gives the first, which takes "
                           f"about {CYCLED} times what writing it out does, and the disjunctions come to more than "
                           f"{SHIFTED:,} such readings before the search began. Where exactly one atom is to hold, write a "
                           "choice, such as 1 { p(X) : q(X) } 1, or narrow the ranges, such as 1..1000")
        for code, message in said:
            if message.startswith("<milfoil>"):
                continue  # A check of Milfoil's own, such as one that would divide by zero, which clingo then skips.
            if code in (C.MessageCode.OperationUndefined, C.MessageCode.VariableUnbounded, C.MessageCode.GlobalVariable):
                raise Refused(_undefined(program, message, code))
        self.conf = self.ctl.configuration.solve
        atoms = self.ctl.symbolic_atoms
        _wrapped(program, [atom.symbol.arguments[0].number for atom in atoms.by_signature("__wrap", 1) if atom.is_fact])
        _wrapped(program, [atom.symbol.arguments[0].number for atom in atoms.by_signature("__sum", 4)
                           if atom.symbol.arguments[3].type == C.SymbolType.Number
                           and atom.symbol.arguments[2].number * atom.symbol.arguments[3].number > 2**31 - 1], could=True)
        self.largest = _numbers(atom.symbol for atom in self.ctl.symbolic_atoms)
        if max(self.largest, self.weights) >= WRAP:
            raise Refused(f"A number in the rules reached {max(self.largest, self.weights):,}. clingo's numbers wrap round past "
                          "2,147,483,647 without a word, so the answer could not be trusted. Choose a larger unit, such as thousands")
        # What one model can go either way on, and what each model reads again of the disjunctions as clasp writes them out:
        # one atom of 1,000 that one of them holds reads the other 999 in every model, as it would 50 other atoms.
        self.size = max(1, sum(not atom.is_fact for atom in self.ctl.symbolic_atoms) + shifted // READINGS)
        self.too_many = _TOO_MANY_READ if shifted // READINGS else _TOO_MANY_MODELS

    def _room(self):
        """How many models this program may still go through, within what the whole job has left."""
        if Solver.budget <= 0:
            raise Stopped(f"The search stopped after {CONFLICTS:,} conflicts, before it had gone through every case")
        room = Solver.models // self.size
        if room < 1:
            raise Stopped(self.too_many)
        return room

    def _spent(self):
        """Charge the last search to the whole job: its conflicts, and its models, each counted as many as there are
        atoms that could go either way, and a search that found none as if it found one."""
        statistics = self.ctl.statistics
        Solver.budget -= int(statistics["solving"]["solvers"]["conflicts"])
        found = int(statistics["summary"]["models"]["enumerated"])
        Solver.models -= max(1, found) * self.size
        return found

    def solve(self, assumptions=(), mode="auto", models=1, project="no", optimize="ignore", collect=None, limit=None):
        """One search within the conflicts and models still left. Gives what collect made of each model, and whether there
        was one. Where each model only adds to what may hold, or takes from what must, only the last one is read."""
        room = self._room()
        wanted = min(models, room) if models else room
        self.conf.enum_mode, self.conf.models, self.conf.project, self.conf.opt_mode = mode, str(wanted), project, optimize
        self.conf.solve_limit = str(Solver.budget)
        seen, found, enough = [], False, False
        if mode in ("brave", "cautious"):
            result = self.ctl.solve(assumptions=_assumed(assumptions), on_last=lambda model: seen.append(collect(model)))
            found = bool(result.satisfiable)
        else:
            with self.ctl.solve(assumptions=_assumed(assumptions), yield_=True) as handle:
                for model in handle:
                    found = True
                    if collect is not None and (item := collect(model)) is not None:
                        seen.append(item)
                    if limit and len(seen) >= limit:
                        enough = True
                        handle.cancel()
                        break
                result = handle.get()
        went = self._spent()
        if result.unknown and not enough:
            raise Stopped(f"The search stopped after {CONFLICTS:,} conflicts, before it had gone through every case")
        if not enough and not result.exhausted and wanted < (models or wanted + 1) and went >= wanted:
            raise Stopped(self.too_many)
        # Reading a model's atoms here costs far more than clingo's search for them, so each atom read is counted too.
        Solver.named -= sum(len(item) for item in seen if isinstance(item, (list, tuple)))
        if Solver.named < 0:
            raise Stopped(_TOO_MANY_NAMED.format(named=NAMED))
        return seen, found

    def core(self, assumptions):
        """The assumptions that cannot all hold together, or None if they can."""
        self._room()
        self.conf.enum_mode, self.conf.models, self.conf.project, self.conf.opt_mode = "auto", "1", "no", "ignore"
        self.conf.solve_limit = str(Solver.budget)
        with self.ctl.solve(assumptions=_assumed(assumptions), yield_=True) as handle:
            result = handle.get()
            core = handle.core() if result.unsatisfiable else None
        self._spent()
        if result.unknown:
            raise Stopped(f"The search stopped after {CONFLICTS:,} conflicts, before it had gone through every case")
        return core

    def literal(self, symbol):
        found = self.ctl.symbolic_atoms[_as_grounded(symbol)]
        return found.literal if found is not None else None

    def fact(self, symbol):
        found = self.ctl.symbolic_atoms[_as_grounded(symbol)]
        return found is not None and found.is_fact


def _assumed(assumptions):
    return [(_as_grounded(symbol), value) for symbol, value in assumptions]


def _wrapped(program, numbers, could=False):
    """Refuse a program where an entry works out a number past what clingo's numbers hold."""
    if numbers:
        item = program.items[min(numbers)]
        raise Refused(f"{item['where']} {'could work' if could else 'works'} out a number past 2,147,483,647, where clingo's numbers "
                      "wrap round without a word, so the answer could not be trusted. Choose a larger unit, such as thousands")


def _entry(program, message):
    """The entry a message of clingo's is about, by its line."""
    try:
        line = int(message.split(":")[1])
    except (IndexError, ValueError):
        return "A rule"
    return next((item["where"] for item in program.items if item["first"] <= line <= item["last"]), "A rule")


_ADVICE = {
    "OperationUndefined": "clingo would leave out that rule for those values without a word, so add a condition that keeps it to "
                          "values where it is defined, such as N > 0",
    "VariableUnbounded": "clingo would leave it out without a word, so give the variable a value from an atom first",
    "GlobalVariable": "Work the value out in the condition instead, as in #sum { W,Z : a(Z), W = X*3 }",
}


def _undefined(program, message, code):
    """A grounding message, pointed at the entry it is about, with what to change."""
    first, *rest = message.strip().split("\n")
    text = first.split(": ", 2)[-1].strip().rstrip(":")
    detail = " ".join(part.strip() for part in rest)
    return f"{_entry(program, message)}: {text}{f' ({detail})' if detail else ''}. {_ADVICE[code.name]}"


def _grounding(program, said):
    """Why clingo would not ground the program, pointed at the entry, with what to change."""
    for code, message in said:
        if message.startswith("<milfoil>") or code != C.MessageCode.RuntimeError:
            continue
        unsafe = re.findall(r"note: '([^']+)' is unsafe", message)
        if unsafe:
            names = " and ".join(dict.fromkeys(unsafe))
            return (f"{_entry(program, message)}: {names} {'gets' if len(set(unsafe)) == 1 else 'get'} no value. Every variable in a "
                    "rule needs its value from an atom in the same rule that is not under not, as X does in b(X) :- a(X)")
        return f"{_entry(program, message)}: {message.strip().split(chr(10))[0].split(': ', 2)[-1]}"
    return "clingo could not ground Milfoil's own checks of these rules, which is a fault in Milfoil. Write the rules more simply"


def _guarded(statement, *names):
    """The same statement, holding only while Milfoil's own atoms are true."""
    return statement.update(body=[*statement.body, *(_atom(*name) for name in names)])


def _not(name):
    return A.Literal(_place(), A.Sign.Negation, A.SymbolicAtom(A.Function(_place(), name, [], 0)))


def _strict(number, statement, item, loop=None, beneath=False, shadowed=False, grounded=False):
    """A rule as the search reads it. A rule that can rule a case out by itself holds that part of it only while
    __strict does, as a rule without a head does, so the combinations of the unknowns that can arise are found without
    it: the bounds of a choice, as in { works(P) : person(P) } = 1, and a disjunction whose every part has a condition,
    which holds nothing where no condition holds. A clash between an atom and its classical negation is guarded where
    the program is grounded (_positive). A rule on an odd loop through not, as ok :- not ok, can leave no case at all
    (_looped, which gives the kinds of atom on its loop). Where no unknown's condition depends on it (_beneath), it holds
    only while __strict does, whole. Where one does, it is otherwise a choice of what it makes, with the same body, as in
    { ok } :- not ok, wherever the loop can go round in that combination: that makes nothing the rule could not make, and
    always leaves a case, as a choice without its bounds does. Where the loop cannot go round, it holds as written: as a
    choice it could leave unmade what the rule makes, and a condition that reads it under not would then hold where no
    case has it so. The loop goes through the rule only where the atom it makes is on a loop through not an odd number
    of times in the program as clingo grounds it (_odd_atoms): where a attacks b and b attacks c, in(c) is on none, so
    in(X) :- arg(X), not out(X) holds as written there, though its kinds of atom make a loop. And the loop can go round
    only where an atom of it that the rule reads other than plainly can hold, which its shadow tells (_shadows): for
    works(P) :- person(P), not excused(P) with excused(P) :- works(P), sick(P), wherever sick(P) is so. A choice reads
    the shadow under not not, so no atom holds through what the shadow makes, which holds in turn through it. A rule with
    a ; is read one part at a time, as clingo grounds it, each with its own atoms (_gates). A disjunction is read by its
    shadow alone: clingo grounds the condition of a part through atoms of its own, where a loop through it does not show.
    Where a loop has no shadow, its rule is a choice wherever the loop goes through it, and a disjunction is one in every
    combination."""
    if item["constraint"] or loop and not beneath:
        return [_guarded(statement, ("__strict",))]
    head = statement.head
    if loop and head.ast_type.name in ("Literal", "Disjunction"):
        if _pooled(statement)[0] > UNPOOLED:
            # Written out here, each copy would be three statements, which _pools would count only once clingo had them:
            # ok :- not ok, p0(0;1), …, p9(0;1) gave 3,073, and took gringo past 1 GB. Kept as written, clingo writes the
            # pools out itself, as they are counted, and the loop is a choice in every combination.
            return [_guarded(statement, ("__strict",)), _moved(_free(statement))]
        found, variants = [_guarded(statement, ("__strict",))], statement.unpool() if shadowed else []
        gates = [_gates(variant, loop) for variant in variants]
        odd = grounded and head.ast_type.name == "Literal"
        if not variants or None in gates:
            if not odd:  # The loop cannot be told apart, so it is a choice in every combination.
                return [*found, _moved(_free(statement))]
            for variant in statement.unpool():  # one atom for each __odd, whose ; clingo would pair with every part
                on = _odd(variant.head.atom.symbol)
                found += [_moved(_free(variant, on)), _moved(_plain(variant, on.update(sign=A.Sign.Negation)))]
            return found
        for variant, atoms in zip(variants, gates):
            on = [_odd(variant.head.atom.symbol)] if odd else []
            found += [_moved(_free(variant, *on, _can(atom, A.Sign.DoubleNegation))) for atom in atoms]
            found.append(_moved(_plain(variant, *(_can(atom, A.Sign.Negation) for atom in atoms))))
            found += [_moved(_plain(variant, atom.update(sign=A.Sign.Negation))) for atom in on]
        return found
    if head.ast_type.name == "Aggregate" and (head.left_guard is not None or head.right_guard is not None):
        loose = statement.update(head=head.update(left_guard=None, right_guard=None))
        return [_guarded(statement, ("__strict",)), _moved(loose.update(body=[*loose.body, _not("__strict")]))]
    if head.ast_type.name == "Disjunction" and head.elements and all(element.condition for element in head.elements):
        body = list(statement.body)
        outside = [A.Variable(_place(), name) for name in sorted(_outside(body) - {"_"})]
        none, some = _atom("__none", number, *outside), _atom("__some", number, *outside)
        free = A.ConditionalLiteral(_place(), _atom("__free", number, *outside), [none, _not("__strict")])
        return [statement.update(head=head.update(elements=[*head.elements, free])),
                _rule(none, [*body, some.update(sign=A.Sign.Negation)]),
                *(_rule(some, [*body, *element.condition]) for element in head.elements)]
    return [statement]


def _free(statement, *more):
    """A choice of what a rule makes, with the same body, holding only while __strict does not."""
    head = statement.head
    elements = list(head.elements) if head.ast_type.name == "Disjunction" else [A.ConditionalLiteral(_place(), head, [])]
    return statement.update(head=A.Aggregate(_place(), None, elements, None), body=[*statement.body, _not("__strict"), *more])


def _plain(statement, *more):
    """A rule as written, with the same body, holding only while __strict does not and wherever each of more holds."""
    return statement.update(body=[*statement.body, _not("__strict"), *more])


def _can(term, sign=None):
    """The atom of Milfoil's own that holds where the atom a term writes can hold at all, as its loop's shadow has it."""
    return A.Literal(_place(), A.Sign.NoSign if sign is None else sign, A.SymbolicAtom(A.Function(_place(), "__can", [term], 0)))


def _odd(term):
    """The atom of Milfoil's own that holds where the atom a term writes is on an odd loop of the ground program."""
    return A.Literal(_place(), A.Sign.NoSign, A.SymbolicAtom(A.Function(_place(), "__odd", [term], 0)))


def _gates(rule, kinds):
    """The atoms of a loop that a rule reads other than plainly, as written there: under not, in an aggregate or a
    conditional literal, or in the condition of a part of its head. An argument that holds a variable of its own, such as
    Q in #count { Q : excused(P,Q) }, or a range or a ;, which clingo goes through value by value, is read as _, so the
    gate holds wherever any atom of that form can: excused(P,_). None where the atom itself is a ;."""
    bound, found = _binds(rule.body), {}

    def gate(symbol):
        if symbol.ast_type.name == "UnaryOperation":
            inner = gate(symbol.argument)
            return None if inner is None else symbol.update(argument=inner)
        if symbol.ast_type.name != "Function":
            return None if symbol.ast_type.name == "Pool" else symbol
        loose = lambda term: not _variables(term) <= bound or any(node.ast_type.name in ("Interval", "Pool") for node in _nodes(term))
        return symbol.update(arguments=[A.Variable(_place(), "_") if loose(term) else term for term in symbol.arguments])

    parts = [literal for literal in rule.body if not (literal.ast_type.name == "Literal" and literal.sign == A.Sign.NoSign
                                                       and literal.atom.ast_type.name == "SymbolicAtom")]
    if rule.head.ast_type.name == "Disjunction":
        parts += [condition for element in rule.head.elements for condition in element.condition]
    for part in parts:
        for node in _nodes(part):
            if node.ast_type.name == "SymbolicAtom" and _signatures(node.symbol) & kinds:
                symbol = gate(node.symbol)
                if symbol is None:
                    return None
                found.setdefault(str(symbol), symbol)
    return list(found.values())


def _shadows(program, below, looped):
    """For each loop that an unknown's condition depends on, rules of Milfoil's own that tell where each of its atoms can
    hold at all, in the combination of the unknowns being tried: __can(excused(anna)) where excused(anna) can. Each rule,
    fact and unknown that makes an atom of the loop has one, which reads every atom of the loop as __can, leaves out what
    it reads of the loop under not, in an aggregate or in a conditional literal, and reads everything else as written, the
    unknowns as the combination sets them: __can(works(P)) :- person(P). and __can(excused(P)) :- __can(works(P)), sick(P).
    So it holds wherever the atom could hold in any case, the rules' own or the choices' of the first look, other than
    through a choice in the rules, which has none: a choice never forces what it makes, so the loop can always be broken
    there, and only another rule carries it round. It reads nothing on the loop but itself, so it makes no loop of its
    own, and it holds only while __strict does not. A loop gets
    none where a rule of it would leave a variable without a value, once what it reads of the loop is left out, or where it
    builds a term from what the shadow makes, as __can(n(X+1)) :- __can(n(X)) does, for without what stops the rules the
    shadow could grow without end. Gives each loop's rules by the entry they come from, or None."""
    found = {}
    for number, kinds in looped.items():
        if number not in below or kinds in found or program.entries[number]["statements"][0].head.ast_type.name not in ("Literal", "Disjunction"):
            continue
        made = {}
        for at, item in enumerate(program.items):
            if not item["made"] & kinds:
                continue
            if item["section"] == "rules" and all(statement.head.ast_type.name == "Aggregate" for statement in item["statements"]):
                continue  # A choice never forces what it makes, so a loop never goes round through it (_looped).
            if item["section"] == "unknowns":
                atom = A.SymbolicTerm(_place(), item["atom"])
                made[at] = [_rule(_can(atom), [A.Literal(_place(), A.Sign.NoSign, A.SymbolicAtom(atom)), _not("__strict")])]
                continue
            shadow = []
            for statement in item["statements"]:
                rules = _shadow(statement, kinds)
                if rules is None or any(not _settled(rule) or _grows(rule) for rule in rules):
                    break
                shadow += rules
            else:
                made[at] = shadow
                continue
            made = None
            break
        found[kinds] = made
    return found


def _shadow(statement, kinds):
    """A rule's shadow on a loop: each atom of the loop it makes as __can, from what it reads, with each atom of the loop
    it reads plainly as __can and what it reads of the loop otherwise left out. None where a part names kinds both on the
    loop and off it."""
    def kept(literal):
        if literal.ast_type.name == "Literal" and literal.atom.ast_type.name == "SymbolicAtom":
            signatures = _signatures(literal.atom.symbol)
            if not signatures & kinds:
                return literal
            if not signatures <= kinds:
                raise ValueError
            return _can(literal.atom.symbol) if literal.sign == A.Sign.NoSign else None
        return None if _atoms(literal) & kinds else literal  # an aggregate or a conditional literal over the loop is left out

    head = statement.head
    makes = lambda literal: literal.sign == A.Sign.NoSign and literal.atom.ast_type.name == "SymbolicAtom"
    if head.ast_type.name == "Literal":
        parts = [(head.atom.symbol, [])] if makes(head) else []
    else:
        parts = [(element.literal.atom.symbol, list(element.condition)) for element in head.elements if makes(element.literal)]
    try:
        body = [literal for literal in map(kept, statement.body) if literal is not None]
        found = []
        for symbol, condition in parts:
            signatures = _signatures(symbol)
            if not signatures & kinds:
                continue
            if not signatures <= kinds:
                return None
            more = [literal for literal in map(kept, condition) if literal is not None]
            found.append(_moved(A.Rule(_place(), _can(symbol), [*body, *more, _not("__strict")])))
        return found
    except ValueError:
        return None


def _settled(rule):
    """Whether every variable a rule of Milfoil's own needs gets a value: each in its head and its literals, and each
    that an aggregate or a conditional literal shares with the rest of the rule."""
    body, bound = list(rule.body), _binds(rule.body)
    needed = _variables(rule.head)
    for literal in body:
        inner = literal.ast_type.name == "ConditionalLiteral" or literal.atom.ast_type.name in ("BodyAggregate", "Aggregate")
        if not inner:
            needed |= _variables(literal)
            continue
        rest = _variables(rule.head).union(*(_variables(other) for other in body if other is not literal))
        needed |= _variables(literal) & rest
        if literal.ast_type.name == "Literal":
            needed |= set().union(*(_variables(guard.term) for guard in (literal.atom.left_guard, literal.atom.right_guard)
                                    if guard is not None))
    return needed <= bound


def _grows(rule):
    """Whether a rule of a loop's shadow builds a term from what the shadow makes: arithmetic, a range or a function of
    a variable, in what its head holds or in a comparison, where it reads __can."""
    if not any(literal.ast_type.name == "Literal" and literal.atom.ast_type.name == "SymbolicAtom"
               and literal.atom.symbol.ast_type.name == "Function" and literal.atom.symbol.name == "__can" for literal in rule.body):
        return False
    parts, todo = [], [rule.head.atom.symbol.arguments[0]]  # the atom, under its classical negation and in a ;, builds nothing
    while todo:
        term = todo.pop()
        if term.ast_type.name == "Pool":
            todo.extend(term.arguments)
        elif term.ast_type.name == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus":
            todo.append(term.argument)
        elif term.ast_type.name == "Function":
            parts += term.arguments
    parts += [literal for literal in rule.body if literal.ast_type.name == "Literal" and literal.atom.ast_type.name == "Comparison"]
    return any(node.ast_type.name in ("BinaryOperation", "UnaryOperation", "Interval")
               or node.ast_type.name == "Function" and not node.external and _variables(node)
               for part in parts for node in _nodes(part))  # a call of Milfoil's own builds nothing: only what it is given


def _loose(statement):
    """Whether a statement is one of the first look's own, which hold only while __strict does not: a choice's copy
    without its bounds, a loop's copies, and the shadow that tells where a loop can go round. Each goes through the ranges
    of the rule it comes from again."""
    return statement.ast_type.name == "Rule" and any(
        literal.ast_type.name == "Literal" and literal.sign == A.Sign.Negation and literal.atom.ast_type.name == "SymbolicAtom"
        and literal.atom.symbol.ast_type.name == "Function" and literal.atom.symbol.name == "__strict" for literal in statement.body)


def _outside(literals):
    """The variables a rule's literals share with the rest of it: in an aggregate only those of its guards, for a
    variable that occurs only inside one of its elements belongs to that element alone."""
    found = set()
    for literal in literals:
        atom = literal.atom if literal.ast_type.name == "Literal" else None
        if atom is not None and atom.ast_type.name in ("BodyAggregate", "Aggregate"):
            found |= set().union(*(_variables(guard.term) for guard in (atom.left_guard, atom.right_guard) if guard is not None))
        elif literal.ast_type.name != "ConditionalLiteral":
            found |= _variables(literal)
    return found


_NEGATED = "__neg"  # -a(X) as clingo is given it: __neg(a(X)), an atom of Milfoil's own


def _positive(statement, negated):
    """The statement with each classically negated atom written as an atom of Milfoil's own: -works(anna) as
    __neg(works(anna)), each signature so written added to negated. clingo rules out every case where an atom and its
    negation both hold, whether __strict is set or not. Written so, that clash is a constraint of Milfoil's own, which
    __strict guards as it guards every other. Only atoms change: a term such as the -p(X) in __read(1,-p(X)) stays."""
    kind = statement.ast_type.name
    if kind == "SymbolicAtom":
        return statement.update(symbol=_unnegated(statement.symbol, negated))
    if kind in ("Function", "SymbolicTerm", "Variable", "UnaryOperation", "BinaryOperation", "Interval", "Pool"):
        return statement
    changes = {}
    for key in statement.child_keys:
        child = getattr(statement, key)
        if child is not None:
            changes[key] = _positive(child, negated) if isinstance(child, A.AST) else [_positive(part, negated) for part in child]
    return statement.update(**changes) if changes else statement


def _unnegated(term, negated):
    kind = term.ast_type.name
    if kind == "UnaryOperation" and A.UnaryOperator(term.operator_type).name == "Minus":
        inner = term.argument
        if inner.ast_type.name == "Pool":
            return inner.update(arguments=[_unnegated(A.UnaryOperation(part.location, A.UnaryOperator.Minus, part), negated)
                                           for part in inner.arguments])
        if inner.ast_type.name == "Function":
            negated.add((inner.name, len(inner.arguments)))
            return A.Function(term.location, _NEGATED, [inner], 0)
        if inner.ast_type.name == "SymbolicTerm" and inner.symbol.type == C.SymbolType.Function:
            negated.add((inner.symbol.name, len(inner.symbol.arguments)))
            return A.Function(term.location, _NEGATED, [inner], 0)
        return term
    if kind == "SymbolicTerm" and term.symbol.type == C.SymbolType.Function and term.symbol.negative:
        negated.add((term.symbol.name, len(term.symbol.arguments)))
        return term.update(symbol=C.Function(_NEGATED, [_flipped(term.symbol)]))
    if kind == "Pool":
        return term.update(arguments=[_unnegated(part, negated) for part in term.arguments])
    return term


def _flipped(symbol):
    return C.Function(symbol.name, symbol.arguments, not symbol.positive)


def _as_grounded(symbol):
    """An atom as clingo holds it: a classically negated one as an atom of Milfoil's own (_positive)."""
    return C.Function(_NEGATED, [_flipped(symbol)]) if symbol.type == C.SymbolType.Function and symbol.negative else symbol


def _clashes(negated, strict):
    """For each signature written classically negated, a constraint that an atom and its negation never both hold,
    guarded by __strict as every constraint is, where the program has it."""
    found = []
    for name, arity in sorted(negated):
        terms = f"({','.join(f'_C{k}' for k in range(arity))})" if arity else ""
        found.append(f":- {name}{terms}, {_NEGATED}({name}{terms}){', __strict' if strict else ''}.")
    return " ".join(found)


def _show(signatures):
    """What to show of the atoms asked about. A classically negated atom is shown as the term it stands for, -a(X),
    wherever Milfoil's own __neg(a(X)) holds."""
    shown = []
    for name, arity, positive in signatures:
        if positive:
            shown.append(f"#show {name}/{arity}.")
        else:
            terms = f"({','.join(f'_S{k}' for k in range(arity))})" if arity else ""
            shown.append(f"#show -{name}{terms} : {_NEGATED}({name}{terms}).")
    return " ".join(shown)


_TOO_MANY_TERMS = ("Milfoil read more than {named:,} atoms and the terms in them, checking the numbers the rules made and reading "
                   "the answers, before it had read every case. Narrow the ranges, such as 1..1000, or split the question")


_TEXTS, _SIZES = {}, {}  # each atom read, written out once, and how long each term is written out


def _text(symbol):
    """An atom written out, once. The first time, its length counts against the answer's bytes before it is written,
    so an atom whose terms double at each step ends the job at the size the parent reads, not past it. Every atom
    read is in the answer at least once, so the answer would have run past that size anyway."""
    text = _TEXTS.get(symbol)
    if text is None:
        _spend(_written(symbol))
        text = _TEXTS[symbol] = str(symbol)
    return text


def _kept(answer):
    """A new answer, its atoms counted against the answer's bytes once more, for the answer lists each of them again."""
    _spend(sum(map(len, answer[0])) + sum(map(len, answer[1])))
    return answer


def _spend(size):
    """Count bytes the answer will hold. Each count is less than they take in it, so a job stopped here would have
    given an answer past the size the parent reads: it ends sooner, never otherwise."""
    Solver.text -= size
    if Solver.text < 0:
        raise TooLong(f"The answer ran past {_in_bytes(ANSWER)}, more than Milfoil reads. Ask about fewer predicates, or split "
                      "the question")


def _written(symbol):
    """How many characters a term takes written out, as str gives it, worked out once for each distinct term, whose
    arguments are read once."""
    todo = [(symbol, None)]
    while todo:
        top, arguments = todo[-1]
        if top in _SIZES:
            todo.pop()
            continue
        if arguments is None:
            arguments = top.arguments if top.type == C.SymbolType.Function else ()
            missing = [argument for argument in arguments if argument not in _SIZES]
            if missing:
                todo[-1] = (top, arguments)
                todo.extend((argument, None) for argument in missing)
                continue
        if arguments:
            count = len(arguments)
            # name(a,b), -name(a,b), (a,b), and (a,) for a tuple of one
            _SIZES[top] = (len(top.name) + (not top.positive) + 2 + sum(_SIZES[argument] for argument in arguments) + count - 1
                           + (not top.name and count == 1))
        else:
            _SIZES[top] = len(str(top))
        todo.pop()
    return _SIZES[symbol]


def _numbers(symbols):
    """The largest number in these atoms. Each distinct atom and term is read once, however many atoms share it, and
    each counts against the atoms the whole job may read, so a term made deep, or doubled at each step, as in
    t(f(X,X),N+1) :- t(X,N), costs no more than the terms clingo made."""
    largest, todo, seen = 0, list(symbols), set()
    while todo:
        symbol = todo.pop()
        if symbol in seen:
            continue
        seen.add(symbol)
        if len(seen) > Solver.named:
            raise Stopped(_TOO_MANY_TERMS.format(named=NAMED))
        if symbol.type == C.SymbolType.Number:
            largest = max(largest, abs(symbol.number))
        elif symbol.type == C.SymbolType.Function:
            todo.extend(symbol.arguments)
    Solver.named -= len(seen)
    return largest


def _parts(symbol):
    """An atom in parts the page can put into words without clingo: its predicate and each argument."""
    def part(argument):
        if argument.type == C.SymbolType.Number:
            return ["n", argument.number]
        if argument.type == C.SymbolType.String:
            return ["s", argument.string]
        if argument.type == C.SymbolType.Function and not argument.arguments and argument.name:
            return ["c", argument.name if argument.positive else "-" + argument.name]
        return ["t", str(argument)]
    return [f"{'' if symbol.positive else '-'}{symbol.name}/{len(symbol.arguments)}", [part(argument) for argument in symbol.arguments]]


_KEYS = {}  # each atom's place among the atoms an answer lists, worked out once
_RANKS = {}  # each term's rank at each level it sits at, in each order, so equal arguments share one rank
LEVELS = 3  # how many levels below an atom go in clingo's order exactly, such as the 9 in late(date(2026,9,30))


def _order(symbol):
    """An atom's place among the atoms an answer lists: clingo's own order, by its signature and then its arguments, a
    number by its value and a constant or a string by its characters, as far as LEVELS levels into its arguments, so
    p(g(-3)) comes before p(g(3)), and date(2026,9,30) before date(2026,10,1). Below that, two terms alike in signature
    go the shorter first and then by their text, so terms that grow at each step are listed smallest first. clingo's own
    comparison of two deep atoms costs the square of their depth, counted nowhere. This one costs no more than their
    text, which is counted before anything is built from it, and a term many atoms share is ranked once."""
    key = _KEYS.get(symbol)
    if key is None:
        _text(symbol)
        key = _KEYS[symbol] = _ranked(symbol, 0, True)
    return key


def _written_out(term):
    text = str(term)  # part of an atom's text, counted with it
    return len(text), text


def _shallow(symbol):
    """The same order as far as LEVELS levels into an atom's arguments, and no further. Nothing is written out for it,
    so atoms alike that far keep the order they came in."""
    return _ranked(symbol, 0, False)


def _ranked(symbol, level, written):
    """A term's rank as it sits level levels below an atom, worked out once for each: exact as far as LEVELS, and below
    that by its length and text where written, or by nothing."""
    found = _RANKS.get((symbol, level, written))
    if found is None:
        if level < LEVELS:
            found = _rank(symbol, lambda term: tuple(_ranked(argument, level + 1, written) for argument in term.arguments))
        else:
            found = _rank(symbol, _written_out if written else lambda term: ())
        _RANKS[(symbol, level, written)] = found
    return found


def _rank(symbol, inner):
    """A term's place in clingo's order: #inf, numbers, constants, negated constants, strings, then terms with
    arguments, by sign, by how many arguments, by name and then by inner(term), and #sup last."""
    kind = symbol.type
    if kind == C.SymbolType.Number:
        return (1, symbol.number)
    if kind == C.SymbolType.String:
        return (4, symbol.string)
    if kind == C.SymbolType.Function:
        if not symbol.arguments:
            return (2 if symbol.positive else 3, symbol.name)
        return (5, not symbol.positive, len(symbol.arguments), symbol.name, inner(symbol))
    return (0,) if kind == C.SymbolType.Infimum else (6,)


# The work.

def _limits(job):
    """The limits the parent sets. Only it writes them, never the input."""
    global GROUND, CONFLICTS, MODELS, NAMED, SECONDS, ANSWER
    limits = job.get("limits") or {}
    GROUND, CONFLICTS, MODELS, NAMED, SECONDS, ANSWER = (
        int(limits.get(key, value)) for key, value in
        (("ground", GROUND), ("conflicts", CONFLICTS), ("models", MODELS), ("named", NAMED), ("seconds", SECONDS),
         ("answer", ANSWER)))
    Solver.budget, Solver.models, Solver.named, Solver.text = CONFLICTS, MODELS, NAMED, ANSWER
    _TEXTS.clear()
    _DEPTHS.clear()
    _WEIGHED.clear()
    _WORK[0] = 0
    _SIZES.clear()
    _KEYS.clear()


def work(job):
    program = Program(job)
    unknown = [item["atom"] for item in program.unknowns]
    facts = [statement for item in program.entries if item["section"] == "facts" for statement in item["statements"]]
    choices = [item["statements"][0] for item in program.unknowns]
    stated = ({signature for item in program.entries if item["section"] == "facts" for signature in item["made"]}
              | {signature for item in program.unknowns for signature in item["made"]})
    rules, probes, below, looped, crowd = [], [], _beneath(program), _looped(program), []
    shadows, odd = _shadows(program, below, looped), _odd_atoms(program, below, looped)
    rules += [_rule(_atom("__odd", _term(symbol)), [A.Literal(_place(), A.Sign.NoSign, A.SymbolicAtom(_term(gate)))
                                                    for gate in gates]) for symbol, gates in odd or ()]
    for number, item in enumerate(program.items):
        counts = Counts(number)
        for at, statement in enumerate(item["statements"]):
            if item["section"] == "rules":
                # A rule on an odd loop through not holds only while __strict does. One no unknown's condition depends on
                # can only leave fewer cases, so it is otherwise left out; one a condition depends on is otherwise a
                # choice wherever its loop can go round, and as written where it cannot.
                loop = looped.get(number)
                rules += _strict(number, counts.rule(statement), item, loop, number in below, shadows.get(loop) is not None,
                                 odd is not None)
            found = _number_probes(number, statement)
            if statement.body:
                found += _silent_probes(number, statement, stated)
                found += _sum_probes(number, statement)
            # A check repeats the rest of its rule, so a rule with k conditional literals makes about k checks of k each,
            # which cost Milfoil the cube of k to go through, before clingo grounds them: so they are counted first.
            crowd += [_pooled(one) for one in [statement, *found]]
            total, steps = _crowd(crowd)
            if steps > CONDITIONED:
                rest = [*item["statements"][at + 1:], *(one for other in program.items[number + 1:] for one in other["statements"])]
                raise Grew(_crowded(program, total, more=any(_pooled(one)[3] for one in rest)))
            probes += [counts.rule(probe) for probe in found]
        rules += [counts.rule(shadow) for made in shadows.values() if made for shadow in made.get(number, ())]
        probes += counts.rules
    probes += [_rule(_atom("__open", k), list(item["statements"][0].body)) for k, item in enumerate(program.unknowns)]
    main = Solver(program, [*facts, *choices, *rules, *probes],
                  "#external __strict. #show __wrap/1. #show __rem/1. #show __open/1. " + _show(program.shown))
    # An unknown arises where its condition can be grounded: read from __open, which holds where the condition does.
    arises = [main.literal(C.Function("__open", [C.Number(k)])) is not None for k in range(len(unknown))]

    def fixed(mask):
        """The unknowns as one combination has them. One whose condition never holds is not so, and needs no saying."""
        return [(atom, bool(mask >> k & 1)) for k, atom in enumerate(unknown) if arises[k]]

    def opened(model):
        return sum(1 << k for k in range(len(unknown)) if model.contains(C.Function("__open", [C.Number(k)])))

    noted, held = {"__wrap": set(), "__rem": set()}, [0]

    def shown(model):
        """The atoms a model shows, with Milfoil's own taken out: the unknowns whose condition holds go to held."""
        found, held[0] = [], 0
        for symbol in model.symbols(shown=True):
            if symbol.name in noted:
                noted[symbol.name].add(symbol.arguments[0].number)
            elif symbol.name == "__open":
                held[0] |= 1 << symbol.arguments[0].number
            else:
                found.append(symbol)
        return found

    # Which combinations of the unknowns could arise at all: with every rule that only forbids something left out, and
    # each loop through not that a condition depends on read as a choice of what it makes.
    main.ctl.assign_external(C.Function("__strict"), False)
    combos = {}
    for mask in range(1 << len(unknown)):
        if any(mask >> k & 1 and not arises[k] for k in range(len(unknown))):
            continue  # Its condition never holds, so it cannot be so.
        seen, found = main.solve(fixed(mask), collect=opened, limit=1)
        if found:
            combos[mask] = seen[0]
    # Which of them the rules allow, and what follows in each.
    main.ctl.assign_external(C.Function("__strict"), True)
    answers, index, cases, atoms = [], {}, {}, {}
    for mask in sorted(combos):
        may, found = main.solve(fixed(mask), mode="brave", models=0, collect=shown)
        if not found:
            continue
        must, _ = main.solve(fixed(mask), mode="cautious", models=0, collect=shown)
        # Whose condition holds, as the rules have it: in every case of the combination. The pass that found it could
        # arise holds without what only forbids, such as a choice's bounds, so its model can leave out what they make.
        combos[mask] = held[0]
        may, must = sorted(may[-1], key=_order), sorted(must[-1], key=_order)
        for symbol in may:
            atoms.setdefault(_text(symbol), symbol)
        answer = (tuple(map(_text, must)), tuple(map(_text, may)))
        if answer not in index:
            index[answer] = len(answers)
            answers.append(_kept(answer))
        cases[mask] = index[answer]
    _wrapped(program, sorted(noted["__wrap"]))
    ruled = sorted(set(combos) - set(cases))
    # Facts nobody stated that a rule reads and finds missing. A declared unknown is missing only where it never arises,
    # not where the search showed that no case has it so, after which clingo leaves its atom out.
    silent = {}
    for atom in main.ctl.symbolic_atoms.by_signature("__read", 2):
        number, read_atom = atom.symbol.arguments
        if read_atom.type == C.SymbolType.Function and read_atom.name and (
                not arises[unknown.index(read_atom)] if read_atom in unknown else main.literal(read_atom) is None):
            silent[read_atom] = min(silent.get(read_atom, number.number), number.number)
    out = dict(unknowns=[dict(atom=str(atom), arises=arises[k]) for k, atom in enumerate(unknown)],
               combos=[[mask, combos[mask], cases.get(mask, -1)] for mask in sorted(combos)],
               answers=[dict(must=list(must), may=list(may)) for must, may in answers],
               dropped=[program.items[k]["id"] for k in sorted(noted["__rem"])],
               largest=main.largest, ground=[main.ground], ruled=[], ruled_more=0)
    if ruled or not cases:
        try:
            _give_up(program, unknown, arises, ruled, cases, out)
        except TooLong:
            raise
        except Stopped:
            # It grounds the rules once more, within what the whole job may still spend. The answer found stands, and so
            # does what to give up for each combination worked through before it ran out, each written whole.
            out["give_up_left"] = "stopped"
    reference = sum(1 << k for k, item in enumerate(job["unknowns"]) if item.get("usual"))
    _doubts(program, [*facts, *choices, *rules, *probes], unknown, arises, silent, reference, combos, out, atoms)
    # Every atom once, in the order each answer lists its atoms in, so the parent can list them so too.
    out["atoms"] = {text: _parts(symbol) for text, symbol in sorted(atoms.items(), key=lambda item: _order(item[1]))}
    if program.claim is not None:
        out["claim"] = str(program.claim)  # as clingo writes it, as every atom of the answer is written
    out["conflicts"] = CONFLICTS - Solver.budget
    out["models"] = MODELS - Solver.models
    out["named"] = NAMED - Solver.named
    return out


def _beneath(program):
    """The rules that make what an unknown's condition reads, the rules that make what those read or make, and so on: the
    only rules that can change whether a condition holds. Each other rule can only leave fewer cases."""
    wanted = set().union(*(item["read"] for item in program.unknowns))
    below, grew = set(), True
    while grew:
        grew = False
        for number, item in enumerate(program.entries):
            if item["section"] == "rules" and number not in below and item["made"] & wanted:
                below.add(number)
                wanted |= item["made"] | item["read"]
                grew = True
    return below


def _looped(program):
    """The rules on an odd loop through not, each with the kinds of atom on its loop: each rule that reads, under not, in
    an aggregate or in a conditional literal, something that depends on what it makes, as ok :- not ok, ok :- #count
    { 1 : ok } = 0, or works(P) :- person(P), not excused(P) with excused(P) :- works(P), sick(P) do. A part of a
    disjunction drops out where its condition fails, so each condition there is read as under not too: a ; g : a with
    g :- a leaves no case, as a :- not g with g :- a does. Only such a loop can leave no case by itself, once a choice's
    bounds, a clash and a disjunction with no part that holds are left out, and only one through not an odd number of
    times: works(anna) :- not rests(anna) with rests(anna) :- not works(anna) always leaves one, as every loop through not
    twice does (Fages, 1994). So the kinds of each part of the graph where each leads to each other are coloured two ways,
    by whether the turns between them are odd or even, and its rules count only where that fails. not not is two turns. An
    aggregate, a conditional literal and the condition of a disjunction's part can read what they read either way, as
    #count { 1 : ok } = 0 reads ok as not does and #count { 1 : ok } > 0 as a plain atom does, so a loop through one
    counts whatever else it goes through. A choice never forces what it makes, so a loop through what it makes can always
    be broken by leaving that unmade, and is left out: works(P) :- person(P), not excused(P) with { excused(P) } :-
    works(P), sick(P) always leaves a case. Its bounds are left out while what can arise is found, so this holds for one
    with bounds too. Read by kinds of atom, so a loop between two atoms of one kind counts, whichever atoms they are, and
    the ground program tells where one goes round (_odd_atoms). Each rule stands between what it reads and what it makes,
    so the graph grows as the rules' text does, and is gone through once, and then once more to colour it."""
    edges, ways, turned = {}, {}, {}
    for number, item in enumerate(program.entries):
        if item["section"] != "rules":
            continue
        reads = {}  # each kind the rule reads, with whether that read turns it an even number of times, an odd one, or either
        for rule in item["statements"]:
            for literal in rule.body:
                plainly = literal.ast_type.name == "Literal" and literal.atom.ast_type.name == "SymbolicAtom"
                for kind in _atoms(literal):
                    reads.setdefault(kind, set()).update(((1,) if literal.sign == A.Sign.Negation else (0,)) if plainly else (0, 1))
            if rule.head.ast_type.name in ("Aggregate", "Disjunction"):
                chosen = rule.head.ast_type.name == "Aggregate"  # a choice's part is made only where its condition holds
                for element in rule.head.elements:
                    for condition in element.condition:
                        for kind in _atoms(condition):
                            reads.setdefault(kind, set()).update(((1,) if condition.sign == A.Sign.Negation else (0,))
                                                                 if chosen else (0, 1))
        chooses = all(rule.head.ast_type.name == "Aggregate" for rule in item["statements"])
        edges[number] = set() if chooses else set(item["made"])  # a rule is a number, a kind of atom a tuple
        for kind, parity in reads.items():
            edges.setdefault(kind, set()).add(number)
            ways[kind, number] = parity
        turned[number] = {kind for kind, parity in reads.items() if 1 in parity}
    part, odd = _odd_parts(edges, ways)
    kinds = {}
    for node, root in part.items():
        if root in odd and isinstance(node, tuple):
            kinds.setdefault(root, set()).add(node)
    return {number: frozenset(kinds[part[number]]) for number, reads in turned.items()
            if part[number] in odd and any(part[kind] == part[number] for kind in reads)}


def _head_cycles(program):
    """The kinds of atom made by a disjunction in the rules whose kinds reach what it reads plainly, through what rules
    read plainly and make, as p(X) : r(X) :- go with go :- p(X) does: such a disjunction is not free of head cycles, and
    clasp checks each of its models for a smaller one. Read by kinds of atom, as _looped reads loops."""
    edges, disjunctions = {}, []
    for item in program.entries:
        if item["section"] != "rules":
            continue
        for rule in item["statements"]:
            plain = set().union(*(_atoms(literal) for literal in rule.body if literal.ast_type.name == "Literal"
                                  and literal.sign == A.Sign.NoSign and literal.atom.ast_type.name == "SymbolicAtom"))
            for kind in plain:
                edges.setdefault(kind, set()).update(item["made"])
            if rule.head.ast_type.name == "Disjunction" and len(rule.head.elements) and item["made"]:
                disjunctions.append((item["made"], plain))
    cycled = set()
    for made, plain in disjunctions:
        seen, todo = set(made), list(made)
        while todo:
            for following in edges.get(todo.pop(), ()):
                if following not in seen:
                    seen.add(following)
                    todo.append(following)
        if seen & plain:
            cycled |= made
    return cycled


def _odd_parts(edges, ways):
    """Which strongly connected part of a graph each node is in, and the parts closed by an odd number of turns: those
    whose nodes cannot be coloured two ways so that each edge with a turn joins two colours and each without one joins
    one. ways gives the turns an edge can take, 0 or 1 or either, and an edge it leaves out takes none."""
    part = _components(edges)
    colour, odd = {}, set()
    for start in part:
        if start in colour:
            continue
        colour[start], todo = 0, [start]
        while todo:
            node = todo.pop()
            for following in edges.get(node, ()):
                if part[following] != part[node]:
                    continue
                for parity in ways.get((node, following), (0,)):  # what a rule makes, it makes without a turn
                    if following not in colour:
                        colour[following] = colour[node] ^ parity
                        todo.append(following)
                    elif colour[following] != colour[node] ^ parity:
                        odd.add(part[node])
    return part, odd


class _Grounded:
    """The program as clingo grounds it, read as it goes: each rule that is not a choice, as the atoms it makes and the
    literals it reads, one after another in one array of numbers, and the atom each number stands for. A choice never
    forces what it makes, and a rule without a head or a body joins nothing, so each is left out. A literal of a count or
    a sum reads its atom as it is written where its weight is above 0, and the other way round where its weight is below
    0, since more of it then counts for less. Only an atom of a kind in wanted, or one of clingo's own, is kept: no other
    atom can be on a loop with them."""

    def __init__(self, wanted, free=frozenset()):
        self.wanted, self.rules, self.names, self.free, self.chosen = wanted, array.array("q"), {}, free, {}

    def rule(self, choice, head, body):
        if not choice and head and body:
            self.rules.extend((len(head), *head, len(body), *body))

    def weight_rule(self, choice, head, lower_bound, body):
        read = [literal if weight > 0 else -literal for literal, weight in body if weight] if not choice and head else []
        if read:
            self.rules.extend((len(head), *head, len(read), *read))

    def output_atom(self, symbol, atom):
        if atom:  # a fact has no number, and is on no loop
            self.names[atom] = symbol if (symbol.name, len(symbol.arguments), symbol.positive) in self.wanted else None
            if symbol in self.free:
                self.chosen[atom] = symbol


def _odd_atoms(program, below, looped):
    """The atoms that a rule on an odd loop, beneath an unknown's condition and with one atom for its head, makes where
    the loop goes through it in the program as clingo grounds it: the facts, the unknowns free wherever their conditions
    hold, and the rules beneath a condition, as written. A rule elsewhere makes nothing they read. Where a attacks b and
    b attacks c, in(X) :- arg(X), not out(X) with out(X) :- attacks(Y,X), in(Y) is a loop between kinds of atom, but its
    ground atoms make a chain, and in(c) is on no loop at all. A loop is read from the ground rules as _looped reads one
    from the rules as written, by parts coloured two ways, with a choice left out. A ground rule with a ; stands between
    what it reads and what it makes, as each rule does in _looped, so the graph grows as the ground program does, not as
    each head times its body. An atom of a loop's kinds is the only kind that can share a part with one, so only those
    and clingo's own atoms, which stand for what a count, a conditional literal or not not reads, are kept. Grounded
    once, with each combination of values a rule goes through counted as the search counts it (Counts), under a count of
    statements of its own, so a program that grows past the limit stops here as the search would. None where clingo
    would not ground it, or where its ranges go past the limit before it starts, which the search then says, as it says
    why."""
    heads = [number for number in looped if number in below and all(
        statement.head.ast_type.name == "Literal" for statement in program.entries[number]["statements"])]
    if not heads:
        return []
    statements = [*(statement for number, item in enumerate(program.entries) if item["section"] == "facts" or number in below
                    for statement in item["statements"]), *(item["statements"][0] for item in program.unknowns)]
    spread = [(statement, _pooled(statement)) for statement in statements]
    if sum(count[2] for _, count in spread) > GROUND or _pools(program, spread) is not None:
        return None
    counted = [statement for item in program.entries if item["section"] == "facts" for statement in item["statements"]]
    for number, item in enumerate(program.entries):
        if item["section"] != "facts" and number in below:
            counts = Counts(number)  # each combination of values counts, as in the search, so the same limit stops it
            counted += [*(counts.rule(statement) for statement in item["statements"]), *counts.rules]
    statements = [*counted, *(item["statements"][0] for item in program.unknowns)]
    # An unknown with no condition, of a kind no rule makes, goes either way in every combination, whatever the rules do:
    # a ground rule that reads it plainly takes its loop round only where it is so.
    made = set().union(*(item["made"] for item in program.entries if item["section"] == "rules"))
    free = frozenset(item["atom"] for item in program.unknowns
                     if not item["statements"][0].body and not item["made"] & made)
    reading = _Grounded(set().union(*(looped[number] for number in heads)), free)
    ctl = C.Control(["--warn=none"], logger=lambda code, message: None)
    ctl.register_observer(reading)
    ctl.register_observer(Counter(program))
    try:
        with A.ProgramBuilder(ctl) as builder:
            for statement in statements:
                builder.add(statement)
        _grounded(ctl)
    except RuntimeError:
        return None
    del ctl
    names, rules, edges, ways, at = reading.names, reading.rules, {}, {}, 0
    # The edges some rule makes whatever the free unknowns are, and for each other edge the free unknowns each rule that
    # makes it reads plainly, any one set of which takes it round.
    always, gated = {}, {}
    kept = lambda atom: names.get(atom, True) is not None
    while at < len(rules):
        made, node = [atom for atom in rules[at + 1:at + 1 + rules[at]] if kept(atom)], -at - 1
        at += 1 + rules[at]
        read = rules[at + 1:at + 1 + rules[at]]
        at += 1 + rules[at]
        gate = tuple(sorted({literal for literal in read if literal > 0 and literal in reading.chosen}))
        if len(made) > 1:  # A rule with a ; stands between what it reads and what it makes, so its edges grow as it does.
            edges[node], made = set(made), [node]
            always[node] = set(edges[node])
        for literal in read if made else ():
            atom, turn = abs(literal), int(literal < 0)
            if not kept(atom):
                continue
            following = edges.setdefault(atom, set())
            for head in made:
                if gate:
                    gated.setdefault((atom, head), set()).add(gate)
                else:
                    always.setdefault(atom, set()).add(head)
                if head in following:
                    was = ways.get((atom, head), (0,))
                    if turn not in was:
                        ways[atom, head] = (0, 1)
                else:
                    following.add(head)
                    if turn:
                        ways[atom, head] = (1,)
    # An atom that reads itself under not, as rests :- sick, not rests does, is on an odd loop by itself, and only the
    # rules that make it need be choices there: once they are, the other rules of its part leave a case whatever they
    # read of it, unless they make an odd loop of their own without it. So such a loop is taken out of the graph before
    # its parts are coloured, and its atom is on an odd loop where the loop's own rule can go round. Then the even loop
    # works :- not rests, rests :- not works holds as written beside it, and one of the two holds in every case.
    selves = {atom for atom, following in edges.items() if atom in following and 1 in ways.get((atom, atom), (0,))}
    plain = lambda graph: {atom: following - {atom} if atom in selves else following for atom, following in graph.items()}
    part, odd = _odd_parts(plain(edges), ways)
    # A part that is odd only through edges a free unknown gates is odd only where one of those gates holds: where none
    # does, what can go round is what the other edges leave, and no loop there is odd. So the same even loop holds as
    # written where rests :- sick, not rests cannot go round, wherever sick is not so.
    steady, alone = _odd_parts(plain(always), ways)
    makes = set().union(*(program.entries[number]["made"] for number in heads))
    gates = {}
    for (one, other), held in gated.items():
        if one != other and part.get(one) == part.get(other):
            gates.setdefault(part[one], set()).update(held)
    found = []
    for atom, symbol in names.items():
        if symbol is None or (symbol.name, len(symbol.arguments), symbol.positive) not in makes:
            continue
        if steady.get(atom) in alone or atom in selves and atom in always.get(atom, ()):
            found.append((symbol, ()))
            continue
        held = set(gates.get(part[atom], ())) if part.get(atom) in odd else set()
        held |= gated.get((atom, atom), set()) if atom in selves else set()
        found += [(symbol, tuple(reading.chosen[literal] for literal in gate)) for gate in sorted(held)]
    return found


def _components(edges):
    """Which strongly connected part of a graph each node is in, named by one of its nodes: two nodes share one where
    each leads to the other. Tarjan's way, without recursion, going through each node and edge once."""
    index, low, part, stack, held = {}, {}, {}, [], set()

    def enter(node):
        index[node] = low[node] = len(index)
        stack.append(node)
        held.add(node)
        return node, iter(edges.get(node, ()))

    for root in edges:
        if root in index:
            continue
        work = [enter(root)]
        while work:
            node, after = work[-1]
            for child in after:
                if child not in index:
                    work.append(enter(child))
                    break
                if child in held:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    while True:
                        member = stack.pop()
                        held.discard(member)
                        part[member] = node
                        if member == node:
                            break
    return part


def _give_up(program, unknown, arises, ruled, cases, out):
    """The fewest rules or facts to give up so that a case fits, and a set that cannot all hold together."""
    givable = [k for k, item in enumerate(program.entries) if not item["fixed"]]
    statements = []
    for k, item in enumerate(program.entries):
        statements += [_guarded(statement, ("__keep", k)) if k in givable else statement for statement in item["statements"]]
    statements += [item["statements"][0] for item in program.unknowns]
    own = " ".join(f"{{ __keep({k}) }}. :~ not __keep({k}). [1@0,{k}]" for k in givable) + " #project __keep/1. #show __keep/1."
    solver = Solver(program, statements, own, strict=False)  # here every rule holds in full, and so does every clash
    keep = {k: C.Function("__keep", [C.Number(k)]) for k in givable}
    literal = {k: solver.literal(atom) for k, atom in keep.items()}

    def dropped(model):
        if not model.optimality_proven:
            return None
        return tuple(program.entries[k]["id"] for k in givable if not model.contains(keep[k]))

    def fewest(assumptions):
        seen, _ = solver.solve(assumptions, models=0, project="project", optimize="optN", collect=dropped, limit=GIVE_UP + 1)
        unique = sorted(set(seen), key=lambda ids: (len(ids), [(i[0], int(i[1:])) for i in ids]))
        return [list(ids) for ids in unique[:GIVE_UP]], len(unique) > GIVE_UP

    def clash(assumptions):
        """Rules and facts that cannot all hold, whatever else is given up, and each of them needed for that."""
        core = solver.core([*assumptions, *((keep[k], True) for k in givable)])
        if core is None:
            return None
        inside = [k for k in givable if literal[k] is not None and literal[k] in set(core)]
        for k in list(inside):
            trial = [j for j in inside if j != k]
            if solver.core([*assumptions, *((keep[j], True) for j in trial)]) is not None:
                inside = trial
        return [program.entries[k]["id"] for k in inside]

    def fix(mask):
        return [(atom, bool(mask >> k & 1)) for k, atom in enumerate(unknown) if arises[k]]

    if not cases:
        sets, more = fewest([])
        out["none"] = dict(give_up=sets, more=more, clash=clash([]))
    for number, mask in enumerate(ruled[:RULED]):
        sets, more = fewest(fix(mask))
        out["ruled"].append([mask, dict(give_up=sets, more=more, clash=clash(fix(mask)) if number < CLASHES else None)])
    out["ruled_more"] = max(0, len(ruled) - RULED)
    out["ground"].append(solver.ground)


def _doubts(program, statements, unknown, arises, silent, reference, combos, out, atoms):
    """Each fact nobody stated that a rule read as not so, tried as if it were so, alone, in each combination of the
    unknowns that can arise: in every one where TRIES allows it, or else in as many as it allows, the ones nearest the
    combination the answer is read at first. Every fact tried is tried in the same combinations, and each try is charged
    to the conflicts and models of the whole job. Where those run out, the facts not yet tried in full are left out.

    Gives, for each fact tried, its answer in each combination as an index into silent_answers, or -1 where no case would
    fit. A fact that would drive a number past what clingo's numbers hold is left out and counted in silent_wrapped."""
    out.update(silent=[], silent_read=len(silent), silent_answers=[], silent_in=0, silent_wrapped=0, silent_left=None)
    if not silent or not combos:
        return
    near = min(combos, key=lambda mask: (bin(mask ^ reference).count("1"), mask))
    out["doubted_at"] = near
    facts = sorted(silent, key=lambda atom: (silent[atom], _shallow(atom)))[:SILENT]
    where = sorted(combos, key=lambda mask: (bin(mask ^ near).count("1"), mask))[:max(1, TRIES // len(facts))]
    out["silent_in"] = len(where)
    try:
        solver = Solver(program, [*statements, *_chosen(facts)], "#external __strict. #show __wrap/1. " + _show(program.shown))
    except Refused:
        out["silent_left"] = "numbers"  # a fact nobody stated drives a number too far, so none can be tried
        return
    except Grew:
        out["silent_left"] = "grew"  # with them, the rules would grow past what is counted
        return
    except TooLong:
        raise
    except Stopped:
        out["silent_left"] = "stopped"  # what the whole job may read ran out on reading what the rules then make
        return
    solver.ctl.assign_external(C.Function("__strict"), True)
    index, answers = {}, []

    def shown(model):
        return list(model.symbols(shown=True))  # read while the model lasts, and counted as atoms read

    try:
        for atom in facts:
            tried, wraps = [], False
            for mask in where:
                assumptions = ([(other, bool(mask >> k & 1)) for k, other in enumerate(unknown) if arises[k]] +
                               [(other, other == atom) for other in facts])
                may, possible = solver.solve(assumptions, mode="brave", models=0, collect=shown)
                if not possible:
                    tried.append([mask, -1])
                    continue
                must, _ = solver.solve(assumptions, mode="cautious", models=0, collect=shown)
                wraps = any(symbol.name == "__wrap" for symbol in may[-1])
                if wraps:
                    break
                may, must = sorted(may[-1], key=_order), sorted(must[-1], key=_order)
                answer = (tuple(map(_text, must)), tuple(map(_text, may)))
                for symbol in may:
                    atoms.setdefault(_text(symbol), symbol)
                if answer not in index:
                    index[answer] = len(answers)
                    answers.append(_kept(answer))
                tried.append([mask, index[answer]])
            if wraps:
                out["silent_wrapped"] += 1
                continue
            atoms.setdefault(_text(atom), atom)
            out["silent"].append(dict(atom=_text(atom), by=program.items[silent[atom]]["id"], at=tried))
    except TooLong:
        raise
    except Stopped:
        out["silent_left"] = "stopped"  # the search ran out before every fact was tried; those tried in full stand
    out["silent_answers"] = [dict(must=list(must), may=list(may)) for must, may in answers]
    out["ground"].append(solver.ground)


def _warm():
    """Load whatever clingo loads lazily, while files can still be opened."""
    ctl = C.Control(["--seed=1"], logger=lambda code, message: None)
    ctl.register_observer(Counter())
    with A.ProgramBuilder(ctl) as builder:
        A.parse_string("#external e. { a; c }. b :- a, e. :~ c. [1@0] #show b/0. #project a/0.", builder.add)
    ctl.ground([("base", [])])
    ctl.assign_external(C.Function("e"), True)
    for mode, opt in (("cautious", "ignore"), ("brave", "ignore"), ("auto", "optN")):
        ctl.configuration.solve.enum_mode, ctl.configuration.solve.models, ctl.configuration.solve.opt_mode = mode, "0", opt
        with ctl.solve(yield_=True, assumptions=[(C.Function("a"), True)]) as handle:
            for model in handle:
                model.symbols(shown=True)
                model.optimality_proven
            handle.get()
    with ctl.solve(yield_=True, assumptions=[(C.Function("b"), False), (C.Function("a"), True)]) as handle:
        handle.get()
        handle.core()
    ctl.configuration.solve.enum_mode, ctl.configuration.solve.models, ctl.configuration.solve.opt_mode = "brave", "0", "ignore"
    result = ctl.solve(assumptions=[(C.Function("a"), True)], on_last=lambda model: model.symbols(shown=True))
    result.exhausted, result.unknown, result.satisfiable
    list(ctl.symbolic_atoms.by_signature("b", 0))
    ctl.statistics["solving"]["solvers"]["conflicts"]
    ctl.statistics["summary"]["models"]["enumerated"]
    C.parse_term("a(1)")
    json.dumps({"warm": [1, "a"]})


def main():
    global C, A
    out, sys.stdout = sys.stdout, sys.stderr  # Libraries may print. Only the answer leaves here.
    job = json.load(sys.stdin)
    try:
        import clingo
        import clingo.ast
    except ImportError:  # This process may not see the packages the one that started it saw.
        json.dump(dict(unavailable=True), out)
        out.flush()
        return
    C, A = clingo, clingo.ast
    _limits(job)
    _warm()
    resource.setrlimit(resource.RLIMIT_CPU, (SECONDS, SECONDS + 5))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))  # From here no file opens.
    try:
        answer = work(job)
    except (Refused, Stopped) as error:
        answer = dict(error=str(error), stopped=isinstance(error, Stopped))
    except Exception as error:  # clingo reports its own errors as RuntimeError. Anything else is a fault here, said plainly.
        answer = dict(error=" ".join(f"{type(error).__name__}: {error}".split())[:300], stopped=False)
    text = json.dumps(answer)  # ASCII only, so its length is its size in bytes
    if len(text) > ANSWER:
        text = json.dumps(dict(error=f"The answer ran past {_in_bytes(ANSWER)}, more than Milfoil reads. Ask about fewer predicates, "
                                     "or split the question", stopped=True))
    out.write(text)
    out.flush()


def _in_bytes(count):
    """A number of bytes in words."""
    return f"{count >> 20:,} MB" if count >= 1 << 20 and not count % (1 << 20) else f"{count:,} bytes"


if __name__ == "__main__":
    main()
