"""Runs one clingo program in a process of its own: what follows in every case the unknowns leave open.

The job comes in as JSON on standard input, the answer leaves on standard output. Once the job is read, this process
can open no file at all, so an #include has nothing to read and cannot wait on a pipe. clingo's own parser then reads
each fact, unknown and rule, and every statement it finds is checked against a short list before anything is grounded.
Limits count ground statements and conflicts, never seconds, so a repeat gives the same answer. Only the standard
library loads with this file, so it can be found without loading clingo.
"""

import json
import re
import resource
import sys


GROUND = 200_000  # ground statements in one program
CONFLICTS = 400_000  # for the whole job
SECONDS = 120  # a backstop on computing. Reaching it is an error, never an answer
GIVE_UP = 8  # smallest ways to give up rules, for one combination
RULED = 32  # combinations ruled out that are worked through
CLASHES = 8  # of those, the ones whose clash is worked out
SILENT = 16  # facts nobody stated that are tried, one at a time
LARGEST = 10**8  # for a number written in the input
WRAP = 10**9  # a number this large means clingo's own numbers may have wrapped round past 2,147,483,647

C = A = None  # clingo and clingo.ast, loaded before the files close


class Refused(Exception):
    """The input cannot run as it is. The message says what to change."""


class Stopped(Exception):
    """A limit was reached. Reaching one is never an answer."""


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
_UNKNOWN = "If nobody knows whether it holds, declare it in unknowns, such as {example}. If it is so, state it as a fact"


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
        item["constraint"] = rule.head.ast_type.name == "Literal" and rule.head.atom.ast_type.name == "BooleanConstant"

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
                example = f"{{ {signature[0]}{'(' + ','.join('...' for _ in range(signature[1])) + ')' if signature[1] else ''} }}."
                raise Refused(f"{item['where']} reads {_sig(signature)}, but no fact states it, no rule makes it true and no unknown "
                              f"declares it. {_UNKNOWN.format(example=example)}")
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


def _binds(literals):
    """Variables these literals give a value for certain."""
    return set().union(*(_variables(literal) for literal in literals if _pure(literal)))


def _safe(literals):
    """The literals that keep their meaning on their own: atoms that are so, and anything over the variables they bind."""
    bound = _binds(literals)
    return [literal for literal in literals if _pure(literal) or _variables(literal) <= bound], bound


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
    a remainder. Each changes nothing else. Gives the probes, and whether some operation could not be checked.

    Each operation's parts and result are first put into an atom of Milfoil's own, so clingo works them out as plain
    numbers, and only then compared. clingo reasons about a comparison with arithmetic in it as a whole, which can hide
    a number that wrapped round."""
    places = []  # each operation, with the literals that give its variables values, or None for the rule's whole body

    def collect(node, context):
        places.extend((part, context) for part in _nodes(node) if part.ast_type.name == "BinaryOperation")

    def parts(condition, rest):
        """Each literal of a condition, with the others and the rest of the rule to give its variables values, but never
        itself: a comparison that wrapped round must not hide its own check."""
        for at, part in enumerate(condition):
            collect(part, [*condition[:at], *condition[at + 1:], *rest])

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
            collect(literal, rest)
    probes, unchecked = [], False
    for node, context in places:
        kind = A.BinaryOperator(node.operator_type).name
        if kind not in _CHECKS:
            continue
        if context is None:
            where = body
        else:
            where, bound = _safe(context)
            if not _variables(node) <= bound:
                unchecked = unchecked or kind != "Division"
                continue
        left, right = _moved(node.left), _moved(node.right)
        operator = A.BinaryOperator.Modulo if kind == "Division" else A.BinaryOperator(node.operator_type)
        index = len(probes)
        probes.append(_rule(_atom("__op", number, index, left, right, A.BinaryOperation(_place(), operator, left, right)), where))
        probes += _own(" ".join(check.format(n=number, i=index) for check in _CHECKS[kind]))
    return probes, unchecked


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
        size, top = A.Variable(_place(), "N"), A.Variable(_place(), "M")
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


class Counter:
    """Counts ground statements as clingo makes them, and stops it at the limit."""

    def __init__(self):
        self.count, self.weights = 0, 0

    def _tick(self):
        self.count += 1
        if self.count > GROUND:
            raise Stopped(f"The rules grew past {GROUND:,} ground statements before the search began. Narrow the ranges, "
                          "such as 1..1000, or split the question")

    def rule(self, choice, head, body):
        self._tick()

    def weight_rule(self, choice, head, lower_bound, body):
        self._tick()
        self.weights = max(self.weights, abs(lower_bound), sum(abs(weight) for _, weight in body))

    def minimize(self, priority, literals):
        self._tick()


class Solver:
    """One grounded program, and the conflicts the whole job may still spend."""

    budget = CONFLICTS

    def __init__(self, program, statements, own=""):
        said = []
        self.ctl = C.Control(["--seed=1", "--parallel-mode=1"], logger=lambda code, message: said.append((code, message)),
                             message_limit=1000)
        counter = Counter()
        self.ctl.register_observer(counter)
        try:
            with A.ProgramBuilder(self.ctl) as builder:
                for statement in [*statements, *_own(own)]:
                    builder.add(statement)
            self.ctl.ground([("base", [])])
        except RuntimeError:
            raise Refused(_grounding(program, said)) from None
        self.ground, self.weights = counter.count, counter.weights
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

    def solve(self, assumptions=(), mode="auto", models=1, project="no", optimize="ignore", collect=None, limit=None):
        """One search within the conflicts still left. Gives what collect made of each model, and whether there was one."""
        if Solver.budget <= 0:
            raise Stopped(f"The search stopped after {CONFLICTS:,} conflicts, before it had gone through every case")
        self.conf.enum_mode, self.conf.models, self.conf.project, self.conf.opt_mode = mode, str(models), project, optimize
        self.conf.solve_limit = str(Solver.budget)
        seen, found, enough = [], False, False
        with self.ctl.solve(assumptions=list(assumptions), yield_=True) as handle:
            for model in handle:
                found = True
                if collect is not None and (item := collect(model)) is not None:
                    seen.append(item)
                if limit and len(seen) >= limit:
                    enough = True
                    handle.cancel()
                    break
            result = handle.get()
        Solver.budget -= int(self.ctl.statistics["solving"]["solvers"]["conflicts"])
        if result.unknown and not enough:
            raise Stopped(f"The search stopped after {CONFLICTS:,} conflicts, before it had gone through every case")
        return seen, found

    def core(self, assumptions):
        """The assumptions that cannot all hold together, or None if they can."""
        if Solver.budget <= 0:
            raise Stopped(f"The search stopped after {CONFLICTS:,} conflicts, before it had gone through every case")
        self.conf.enum_mode, self.conf.models, self.conf.project, self.conf.opt_mode = "auto", "1", "no", "ignore"
        self.conf.solve_limit = str(Solver.budget)
        with self.ctl.solve(assumptions=list(assumptions), yield_=True) as handle:
            result = handle.get()
            core = handle.core() if result.unsatisfiable else None
        Solver.budget -= int(self.ctl.statistics["solving"]["solvers"]["conflicts"])
        if result.unknown:
            raise Stopped(f"The search stopped after {CONFLICTS:,} conflicts, before it had gone through every case")
        return core

    def literal(self, symbol):
        found = self.ctl.symbolic_atoms[symbol]
        return found.literal if found is not None else None

    def fact(self, symbol):
        found = self.ctl.symbolic_atoms[symbol]
        return found is not None and found.is_fact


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


def _show(signatures):
    return " ".join(f"#show {_sig(signature)}." for signature in signatures)


def _numbers(symbols):
    """The largest number in these atoms."""
    largest, todo = 0, list(symbols)
    while todo:
        symbol = todo.pop()
        if symbol.type == C.SymbolType.Number:
            largest = max(largest, abs(symbol.number))
        elif symbol.type == C.SymbolType.Function:
            todo.extend(symbol.arguments)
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


# The work.

def _limits(job):
    """The limits the parent sets. Only it writes them, never the input."""
    global GROUND, CONFLICTS, SECONDS
    limits = job.get("limits") or {}
    GROUND, CONFLICTS, SECONDS = (int(limits.get(key, value)) for key, value in
                                  (("ground", GROUND), ("conflicts", CONFLICTS), ("seconds", SECONDS)))
    Solver.budget = CONFLICTS


def work(job):
    program = Program(job)
    unknown = [item["atom"] for item in program.unknowns]
    facts = [statement for item in program.entries if item["section"] == "facts" for statement in item["statements"]]
    choices = [item["statements"][0] for item in program.unknowns]
    rules = [_guarded(item["statements"][0], ("__strict",)) if item["constraint"] else item["statements"][0]
             for item in program.entries if item["section"] == "rules"]
    stated = ({signature for item in program.entries if item["section"] == "facts" for signature in item["made"]}
              | {signature for item in program.unknowns for signature in item["made"]})
    probes, unchecked = [], []
    for number, item in enumerate(program.items):
        for statement in item["statements"]:
            found, loose = _number_probes(number, statement)
            probes += found
            if loose and item["id"] not in unchecked:
                unchecked.append(item["id"])
            if statement.body:
                probes += _silent_probes(number, statement, stated)
                probes += _sum_probes(number, statement)
    probes += [_rule(_atom("__open", k), list(item["statements"][0].body)) for k, item in enumerate(program.unknowns)]
    main = Solver(program, [*facts, *choices, *rules, *probes],
                  "#external __strict. #show __wrap/1. #show __rem/1. " + _show(program.shown))
    arises = [main.literal(atom) is not None for atom in unknown]

    def fixed(mask):
        """The unknowns as one combination has them. One whose condition never holds is not so, and needs no saying."""
        return [(atom, bool(mask >> k & 1)) for k, atom in enumerate(unknown) if arises[k]]

    def opened(model):
        return sum(1 << k for k in range(len(unknown)) if model.contains(C.Function("__open", [C.Number(k)])))

    noted = {"__wrap": set(), "__rem": set()}

    def shown(model):
        found = []
        for symbol in model.symbols(shown=True):
            if symbol.name in noted:
                noted[symbol.name].add(symbol.arguments[0].number)
            else:
                found.append(symbol)
        return sorted(found)

    # Which combinations of the unknowns could arise at all: with every rule that only forbids something left out.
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
        for symbol in may[-1]:
            atoms.setdefault(str(symbol), _parts(symbol))
        answer = (tuple(map(str, must[-1])), tuple(map(str, may[-1])))
        if answer not in index:
            index[answer] = len(answers)
            answers.append(answer)
        cases[mask] = index[answer]
    _wrapped(program, sorted(noted["__wrap"]))
    ruled = sorted(set(combos) - set(cases))
    # Facts nobody stated that a rule reads and finds missing.
    silent = {}
    for atom in main.ctl.symbolic_atoms.by_signature("__read", 2):
        number, read_atom = atom.symbol.arguments
        if read_atom.type == C.SymbolType.Function and read_atom.name and main.literal(read_atom) is None:
            silent[read_atom] = min(silent.get(read_atom, number.number), number.number)
    out = dict(unknowns=[dict(atom=str(atom), arises=arises[k]) for k, atom in enumerate(unknown)],
               combos=[[mask, combos[mask], cases.get(mask, -1)] for mask in sorted(combos)],
               answers=[dict(must=list(must), may=list(may)) for must, may in answers],
               dropped=[program.items[k]["id"] for k in sorted(noted["__rem"])], unchecked=unchecked,
               largest=main.largest, ground=[main.ground], ruled=[], ruled_more=0)
    if ruled or not cases:
        _give_up(program, unknown, arises, ruled, cases, out)
    reference = sum(1 << k for k, item in enumerate(job["unknowns"]) if item.get("usual"))
    _doubts(program, [*facts, *choices, *rules], unknown, arises, silent, reference, combos, out, atoms)
    out["atoms"] = atoms
    out["conflicts"] = CONFLICTS - Solver.budget
    return out


def _give_up(program, unknown, arises, ruled, cases, out):
    """The fewest rules or facts to give up so that a case fits, and a set that cannot all hold together."""
    givable = [k for k, item in enumerate(program.entries) if not item["fixed"]]
    statements = []
    for k, item in enumerate(program.entries):
        statements += [_guarded(statement, ("__keep", k)) if k in givable else statement for statement in item["statements"]]
    statements += [item["statements"][0] for item in program.unknowns]
    own = " ".join(f"{{ __keep({k}) }}. :~ not __keep({k}). [1@0,{k}]" for k in givable) + " #project __keep/1. #show __keep/1."
    solver = Solver(program, statements, own)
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
    """Each fact nobody stated, tried as if it were so, at the combination of unknowns the answer is read at."""
    out["silent"], out["silent_more"] = [], max(0, len(silent) - SILENT)
    if not silent or not combos:
        return
    near = min(combos, key=lambda mask: (bin(mask ^ reference).count("1"), mask))
    tried = sorted(silent, key=lambda atom: (silent[atom], atom))[:SILENT]
    try:
        solver = Solver(program, statements, " ".join(f"{{ {atom} }}." for atom in tried) + " #external __strict. " + _show(program.shown))
    except Refused:
        return  # A fact nobody stated drives a number too far. The answer itself stands, and its doubts are left out.
    solver.ctl.assign_external(C.Function("__strict"), True)
    base = [(atom, bool(near >> k & 1)) for k, atom in enumerate(unknown) if arises[k]]

    def shown(model):
        return sorted(model.symbols(shown=True))

    for atom in tried:
        assumptions = base + [(other, other == atom) for other in tried]
        may, possible = solver.solve(assumptions, mode="brave", models=0, collect=shown)
        answer = None
        if possible:
            must, _ = solver.solve(assumptions, mode="cautious", models=0, collect=shown)
            for symbol in may[-1]:
                atoms.setdefault(str(symbol), _parts(symbol))
            answer = dict(must=list(map(str, must[-1])), may=list(map(str, may[-1])))
        atoms.setdefault(str(atom), _parts(atom))
        out["silent"].append(dict(atom=str(atom), by=program.items[silent[atom]]["id"], answer=answer))
    out["doubted_at"] = near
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
    list(ctl.symbolic_atoms.by_signature("b", 0))
    ctl.statistics["solving"]["solvers"]["conflicts"]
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
    json.dump(answer, out)
    out.flush()


if __name__ == "__main__":
    main()
