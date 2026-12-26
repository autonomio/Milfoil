"""One module per solver. Each module here that defines CARD is a solver, and there is no other list of them.

Everything else learns its solvers from the cards: which ones read the small model, what each needs from the agent, what
people pick it by and what the desk draws for it. A new solver is a new module, with its own files beside it.
"""

from dataclasses import dataclass
from functools import cache
from importlib import import_module
import pkgutil
from types import MappingProxyType
from typing import Callable


@dataclass(frozen=True)
class Plain:
    """Input beside the small model in a strict shape of the solver's own. It is parsed and never evaluated, so unlike
    code it runs wherever its solver runs. Its job is worked out and read as code's is, in a process of its own."""

    field: str  # Its key beside the model, in place of code: "fuller":{SOLVER:{FIELD:...}}.
    format: str  # How to write it, sent to the agent in bindings.fuller wherever the solver runs.
    reads: Callable  # (value, quantities) -> the names of the quantities it uses. Refuses anything outside its shape.


@dataclass(frozen=True)
class Code:
    """Code an agent writes beside the small model, for what one formula cannot hold. It runs in a process of its own.

    This process checks the code against the words below and writes down a job. The other process works the job out
    with `work`, and this one reads its answer with `read`. Nothing the code names is ready unless it is listed here.
    """

    format: str  # How to write it, sent to the agent in bindings.fuller.
    also: str  # What it adds, shown after the always line where code runs: "Can also ...".
    guide: str  # When to write it and what to put in it, sent after the solver's guide where code runs.
    words: frozenset  # Names the code may use, besides the quantities.
    parts: frozenset  # Names that may follow a dot.
    keys: frozenset  # Arguments that may be named.
    prepare: Callable  # (spec, m, job, nodes, drawn) -> job, with what the process needs. Nothing runs yet.
    work: Callable  # (job) -> dict. Runs in the process of its own, so it imports its engine itself.
    read: Callable  # (model, m, job, got) -> (status, says, details, results, chance)
    limits: tuple  # What its answer can never show.
    fields: tuple = ("quantities",)  # What may sit beside the code.
    nodes: tuple = ()  # Python beyond the plain kinds, such as with or yield.
    catches: frozenset = frozenset()  # What except may catch.
    compares: bool = True  # Compare numbers as people do. False where a comparison is part of the model.
    odds: tuple = ()  # Where the small model's details keep its chance, first found first.
    remark: Callable | None = None  # (m, details) -> text said after the two answers are compared.
    plain: Plain | None = None  # Input that is parsed and never evaluated, taken in place of code on every desk.


@dataclass(frozen=True)
class Files:
    """A binding that names files. Only a trusted plan with a base the host supplies can run it."""

    resolve: Callable  # (binding, base) -> None. Makes its file names absolute, in place.
    named: Callable  # (binding) -> the file names whose contents decide its answer.


@dataclass(frozen=True)
class Asked:
    """What a turn asks, for a card to tell whether a claim it was sent settles anything about it."""

    question: str  # The researcher's words on this turn.
    told: str  # Those words and the text of every source read this turn.
    claims: tuple  # Every claim the turn has sent so far, this batch's included, as sent.


@dataclass(frozen=True)
class Hollow:
    """A claim that passes its solver's rules and settles nothing about the question: what reported it would follow from
    how the claim was built."""

    says: str  # What to change, in plain words.
    found: str = ""  # Where the question gives the solver nothing to work: what a pause cites. Empty where the claim can be mended.


@dataclass(frozen=True)
class Card:
    """What Milfoil knows about one solver."""

    name: str  # Its key in plans and saved inquiries, the same as its module's name.
    kind: str  # Evidence.kind
    order: int  # Its place in the catalog. Setup lists solvers by library name instead.
    library: str  # Its name in print, as "SymPy".
    asks: str  # The question it answers, in a reader's words. Setup shows it when a reader points at the library.
    always: str  # What it always does when picked.
    cannot: str  # What it can never do.
    model: Callable | None = None  # Claim -> Evidence on the shared small model.
    run: Callable | None = None  # Claim -> Evidence on a binding of its own.
    binding: str = ""  # What the agent sends for run.
    guide: str = ""  # How to use it well, sent to the agent wherever it runs when it is selected.
    code: Code | None = None  # Code beside the small model.
    alone: bool = False  # It must run one at a time in a process.
    hosted: bool = True  # False: offered only where the local desk or the command line turns local solvers on.
    offered: bool = True  # False: saved inquiries and plans still run it, but people cannot pick it.
    files: Files | None = None  # Its binding names files, so it needs a trusted plan.
    packages: tuple = ()  # The distributions whose versions identify its results.
    hollow: Callable | None = None  # (claim, Asked) -> Hollow where a new claim settles nothing about the question, else None.


# A solver's own helpers, such as the code that runs in its engine's own process, sit beside its card with a name that
# starts with _. Milfoil never imports them to look for cards.
def _modules():
    return [module.name for module in pkgutil.iter_modules(__path__) if not module.name.startswith("_")]


@cache
def _cards():
    found = []
    for name in _modules():
        card = getattr(import_module(f"{__name__}.{name}"), "CARD", None)
        if card is None:
            continue
        if not isinstance(card, Card) or card.name != name:
            raise ValueError(f"{__name__}.{name} must define CARD as a Card named {name!r}")
        found.append(card)
    if len({card.order for card in found}) != len(found):
        raise ValueError("Each solver needs an order of its own")
    return MappingProxyType({card.name: card for card in sorted(found, key=lambda card: card.order)})


def cards():
    """Every solver's card, in the order people see them."""
    return _cards()


def card(name):
    """One solver's card. Only its own module loads, as a process that runs an agent's code needs."""
    if name not in _modules():
        raise KeyError(name)
    found = getattr(import_module(f"{__name__}.{name}"), "CARD", None)
    if not isinstance(found, Card) or found.name != name:
        raise KeyError(name)
    return found
