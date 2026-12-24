"""Build a thread on a project's Resolvent world model, and hand its findings back turn by turn.

The project's claims were admitted from other chats, reviews and threads. They are
earlier findings with their own uncertainty, never fresh evidence for a new claim.
"""

from collections import Counter
from itertools import chain
import json
from math import log
from pathlib import Path
from textwrap import shorten
from typing import Annotated

from pydantic import Field, ValidationError

from ._claim_reader import index_terms
from .manifest import Record, digest, require_json, unique
from .resolvent import contribution, record_ids
from .world import _history, claim_data, completed, inherited, research_state, size

# A Canary declaration accepts the same export as its research_state.
MAX_BYTES = 10 * 1024 * 1024
VIEW_BYTES = 64 * 1024
CARD = ("id", "class", "statement", "uncertainty")


class Pin(Record):
    """What a turn relied on, and what its thread lost, at one revision of the project."""
    repository: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    state_id: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    claims: dict[Annotated[str, Field(pattern=r"^C-[a-f0-9]{32}$")], str]
    withdrawn: list[Annotated[str, Field(pattern=r"^[Cc]-[a-f0-9]{32}$")]]


class ProjectWorld:
    """One exported research state, pinned to its repository revision and content."""

    def __init__(self, state):
        require_json(state)
        try:
            self.source = dict(repository=state["repository"], revision=state["build"]["source_revision"],
                               state_id=digest(state))
            Pin(**self.source, claims={c["id"]: c["statement"] for c in state["claims"]}, withdrawn=[])
            self.evidence, self.sources = ({r["id"]: r for r in state[k]} for k in ("evidence", "sources"))
            self.claims = {c["id"]: c for c in state["claims"] if c["state"] == "active"}
            gone = {c["id"]: c for c in state["claims"] if c["state"] != "active"}
            # A project can keep a claim active until someone rechecks it. Do not build on it meanwhile.
            while broken := [key for key, claim in self.claims.items() if self._unsupported(claim, gone)]:
                gone.update((key, self.claims.pop(key)) for key in broken)
            # A withdrawn claim leaves the thread that found it too, unless another claim keeps its calculation.
            lost = self._receipts(gone.values()) - self._receipts(self.claims.values())
            self.withdrawn = gone.keys() | {record_ids(dict(receipt_id=key))[0] for key in lost}
            self.cards = {key: {k: claim[k] for k in CARD} for key, claim in self.claims.items()}
            self.questions = [q["question"] for q in state["questions"] if q["state"] == "open"]
            # An export can hold part of the project. Say so, or silence reads as absence.
            self.unexported = state.get("coverage", {}).get("omitted_record_counts", {}).get("claims", 0)
        except (AttributeError, KeyError, TypeError, ValidationError) as error:
            raise ValueError("Supply a research state exported from a Resolvent world model") from error

    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        if len(data) > MAX_BYTES:
            raise ValueError("A project's research state can hold at most 10 MiB")
        return cls(json.loads(data, object_pairs_hook=unique))

    def _support(self, claim):
        evidence = [self.evidence[key] for key in claim["evidence_ids"] if key in self.evidence]
        return evidence, [self.sources[key] for row in evidence for key in row["source_ids"] if key in self.sources]

    def _unsupported(self, claim, gone):
        evidence, _ = self._support(claim)
        return evidence and all(gone.keys() & row["premise_claim_ids"] for row in evidence)

    def _receipts(self, claims):
        return {source["locator"] for claim in claims for source in self._support(claim)[1]}

    def _own(self, turns):
        """Project claims that keep a calculation of this thread, each with the finding it already holds."""
        held = {}
        for turn in turns:
            # A finding the project withdrew is the thread's again once a later turn repeats it.
            lost = turn.get("world", {}).get("withdrawn", [])
            held = {receipt: key for receipt, key in held.items() if key not in lost}
            held.update((check["receipt_id"], record_ids(check)[0]) for check in turn["checks"])
        return {key: held[source["locator"]] for key, claim in self.claims.items()
                for source in self._support(claim)[1] if source["locator"] in held}

    def other(self, turns):
        """The project these turns build on, if this is a different one."""
        names = [turn["world"]["repository"] for turn in turns if "world" in turn]
        cited = inherited(turns).keys()
        # A project that moves, such as to GitHub, gets a new name and keeps its claims.
        moved = cited and cited <= self.claims.keys() | self.withdrawn
        return names[-1] if names and self.source["repository"] not in names and not moved else None

    def view(self, query, turns):
        """Claims this thread relies on, then in turns those nearest the request and those first in the file."""
        cited, (entries, held) = inherited(turns), _history(turns)
        lost = held - _history(turns, withdrawn=self.withdrawn)[1]
        own, words = self._own(turns), index_terms(query)
        spread = Counter(word for claim in self.claims.values() for word in index_terms(claim["statement"]))

        def distance(text):
            # A word in every claim says nothing about this request.
            return -sum(log((len(self.claims) + 1) / (spread[word] or 1)) for word in words & index_terms(text))

        near = sorted(self.claims.values(), key=lambda c: distance(c["statement"]))
        # A project lists first what the request's own words can miss, such as its newest claims.
        # Resolvent's own export is in ID order, which says nothing.
        listed = [] if [*self.claims] == sorted(self.claims) else [self.claims.values()]
        order = chain((c for c in near if c["id"] in cited), *zip(near, *listed))
        ranked = {c["id"]: c for c in order}.values()
        cards, room = [], VIEW_BYTES
        for claim in ranked:
            if claim["id"] in own:
                continue
            card = self.cards[claim["id"]]
            room -= size(card) + 2
            if room < 0:
                break
            cards.append(card)
        return dict(**self.source, claims=cards, questions=sorted(self.questions, key=distance)[:20],
                    withdrawn=[dict(id=key, statement=cited.get(key) or claim_data(*entries[key])[0])
                               for key in sorted(lost)],
                    omitted=room < 0, unexported=self.unexported)

    def pin(self, earlier, findings=()):
        """Keep what a turn relied on and what its thread lost, so it also reads without the project."""
        cited = {key for finding in findings for key in finding.premise_claim_ids if key in self.claims}
        return self.source | dict(claims={key: self.claims[key]["statement"] for key in sorted(cited)},
                                  withdrawn=sorted(_history(earlier)[1] & self.withdrawn))

    def rows(self, turns, asked):
        """The statement, premises and full record of each claim but the thread's own, for the shared reader."""
        # A question can name the ID the project gave a finding of this thread.
        own = {key: finding for key, finding in self._own(turns).items() if key != asked}
        for key, claim in self.claims.items():
            if key in own:
                continue
            evidence, sources = self._support(claim)
            links = [("premise", own.get(prior, prior), row["id"]) for row in evidence
                     for prior in row["premise_claim_ids"] if prior in self.claims]
            yield key, claim["statement"], links, dict(claim=claim, evidence=evidence, sources=sources)


def turn_runs(book):
    """One Resolvent run for each turn that calculated something, so findings can be admitted as they arrive.

    A run keeps its ID. Once a later turn or the project retires one of its claims, the run
    comes back without it, which the project admits as that run's next edition. A premise from
    an earlier turn is named RUN-ID#claim until its admission gives it a project ID.
    """
    turns = completed(book)
    # Citing a project claim again after its withdrawal puts it back, with the findings that rest on it.
    back = inherited(turns).keys() & _history(turns)[1]
    runs, holder, parent = [], {}, None
    for n, turn in enumerate(turns):
        state = research_state(book["id"], [turn], delta=True)
        if not state["claims"]:
            continue
        run = "RUN-" + turn["id"].removeprefix("sha256:")[:32]
        retired = {key for later in turns[n + 1:] for key in (
            *later["answer"].get("supersedes", []), *later.get("world", {}).get("withdrawn", []))} - back
        standing = _history(turns[:n + 1], remove=retired)[1]
        rows = [row for row in zip(state["claims"], state["evidence"], state["sources"]) if row[0]["id"] in standing]
        state.update(zip(("claims", "evidence", "sources"), map(list, zip(*rows)) if rows else ([], [], [])))
        for row in state["evidence"]:
            row["premise_claim_ids"] = [f"{holder[key]}#{key}" if key in holder else key
                                        for key in row["premise_claim_ids"]]
        title = shorten(turn["input"] or turn["selected"], 200, placeholder="…")
        runs.append(contribution(book | dict(turns=[turn], title=title), state, run=run, parent=parent))
        holder.update((key, run) for key in (record_ids(check)[0] for check in turn["checks"]))
        parent = run
    return runs
