"""clingo, the engine that says what follows from the rules: each worked question beside a second method, and each guard."""

import contextlib
from dataclasses import asdict
import hashlib
from importlib.util import find_spec
import itertools
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from formalgen.solver_evidence import Claim, Evidence
from formalgen.solvers import clingo as engine


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = json.loads((Path(__file__).parent / "fixtures" / "clingo_questions.json").read_text())
HAVE = find_spec("clingo") is not None


def binding(facts=(), rules=(), unknowns=(), ask=(), **more):
    return dict(facts=[dict(text=text, source="the test") for text in facts],
                unknowns=[dict(text=text, means=f"unknown {n}") for n, text in enumerate(unknowns, 1)],
                rules=[dict(text=text, means=f"rule {n}", source="the test") for n, text in enumerate(rules, 1)],
                ask=list(ask), **more)


@contextlib.contextmanager
def refused_ps(module):
    """ps refused as a sandbox refuses it, for it is set-user-ID: it cannot be started at all."""
    real = module.subprocess.run

    def started(args, **kwargs):
        if args[:1] == ["ps"]:
            raise PermissionError(1, "Operation not permitted", "ps")
        return real(args, **kwargs)
    with patch.object(module.subprocess, "run", started):
        yield


def run(parameters):
    return engine.run(Claim("c1", "a test", parameters=parameters))


def plain(evidence):
    return json.dumps(asdict(evidence), sort_keys=True, ensure_ascii=False)


def ordered(atoms):
    """Atoms as the process lists them, worked out in this process."""
    from formalgen.solvers import _clingo_run as child
    import clingo
    with patch.object(child, "C", clingo), patch.object(child, "_TEXTS", {}), patch.object(child, "_SIZES", {}), \
            patch.object(child, "_KEYS", {}), patch.object(child, "_RANKS", {}), patch.object(child.Solver, "text", 1 << 24):
        return [str(atom) for atom in sorted(atoms, key=child._order)]


# Second methods. None of them uses clingo: each works the question out from its sources in plain Python.

def inheritance(so):
    """GOV.UK, intestacy in England and Wales, for deaths from 26 July 2023: a spouse keeps the personal items, the first
    £322,000 and half of the rest; the children share the other half, and a child who died first passes their share to
    their own children. A judicially separated spouse, or one who dies within 28 days, takes nothing. A stepchild takes
    nothing unless adopted. Someone she only lived with takes nothing."""
    estate, fixed = 410_000, 322_000
    spouse = not {"court_separation", "husband_died_within_28_days"} & so
    son = "step(aunt,son)" not in so or "adopted(aunt,son)" in so
    to_children = (estate - fixed) // 2 if spouse else estate
    lines = 1 + son  # the daughter's line passes to her two children
    shares = dict(granddaughter=to_children // lines // 2, grandson=to_children // lines // 2)
    if spouse:
        shares["husband"] = fixed + (estate - fixed) // 2
    if son:
        shares["son"] = to_children // lines
    return {f"gets({who},{amount})" for who, amount in shares.items()}


def house(so):
    """The study's own second method: a plain look-ahead over the tree of moves. She says first whether she backs him,
    then I offer or not, then he goes to court or not, and each picks what they like better."""
    threat, needs, pay, feels = (name in so for name in
                                 ("would_rather_go_to_court", "needs_her_support", "i_would_rather_pay", "she_feels_for_him"))

    def brother(b, o, c):
        serious = threat and (b or not needs)
        return (2 if c else 3) if o else (1 if bool(c) == bool(serious) else 0)

    def me(b, o, c):
        return {(0, 0): 3, (1, 1): 0, (1, 0): 2 if pay else 1, (0, 1): 1 if pay else 2}[o, c]

    def sister(b, o, c):
        return (0 if c else 4) + (2 if o else 0) + (b if feels and not o else 1 - b)

    def look(path):
        if len(path) == 3:
            return path
        who = (sister, me, brother)[len(path)]
        return max((look(path + (x,)) for x in (0, 1)), key=lambda ending: who(*ending))
    b, o, c = look(())
    return {"ends_in(court)" if c else "ends_in(a_buy_out)" if o else "ends_in(nothing_changing)"} | ({"sister_backs_him"} if b else set())


CAFE = {f"r{n}" for n in range(3, 12)}  # the café's rules that someone could change; r1 and r2 are fixed


def rota_exists(rules):
    """Whether any week's rota keeps these of the café's rules, by plain counting, day by day."""
    people, trained = ("anna", "ben", "carla", "dina", "emil", "farid"), {"anna", "ben", "carla"}

    def allowed(person, day, shift):
        return not (("r7" in rules and person == "anna" and day == 7) or ("r8" in rules and person == "ben" and day in (6, 7))
                    or ("r9" in rules and person == "carla" and shift == "evening")
                    or ("r10" in rules and person in ("dina", "emil") and day <= 5 and shift == "morning")
                    or ("r11" in rules and person == "farid" and day == 3))

    def crews(day, shift):
        size = 3 if (day, shift) == (6, "evening") else 2
        return [frozenset(crew) for crew in itertools.combinations(range(6), size)
                if all(allowed(people[p], day, shift) for p in crew) and ("r3" not in rules or any(people[p] in trained for p in crew))]

    states = {(frozenset(), (0,) * 6)}  # who worked the evening before, and how many shifts each has worked
    for day in range(1, 8):
        mornings, evenings, after = crews(day, "morning"), crews(day, "evening"), set()
        for evening_before, counts in states:
            for morning in mornings:
                if "r5" in rules and morning & evening_before:
                    continue
                for evening in evenings:
                    if "r4" in rules and morning & evening:
                        continue
                    worked = tuple(count + (p in morning) + (p in evening) for p, count in enumerate(counts))
                    if "r6" in rules and max(worked) > 5:
                        continue
                    after.add((evening, worked if "r6" in rules else (0,) * 6))
        states = after
    return bool(states)


def returns(so):
    """Consumer Rights Act 2015 s.22 and s.23, the Consumer Contracts Regulations 2013, and the shop's own policy, for a
    jacket bought 20 days ago and, if posted, delivered 10 days ago."""
    bought, delivered = 20, 10
    if "faulty" in so:
        return {"gets(a_full_refund)" if bought <= 30 else "gets(a_repair_or_replacement)"}
    if "bought_online" in so:
        return {"gets(a_full_refund)" if delivered <= 14 else "gets(nothing_by_right)"}
    if "has_receipt" in so and "worn" not in so and bought <= 28:
        return {"gets(an_exchange_or_credit_note)" if "sale_item" in so else "gets(a_full_refund)"}
    return {"gets(nothing_by_right)"}


def migraine(so):
    """ICHD-3 1.1, migraine without aura: A at least five attacks, B lasting 4 to 72 hours, C two of four pain features,
    D nausea or vomiting, or both light and noise hurting, E not better accounted for by another diagnosis."""
    features = {"one_side", "throbbing"} & {"one_side", "throbbing", "moderate_or_severe", "worse_with_activity"}
    met = dict(a=8 >= 5, b=4 <= 6 <= 72, c=len(features) >= 2,
               d="symptom(feels_sick)" in so or "symptom(noise_hurts)" in so,  # light already hurts
               e="better_explained" not in so)
    return {f"missing({name})" for name, ok in met.items() if not ok} | ({"migraine"} if all(met.values()) else set())


def blood(so):
    """A Punnett square: the child takes one gene from each parent. A and B together give AB; O gives way to either."""
    mother = ["a", "o"] if "carries(mother,o)" in so else ["a"]
    father = ["b", "o"] if "carries(father,o)" in so else ["b"]
    groups = set()
    for genes in itertools.product(mother, father):
        groups.add("AB" if set(genes) == {"a", "b"} else "A" if "a" in genes else "B" if "b" in genes else "O")
    every = groups if len(groups) == 1 else set()
    return {f'child_group("{group}")' for group in every}, {f'child_group("{group}")' for group in groups}


def wedding(so):
    """What is usual: a guest in white seems to compete with a bride in white, and white is worn for mourning at Hindu and
    traditional Chinese weddings, unless the couple asked guests to wear white. Cream reads as white."""
    if {"hindu_wedding", "chinese_wedding"} <= so:
        return None  # a wedding is not both
    reasons = set()
    if "dress_code_white" not in so:
        if "bride_not_in_white" not in so:
            reasons.add("upstaging_the_bride")
        if {"hindu_wedding", "chinese_wedding"} & so:
            reasons.add("a_mourning_colour")
    return {f"reason({reason})" for reason in reasons} | ({"avoid"} if reasons else set())


def castle(so):
    """FIDE Laws of Chess 3.8.2, worked out on the board itself: the right is lost once the king or that rook has moved;
    castling is prevented for now by a piece between them, by check, or by an attacked square the king crosses or lands
    on. The squares a bishop on c4 attacks are traced along its diagonals until a piece stops it."""
    standing = {"e1", "a1", "h1", "f2", "g2", "h2"}  # my king, my rooks and the pawns still at home

    def square(file, rank):
        return f"{'abcdefgh'[file]}{rank + 1}"
    attacked = set()
    for step_file, step_rank in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        file, rank = 2 + step_file, 3 + step_rank  # from c4
        while 0 <= file < 8 and 0 <= rank < 8:
            attacked.add(square(file, rank))
            if square(file, rank) in standing:
                break
            file, rank = file + step_file, rank + step_rank
    found = set()
    for side, rook, to in (("kingside", "h1", 6), ("queenside", "a1", 2)):
        rook_file = "abcdefgh".index(rook[0])
        between = {square(file, 0) for file in range(min(4, rook_file) + 1, max(4, rook_file))}
        crossed = {square(file, 0) for file in range(min(4, to), max(4, to) + 1)} - {"e1"}
        lost = "king_moved" in so or f"moved({rook})" in so
        prevented = bool(between & standing) or "e1" in attacked or bool(crossed & attacked)
        if not lost and not prevented:
            found.add(f"can_castle({side})")
    return found


class BindingTests(unittest.TestCase):
    """The binding is checked before anything runs, and every mistake says what to change."""

    def test_without_a_binding_it_is_skipped(self):
        evidence = engine.run(Claim("c1", "a test"))
        self.assertEqual((evidence.status, evidence.details), ("skipped", {"reason": "No clingo binding."}))

    def test_mistakes_are_named_before_anything_runs(self):
        good = binding(["a."], ["b :- a."], ask=["b/0"])
        cases = {
            "needs facts, unknowns, rules and ask": {key: value for key, value in good.items() if key != "ask"},
            "It does not know program": good | {"program": "a."},
            "plain characters only": good | {"facts": [dict(text="paid(£5).", source="x")]},
            "a list of 0 to 10 entries": good | {"unknowns": [dict(text=f"{{ u{n} }}.", means="x") for n in range(11)]},
            "needs text, means, source": good | {"rules": [dict(text="b :- a.", source="x")]},
            "one line of plain words": good | {"rules": [dict(text="b :- a.", means="two\nlines", source="x")]},
            "It has 201. Say it shorter": good | {"rules": [dict(text="b :- a.", means="m" * 201, source="x")]},
            "up to 12 different predicates": good | {"ask": ["b"]},
            "may use {0} to {1}": good | {"words": {"gets/2": "{0} gets {2}"}},
            "must be true or false": good | {"facts": [dict(text="a.", source="x", fixed="yes")]},
            "clingo text of 2 to 600": good | {"facts": [dict(text="a" * 601, source="x")]},
        }
        with patch.object(engine.subprocess, "Popen", side_effect=AssertionError("it ran")):
            for words, parameters in cases.items():
                with self.subTest(words=words):
                    evidence = run(parameters)
                    self.assertEqual(evidence.status, "error")
                    self.assertIn(words, evidence.details["error"])

    def test_the_binding_is_normalised(self):
        parameters = binding(["a."], ["b :- a, not c."], ["{ c }."], ask=["b/0"], words={"b/0": "  b   holds "}, claim="b.")
        parameters["unknowns"][0]["means"] = "whether c is so"
        job = engine.binding(parameters)
        self.assertEqual((job["words"], job["claim"], job["unknowns"][0]["means"]), ({"b/0": "b holds"}, "b", "c is so"))


class CardTests(unittest.TestCase):
    """Milfoil knows clingo by its card alone, and still loads where clingo is not installed."""

    def test_its_card_is_found_with_the_others(self):
        from formalgen.solvers import card, cards
        self.assertIs(card("clingo"), engine.CARD)
        self.assertIs(cards()["clingo"], engine.CARD)
        one = engine.CARD
        self.assertEqual((one.name, one.kind, one.order, one.library, one.asks), ("clingo", "consequence", 60, "clingo",
                                                                                   "What follows from the rules?"))
        self.assertEqual((one.hosted, one.alone, one.offered, one.packages, one.files, one.code, one.model),
                         (False, False, True, ("clingo",), None, None, None))
        self.assertIs(getattr(engine, one.run.__name__), engine.run)
        self.assertEqual((one.binding, one.guide), (engine.FORMAT, engine.GUIDE))
        names = [unit.name for unit in __import__("pkgutil").iter_modules([str(Path(engine.__file__).parent)])]
        self.assertIn("_clingo_run", names)
        self.assertNotIn("clingo_run", names)

    def test_milfoil_loads_and_says_unavailable_where_clingo_cannot_be_imported(self):
        code = ("import json, sys\n"
                "sys.modules['clingo'] = None\n"
                "from formalgen import milfoil\n"
                "from formalgen.solvers import cards\n"
                "from formalgen.solver_evidence import Claim\n"
                "milfoil.LOCAL = True\n"
                "claim = milfoil.Claim('c1', 'a test', parameters={'clingo': json.load(sys.stdin)})\n"
                "found = milfoil.evaluate(claim, (milfoil.Stage(('clingo',)),))['evidence'][0]\n"
                "direct = cards()['clingo'].run(Claim('c1', 'a test', parameters=claim.parameters['clingo']))\n"
                "print(json.dumps([list(cards()), found['status'], found['details'], direct.status, 'clingo' in sys.modules\n"
                "                  and sys.modules['clingo'] is not None]))")
        done = subprocess.run([sys.executable, "-c", code], input=json.dumps(binding(["a."], ["b :- a."], ask=["b/0"])),
                              capture_output=True, text=True, cwd=ROOT, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        names, status, details, direct, loaded = json.loads(done.stdout.splitlines()[-1])
        self.assertIn("clingo", names)
        self.assertGreater(len(names), 1)
        self.assertEqual((status, details, direct, loaded), ("unavailable", {"dependency": "clingo"}, "unavailable", False))

    def test_its_own_process_says_so_where_clingo_cannot_be_imported(self):
        job = json.dumps(engine.binding(binding(["a."], ["b :- a."], ask=["b/0"])))
        child = Path(engine.__file__).with_name("_clingo_run.py")
        done = subprocess.run([sys.executable, "-S", "-B", "-P", str(child)], input=job, capture_output=True, text=True,
                              timeout=60)
        self.assertEqual((done.returncode, json.loads(done.stdout)), (0, {"unavailable": True}), done.stderr[-2000:])
        with patch.object(engine, "_isolated", return_value={"unavailable": True}), \
                patch.object(engine.importlib.util, "find_spec", return_value=object()):
            evidence = run(binding(["a."], ["b :- a."], ask=["b/0"]))
            self.assertEqual((evidence.status, evidence.details), ("unavailable", {"dependency": "clingo"}))
            with self.assertRaisesRegex(ValueError, "^clingo is not installed where its process runs$"):
                engine.answers_by_case(binding(["a."], ["b :- a."], ask=["b/0"]))

    def test_a_hosted_desk_neither_offers_nor_runs_it(self):
        from formalgen import milfoil
        from milfoil import inquiry
        claim = milfoil.Claim("c1", "a test", parameters={"clingo": binding(["a."], ["b :- a."], ask=["b/0"])})
        with patch.object(milfoil, "LOCAL", False):
            self.assertNotIn("clingo", inquiry.solver_guide())
            self.assertEqual(inquiry.solver_bindings(["clingo"]), {})
            with self.assertRaisesRegex(ValueError, "^clingo runs only on a local desk or the command line. Leave it out$"):
                milfoil._validate_plan(claim, (milfoil.Stage(("clingo",)),))
        with patch.object(milfoil, "LOCAL", True):
            self.assertEqual(inquiry.solver_guide()["clingo"], [engine.ALWAYS, engine.CANNOT])
            self.assertEqual(inquiry.solver_bindings(["clingo"]), {"guides": {"clingo": engine.GUIDE}, "clingo": engine.FORMAT})
            milfoil._validate_plan(claim, (milfoil.Stage(("clingo",)),))


@unittest.skipUnless(HAVE, "clingo is not installed")
class GuardTests(unittest.TestCase):
    """What could read a file, run code or take the computer is refused, or stopped from outside."""

    def refused(self, parameters, words):
        evidence = run(parameters)
        self.assertEqual(evidence.status, "error", evidence.details)
        self.assertIn(words, evidence.details["error"])
        return evidence

    def test_an_include_reads_nothing_and_never_waits(self):
        with tempfile.TemporaryDirectory() as box:
            secret = Path(box, "secret.lp")
            secret.write_text("a. secret_marker_7319.\n")
            fifo = Path(box, "pipe.lp")
            os.mkfifo(fifo)
            for path in (secret, fifo, Path("/dev/zero")):
                with self.subTest(path=path.name):
                    done = []
                    worker = threading.Thread(target=lambda: done.append(run(binding([f'#include "{path}".'], ["b :- a."],
                                                                                      ask=["b/0"]))))
                    worker.start()
                    worker.join(120)
                    self.assertFalse(worker.is_alive(), "the include waited")
                    self.assertEqual(done[0].status, "error")
                    self.assertIn("#include reads another file", done[0].details["error"])
                    self.assertNotIn("secret_marker", plain(done[0]))

    def test_an_include_by_name_is_refused_too(self):
        self.refused(binding(["#include <incmode>. a."], ["b :- a."], ask=["b/0"]), "#include reads another file")

    def test_scripts_never_run(self):
        for language in ("python", "lua"):
            with self.subTest(language=language):
                script = f"#script ({language})\nimport os\nos._exit(7)\n#end."
                self.refused(binding(["a."], [script], ask=[]), "scripts are not available")

    def test_functions_written_in_python_or_lua_are_refused(self):
        self.refused(binding(["a(1)."], ["b(@f(X)) :- a(X)."], ask=["b/1"]), "@f calls a function written in Python or Lua")

    def test_directives_that_change_the_program_are_refused(self):
        for rule, words in (("#const n = 3.", "#const is not available"), ("#show b/0.", "leave #show out"),
                            ("#external c.", "#external is not available"), ("#program step(t).", "#program is not available"),
                            ("#minimize { 1,X : a(X) }.", "#minimize and weak constraints"), (":~ a(X). [1@1,X]", "#minimize and weak constraints"),
                            ("#heuristic a(1). [1,true]", "#heuristic is not available"), ("#project a/1.", "#project is not available"),
                            ("#defined c/0.", "#defined is not available"), ("&diff { a - b } <= 3.", "theory atoms"),
                            ("#edge (1,2).", "#edge is not available"), ("#count { X : a(X) } = 1.", "write a choice")):
            with self.subTest(rule=rule):
                self.refused(binding(["a(1)."], [rule], ask=[]), words)

    def test_operators_that_are_easy_to_misread_are_refused(self):
        for term, words in (("X**2", "powers are not available"), ("X^2", "^ means exclusive or"), ("X?2", "bitwise operators"),
                            ("X&2", "bitwise operators"), ("~X", "~ is a bitwise operator")):
            with self.subTest(term=term):
                self.refused(binding(["a(2)."], [f"b({term}) :- a(X)."], ask=["b/1"]), words)

    def test_names_that_start_with_an_underscore_are_kept_for_milfoil(self):
        for rules in (["b :- __strict."], ["b :- a(_X)."], ['b :- a("x"), _c.']):
            with self.subTest(rules=rules):
                self.refused(binding(["a(1).", 'a("x").'], rules, ask=["b/0"]), "cannot start with _")

    def test_a_list_split_by_a_semicolon_is_caught(self):
        evidence = self.refused(binding(["child(aunt,son;daughter)."], ["b :- child(aunt,son)."], ask=["b/0"]),
                                "child(...) gives atoms with 1 and 2 arguments")
        self.assertIn("child(aunt,(son;daughter))", evidence.details["error"])
        fixed = run(binding(["child(aunt,(son;daughter))."], ["b :- child(aunt,son), child(aunt,daughter)."], ask=["b/0"]))
        self.assertEqual(fixed.status, "supported", fixed.details)

    def test_each_unknown_is_one_atom_that_may_be_so_or_not(self):
        for unknown, words in (("{ busy(D) : day(D) }.", "put the condition after :-"),
                               ("{ busy(1..2) }.", "an unknown is one atom without variables, ranges or ;"),
                               ("1 { busy(1) }.", "leave out the numbers around its braces"),
                               ("{ busy(D) } :- day(D).", "an unknown is one atom without variables")):
            with self.subTest(unknown=unknown):
                self.refused(binding(["day(1..2)."], ["free :- day(D), not busy(D)."], [unknown], ask=["free/0"]), words)

    def test_what_nobody_stated_or_declared_is_named(self):
        evidence = self.refused(binding(["a."], ["b :- a, not c."], ask=["b/0"]), "reads c/0, but no fact states it")
        self.assertIn("declare it in unknowns", evidence.details["error"])

    def test_no_fact_or_rule_may_make_an_unknown_true(self):
        self.refused(binding(["a."], ["c :- a."], ["{ c }."], ask=["c/0"]), "Unknown 1 (c) could also be made true by Rule 1")
        evidence = run(binding(["symptom(light)."], ["ill :- symptom(light), symptom(nausea)."], ["{ symptom(nausea) }."], ask=["ill/0"]))
        self.assertEqual(evidence.status, "supported", evidence.details)

    def test_numbers_that_clingo_would_wrap_round_are_refused(self):
        for facts, rule in ((["n(50000)."], "big(X*Y) :- n(X), n(Y)."), (["n(100000)."], "t :- n(X), X*X > 5."),
                            (["n(99999999)."], "t(X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X) :- n(X)."),
                            (["n(1..40)."], "s(S) :- S = #sum { 90000000,X : n(X) }."),
                            (["n(50000)."], "t :- n(X), #count { Y : n(Y), Y*X > 2 } > 0."),
                            (["n(99999999)."], "t :- n(X), X > 0, X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X+X < 0.")):
            with self.subTest(rule=rule):
                self.refused(binding(facts, [rule], ask=[]), "a number past 2,147,483,647")
        self.refused(binding(["a(100000000)."], ["b :- a(_)."], ask=["b/0"]), "numbers stop below 100,000,000")

    def test_a_variable_without_a_value_is_named(self):
        self.refused(binding(["a(1)."], ["b :- a(X), Y > X."], ask=["b/0"]), "Rule 1: Y gets no value")

    def test_a_rule_left_out_for_some_values_is_refused(self):
        self.refused(binding(["n(0;2)."], ["q(10/X) :- n(X)."], ask=["q/1"]), "Rule 1: operation undefined")

    def test_a_claim_is_said_with_what_else_was_asked(self):
        parameters = binding(["delay(4)."], ["owed :- delay(H), H >= 3, not extraordinary.", "pay(220) :- owed, not halved.",
                                             "pay(110) :- owed, halved."], ["{ extraordinary }.", "{ halved }."],
                             ask=["owed/0", "pay/1"], words={"owed/0": "you are owed compensation", "pay/1": "£{0} is due"},
                             claim="owed")
        evidence = run(parameters)
        self.assertEqual(evidence.status, "counterexample")
        self.assertIn("You are owed compensation in 2 of the 4 cases the rules leave open, as it is if none of the 2 unknowns is "
                      "so, and then £220 is due.", evidence.details["says"])

    def test_a_division_that_drops_its_remainder_is_said(self):
        evidence = run(binding(["n(3)."], ["q(10/X) :- n(X)."], ask=["q/1"]))
        self.assertEqual(evidence.status, "supported")
        self.assertEqual(evidence.details["dropped_remainder"], ["rule 1"])
        self.assertIn("A division in rule 1 drops its remainder.", evidence.details["says"])

    def test_rules_that_grow_too_large_are_stopped_before_the_search(self):
        evidence = run(binding(["a(1..120)."], ["b(X,Y,Z) :- a(X), a(Y), a(Z)."], ask=["b/3"]))
        self.assertEqual(evidence.status, "inconclusive")
        self.assertIn("grew past 200,000 ground statements", evidence.details["stopped"])
        self.assertTrue(evidence.details["says"].endswith("so it claims nothing."))

    def test_a_search_stops_after_its_conflicts_and_says_the_same_each_time(self):
        pigeons = binding(["pigeon(1..8).", "hole(1..7)."], ["1 { in(P,H) : hole(H) } 1 :- pigeon(P).", ":- in(P,H), in(Q,H), P < Q."])
        with patch.object(engine, "CONFLICTS", 50):
            first, second = run(pigeons), run(pigeons)
        self.assertEqual(first.status, "inconclusive")
        self.assertIn("stopped after 50 conflicts", first.details["stopped"])
        self.assertEqual(plain(first), plain(second))

    def test_memory_is_watched_from_outside(self):
        with patch.object(engine, "MEMORY", 1 << 20):
            evidence = run(binding(["a(1..300)."], ["b(X,Y) :- a(X), a(Y)."], ask=["b/2"]))
        self.assertEqual(evidence.status, "error")
        self.assertIn("more than 1 MB of memory", evidence.details["error"])

    def test_memory_is_watched_where_ps_cannot_run(self):
        # On macOS the watch read memory and computing through ps, which a sandbox refuses to start, so a question past
        # MEMORY failed for another reason or ran to its end. libproc is read instead.
        with patch.object(engine, "MEMORY", 1 << 20), refused_ps(engine):
            evidence = run(binding(["a(1..300)."], ["b(X,Y) :- a(X), a(Y)."], ask=["b/2"]))
        self.assertEqual(evidence.status, "error")
        self.assertIn("more than 1 MB of memory", evidence.details["error"])

    def test_computing_has_a_backstop_that_is_never_an_answer(self):
        pigeons = binding(["pigeon(1..12).", "hole(1..11)."], ["1 { in(P,H) : hole(H) } 1 :- pigeon(P).", ":- in(P,H), in(Q,H), P < Q."])
        with patch.object(engine, "SECONDS", 1), patch.object(engine, "CONFLICTS", 10**9):
            evidence = run(pigeons)
        self.assertEqual(evidence.status, "error")
        self.assertIn("stopped after 1 second of computing", evidence.details["error"])

    def test_the_rules_run_without_this_process_s_settings(self):
        seen = {}

        def start(command, **options):
            seen.update(options["env"], command=command, cwd=options["cwd"], session=options["start_new_session"])
            raise ValueError("enough")
        with patch.dict(os.environ, SECRET_KEY="hidden"), patch.object(engine.subprocess, "Popen", start):
            self.assertIn("enough", run(binding(["a."], ["b :- a."], ask=["b/0"])).details["error"])
        self.assertNotIn("SECRET_KEY", seen)
        self.assertNotEqual(seen["HOME"], os.environ.get("HOME"))
        self.assertEqual(seen["HOME"], seen["cwd"])
        self.assertTrue({"-B", "-P"} <= set(seen["command"]))
        self.assertTrue(seen["session"])


def stand_in(box, name, code):
    """A process of clingo's own, stood in for by a few lines, run just as the real one is."""
    path = Path(box, name)
    path.write_text(code)
    return path


REAL_CHILD = Path(engine.__file__).with_name("_clingo_run.py")


@unittest.skipUnless(HAVE, "clingo is not installed")
class GuardReviewTests(unittest.TestCase):
    """What a second review that tried to break the guards found, each fixed, and kept fixed here."""

    refused = GuardTests.refused

    def stopped(self, parameters, words):
        evidence = run(parameters)
        self.assertEqual(evidence.status, "inconclusive", evidence.details)
        self.assertIn(words, evidence.details["stopped"])
        return evidence

    # 1. Arithmetic through an assignment is checked like arithmetic through an atom.

    def test_arithmetic_through_an_assignment_is_checked_too(self):
        estate = binding(["asset(house,25000000).", "asset(savings,8000000)."],
                         ["pence(P) :- S = #sum { V,A : asset(A,V) }, P = S*100."], ask=["pence/1"],
                         words={"pence/1": "the estate is {0} pence"})
        self.assertNotIn("-994,967,296", json.dumps(asdict(run(estate))))
        self.refused(estate, "a number past 2,147,483,647")
        for rule in ("p :- X = 50000, Y = X*X, Y < 0.", "p :- a(X), Y = X*1000, Y*Y < 0."):
            with self.subTest(rule=rule):
                self.refused(binding(["a(50)."], [rule], ask=["p/0"]), "a number past 2,147,483,647")
        # clingo's own word about a value from outside an element, where Milfoil could not check it before.
        self.refused(binding(["a(1..3)."], ["p(S) :- K = 1000, S = #sum { K,X : a(X) }."], ask=["p/1"]),
                     "Rule 1: global variable in tuple of aggregate element (K)")
        # What does not wrap round still answers, and an assignment clingo works backwards gives what it should.
        for facts, rule, ask, holds in ((["a(1..3)."], "b(Y) :- a(X), Y = X*2.", "b/1", ["b(2)", "b(4)", "b(6)"]),
                                        (["a(1..3)."], "b(Y) :- a(X), X = Y+1.", "b/1", ["b(0)", "b(1)", "b(2)"]),
                                        # A test before an assignment keeps it from values it is not defined for, as
                                        # before: the rules that count the join never stand in for the rule itself.
                                        (["a(4).", "c(0).", "c(2)."], "b(Z) :- a(X), c(Y), Y != 0, Z = X/Y.", "b/1", ["b(2)"]),
                                        (["a(foo).", "a(1).", "c(1..3)."], "b(Y) :- a(X), c(W), X != foo, Y = X+W.", "b/1",
                                         ["b(2)", "b(3)", "b(4)"]),
                                        (["asset(house,250000).", "asset(savings,80000)."],
                                         "pence(P) :- S = #sum { V,A : asset(A,V) }, P = S*100.", "pence/1", ["pence(33000000)"])):
            with self.subTest(rule=rule):
                got = engine.answers_by_case(binding(facts, [rule], ask=[ask]))
                self.assertEqual(got, {frozenset(): (frozenset(holds), frozenset(holds))})

    def test_an_operation_is_checked_even_where_the_analysis_cannot_follow_its_values(self):
        from formalgen.solvers import _clingo_run as child
        import clingo
        import clingo.ast
        gives = child._gives
        # As if the analysis could not tell that = gives a variable its value, nor an aggregate: the check then reads
        # the rule as clingo reads it, and still finds the number that wraps round.
        blind = lambda literal, bound: None if literal.atom.ast_type.name in ("Comparison", "BodyAggregate") else gives(literal, bound)
        for facts, rule in ((["a(50)."], "p :- a(X), Y = X*1000, Y*Y < 0."),
                            (["asset(house,25000000)."], "p(P) :- S = #sum { V,A : asset(A,V) }, P = S*100."),
                            (["a(50)."], "p :- a(X), Y = X*1000, Z = Y*Y, Z < 0.")):
            with self.subTest(rule=rule), patch.object(child, "C", clingo), patch.object(child, "A", clingo.ast):
                job = engine.binding(binding(facts, [rule], ask=["p/0" if rule.startswith("p :-") else "p/1"]))
                child._limits(job)
                with patch.object(child, "_gives", blind), self.assertRaises(child.Refused) as caught:
                    child.work(job)
                self.assertIn("a number past 2,147,483,647", str(caught.exception))

    # 2. Counted steps decide, never seconds.

    def test_grounding_that_makes_nothing_is_counted_too(self):
        chain = "X < Y, Y < Z, Z < X"
        for facts, rule in ((["a(1..200)."], f"b :- a(X), a(Y), a(Z), {chain}."),
                            (["a(1..100)."], f"n(M) :- M = #count {{ X,Y,Z : a(X), a(Y), a(Z), {chain} }}."),
                            (["a(1..100)."], f"{{ c(X,Y,Z) : a(X), a(Y), a(Z), {chain} }}."),
                            (["a(1..100).", "c(1,2,3)."], f"b :- c(X,Y,Z) : a(X), a(Y), a(Z), {chain}."),
                            (["r(1..2000)."], "q(Z) :- q(X), q(Y), X+Y < 0, Z = X."),
                            # A range in what an element makes or counts goes in one statement, an element for each value.
                            (["n(5000000)."], "1 { p(1..X) } 1 :- n(X)."),
                            (["n(5000000)."], "c(C) :- n(X), C = #count { 1..X : n(X) }."),
                            ([], ":- X = 1..1000, Y = 1..1000, X*Y < 0.")):
            with self.subTest(rule=rule):
                rules = [rule, "q(X) :- r(X)."] if rule.startswith("q(") else [rule]
                self.stopped(binding(facts, rules, ask=[]), "grew past 200,000 ground statements")
        # Ranges clingo narrows before it grounds anything are counted before it starts.
        with patch.object(engine, "GROUND", 1000):
            self.stopped(binding([], [":- X = 1..100000, Y = 1..100000, X < Y, Y < X."], ask=[]),
                         "The ranges in the rules go through 400,000 values before the search begins, more than the 1,000 counted: "
                         "200,000 as written, and 200,000 in Milfoil's own checks of them")
        # The same rules over a few values answer, and give the answer they should, as plain clingo gives it.
        for facts, rule, ask, must, may in ((["n(3)."], "1 { p(1..X) } 1 :- n(X).", "p/1", [], ["p(1)", "p(2)", "p(3)"]),
                                            (["n(3)."], "c(C) :- n(X), C = #count { 1..X : n(X) }.", "c/1", ["c(3)"], ["c(3)"]),
                                            (["m(2;3)."], "1 { p(1..Y) : m(Y) } 2.", "p/1", [], ["p(1)", "p(2)", "p(3)"])):
            with self.subTest(rule=rule):
                self.assertEqual(engine.answers_by_case(binding(facts, [rule], ask=[ask])), {frozenset(): (frozenset(must), frozenset(may))})
        self.assertEqual(run(binding(["a(1..5)."], [f"b :- a(X), a(Y), a(Z), {chain}."], ask=["b/0"])).details["says"],
                         "In the one case the rules leave open, it is not so that b. It counts anything nobody stated as not so.")

    def test_the_same_steps_decide_at_any_priority(self):
        wrapper = ["/usr/bin/nice", "-n", "19"]  # The report shows the same at macOS background priority, as the reviewer ran it.
        if not Path(wrapper[0]).exists():
            self.skipTest("no way to run a process at low priority here")
        chain = binding(["a(1..1500)."], ["b :- a(X), a(Y), a(Z), X < Y, Y < Z, Z < X."], ask=["b/0"])
        questions = [chain, QUESTIONS["inheritance"]["binding"]]
        normal = [plain(run(parameters)) for parameters in questions]
        with tempfile.TemporaryDirectory() as box:
            low = stand_in(box, "low_python", f"#!/bin/sh\nexec {' '.join(wrapper)} '{sys.executable}' \"$@\"\n")
            low.chmod(0o755)
            with patch.object(engine.sys, "executable", str(low)):
                background = [plain(run(parameters)) for parameters in questions]
        self.assertEqual(background, normal)
        self.assertIn('"status": "inconclusive"', normal[0])

    def test_the_clock_runs_only_while_the_process_computes_nothing(self):
        with tempfile.TemporaryDirectory() as box:
            asleep = stand_in(box, "asleep.py", "import time\ntime.sleep(60)\n")
            busy = stand_in(box, "busy.py", "import runpy, sys, time\nend = time.process_time() + 3\n"
                                            "while time.process_time() < end:\n    pass\n"
                                            f"sys.argv = [{str(REAL_CHILD)!r}]\nrunpy.run_path({str(REAL_CHILD)!r}, run_name='__main__')\n")
            question = binding(["a."], ["b :- a."], ask=["b/0"])
            with patch.object(engine, "WAITING", 1):
                with patch.object(engine, "CHILD", asleep):
                    started = engine.time.monotonic()
                    evidence = run(question)
                    waited = engine.time.monotonic() - started
                with patch.object(engine, "CHILD", busy):
                    computed = run(question)
        self.assertEqual(evidence.status, "error")
        self.assertIn("computed nothing for 1 second and was stopped", evidence.details["error"])
        self.assertLess(waited, 30)
        # Three seconds of computing is three seconds of computing, however long it waited on the clock.
        self.assertEqual(computed.status, "supported", computed.details)

    # 3. The sentence about facts nobody stated says only what the run tried.

    def test_each_fact_nobody_stated_is_tried_in_every_combination(self):
        crowd = binding(["person(p1;p2;p3;p4;p5;p6;p7;p8;p9;p10;p11;p12;p13;p14;p15;p16;p17).", "ok(nobody).", "closed(shop1)."],
                        ["crowd :- person(X), not ok(X).", "open_now :- not closed(shop2)."], ask=["crowd/0", "open_now/0"],
                        words={"open_now/0": "shop 2 is open", "crowd/0": "a crowd forms"})
        self.assertIn("It counts anything nobody stated as not so. Rules read 18 such facts, and each was tried as so, one at a "
                      "time: if it were so that closed(shop2), the answer would change.", run(crowd).details["says"])
        late = binding(["f(0)."], ["win :- not u.", "win :- u, not f(1)."], ["{ u }."], ask=["win/0"], claim="win",
                       words={"win/0": "you win"})
        self.assertIn("Rules read 1 such fact, and it was tried as so, in each of the 2 combinations of the unknowns: if it were so "
                      "that f(1), the answer would change if unknown 1.", run(late).details["says"])
        # Too many facts for every combination: the sentence says how many were tried, and where.
        many = binding(["f(0)."], ["p :- " + ", ".join(f"not f({k})" for k in range(1, 41)) + ".", "q :- u1.", "q :- u2.", "q :- u3.",
                            "q :- u4."], ["{ u1 }.", "{ u2 }.", "{ u3 }.", "{ u4 }."], ask=["p/0", "q/0"])
        says = run(many).details["says"]
        self.assertIn("Rules read 40 such facts, and each was tried as so, one at a time, in the 12 of the 16 combinations of the "
                      "unknowns nearest the one where none of the 4 unknowns is so: if it were so that f(1), the answer would change, "
                      "and so it would for 39 more such facts.", says)
        self.assertEqual({row["tried_in"] for row in run(many).details["silent"]}, {12})

    def test_what_each_fact_nobody_stated_would_change_is_worked_out_again_with_it_stated(self):
        questions = [binding(["f(0)."], ["win :- not u.", "win :- u, not f(1)."], ["{ u }."], ask=["win/0"], claim="win"),
                     *(QUESTIONS[key]["binding"] for key in ("inheritance", "migraine", "wedding", "castle"))]
        for parameters in questions:
            job = engine.binding(parameters)
            reading = engine._Reading(job, engine._isolated(job))
            rows = engine._silent(reading)
            self.assertTrue(rows)
            for row in rows:
                stated = engine.answers_by_case(engine.pushed(parameters, {"fact": row["atom"] + "."}))
                for mask, answer in row["tried"].items():
                    key = frozenset(reading.got["unknowns"][k]["atom"] for k in range(len(job["unknowns"])) if mask >> k & 1)
                    with self.subTest(fact=row["atom"], combination=sorted(key)):
                        self.assertEqual(stated.get(key), None if answer is None else (frozenset(answer[0]), frozenset(answer[1])))

    # 4. A claim that may hold in some cases never reads "in none of the cases".

    def test_a_claim_that_may_hold_is_never_said_to_hold_in_none(self):
        shift = dict(facts=[dict(text="person(anna;ben).", source="the rota")], unknowns=[],
                     rules=[dict(text="1 { works(P) : person(P) } 1.", means="one person works the shift", source="the rota")],
                     ask=["works/1"], claim="works(anna)", words={"works/1": "{0} works the shift"})
        late = dict(shift, unknowns=[dict(text="{ late(bus) }.", means="the bus is late")])
        says = run(late).details["says"]
        self.assertIn("Anna works the shift for certain in none of the 2 cases the rules leave open, though it may be so in both", says)
        self.assertNotIn("in none of the 2 cases the rules leave open;", says)
        self.assertIn("Anna works the shift or not, as the case goes, in the one case the rules leave open, and then ben works the "
                      "shift may hold.", run(shift).details["says"])
        forced = dict(late, rules=[*late["rules"], dict(text="works(anna) :- late(bus).", means="anna covers a late bus", source="the rota")])
        self.assertIn("Anna works the shift in 1 of the 2 cases the rules leave open, and may be so in 1 more", run(forced).details["says"])

    # 5. The desk side is bounded too.

    def test_what_follows_is_named_as_a_sentence_names_it(self):
        follows = run(binding(["a(1..30)."], ["b(X) :- a(X)."], ask=["b/1"])).details["follows"]
        self.assertEqual((len(follows["every"]), follows["every_more"]), (8, 22))

    def test_only_so_much_is_read_from_the_process(self):
        code = ("import json, resource, sys\nfrom pathlib import Path\nfrom formalgen.solvers import clingo as engine\n"
                "engine.CHILD = Path(sys.argv[1])\nbefore = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
                "try:\n    engine._isolated({})\n    said = 'answered'\nexcept ValueError as error:\n    said = str(error)\n"
                "grew = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before\n"
                "print(json.dumps(dict(said=said, grew_mb=grew / (2**20 if sys.platform == 'darwin' else 2**10))))\n")
        with tempfile.TemporaryDirectory() as box:
            floods = {"answer": stand_in(box, "out.py", "import sys\nsys.stdout.write('{\"error\": \"' + 'y' * (200 << 20) + '\"}')\n"),
                      "beside": stand_in(box, "err.py", "import sys\nfor _ in range(200):\n    sys.stderr.write('e' * (1 << 20))\n"
                                                         "sys.exit(1)\n")}
            seen = {name: json.loads(subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True,
                                                    cwd=ROOT, check=True).stdout) for name, path in floods.items()}
        self.assertIn("answer ran past 16 MB", seen["answer"]["said"])
        self.assertTrue(seen["beside"]["said"].startswith("clingo could not run. ee"), seen["beside"]["said"][:80])
        self.assertLess(len(seen["beside"]["said"]), 400)
        for name, found in seen.items():
            with self.subTest(flood=name):
                self.assertLess(found["grew_mb"], 64)

    def test_an_answer_longer_than_milfoil_reads_is_a_limit_reached(self):
        question = binding(["a(1..2000)."], ["b(X) :- a(X)."], ask=["b/1"])
        self.assertEqual(run(question).status, "supported")
        with patch.object(engine, "ANSWER", 4096):
            self.stopped(question, "The answer ran past 4,096 bytes, more than Milfoil reads")

    def test_what_the_process_says_went_wrong_is_trimmed(self):
        with tempfile.TemporaryDirectory() as box:
            long = stand_in(box, "long.py", "import json\nprint(json.dumps({'error': 'it went wrong\\n' * 5000}))\n")
            with patch.object(engine, "CHILD", long):
                evidence = run(binding(["a."], ["b :- a."], ask=["b/0"]))
        self.assertEqual(evidence.status, "error")
        self.assertLessEqual(len(evidence.details["error"]), engine.SAID)
        self.assertNotIn("\n", evidence.details["error"])

    # 6. Models are counted against a budget, and only the latest brave or cautious model is kept.

    def test_models_are_counted_against_a_budget(self):
        choices = binding(["a(1..200)."], ["{ p(X) } :- a(X)."], ask=["p/1"])
        self.assertEqual(run(choices).status, "supported")
        with patch.object(engine, "MODELS", 10_000):
            self.stopped(choices, "The search went through as many models as it may")

    def test_the_atoms_read_from_the_answers_are_counted(self):
        many = binding(["a(1..100)."], ["b(X) :- a(X), u1."], ["{ u1 }.", "{ u2 }.", "{ u3 }.", "{ u4 }."], ask=["a/1", "b/1"])
        self.assertEqual(run(many).status, "supported")
        with patch.object(engine, "NAMED", 1000):
            self.stopped(many, "The search read more than 1,000 atoms from its answers")

    def test_only_the_latest_brave_or_cautious_model_is_kept(self):
        with patch.object(engine, "MEMORY", 200 << 20):
            evidence = run(binding(["a(1..4000)."], ["{ p(X) } :- a(X)."], ask=["p/1"]))
        self.assertEqual(evidence.status, "supported", evidence.details.get("error"))
        self.assertIn("any of these may hold: p(1), p(2), p(3), p(4), p(5), p(6), p(7) or 3993 more", evidence.details["says"])

    # 7. Only an object is an answer, and the process is stopped once.

    def test_only_an_object_is_an_answer(self):
        with tempfile.TemporaryDirectory() as box:
            for name, code in (("list", "print('[]')\n"), ("garbage", "print('not json at all')\n"), ("number", "print('7')\n")):
                with self.subTest(answer=name), patch.object(engine, "CHILD", stand_in(box, f"{name}.py", code)):
                    evidence = run(binding(["a."], ["b :- a."], ask=["b/0"]))
                    self.assertEqual(evidence.status, "error")
                    self.assertEqual(evidence.details["error"], "clingo's process gave an answer Milfoil cannot read")

    def test_the_process_is_stopped_once(self):
        calls, kill = [], engine.os.killpg

        def once_then_refused(pid, number):
            calls.append(pid)
            kill(pid, number)
            raise PermissionError("the group is gone")  # As macOS says of a group whose leader has been killed.
        with patch.object(engine, "MEMORY", 1 << 20), patch.object(engine.os, "killpg", once_then_refused):
            evidence = run(binding(["a(1..300)."], ["b(X,Y) :- a(X), a(Y)."], ask=["b/2"]))
        self.assertEqual(evidence.status, "error")
        self.assertIn("more than 1 MB of memory", evidence.details["error"])
        self.assertEqual(len(calls), 1)


def frozen(pid, usage=engine._usage):
    """A process's usage as a starved process shows it: whatever it holds and whatever state the computer gives, but not
    a second computed, ever."""
    held, _, *rest = usage(pid)
    return (held, 0.0, *rest)


@unittest.skipUnless(HAVE, "clingo is not installed")
class SecondReviewTests(unittest.TestCase):
    """What a second review of the guards found, each fixed, and kept fixed here."""

    stopped = GuardReviewTests.stopped
    question = binding(["a."], ["b :- a."], ask=["b/0"])

    # A. A process the computer keeps waiting is slow, not stuck.

    def test_the_state_of_a_process_is_read_as_the_computer_gives_it(self):
        spin = subprocess.Popen([sys.executable, "-c", "while True:\n    pass\n"])
        sleep = subprocess.Popen([sys.executable, "-c", "import time\nprint('asleep', flush=True)\ntime.sleep(60)\n"],
                                 stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(sleep.stdout.readline(), "asleep\n")
            seen = []
            for _ in range(50):  # It prints, then sleeps: the state follows within a moment.
                seen.append((engine._usage(spin.pid)[2], engine._usage(sleep.pid)[2]))
                if seen[-1][1] is False:
                    break
                engine.time.sleep(0.1)
        finally:
            for process in (spin, sleep):
                process.kill()
                process.wait()
            sleep.stdout.close()
        self.assertEqual(seen[-1], (True, False), seen)
        self.assertTrue(all(ready for ready, _ in seen), seen)

    def test_a_process_the_computer_keeps_waiting_is_never_taken_for_stuck(self):
        with tempfile.TemporaryDirectory() as box:
            busy = stand_in(box, "busy.py", "import runpy, sys, time\nend = time.process_time() + 3\n"
                                            "while time.process_time() < end:\n    pass\n"
                                            f"sys.argv = [{str(REAL_CHILD)!r}]\nrunpy.run_path({str(REAL_CHILD)!r}, run_name='__main__')\n")
            asleep = stand_in(box, "asleep.py", "import time\ntime.sleep(60)\n")
            with patch.object(engine, "WAITING", 1), patch.object(engine, "_usage", frozen):
                with patch.object(engine, "CHILD", busy):
                    computed = run(self.question)
                with patch.object(engine, "CHILD", asleep):
                    slept = run(self.question)
        # Runnable all along, with not a second computed as far as the clock can tell: it answers as it would have.
        self.assertEqual(plain(computed), plain(run(self.question)))
        self.assertEqual(slept.status, "error")
        self.assertIn("computed nothing for 1 second and was stopped", slept.details["error"])

    def test_a_process_that_gets_no_time_at_all_is_stopped_in_the_end(self):
        with tempfile.TemporaryDirectory() as box:  # It spins for a minute at most, so a missing backstop cannot hang here.
            spin = stand_in(box, "spin.py", "import time\nend = time.monotonic() + 60\nwhile time.monotonic() < end:\n    pass\n")
            with patch.object(engine, "STARVED", 2), patch.object(engine, "_usage", frozen), patch.object(engine, "CHILD", spin):
                started = engine.time.monotonic()
                evidence = run(self.question)
                took = engine.time.monotonic() - started
        self.assertEqual(evidence.status, "error")
        self.assertIn("clingo's process got no time on the computer for 2 seconds and was stopped", evidence.details["error"])
        self.assertLess(took, 30)

    # B. Each term is read once, and counted.

    def test_each_term_is_read_once_however_many_atoms_share_it(self):
        # A term doubled at each step: 2**40 leaves written out, and 40 terms as clingo keeps them.
        doubling = binding(["t(a,0)."], ["t(f(X,X),N+1) :- t(X,N), N < 40.", "done :- t(X,40)."], ask=["done/0"])
        with patch.object(engine, "SECONDS", 10):
            evidence = run(doubling)
        self.assertEqual(evidence.status, "supported", evidence.details)

    def test_the_terms_read_for_numbers_are_counted(self):
        chain = binding(["t(a,0)."], ["t(f(X),N+1) :- t(X,N), N < 2000.", "done :- t(X,2000)."], ask=["done/0"])
        self.assertGreater(run(chain).details["search"]["named"], 3 * 2000)  # each level's atom, its term and its number
        with patch.object(engine, "NAMED", 5000):
            self.stopped(chain, "Milfoil read more than 5,000 atoms and the terms in them, checking the numbers the rules made")
        # Where they run out only on the rules with the unstated facts tried, the sentence says the search ran out, and
        # names no other reason.
        late = binding(["f(0).", "g(1..300)."], ["win :- not f(1), not f(2).", "h(X) :- g(X)."], ask=["win/0"])
        full = run(late).details["search"]["named"]
        with patch.object(engine, "NAMED", full - 1):
            says = run(late).details["says"]
        self.assertTrue(says.endswith("It counts anything nobody stated as not so. Rules read 2 such facts, and the search ran out "
                                      "before any could be tried as so."), says)

    def test_an_atom_is_written_out_once_and_counted_by_its_length(self):
        from formalgen.solvers import _clingo_run as child
        import clingo
        F, N, S = clingo.Function, clingo.Number, clingo.String
        deep = F("z")
        for _ in range(6):
            deep = F("g", [deep, deep])
        with patch.object(child, "C", clingo), patch.object(child, "_SIZES", {}):
            for symbol in (N(-17), S('a"b\\c\nd'), S("ünï"), clingo.Infimum, clingo.Supremum, F("a", [], False), F(""),
                           F("", [N(1)]), F("", [N(1), N(2)]), F("f", [N(1), F("", [S("x")])], False), F("t", [deep, N(6)])):
                self.assertEqual(child._written(symbol), len(str(symbol)), str(symbol))
        # Atoms long written out, read in each of 1,024 combinations: the answer runs far past what Milfoil reads, and it is
        # stopped for that, before each atom is written out again for each combination, in more memory than it may hold.
        many = binding(["t(z,0)."], ["t(g(X,X),N+1) :- t(X,N), N < 15.", *[f"w({k}) :- u{k}." for k in range(10)]],
                       [f"{{ u{k} }}." for k in range(10)], ask=["t/2", "w/1"])
        with patch.object(engine, "MEMORY", 300 << 20):
            self.stopped(many, "The answer ran past 16 MB, more than Milfoil reads")

    # D. A range is counted as often as clingo goes through it, and the reason says whose each count is.

    def test_a_range_is_counted_as_often_as_clingo_goes_through_it(self):
        alone = run(binding([], ["a(X) :- X = 1..100001."], ask=[]))
        self.assertEqual(alone.status, "supported", alone.details.get("says"))
        with patch.object(engine, "GROUND", 1000):
            self.stopped(binding([], ["a(X) :- X = 1..1001."], ask=[]),
                         "The ranges written in the rules go through 1,001 values before the search begins, more than the 1,000 counted")
            self.stopped(binding([], ["a(Y) :- X = 1..600, Y = X*2."], ask=[]),
                         "The ranges in the rules go through 1,200 values before the search begins, more than the 1,000 counted: "
                         "600 as written, and 600 in Milfoil's own checks of them")
            # A range in a choice's elements, in their condition or in what an aggregate counts is counted once, as written.
            self.stopped(binding([], ["{ p(1..1001) }."], ask=[]),
                         "The ranges written in the rules go through 1,001 values before the search begins, more than the 1,000 counted")
            for rules in (["{ p(X) : X = 1..600 }."], ["c(C) :- C = #count { X : X = 1..600 }."]):
                self.assertEqual(run(binding([], rules, ask=[])).status, "supported", rules)

    # E. Smaller.

    def test_words_may_name_an_argument_twice_and_stay_short(self):
        owes = binding(["owes(ann,bob)."], ["pays(X,Y) :- owes(X,Y)."], ask=["pays/2"],
                       words={"pays/2": "{0} pays {1}, so {0} is square"})
        self.assertIn("ann pays bob, so ann is square", run(owes).details["says"])
        echo = run(binding([f"b(1,{'c' * 500})."], ["a(X,Y) :- b(X,Y)."], ask=["a/2"], words={"a/2": "{1}" * 40}))
        self.assertEqual(echo.status, "supported", echo.details)
        self.assertEqual(echo.details["follows"]["every"], ["c" * (engine.WORDS - 1) + "…"])
        self.assertLess(len(echo.details["says"]), 2 * engine.WORDS)

    def test_what_follows_is_listed_in_the_order_a_sentence_lists_it(self):
        evidence = run(binding(["n(1..30)."], ["{ p(X) } :- n(X).", "q(X) :- n(X)."], ask=["p/1", "q/1"]))
        follows = evidence.details["follows"]
        self.assertEqual((follows["every"], follows["every_more"]), ([f"q({k})" for k in range(1, 9)], 22))
        self.assertEqual((follows["some"], follows["some_more"]), ([f"p({k})" for k in range(1, 9)], 22))
        self.assertIn("q(1), q(2), q(3), q(4), q(5), q(6), q(7) and 23 more", evidence.details["says"])
        # Atoms first met in different cases: r(5) in the first, and q(1) to q(15) only once the unknown is so.
        found = run(binding(["n(1..30)."], ["q(X) :- n(X), X > 15.", "q(X) :- n(X), u.", "r(5) :- not u."], ["{ u }."],
                            ask=["q/1", "r/1"])).details["follows"]
        self.assertEqual((found["every"], found["some"]), ([f"q({k})" for k in range(16, 24)], [f"q({k})" for k in range(1, 9)]))
        # A term doubled at each step: the smallest atoms first, as the sentence names them, each cut short.
        doubling = run(binding(["t(z,0)."], ["t(g(X,X),N+1) :- t(X,N), N < 18."], ask=["t/2"]))
        every = doubling.details["follows"]["every"]
        self.assertEqual(every[:3], ["t(z,0)", "t(g(z,z),1)", "t(g(g(z,z),g(z,z)),2)"])
        self.assertTrue(all(len(words) <= engine.WORDS for words in every), every)
        self.assertLess(len(json.dumps(doubling.details)), 64 << 10)

    def test_a_fact_nobody_stated_is_named_short_too(self):
        # Each fact nobody stated is a term doubled at each step, so the 16 of them run to a megabyte written out.
        evidence = run(binding(["t(z,0).", "ok(z)."], ["t(g(X,X),N+1) :- t(X,N), N < 16.", "bad(N) :- t(X,N), not ok(X).",
                                                        "ok(X) :- t(X,N), N < 0."], ask=["bad/1"]))
        rows = evidence.details["silent"]
        self.assertEqual(len(rows), 16)
        self.assertEqual((rows[0]["atom"], rows[0]["fact"]), ("ok(g(z,z))", "ok(g(z,z))."))
        self.assertTrue(all(len(row["atom"]) <= engine.TEXT and len(row["fact"]) <= engine.TEXT for row in rows), rows[-1]["atom"][-20:])
        self.assertLess(len(json.dumps(evidence.details)), 128 << 10)

    def test_a_fact_nobody_stated_is_tried_without_being_written_out(self):
        # The facts tried as so are terms doubled at each step: written out, the deepest runs to half a megabyte, and
        # reading them back as text took longer than the computing limit here.
        deep = binding(["t(z,0).", "ok(z)."], ["t(g(X,X),N+1) :- t(X,N), N < 18.", "bad(N) :- t(X,N), not ok(X).",
                                                "ok(X) :- t(X,N), N < 0."], ask=["bad/1"])
        with patch.object(engine, "SECONDS", 10):
            evidence = run(deep)
        self.assertEqual(evidence.status, "supported", evidence.details)
        self.assertEqual(evidence.details["silent_read"], 18)
        self.assertTrue(all(row["changes"] and row["tried_in"] == 1 for row in evidence.details["silent"]))

    def test_where_a_fact_nobody_stated_changes_the_answer_is_counted_past_the_list(self):
        many = binding(["f(0)."], ["p :- " + ", ".join(f"not f({k})" for k in range(1, 41)) + ".", "q :- u1.", "q :- u2.", "q :- u3.",
                            "q :- u4."], ["{ u1 }.", "{ u2 }.", "{ u3 }.", "{ u4 }."], ask=["p/0", "q/0"])
        rows = run(many).details["silent"]
        self.assertEqual({(row["tried_in"], len(row["changes_where"]), row.get("changes_more")) for row in rows}, {(12, 8, 4)})

    def test_an_answer_nested_deeper_than_json_can_follow_is_a_plain_error(self):
        with tempfile.TemporaryDirectory() as box:
            nested = stand_in(box, "nested.py", "import sys\nsys.stdout.write('[' * 200000 + ']' * 200000)\n")
            with patch.object(engine, "CHILD", nested):
                evidence = run(self.question)
        self.assertEqual((evidence.status, evidence.details["error"]), ("error", "clingo's process gave an answer Milfoil cannot read"))

    def test_nothing_waits_on_pipes_held_by_something_the_process_left_behind(self):
        # What it leaves behind holds the pipes for a minute, out of the process's group: asleep, or writing a little
        # at a time, so that a pipe always has something new to read.
        for name, holds in (("asleep", "time.sleep(60)"), ("writing", "for _ in range(1200):\n        os.write(2, b'.')\n"
                                                                       "        time.sleep(0.05)")):
            with self.subTest(name), tempfile.TemporaryDirectory() as box:
                mark = Path(box, "left_behind")
                code = ("import os, sys, time\nsys.stdin.read()\nif os.fork() == 0:\n    os.setsid()\n"
                        f"    open({str(mark)!r}, 'w').write(str(os.getpid()))\n    {holds}\n    os._exit(0)\n"
                        f"while not os.path.exists({str(mark)!r}):\n    time.sleep(0.01)\n"
                        "sys.stdout.write('{\"error\": \"it ended\"}')\nsys.stdout.flush()\nos._exit(0)\n")
                with patch.object(engine, "CHILD", stand_in(box, "leaves.py", code)):
                    started = engine.time.monotonic()
                    evidence = run(self.question)
                    took = engine.time.monotonic() - started
                try:
                    os.kill(int(mark.read_text()), engine.signal.SIGKILL)
                except (OSError, ValueError):
                    pass
                self.assertEqual((evidence.status, evidence.details["error"]), ("error", "it ended"))
                self.assertLess(took, 30)


@unittest.skipUnless(HAVE, "clingo is not installed")
class ThirdReviewTests(unittest.TestCase):
    """What a third review found, fixed, and kept fixed here."""

    stopped = GuardReviewTests.stopped

    # H. Atoms are listed in an order whose comparisons cost no more than their text, which is counted.

    def test_no_two_atoms_are_compared_as_clingo_compares_them(self):
        # clingo's own comparison of two deep atoms costs the square of their depth. Here every place that lists atoms
        # is reached: the atoms asked about, every atom of the answer, the facts nobody stated, and the atoms asked about
        # with each of those tried as so.
        from formalgen.solvers import _clingo_run as child
        import clingo
        import clingo.ast
        compared = []

        def counted(name):
            compare = getattr(clingo.Symbol, name)

            def counting(one, other):
                compared.append(name)
                return compare(one, other)
            return counting

        question = binding(["t(a,0).", "ok(z)."], ["t(f(X),N+1) :- t(X,N), N < 30.", "bad(X) :- t(X,N), not ok(X).",
                                                  "ok(X) :- t(X,N), N < 0."], ask=["bad/1"])
        job = engine.binding(question)
        with patch.object(child, "C", clingo), patch.object(child, "A", clingo.ast), \
                patch.multiple(clingo.Symbol, **{name: counted(name) for name in ("__lt__", "__le__", "__gt__", "__ge__")}):
            child._limits(job)
            got = child.work(job)
        self.assertEqual(compared, [])
        self.assertEqual((len(got["answers"][0]["may"]), got["silent_read"], len(got["silent"])), (31, 31, 31))

    def test_atoms_nested_deep_answer_within_the_counted_limits(self):
        # Each is small by every count Milfoil keeps. Sorted as clingo compares atoms, each took 23 to 47 seconds of
        # computing, past the limit here.
        chain = binding(["t(a,0)."], ["t(f(X),N+1) :- t(X,N), N < 2000."], ask=["t/2"])
        roots, grown = ",".join(f"r{k}" for k in range(1, 11)), ",".join(f"X{k}" for k in range(1, 11))
        ten = binding([f"t({roots},0)."], [f"t({','.join(f'f(X{k})' for k in range(1, 11))},N+1) :- t({grown},N), N < 10000.",
                                           *[f"deep(X{k}) :- t({grown},10000)." for k in range(1, 11)]], ask=["deep/1"])
        silent = binding(["t(a,0).", "ok(z)."], ["t(f(X),N+1) :- t(X,N), N < 3000.", "bad(N) :- t(X,N), not ok(X).",
                                                "ok(X) :- t(X,N), N < 0."], ask=["bad/1"])
        with patch.object(engine, "SECONDS", 15):
            self.stopped(chain, "The answer ran past 16 MB, more than Milfoil reads")
            evidence = run(ten)
            self.assertEqual(evidence.status, "supported", evidence.details)
            self.assertEqual((len(evidence.details["follows"]["every"]), evidence.details["follows"]["every_more"]), (8, 2))
            evidence = run(silent)
            self.assertEqual(evidence.status, "supported", evidence.details)
            self.assertEqual((evidence.details["silent_read"], len(evidence.details["silent"])), (3001, 64))

    def test_atoms_are_listed_as_clingo_orders_them_three_levels_down(self):
        import clingo
        F, N, S = clingo.Function, clingo.Number, clingo.String
        T = clingo.Tuple_
        atoms = [F("p", [F("f", [N(10)])]), F("p", [N(10)]), F("q"), F("p", [S("s")]), F("p", [F("f", [N(2)])]), F("p", [N(2)]),
                 F("q", [], False), F("p", [N(1), N(1)]), F("p", [F("a")]), F("p", [N(1)], False), F("p", [T([N(1), N(10)])]),
                 F("p", [T([N(2), N(1)])]), F("p", [F("g", [F("g", [F("z")])])]), F("p", [F("g", [F("z")])])]
        # Numbers by their value, as clingo orders them, inside nested terms too, so (1,10) before (2,1).
        self.assertEqual(ordered(atoms), ["q", "-q", "p(2)", "p(10)", "p(a)", 'p("s")', "p(f(2))", "p(f(10))", "p(g(z))",
                                               "p(g(g(z)))", "p((1,10))", "p((2,1))", "p(1,1)", "-p(1)"])
        # Three levels into its arguments an atom goes in clingo's order. Below that, two terms of one signature go the
        # shorter first and then by their text, so 3 before -1, where clingo puts -1 first.
        f = lambda term: F("f", [term])
        self.assertEqual(ordered([F("p", [f(f(N(3)))]), F("p", [f(f(N(-1)))])]), ["p(f(f(-1)))", "p(f(f(3)))"])
        self.assertEqual(ordered([F("p", [f(f(f(N(-1))))]), F("p", [f(f(f(F("g", [N(10)]))))]), F("p", [f(f(f(N(3))))]),
                                  F("p", [f(f(f(F("g", [N(2)]))))])]),
                         ["p(f(f(f(3))))", "p(f(f(f(-1))))", "p(f(f(f(g(2)))))", "p(f(f(f(g(10)))))"])

    def test_each_term_is_read_once_to_work_out_how_long_its_atom_is(self):
        # Ten terms grown together, as the review grew them, 300 deep. Each term's arguments were read six times, which
        # at 30,000 deep took most of the job's computing once the atoms were no longer compared as clingo compares them.
        from formalgen.solvers import _clingo_run as child
        import clingo
        F, arguments, read = clingo.Function, clingo.Symbol.arguments, []

        def counting(term):
            read.append(term)
            return arguments.fget(term)

        grown = [F(f"r{k}") for k in range(1, 11)]
        for _ in range(300):
            grown = [F("f", [term]) for term in grown]
        atoms = [F("deep", [term]) for term in grown]
        with patch.object(child, "C", clingo), patch.object(child, "_SIZES", {}), \
                patch.object(clingo.Symbol, "arguments", property(counting)):
            sizes = [child._written(atom) for atom in atoms]
        self.assertEqual(sizes, [len(str(atom)) for atom in atoms])
        self.assertEqual((len(read), len(set(read))), (10 * 302, 10 * 302))  # each deep(...), each f(...) and each root, once

    # I. clingo crashing on a term nested too deep for it to write out is said plainly, naming the signal and no cause it
    # cannot know: the crash can come from anywhere clingo goes through such a term.

    def test_a_crash_in_clingo_itself_is_said_plainly(self):
        crashed = ("clingo itself crashed (SIGSEGV). Terms nested very deep can do this, when rules build a term on itself step "
                   "after step. Nest the terms less deeply")
        # Twenty levels a step, 600,000 deep: far past what clingo's stack holds on any platform's build.
        deep = binding(["t(a,0)."], [f"t({'f(' * 20}X{')' * 20},N+1) :- t(X,N), N < 30000.", "deep(X) :- t(X,30000)."],
                       ask=["deep/1"])
        evidence = run(deep)
        self.assertEqual(evidence.status, "error", evidence.details)
        # A stack run out is SIGSEGV on most builds; a platform's build may bring SIGBUS instead.
        self.assertRegex(evidence.details["error"], "^" + re.escape(crashed).replace("SIGSEGV", "SIG(SEGV|BUS)"))
        with tempfile.TemporaryDirectory() as box:
            child = stand_in(box, "crashes.py", "import os, signal, sys\nsys.stdin.read()\nos.kill(os.getpid(), signal.SIGSEGV)\n")
            with patch.object(engine, "CHILD", child):
                evidence = run(binding(["a."], ["b :- a."], ask=["b/0"]))
            self.assertEqual(evidence.status, "error", evidence.details)
            self.assertEqual(evidence.details["error"], crashed, evidence.details)
            child = stand_in(box, "bus.py", "import os, signal, sys\nsys.stdin.read()\nos.kill(os.getpid(), signal.SIGBUS)\n")
            with patch.object(engine, "CHILD", child):
                evidence = run(binding(["a."], ["b :- a."], ask=["b/0"]))
        self.assertEqual(evidence.status, "error", evidence.details)
        self.assertEqual(evidence.details["error"], crashed.replace("SIGSEGV", "SIGBUS") + ". A fault outside the rules can end it so "
                         "too, such as clingo's own files changing while it runs", evidence.details)


@unittest.skipUnless(HAVE, "clingo is not installed")
class FourthReviewTests(unittest.TestCase):
    """What a fourth review found, fixed, and kept fixed here, with the issues it checked: #188, #196 and #211."""

    stopped = GuardReviewTests.stopped
    refused = GuardTests.refused

    # #188 (c). A rule that can rule a case out by itself is guarded as a rule without a head is, so a combination of
    # the unknowns that it rules out is said to be ruled out, and not taken for one that cannot arise.

    def test_what_rules_a_combination_out_is_said_to(self):
        ruled = ("The rules can all hold together in 1 of the 2 combinations of the unknowns. It turns on whether unknown 1: "
                 "if so, no case fits the rules. It counts anything nobody stated as not so.")
        for rules in (["{ works(P) : person(P), not sick(P) } = 1."],  # bounds a choice cannot meet
                      ["-works(anna) :- sick(anna).", "works(anna) :- person(anna)."],  # an atom and its classical negation
                      ["X > 1 :- person(anna), sick(anna), X = 1."]):  # a comparison for a head
            evidence = run(binding(["person(anna)."], rules, ["{ sick(anna) }."]))
            self.assertEqual((evidence.status, evidence.details["says"]), ("supported", ruled), rules)
            self.assertEqual(evidence.details["ruled"][0]["unknowns"], ["unknown 1"], rules)
        # A disjunction whose every part has a condition holds nothing where no condition holds.
        evidence = run(binding(["go."], ["a(X) : b(X) :- go.", "b(1) :- has."], ["{ has }."]))
        self.assertTrue(evidence.details["says"].startswith("Unless unknown 1, these rules cannot all hold at once. They can in 1 "
                                                            "of the 2 combinations of the unknowns."), evidence.details)
        # Asked about, a classically negated atom is still shown as itself.
        evidence = run(binding(["person(anna)."], ["-works(anna) :- sick(anna).", "works(P) :- person(P), not -works(P)."],
                               ["{ sick(anna) }."], ask=["-works/1", "works/1"]))
        self.assertEqual(evidence.details["says"], "Unless unknown 1, works(anna), as in 1 of the 2 cases the rules leave open. It "
                                                   "turns on whether unknown 1: if so, -works(anna). It counts anything nobody "
                                                   "stated as not so.")

    # #188 (b). The claim is the atom clingo writes, however it is spaced.

    def test_a_claim_is_read_as_clingo_writes_it(self):
        for claim in ("gets(son, 220)", "gets(son,220)", "gets( son ,220 )"):
            evidence = run(binding(["son(ann)."], ["gets(son,220) :- son(ann)."], ask=["gets/2"], claim=claim))
            self.assertEqual((evidence.status, evidence.details["says"]),
                             ("supported", "Gets(son,220) holds in the one case the rules leave open. It counts anything nobody "
                                           "stated as not so."), claim)

    # #196 (a). A variable of an aggregate's own stays inside it when the join it is in is counted.

    def test_an_aggregates_own_variables_stay_inside_it(self):
        two = ["person(ann).", "person(bo)."]
        evidence = run(binding(two, ["seat(X) :- N = #count { P : person(P) }, X = 1..N."], ask=["seat/1"]))
        self.assertEqual(evidence.details.get("says"), "In the one case the rules leave open, seat(1) and seat(2). It counts "
                                                       "anything nobody stated as not so.", evidence.details)
        evidence = run(binding(two, ["1 { seat(P,1..N) } 1 :- person(P), N = #count { Q : person(Q) }."], ask=["seat/2"]))
        self.assertEqual(evidence.details.get("says"), "In the one case the rules leave open, any of these may hold: seat(ann,1), "
                                                       "seat(ann,2), seat(bo,1) or seat(bo,2). It counts anything nobody stated "
                                                       "as not so.", evidence.details)

    # #211. Ranges in one term go through every combination of their values, and are counted so.

    def test_ranges_in_one_term_are_counted_as_their_product(self):
        grew = "grew past 200,000 ground statements before the search began"
        for rule in (":- X = (1..1000,1..1000), X < (0,0).", ":- X = f(1..1000,1..1000), X < f(0,0)."):
            self.stopped(binding(["a."], ["b :- a.", rule], ask=["b/0"]), grew)
        # A million values each way, which clingo went through until it ran out of memory, 11 seconds on.
        self.stopped(binding(["a."], ["b :- a.", ":- X = (1..60000,1..60000), X < (0,0)."], ask=["b/0"]), "The ranges in the rules")
        # A range alone is counted where it is written, so one this long still answers (#196 b).
        evidence = run(binding(["a."], ["p(X) :- X = 1..150000."]))
        self.assertEqual((evidence.status, evidence.details["search"]["ground"]), ("supported", [150001]), evidence.details)

    # K. The desk looks each atom up in a set, and puts into words only the atoms a sentence names.

    def test_the_desk_takes_time_in_proportion_to_the_answer(self):
        # The review's input: one answer of 40,000 atoms took the desk 19 seconds, and the same against an answer with
        # none of them, 8 seconds at 20,000, with the sentence naming every one.
        for rules, unknowns, words in ((["q(X) :- p(X)."], [], "q(7) and 39993 more"),
                                       (["q(X) :- p(X), not u."], ["{ u }."], "nor that q(7) nor that any of 39993 more holds")):
            job = engine.binding(binding(["p(1..40000)."], rules, unknowns, ask=["q/1"]))
            got = engine._isolated(job)
            start = time.process_time()
            status, details, _ = engine.read(job, got)
            self.assertLess(time.process_time() - start, 3)
            self.assertEqual(status, "supported")
            self.assertIn(words, details["says"])
            self.assertLess(len(details["says"]), 400)

    # The order. An atom goes in clingo's order three levels into its arguments, where everyday terms nest.

    def test_everyday_terms_read_in_clingos_order(self):
        # The review's sentences: ranked exactly one level into an atom, then by length, numbers of different widths,
        # negative numbers and names of different lengths read as shuffled, -1 after 3 and 1 October before 30 September.
        dates = binding(["due(date(2026,9,30)).", "due(date(2026,10,1)).", "due(date(2026,10,15)).", "due(date(2026,9,2))."],
                        ["late(D) :- due(D)."], ask=["late/1"])
        negative = binding(["v(-3..3)."], ["p(g(X)) :- v(X)."], ask=["p/1"])
        people = binding(["p(ann;bo;christine;dave)."], ["knows(pair(X,Y)) :- p(X), p(Y), X != Y."], ask=["knows/1"])
        for question, listed in ((dates, "late(date(2026,9,2)), late(date(2026,9,30)), late(date(2026,10,1)) and late(date(2026,10,15))"),
                                 (negative, "p(g(-3)), p(g(-2)), p(g(-1)), p(g(0)), p(g(1)), p(g(2)) and p(g(3))"),
                                 (people, "knows(pair(ann,bo)), knows(pair(ann,christine)), knows(pair(ann,dave)), knows(pair(bo,ann)), "
                                          "knows(pair(bo,christine)), knows(pair(bo,dave)), knows(pair(christine,ann)) and 5 more")):
            evidence = run(question)
            self.assertEqual(evidence.details["says"], f"In the one case the rules leave open, {listed}. "
                                                       "It counts anything nobody stated as not so.")

    # H2. A term many atoms share is ranked once.

    def test_an_argument_many_atoms_share_is_ranked_once(self):
        # The review's shape: p(X,K) for a thousand K, all with one X 1,200 deep. Each atom's rank wrote out its own copy
        # of X's text, and each sort compared the copies character by character.
        from formalgen.solvers import _clingo_run as child
        import clingo
        F, N = clingo.Function, clingo.Number
        shared = F("a")
        for _ in range(1200):
            shared = F("f", [shared])
        atoms = [F("p", [shared, N((k * 7919) % 1000)]) for k in range(1000)]
        written, original = [], child._written_out
        with patch.object(child, "_written_out", lambda term: written.append(term) or original(term)):
            listed = ordered(atoms)
        self.assertEqual(len(written), 1)
        self.assertEqual(listed, [str(atom) for atom in sorted(atoms, key=lambda atom: atom.arguments[1].number)])

    # J. clingo orders two terms at a cost of the square of how deep they are, wherever a rule compares them or takes
    # their #min or #max. Orderings of terms the rules can nest deeper than 16 levels go through Milfoil's own functions
    # as clingo grounds them, which count that work from how deep each term came out, so what the rules nest only so
    # deep answers, however they could nest it.

    def test_terms_nested_deep_are_ordered_within_a_count_of_the_work_their_depth_takes(self):
        grown = ",".join(f"X{k}" for k in range(1, 11))

        def ten(depth):
            """The review's input: ten terms grown together and compared, 32 CPU-s on main at 10,000 deep."""
            return binding([f"t({','.join(f'r{k}' for k in range(1, 11))},0)."],
                           [f"t({','.join(f'f(X{k})' for k in range(1, 11))},N+1) :- t({grown},N), N < {depth}.",
                            *[f"d(X{k}) :- t({grown},{depth})." for k in range(1, 11)], "q :- d(X), d(Y), Y < X."], ask=["q/0"])

        self.stopped(ten(30000), "Rule 12 orders with < terms nested 30,000 deep, as the rules built them")
        lists = ["list(c(X,L),N+1) :- list(L,N), item(X), N < 3."]
        facts = ["item(1..2).", "list(nil,0)."]
        # Recursions that stop shallow, which #221 declined where main before it answered them in 0.1 to 0.2 s, and
        # #222 (1): a term built with an offset, as N+1 is, read as deep as it came out.
        for question, says in ((ten(300), "q"),
                               (binding(["t(a,0)."], ["t(f(X),N+1) :- t(X,N), N < 3.", "q :- t(X,1), t(Y,2), X < Y."], ask=["q/0"]), "q"),
                               (binding(["t(a,0)."], ["t(f(X),N+1) :- t(X,N), N < 1000.", "early(X) :- t(X,N), N < 2.",
                                                      "q :- early(X), early(Y), X < Y."], ask=["q/0"]), "q"),
                               (binding(["p(a)."], ["p(f(X)) :- p(X), X = a.", "q(X,Y) :- p(X), p(Y), X < Y."], ask=["q/2"]),
                                "q(a,f(a))"),
                               (binding(facts, [*lists, "top(M) :- M = #max { A : list(A,_) }."], ask=["top/1"]),
                                "top(c(2,c(2,c(2,nil))))"),
                               (binding(facts, [*lists, "bad(N) :- list(c(X,c(Y,_)),N), X > Y."], ask=["bad/1"]), "bad(2) and bad(3)")):
            with self.subTest(rule=question["rules"][-1]["text"]):
                evidence = run(question)
                self.assertEqual(evidence.status, "supported", evidence.details)
                self.assertIn(f"leave open, {says}.", evidence.details["says"])
        # Terms that do not grow at each step, or that are only compared with something small, are ordered as written.
        blocks = binding(["block(a;b).", "time(0..2).", "holds(on(a,b),0).", "holds(on(b,table),0)."],
                         ["{ move(X,Y,T) : block(X), block(Y) } 1 :- time(T).", "holds(on(X,Y),T+1) :- move(X,Y,T).",
                          "holds(F,T+1) :- holds(F,T), time(T+1), not moved(F,T).", "moved(on(X,Y),T) :- holds(on(X,Y),T), move(X,_,T).",
                          "first(F,G,T) :- holds(F,T), holds(G,T), F < G."], ask=["first/3"])
        dates = binding(["due(date(2026,9,2)).", "due(date(2026,10,1))."], ["soon(D) :- D = #min { E : due(E) }."], ask=["soon/1"])
        counted = binding(facts, [*lists, "big(A) :- list(A,_), A > 5.", "many(N) :- N = #count { A : list(A,_) }."],
                          ask=["big/1", "many/1"])
        # A rule that wraps a term and one that takes it out again go round a cycle that nests nothing deeper.
        wrapped = binding(["q(a).", "q(b)."], ["p(f(X)) :- q(X).", "q(X) :- p(f(X)).", "r(X,Y) :- q(X), q(Y), X < Y."], ask=["r/2"])
        for question in (blocks, dates, counted, wrapped):
            self.assertEqual(run(question).status, "supported", question["rules"])


@unittest.skipUnless(HAVE, "clingo is not installed")
class FifthReviewTests(unittest.TestCase):
    """What the review of #221 and a fifth review found, fixed, and kept fixed here, with issues #222 and #224."""

    stopped = GuardReviewTests.stopped

    # #222 (3). Whose condition holds in a combination is read from its cases, where every rule holds. The pass that
    # finds which combinations can arise holds without what only forbids, such as a choice's bounds, and its model could
    # leave out what they make: step, here, which holds in every case.

    def test_whose_condition_holds_is_read_from_every_case_of_a_combination(self):
        for rules in (["{ step } = 1."], ["{ step }.", ":- not step."]):
            with self.subTest(rules=rules):
                shows = run(binding([], rules, ["{ adopted } :- step."], ask=["step/0"])).details["shows"]
                self.assertEqual(shows["combos"], [[0, 1, 0], [1, 1, 0]])
        # Where it holds in some cases and not in others, it is not said to hold.
        shows = run(binding([], ["{ step }."], ["{ adopted } :- step."], ask=["step/0"])).details["shows"]
        self.assertEqual(shows["combos"], [[0, 0, 0], [1, 1, 1]])

    # M. A choice's copy without its bounds goes through the choice's own ranges again, and is charged to the choice, so
    # a bounded choice holds as many values as the rules as written may go through. One of 150,000 answered on main in
    # 1.8 CPU-s, and stopped after #221, counted twice.

    def test_a_bounded_choice_holds_as_many_values_as_one_without_bounds(self):
        evidence = run(binding(["a."], ["{ p(1..150000) } = 1."]))
        self.assertEqual(evidence.status, "supported", evidence.details)
        with patch.object(engine, "GROUND", 1000):
            for rule in ("{ p(1..600) } = 1.", "{ p(X) : X = 1..600 } = 1.", "{ p(1..600) }."):
                with self.subTest(rule=rule):
                    self.assertEqual(run(binding(["a."], [rule])).status, "supported")
            # A disjunction's own checks of its conditions are work of their own, and count: on main, one of 150,000
            # values ran out of memory.
            self.stopped(binding(["a."], ["p(X) : X = 1..600."]), "600 as written, and 600 in Milfoil's own checks of them")

    # L. A rule on a loop through not can leave no case by itself, as a rule without a head does. Where no condition of
    # an unknown depends on it, it holds only while __strict does, so a combination it rules out is said to be ruled
    # out. Each of the review's four read "Whether anna is sick does not change it", and then, of that same unknown,
    # "if it were so that sick(anna), the answer would change": once the search showed it never so, clingo left its
    # atom out, and it was read as a fact nobody stated.

    LOOPS = (["ok :- not ok, sick(anna)."], ["works(P) :- person(P), not excused(P).", "excused(P) :- works(P), sick(P)."],
             ["a :- sick(anna), not b.", "b :- not c.", "c :- not a."], ["ok :- sick(anna), #count { 1 : ok } = 0."])

    def test_a_loop_through_not_rules_a_combination_out_as_a_rule_without_a_head_does(self):
        for rules in ([":- sick(anna)."], *self.LOOPS):
            with self.subTest(rules=rules):
                details = run(binding(["person(anna)."], rules, ["{ sick(anna) }."])).details
                self.assertIn("in 1 of the 2 combinations of the unknowns. It turns on whether unknown 1: if so, no case fits the "
                              "rules.", details["says"])
                self.assertEqual((details["shows"]["combos"], details["silent"]), ([[0, 1, 0], [1, 1, -1]], []))

    def test_a_loop_a_condition_depends_on_is_a_choice_while_what_can_arise_is_found(self):
        # The loop makes what the second unknown's condition reads. While the combinations that can arise are found, it
        # is a choice of what it makes, with the same body, so it makes nothing the rule could not and leaves a case:
        # tired(anna) :- sick(anna), not tired(anna) then never makes tired(anna), as the rule itself never can, so
        # home(anna), which needs it, cannot arise, as with :- sick(anna) in the loop's place. The second look took each
        # unknown as so whatever its condition, and called home(anna) with sick(anna) ruled out.
        unknowns = ["{ sick(anna) } :- person(anna).", "{ home(anna) } :- tired(anna)."]
        for rule in ("tired(anna) :- sick(anna), not tired(anna).", "tired(anna) :- sick(anna), #count { 1 : tired(anna) } = 0.",
                     "tired(anna) :- sick(anna), absent(anna) : tired(anna)."):
            with self.subTest(rule=rule):
                details = run(binding(["person(anna).", "absent(bob)."], [rule], unknowns)).details
                self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, -1]])
                self.assertIn("It turns on whether unknown 1: if so, no case fits the rules.", details["says"])
                # An unknown is never a fact nobody stated. absent(anna) is one, and with it tired(anna) would follow.
                self.assertNotIn("sick(anna)", [row["atom"] for row in details["silent"]])
        # Sixth review, N3. A loop that forbids what a condition needs rules that combination out, as a rule without a
        # head does. With not ok in the condition, which holds wherever the loop leaves a case, it read "None of the 2
        # unknowns changes it", and so it did beside an unknown that can never be so, though without them it read "if
        # so, no case fits the rules".
        for rules, condition, more in (([":- tired(anna)."], "tired(anna)", []),
                                       (["ok :- tired(anna), not ok."], "tired(anna)", []),
                                       (["ok :- tired(anna), not ok."], "tired(anna), not ok", []),
                                       (["upset(anna) :- tired(anna), not upset(anna)."], "tired(anna)", ["{ late(anna) } :- upset(anna)."])):
            with self.subTest(rules=rules, condition=condition, more=more):
                details = run(binding(["person(anna)."], ["{ tired(anna) }.", *rules],
                                      ["{ sick(anna) }.", f"{{ home(anna) }} :- {condition}.", *more])).details
                self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, 0], [2, 3, -1], [3, 3, -1]])
                self.assertIn("It turns most on whether unknown 2, which changes the answer in 2 of the 2 ways the other unknowns "
                              "can fall: if so, no case fits the rules.", details["says"])
        # So too where tired(anna) comes from an even loop, which leaves it free, rather than from a choice.
        even = ["tired(anna) :- not rested(anna).", "rested(anna) :- not tired(anna)."]
        for rule, condition in (("ok :- tired(anna), not ok.", "tired(anna), not ok"), ("ok :- tired(anna), not ok.", "tired(anna)"),
                                (":- tired(anna).", "tired(anna)")):
            with self.subTest(even=rule, condition=condition):
                details = run(binding(["person(anna)."], [*even, rule], ["{ sick(anna) }.", f"{{ home(anna) }} :- {condition}."])).details
                self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, 0], [2, 3, -1], [3, 3, -1]])
                self.assertIn("It turns most on whether unknown 2, which changes the answer in 2 of the 2 ways the other unknowns "
                              "can fall: if so, no case fits the rules.", details["says"])
        # A loop that makes what a condition reads under not is a choice only where it can go round. Seventh review, O1: it
        # was a choice in every combination, so it could leave works(anna) unmade where anna is not sick, as no case does,
        # and home(anna), which needs that, was said to be ruled out there. The same rule written as a choice with bounds
        # can leave it unmade while what can arise is found, for its bounds only forbid, so there that is ruled out.
        unknowns, excused = ["{ sick(anna) }.", "{ home(anna) } :- not works(anna)."], "excused(P) :- works(P), sick(P)."
        looped, bounded = (run(binding(["person(anna)."], [rule, excused], unknowns)).details
                           for rule in ("works(P) :- person(P), not excused(P).", "1 { works(P) } 1 :- person(P), not excused(P)."))
        self.assertEqual(looped["shows"]["combos"], [[0, 1, 0], [1, 3, -1], [3, 3, -1]])
        self.assertIn("in 1 of the 3 combinations of the unknowns. It turns on whether unknown 1: if so, no case fits the rules.",
                      looped["says"])
        self.assertEqual(bounded["shows"]["combos"], [[0, 1, 0], [1, 3, -1], [2, 3, -1], [3, 3, -1]])
        # An unknown whose condition is never grounded never arises.
        details = run(binding(["person(anna)."], ["tired(anna) :- sick(anna), not tired(anna).", "never :- person(bob)."],
                              ["{ sick(anna) }.", "{ home(anna) } :- tired(anna).", "{ late(anna) } :- never."])).details
        self.assertEqual([row["arises"] for row in details["shows"]["unknowns"]], [True, True, False])
        self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, -1]])

    def test_a_loop_that_cannot_go_round_holds_as_written_while_what_can_arise_is_found(self):
        # Seventh review, O1. sick(anna) never holds, so excused(anna) never does, works(anna) always does, and home(anna),
        # which needs it not to, cannot arise, as main read it. The loop was a choice in every combination while what can
        # arise was found, so it left works(anna) unmade, and each read "It turns on whether unknown 1: if so, no case
        # fits the rules". The loop's atom is read here under not, a classical negation, an anonymous variable, a count
        # with a variable of its own, a range and a conditional literal.
        made = "excused(P,1) :- works(P), sick(P)."
        for facts, rules in ((["person(anna).", "sick(bob)."], ["works(P) :- person(P), not excused(P).", "excused(P) :- works(P), sick(P)."]),
                             (["person(anna).", "sick(bob)."], ["works(P) :- person(P), not -works(P).", "-works(P) :- works(P), sick(P)."]),
                             (["person(anna).", "sick(bob)."], ["works(P) :- person(P), not excused(P,_).", made]),
                             (["person(anna).", "sick(bob)."], ["works(P) :- person(P), #count { Q : excused(P,Q) } = 0.", made]),
                             (["person(anna).", "sick(bob)."], ["works(P) :- person(P), not excused(P,1..2).", made,
                                                                "excused(P,2) :- works(P), sick(P)."]),
                             (["person(anna).", "sick(bob).", "reason(1)."], ["works(P) :- person(P), not excused(P,Q) : reason(Q).", made])):
            with self.subTest(rules=rules):
                details = run(binding(facts, rules, ["{ home(anna) } :- not works(anna)."])).details
                self.assertEqual(details["shows"]["combos"], [[0, 0, 0]])
                self.assertIn("The rules can all hold together. Whether unknown 1 does not change it.", details["says"])
        # So too where an unknown of the loop's own kind would let it go round, and a disjunction, which holds as written
        # where its loop cannot go round, so a and b are never both so.
        for facts, rules, unknowns in ((["person(anna).", "sick(bob)."], ["works(P) :- person(P), not excused(P,_).", made],
                                        ["{ excused(anna,2) }.", "{ home(anna) } :- not works(anna)."]),
                                       (["person(anna)."], ["a ; b :- person(anna), not c.", "c :- a, sick(anna)."],
                                        ["{ sick(anna) }.", "{ home(anna) } :- a, b."])):
            with self.subTest(rules=rules, unknowns=unknowns):
                details = run(binding(facts, rules, unknowns)).details
                self.assertNotIn([2, 3, -1], details["shows"]["combos"])
                self.assertIn("The rules can all hold together, however the 2 unknowns fall.", details["says"])
        # Where the loop can go round is read under not not, so nothing holds through what tells it: u needs h, and h's
        # loop needs u. Read plainly, u could be so only through itself, and "Whether unknown 1 does not change it".
        details = run(binding(["b."], ["h :- b, not a.", "a :- h, u, not c.", "c :- a."], ["{ u } :- h."])).details
        self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, -1]])
        self.assertIn("It turns on whether unknown 1: if so, no case fits the rules.", details["says"])

    def test_an_even_loop_always_leaves_a_case_and_holds_as_written(self):
        # Seventh review, O2. works(anna) :- not rests(anna) with rests(anna) :- not works(anna) leaves a case one way or
        # the other, so it can rule no combination out, and holds as written, as main read it. Taken as a loop through not,
        # each was a choice while what can arise was found, both could be left unmade, and home(anna), which needs that,
        # read as ruled out: "It turns most on whether unknown 2 … if so, no case fits the rules".
        details = run(binding(["person(anna)."], ["works(anna) :- not rests(anna).", "rests(anna) :- not works(anna)."],
                              ["{ sick(anna) }.", "{ home(anna) } :- not works(anna), not rests(anna)."])).details
        self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, 0]])
        self.assertIn("The rules can all hold together, however the 2 unknowns fall.", details["says"])

    def test_a_loop_between_kinds_of_atom_whose_ground_atoms_make_a_chain_holds_as_written(self):
        # Eighth review, Q1. in(X) :- arg(X), not out(X) with out(X) :- attacks(Y,X), in(Y) is a loop between kinds of
        # atom, but where a attacks b and b attacks c its ground atoms make a chain, with one case: a and c in, b out. So
        # appeal, which needs in(c) not to hold, cannot arise, as main read it. The loop was a choice wherever an atom it
        # reads under not could hold at all, so it left in(c) unmade, and each read "It turns most on whether unknown
        # 2, … if so, no case fits the rules". So too for a chain of four, an attack that a rule makes, a count of the
        # attackers, rivals who block a promotion, an excuse that needs another to work who is away, a count whose
        # condition holds nowhere, a classical negation, and a chain of 301.
        args = ["arg(a).", "arg(b).", "arg(c).", "attacks(a,b).", "attacks(b,c)."]
        argue, free = ["in(X) :- arg(X), not out(X).", "out(X) :- attacks(Y,X), in(Y)."], [[0, 1, 0], [1, 1, 0]]
        appeal = lambda condition: ["{ urgent }.", f"{{ appeal }} :- {condition}."]
        for facts, rules, unknowns, combos in (
                (args, argue, appeal("not in(c)"), free),
                ([*args, "arg(d).", "attacks(c,d)."], argue, appeal("not out(d)"), free),
                (["arg(a).", "arg(b).", "arg(c).", "attacks(b,c)."], [*argue, "attacks(a,b) :- strong(a)."],
                 ["{ strong(a) }.", "{ appeal } :- not in(c)."], [[0, 3, 0], [1, 1, 0], [2, 3, 0]]),
                (args, ["in(X) :- arg(X), #count { Y : in(Y), attacks(Y,X) } = 0."], appeal("not in(c)"), free),
                (["candidate(1).", "candidate(2).", "candidate(3).", "rival(1,2).", "rival(2,3)."],
                 ["promoted(P) :- candidate(P), not blocked(P).", "blocked(P) :- promoted(Q), rival(Q,P)."],
                 ["{ urgent }.", "{ appeal(3) } :- not promoted(3)."], free),
                (["person(anna).", "person(bob).", "cover(anna,bob).", "away(bob)."],
                 ["works(P) :- person(P), not excused(P).", "excused(P) :- works(Q), sick(P), cover(P,Q).", "excused(P) :- away(P)."],
                 ["{ sick(anna) }.", "{ home(anna) } :- not works(anna)."], free),
                (["d(1..3).", "e(1,2)."], ["p(X) :- d(X), not q(X).", "q(X) :- d(X), #count { Y : p(Y), e(Y,X) } = 0."],
                 appeal("not q(3)"), free),
                (args, ["-out(X) :- arg(X), not out(X).", "out(X) :- attacks(Y,X), -out(Y)."], appeal("not -out(c)"), free),
                (["arg(1..301)."], [*argue, "attacks(X,X+1) :- arg(X), X < 301."], appeal("not in(301)"), free)):
            with self.subTest(rules=rules, unknowns=unknowns):
                details = run(binding(facts, rules, unknowns)).details
                self.assertEqual(details["shows"]["combos"], combos)
                self.assertIn("The rules can all hold together, however the 2 unknowns fall.", details["says"])
        # A rule with a ; in its head is read one part at a time: works(bob) is on no loop, so it holds as written, and
        # home(bob), which needs it not to, cannot arise, where it read "if so, no case fits the rules" there too.
        details = run(binding(["person(anna).", "person(bob)."], ["works(anna;bob) :- not excused(anna).",
                                                                  "excused(P) :- works(P), sick(P)."],
                              ["{ sick(anna) }.", "{ home(bob) } :- not works(bob)."])).details
        self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, -1]])
        # So too where the loop has no shadow, since excused(P) builds a term in H + 2 > 8: only the part whose atom is
        # on the loop is a choice. With the ; read whole, home(bob) read as ruled out even where anna is not sick.
        details = run(binding(["person(anna).", "person(bob).", "hours(anna,7)."],
                              ["works(anna;bob) :- person(anna), not excused(anna).",
                               "excused(P) :- works(P), sick(P), hours(P,H), H + 2 > 8."],
                              ["{ sick(anna) }.", "{ home(bob) } :- not works(bob)."])).details
        self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, -1]])
        # Where the attacks close a loop of three, or a count's own condition does, the ground atoms make a loop through
        # not an odd number of times, so no case fits the rules. So too through a sum where a weight below 0 reads ok
        # the other way round, as not does: ok :- sick(anna), not ok.
        for facts, rules, unknowns, combos in (
                ([*args, "attacks(c,a)."], argue, ["{ urgent }.", "{ appeal } :- in(b)."], [[0, 1, -1], [1, 1, -1], [2, 3, -1], [3, 3, -1]]),
                ([*args, "attacks(c,a)."], ["in(X) :- arg(X), #count { Y : in(Y), attacks(Y,X) } = 0."],
                 ["{ urgent }.", "{ appeal } :- not in(c)."], [[0, 3, -1], [1, 3, -1], [2, 3, -1], [3, 3, -1]]),
                (["person(anna)."], ["ok :- sick(anna), #sum { -1 : ok } >= 0."], ["{ sick(anna) }.", "{ home(anna) } :- not ok."],
                 [[0, 3, 0], [1, 3, -1], [2, 3, 0], [3, 3, -1]])):
            with self.subTest(rules=rules, unknowns=unknowns):
                self.assertEqual(run(binding(facts, rules, unknowns)).details["shows"]["combos"], combos)

    def test_a_loop_through_what_a_choice_makes_always_leaves_a_case(self):
        # Eighth review, Q2. A choice never forces what it makes, so a loop through { excused(P) } :- works(P), sick(P)
        # can always be broken by leaving excused(anna) unmade. works(anna) holds in every case, and home(anna), which
        # needs it not to, cannot arise, as main read it. Taken as a loop through not, works(P) :- person(P), not
        # excused(P) was a choice while what can arise was found, and home(anna) with sick(anna) read as ruled out. With
        # bounds, 1 { excused(P) } 1 rules out every case where anna is sick, but home(anna) still cannot arise there, as
        # main reads it, for the bounds are left out while what can arise is found.
        unknowns, works = ["{ sick(anna) }.", "{ home(anna) } :- not works(anna)."], "works(P) :- person(P), not excused(P)."
        for rule, combos in (("{ excused(P) } :- works(P), sick(P).", [[0, 1, 0], [1, 1, 0]]),
                             ("1 { excused(P) } 1 :- works(P), sick(P).", [[0, 1, 0], [1, 1, -1]])):
            with self.subTest(rule=rule):
                self.assertEqual(run(binding(["person(anna)."], [works, rule], unknowns)).details["shows"]["combos"], combos)
        # Where a rule makes excused(anna) too, only that rule carries the loop round: where anna is sick but not tired,
        # works(anna) still holds in every case, so home(anna) cannot arise there (mask 5), where it read as ruled out.
        details = run(binding(["person(anna)."], [works, "{ excused(P) } :- works(P), sick(P).", "excused(P) :- works(P), tired(P)."],
                              ["{ sick(anna) }.", "{ tired(anna) }.", "{ home(anna) } :- not works(anna)."])).details
        self.assertEqual(details["shows"]["combos"], [[0, 3, 0], [1, 3, 0], [2, 7, -1], [3, 7, -1], [6, 7, -1], [7, 7, -1]])

    def test_the_rules_a_loop_is_read_from_are_counted_as_the_search_counts_them(self):
        # Ninth review, R1. Where a loop goes round is read from the rules beneath the conditions, grounded once more. As
        # written, a count or a conditional literal over every pair of values was built whole before anything counted it:
        # over n(1..5000) it took clingo past 1 GB, and the answer was an error, where the search counts each combination
        # of values and stops at once. Each rule there is counted as the search counts it, so the same limit stops it.
        grew = "grew past 200,000 ground statements before the search began"
        for rule in ("p(X) :- n(X), #count { Y : b(Y), m(Y), Y != X } >= 999.", "p(X) :- n(X), b(Y) : m(Y), Y != X."):
            with self.subTest(rule=rule):
                self.stopped(binding(["n(1..5000).", "m(1..1000)."], [rule, "b(Y) :- m(Y), not p(Y)."], ["{ u } :- not b(1)."],
                                     ask=["b/1"]), grew)

    def test_a_loop_only_an_unknown_without_its_condition_sets_off_rules_nothing_out(self):
        # Sixth review, N1. home(anna) can be so only where anna is sick, and there the loop never fires. The second look
        # took each unknown as so whatever its condition, set the loop off, and called home(anna) without sick(anna),
        # which cannot arise, ruled out: "in 3 of the 4 combinations", and with a third unknown, "in 3 of the 5".
        rule, three = "upset(anna) :- home(anna), not sick(anna), not upset(anna).", ["{ late(anna) } :- upset(anna)."]
        for unknowns, ask in ((["{ sick(anna) }.", "{ home(anna) } :- sick(anna), not upset(anna)."], []),
                              (["{ sick(anna) }.", "{ home(anna) } :- sick(anna).", *three], []),
                              (["{ sick(anna) }.", "{ home(anna) } :- sick(anna).", *three], ["out/1"])):
            with self.subTest(unknowns=unknowns, ask=ask):
                rules = [rule, *(["out(anna) :- home(anna)."] if ask else [])]
                details = run(binding(["person(anna)."], rules, unknowns, ask=ask)).details
                self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 3, 0], [3, 3, int(bool(ask))]])
                self.assertNotIn("no case fits", details["says"])
                self.assertNotIn("rule out", details["says"])

    def test_a_disjunction_whose_part_has_a_condition_its_rules_make_rules_out_what_it_leaves_no_case_for(self):
        # Sixth review, N2. A part of a disjunction drops out where its condition fails, so a ; g : a with g :- a leaves
        # no case where anna is sick, as a :- not g with g :- a does. Each read "Whether anna is sick does not change it",
        # the last though it has a condition on every part, for one of them always holds.
        for facts, rules in ((["person(anna)."], ["a ; g : a :- sick(anna).", "g :- a."]),
                             (["person(anna)."], ["e ; c : c :- sick(anna).", "c :- e."]),
                             (["person(anna).", "person(bob)."], ["stays(P) ; leaves(P) : stays(P) :- person(P), sick(P).",
                                                                  "leaves(P) :- stays(P)."]),
                             (["person(anna)."], ["a : person(anna) ; g : a :- sick(anna).", "g :- a."])):
            with self.subTest(rules=rules):
                details = run(binding(facts, rules, ["{ sick(anna) }."])).details
                self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, -1]])
                self.assertIn("It turns on whether unknown 1: if so, no case fits the rules.", details["says"])
        # Beneath a condition, it is a choice while what can arise is found. An even loop through a part's condition
        # keeps its cases.
        details = run(binding(["person(anna)."], ["a ; g : a :- sick(anna).", "g :- a."],
                              ["{ sick(anna) }.", "{ home(anna) } :- a."])).details
        self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, -1], [3, 3, -1]])
        details = run(binding(["person(anna)."], ["a ; b : c :- sick(anna).", "c :- not a."], ["{ sick(anna) }."],
                              ask=["a/0", "b/0"])).details
        self.assertEqual(details["shows"]["combos"], [[0, 1, 0], [1, 1, 1]])

    def test_an_unknown_the_search_finds_never_so_is_no_fact_nobody_stated(self):
        # home(anna) needs tired(anna), which home(anna) itself undoes, so no case has it so. Once the search showed that,
        # clingo left its atom out, and main read it as a fact nobody stated: "if it were so that home(anna), the answer
        # would change", of a declared unknown.
        details = run(binding(["person(anna)."], ["tired(anna) :- not rested(anna).", "rested(anna) :- home(anna)."],
                              ["{ sick(anna) }.", "{ home(anna) } :- tired(anna)."])).details
        self.assertEqual((details["shows"]["combos"], details["silent"]), ([[0, 3, 0], [1, 3, 0]], []))
        self.assertNotIn("nobody stated as not so. Rules read", details["says"])

    # A classical negation nothing states cannot be declared an unknown, since an unknown is an atom: the advice was to
    # declare it in unknowns, such as { late(...) }.., which names another atom, with a period too many.

    refused = GuardTests.refused

    def test_a_negation_nobody_stated_is_to_be_stated_or_made_by_a_rule(self):
        for parameters, kind in ((binding(["person(anna)."], ["works(P) :- person(P), not -late(P)."], ask=["works/1"]), "-late/1"),
                                 (binding(["person(anna)."], ["ok :- well."], ["{ well } :- -healthy(anna)."], ask=["ok/0"]),
                                  "-healthy/1")):
            with self.subTest(kind=kind):
                error = self.refused(parameters, f"reads {kind}, but no fact states it").details["error"]
                self.assertIn(f"If it is so, state it as a fact, such as {kind.split('/')[0]}(...), or write a rule that makes it so",
                              error)
                self.assertNotIn("declare it in unknowns", error)
        error = self.refused(binding(["a."], ["b :- a, not c(a)."], ask=["b/0"]), "reads c/1").details["error"]
        self.assertIn("declare it in unknowns, such as { c(...) }. If it is so, state it as a fact", error)
        self.assertNotIn("}..", error)


    # J2. A chain of 48 rules nests a term 9,120 deep without a cycle, and ordering ten such terms took 23.6 CPU-s on
    # main, and 25 the 120-s backstop. The work is counted from the terms as clingo built them, so no cycle is needed.

    def test_depth_a_chain_of_rules_builds_without_a_cycle_is_counted_as_built(self):
        def chain(values):
            wrapped = "f(" * 190 + "X" + ")" * 190
            return binding([f"b(1..{values})."], [f"d1({wrapped}) :- b(X).", *[f"d{k + 1}({wrapped}) :- d{k}(X)." for k in range(1, 48)],
                                                  "q :- d48(X), d48(Y), Y < X."], ask=["q/0"])

        self.assertEqual(run(chain(2)).status, "supported")
        self.stopped(chain(10), "Rule 49 orders with < terms nested 9,120 deep, as the rules built them")

    # #222 (2). A comparison in the condition of a set in a body is counted as one in the body itself is.

    def test_an_ordering_in_the_condition_of_a_set_is_counted_too(self):
        rules = ["t(f(X),N+1) :- t(X,N), N < 40000.", "d(X) :- t(X,40000).", "ok :- t(a,0).", ":- 1 { d(X) : d(X), d(Y), Y < X }."]
        self.stopped(binding(["t(a,0).", "t(b,0)."], rules, ask=["ok/0"]), "Rule 4 orders with < terms nested 40,000 deep")

    # The #max of terms nested deep costs clingo the square of their depth for each pair of elements that can go either
    # way: ten 3,001 levels deep took it 23.9 s to ground, and ten 1,001 deep 2.3 s.

    def test_the_largest_of_terms_nested_deep_is_counted_as_clingo_takes_it(self):
        def chosen(depth):
            return binding(["r(1..10)."], ["t(r(K),0) :- r(K).", f"t(f(X),N+1) :- t(X,N), N < {depth}.", f"d(X) :- t(X,{depth}).",
                                           "{ e(X) } :- d(X).", "m(M) :- M = #max { X : e(X) }."], ask=["m/1"])

        self.assertEqual(run(chosen(20)).status, "supported")
        self.stopped(chosen(3000), "Rule 5 takes the largest of terms nested 3,001 deep, as the rules built them")

    # #224. Terms grown in many places at once are read in time with the places: 80 of them took main's check of how
    # deep they grow past the backstop, and 0.1 s here.

    def test_terms_grown_in_many_places_at_once_are_read_in_time_with_the_places(self):
        grown = lambda term: ",".join([term] * 80)
        for asked in (f"q(N) :- p({grown('_')},N), N > 1.", f"q(N) :- p(X,{grown('_')[2:]},N), p(Y,{grown('_')[2:]},M), X < Y."):
            with self.subTest(rule=asked), patch.object(engine, "SECONDS", 10):
                evidence = run(binding([f"p({grown('a')},0)."], [f"p({grown('f(X)')},N+1) :- p({grown('X')},N), N < 3.", asked],
                                       ask=["q/1"]))
                self.assertEqual(evidence.status, "supported", evidence.details)

    # = with _ on one side, as X = f(f(f(_))), only tests an X given elsewhere. Milfoil's own check of what a rule reads
    # took it to give X a value, and clingo could not ground the check.

    def test_an_assignment_with_an_anonymous_variable_only_tests(self):
        evidence = run(binding(["p(a).", "p(f(f(f(a))))."], ["stop(X) :- p(X), X = f(f(f(_)))."], ask=["stop/1"]))
        self.assertEqual(evidence.status, "supported", evidence.details)
        self.assertIn("leave open, stop(f(f(f(a)))).", evidence.details["says"])

    # A rule that builds a new value at each step of its own recursion and reads, under not, what depends on what it
    # makes never finishes grounding in clingo, however soon the not would stop it. The count stops it, and says so.

    def test_a_recursion_that_a_not_would_stop_is_said_to_go_on_without_end(self):
        for facts, rules, ask, read in ((["n(0)."], ["n(X+1) :- n(X), not done(X).", "done(X) :- n(X), X >= 3."], "n/1", "not done(X)"),
                                        (["p(a)."], ["p(Y) :- p(X), Y = f(X), not stop(X).", "stop(X) :- p(X), X = f(f(f(_))).",
                                                     "q(X,Y) :- p(X), p(Y), X < Y."], "q/2", "not stop(X)")):
            with self.subTest(read=read):
                stopped = self.stopped(binding(facts, rules, ask=[ask]), "grew past 200,000 ground statements").details["stopped"]
                self.assertIn(f"Rule 1 builds a new value at each step of its own recursion and reads {read}, which depends on what "
                              "the rule makes", stopped)
                self.assertIn("Bound the steps in the rule itself, such as with X < 100, or split the question", stopped)

    # Pools. clingo writes out each ; before it grounds anything, so what it writes is counted before it starts: 16
    # literals of two values each in one body made 65,536 rules and 1.2 GB on main, and a condition of 10 made 1,024
    # conditional literals, which took 11.5 s. 12 and 9 answer, as on main.

    def test_what_clingo_writes_out_of_each_choice_of_values_is_counted_before_it_starts(self):
        def pooled(count, condition=False):
            values = ", ".join(f"p{k}(0;1)" for k in range(count))
            return binding(["go.", "q(1).", "r(1).", *(f"p{k}(0;1)." for k in range(count))],
                           [f"c :- go, q(X) : r(X), {values}." if condition else f"c :- {values}."], ask=["c/0"])

        for question in (pooled(12), pooled(9, condition=True)):
            self.assertEqual(run(question).status, "supported", question["rules"])
        self.stopped(pooled(16), "rules before anything is grounded, with")
        self.stopped(pooled(10, condition=True), "The rules hold 2,048 conditional literals once clingo writes out the ; in them")

    # A conditional literal costs clingo far more than it looks: its work to ground them grows with the square of how
    # many the rules hold, and Milfoil's check of what a rule reads repeats the rest of the rule for each of them. One rule
    # of 55 took 4.1 s on main, ten of 70 ran past 150 s, and twenty of 70 past 1 GB.

    def test_conditional_literals_are_counted_with_the_checks_that_repeat_them(self):
        def written(count, rules=1):
            return binding(["c.", f"b(0..{count - 1})."], [f"a{n} :- " + ";".join(f"b({i}):c" for i in range(count)) + "."
                                                          for n in range(rules)], ask=["a0/0"])

        self.assertEqual(run(written(20)).status, "supported")
        for question in (written(55), written(70, rules=10)):
            self.stopped(question, "conditional literals once clingo writes out the ; in them, with Milfoil's own checks of them")

    # clasp writes a disjunction out as a rule for each of its atoms, which reads every other one: 5,000 atoms in one
    # took 1.05 GB on main, and each model reads them all again, so one of 3,000 took 21 s. A choice of one holds the
    # same at the cost of its atoms alone.

    def test_a_disjunction_is_counted_as_clasp_writes_it_out(self):
        self.stopped(binding(["go."], ["p(X) : X = 1..50000 :- go."], ask=["p/1"]),
                     "A disjunction in the rules holds 50,000 atoms once clingo grounds it")
        with patch.object(engine, "MODELS", 1_000_000):
            self.stopped(binding(["go."], ["p(X) : X = 1..300 :- go."], ask=["p/1"]), "write a choice in place of a long disjunction")
            self.assertEqual(run(binding(["go."], ["1 { p(X) : X = 1..300 } 1 :- go."], ask=["p/1"])).status, "supported")


@unittest.skipUnless(HAVE, "clingo is not installed")
class SixthReviewTests(unittest.TestCase):
    """What a sixth review found, fixed, and kept fixed here."""

    stopped = GuardReviewTests.stopped
    ran_out = "The search ran out before it found the fewest rules or facts to give up."

    # S1. Where the rules rule out a combination, or leave no case, the search for what to give up grounds them once more,
    # against the same count of ordering work as the search. Where the count ran out there, the answer the search had
    # found was lost, and the stop said the search had not begun. Each of these answered on main in 4.0 to 5.9 s.

    def test_a_stop_while_it_looks_for_what_to_give_up_keeps_the_answer(self):
        wrapped = "f(" * 190 + "X" + ")" * 190

        def chain(values, rule, unknowns):
            return binding([f"b(1..{values})."], [f"d1({wrapped}) :- b(X).", *[f"d{k + 1}({wrapped}) :- d{k}(X)." for k in range(1, 48)],
                                                  "q :- d48(X), d48(Y), Y < X.", rule], unknowns, ask=["q/0"])

        for question in (chain(4, ":- late.", ["{ late }."]),
                         chain(3, "ok :- not ok, sick(anna), q.", ["{ sick(anna) }.", "{ home(anna) } :- ok."])):
            with self.subTest(rule=question["rules"][-1]["text"]):
                evidence = run(question)
                self.assertEqual(evidence.status, "supported", evidence.details)
                self.assertIn("In the one case the rules leave open, q.", evidence.details["says"])
                self.assertEqual(evidence.details["give_up_left"], "stopped")
        rules = ["t(f(X),N+1) :- t(X,N), N < 20000.", "d(X) :- t(X,20000).", "ok :- t(a,0).", ":- 1 { d(X) : d(X), d(Y), Y < X }."]
        evidence = run(binding(["t(a,0).", "t(b,0)."], rules, ask=["ok/0"]))
        self.assertEqual(evidence.status, "counterexample", evidence.details)
        self.assertTrue(evidence.details["says"].startswith(f"These rules cannot all hold at once. {self.ran_out}"), evidence.details["says"])

    # S2. clasp's readings of a disjunction cost memory, about 38 MB a million on main, so they count up to 16,500,000: one
    # over 4,000 values, which Milfoil's own check of its conditions makes 4,001 atoms and 16,004,000 readings, answers,
    # as main answered it in 1.4 s at 777 MB. One of 50,000 still stops before the search
    # (test_a_disjunction_is_counted_as_clasp_writes_it_out).

    def test_a_disjunction_main_answers_in_a_second_answers(self):
        evidence = run(binding(["r(1..4000)."], ["p(X) : r(X) :- go.", "go :- start."], ["{ start }."], ask=["go/0"]))
        self.assertEqual(evidence.status, "supported", evidence.details)

    # S3. A recursion that builds a new value at each step is bounded where each variable of what it builds stands in an
    # atom no rule makes, as X does in m(X) over the facts m(0..5). There the 250,000 statements are another rule's, and
    # the reason names the ranges, as on main.

    def test_a_recursion_bounded_by_what_no_rule_makes_is_not_said_to_go_on_without_end(self):
        big = "big(X,Y) :- r(X), r(Y)."
        for stated, step in ((["m(0..5)."], "n(X+1) :- n(X), m(X), not done(X)."),
                             (["m(f(0..5))."], "n(X+1) :- n(X), m(f(X)), not done(X).")):
            with self.subTest(step=step):
                stopped = self.stopped(binding(["n(0).", *stated, "r(1..500)."], [step, "done(X) :- n(X), X >= 3.", big], ask=["n/1"]),
                                       "grew past 200,000 ground statements").details["stopped"]
                self.assertIn("Narrow the ranges, such as 1..1000, or split the question", stopped)
                self.assertNotIn("builds a new value", stopped)
        # A variable that does not stand in what the rule builds bounds nothing: Y here, so the steps still go on.
        stopped = self.stopped(binding(["n(0).", "m(0..5)."], ["n(X+1) :- n(X), m(Y), not done(X).", "done(X) :- n(X), X >= 3."],
                                       ask=["n/1"]), "grew past 200,000 ground statements").details["stopped"]
        self.assertIn("Rule 1 builds a new value at each step of its own recursion and reads not done(X)", stopped)

    # S4. A statement clingo writes out costs it more than as many parts spread over many statements cost. 80 rules of
    # ten p(0;1) each, 3.6M parts, and 20 of twelve, 4.3M, took main 661 and 763 MB in 2 s, where one rule of nine
    # three-way choices and a four-way one, 3.5M parts, took it 950 MB, and about 1 GB with Milfoil's own checks. So the
    # statement with the most counts twice.

    def test_choices_of_values_count_twice_in_the_statement_that_holds_the_most(self):
        def pooled(rules, ways):
            values = [";".join(str(value) for value in range(count)) for count in ways]
            body = ", ".join(f"p{i}({value})" for i, value in enumerate(values))
            return binding([f"p{i}({value})." for i, value in enumerate(values)], [f"c{k} :- {body}." for k in range(rules)],
                           ask=["c0/0"])

        for rules, ways in ((80, [2] * 10), (20, [2] * 12)):
            with self.subTest(rules=rules, ways=len(ways)):
                self.assertEqual(run(pooled(rules, ways)).status, "supported")
        self.stopped(pooled(1, [3] * 9 + [4]), "rules before anything is grounded, with")

    # S7. (a) The count of conditional literals stops at the first rule past the line. Of ten rules of 20 it stopped at
    # the sixth and said the rules hold 2,400, so where rules after it hold more, it says more than that.

    def test_a_count_of_conditional_literals_cut_short_says_there_are_more(self):
        rules = [f"a{n} :- " + ";".join(f"b({i}):c" for i in range(20)) + "." for n in range(10)]
        stopped = self.stopped(binding(["c.", "b(0..19)."], rules, ask=["a0/0"]),
                               "conditional literals once clingo writes out the ; in them").details["stopped"]
        self.assertIn("The rules hold more than 2,400 conditional literals", stopped)

    # (b) The models message speaks of disjunctions only where one adds to what each model counts.

    def test_the_models_message_speaks_of_disjunctions_only_where_one_counts(self):
        with patch.object(engine, "MODELS", 1_000_000):
            question = binding(["go."], ["1 { p(X) : X = 1..300 } 1 :- go."], [f"{{ u{k} }}." for k in range(6)], ask=["p/1"])
            stopped = self.stopped(question, "Each model counts as many as there are atoms that could go either way, so ask about "
                                             "fewer atoms, or narrow the ranges").details["stopped"]
            self.assertNotIn("disjunction", stopped)


@unittest.skipUnless(HAVE, "clingo is not installed")
class CostOfWhatALoopReadsTests(unittest.TestCase):
    """Work that clingo does for a rule that reads what it makes, which no count saw, and an even loop read as odd."""

    stopped = GuardReviewTests.stopped

    # A rule that reads its own head under not is copied for each choice of values written with ; in it, and clingo
    # grounds each copy again with every other one: about the square of the copies. ok :- not ok, sick(anna), p0(0;1),
    # ..., p10(0;1) took main to 1 GB in 17 s, where without the loop the same pools answer in a second.

    def test_the_copies_of_a_rule_that_reads_what_it_makes_are_counted_against_each_other(self):
        def pooled(count, condition=" :- ok"):
            body = ", ".join(f"p{i}(0;1)" for i in range(count))
            return binding(["person(anna).", *[f"p{i}(0;1)." for i in range(count)]], [f"ok :- not ok, sick(anna), {body}."],
                           ["{ sick(anna) }.", "{ home(anna) }" + condition + "."], ask=["ok/0"])

        self.assertEqual(run(pooled(10)).status, "supported")
        for count, condition in ((11, " :- ok"), (12, ""), (14, " :- ok")):
            with self.subTest(count=count, condition=condition):
                self.stopped(pooled(count, condition), "more for the copies of a rule that reads what it makes, which clingo grounds "
                                                       "again with each other copy")

    # clasp checks each answer of a disjunction that makes what it reads for a smaller one, which grows far faster than
    # writing it out: p(X) : r(X) :- go. with go :- p(X). over 2,000 values took main 24 s, over 4,000 past the backstop.

    def test_a_disjunction_that_makes_what_it_reads_counts_the_check_of_each_answer(self):
        def cycled(values, back=True):
            return binding([f"r(1..{values})."], ["p(X) : r(X) :- go.", "go :- start.", *(["go :- p(X)."] if back else [])],
                           ["{ start }."], ask=["go/0"])

        self.assertEqual(run(cycled(1000)).status, "supported")
        self.assertEqual(run(cycled(4000, back=False)).status, "supported")
        for values in (2000, 4000):
            with self.subTest(values=values):
                self.stopped(cycled(values), "A disjunction in the rules makes what it reads, through plain atoms, and holds")

    # An odd loop that only an unknown lets go round makes its part odd only where that unknown is so. Elsewhere an even
    # loop in the same part holds as written, and a condition that reads it can fail, which leaves the combination out.

    def test_an_even_loop_beside_an_odd_one_holds_as_written_where_the_odd_one_cannot_go_round(self):
        rules = ["works(anna) :- not rests(anna).", "rests(anna) :- not works(anna).", "rests(anna) :- sick(anna), not rests(anna)."]
        evidence = run(binding(["person(anna)."], rules, ["{ sick(anna) }.", "{ home(anna) } :- not works(anna), not rests(anna)."]))
        self.assertEqual(evidence.status, "supported", evidence.details)
        self.assertIn("The rules can all hold together, however the 2 unknowns fall.", evidence.details["says"])
        # Without sick(anna), works(anna) always holds, so home(anna)'s condition cannot: left out, not ruled out.
        rules = ["works(anna;bob) :- person(anna), not excused(anna).", "excused(P) :- works(P), sick(P), hours(P,H), H + 2 > 8."]
        evidence = run(binding(["person(anna).", "person(bob).", "hours(anna,7)."], rules,
                               ["{ sick(anna) }.", "{ home(anna) } :- not works(anna)."]))
        self.assertIn("in 1 of the 3 combinations of the unknowns", evidence.details["says"])

    # Where a #max reads only what no unknown, choice or loop can change, clingo works it out as it grounds, each term
    # once: over 1,000 terms 30 deep it grounds in 0.02 s, which main stopped as past the ordering count.

    def test_the_largest_of_terms_that_nothing_can_change_is_counted_once_each(self):
        def settled(values, depth):
            return binding([f"r(1..{values})."], ["t(r(K),0) :- r(K).", f"t(f(X),N+1) :- t(X,N), N < {depth}.",
                                                  f"d(X) :- t(X,{depth}).", "m(M) :- M = #max { X : d(X) }."], ask=["m/1"])

        for values, depth in ((1000, 30), (30, 600)):
            with self.subTest(values=values, depth=depth):
                self.assertEqual(run(settled(values, depth)).status, "supported")


@unittest.skipUnless(HAVE, "clingo is not installed")
class PlatformTests(unittest.TestCase):
    """clingo's counts of a job, pinned. ground and named come from grounding, the same code on every platform, so they
    are pinned everywhere. conflicts and models follow clasp's search, and so does the digest of the whole evidence: each
    platform's wheel is built apart, with another compiler and library, and may search another way. They are pinned as
    each platform gives them, and a platform not yet pinned is held to macOS on arm64, so the first run there says
    whether it searches alike, and by how much if not."""

    def jobs(self):
        return dict(pigeons=run(PIGEONS), inheritance=run(QUESTIONS["inheritance"]["binding"]))

    def test_grounding_counts_alike_wherever_it_runs(self):
        for name, evidence in self.jobs().items():
            search = evidence.details["search"]
            self.assertEqual(dict(ground=search["ground"], named=search["named"]), GROUNDED[name], name)

    def test_the_search_counts_alike_wherever_it_runs(self):
        jobs = self.jobs()
        here = (platform.system(), platform.machine())
        got = {name: dict(conflicts=evidence.details["search"]["conflicts"], models=evidence.details["search"]["models"])
               for name, evidence in jobs.items()}
        got["digest"] = hashlib.sha256(plain(jobs["pigeons"]).encode()).hexdigest()[:16]
        pinned = SEARCHED.get(here, SEARCHED[("Darwin", "arm64")])
        self.assertEqual(got, pinned, f"clasp searched another way on {here[0]} {here[1]}: {got}. Pin these for it in SEARCHED"
                                      if here not in SEARCHED else None)


PIGEONS = binding(["pigeon(1..9).", "hole(1..8)."], ["1 { in(P,H) : hole(H) } 1 :- pigeon(P).", ":- in(P,H), in(Q,H), P < Q."])
# The pigeons' bounds, 1 { ... } 1, hold only where Milfoil's __strict does, beside a copy of the choice without them
# (#188 c): 72 more ground statements, and clasp searches another way through them.
GROUNDED = dict(pigeons=dict(ground=[1153, 499], named=931), inheritance=dict(ground=[164, 225], named=1222))
SEARCHED = {("Darwin", "arm64"): dict(pigeons=dict(conflicts=43380, models=3116), inheritance=dict(conflicts=384, models=52160),
                                      digest="a9a9b4c112ebbb82")}


@unittest.skipUnless(HAVE, "clingo is not installed")
class SameAnswerTests(unittest.TestCase):
    def test_the_same_binding_gives_the_same_evidence_byte_for_byte(self):
        parameters = QUESTIONS["inheritance"]["binding"]
        first = plain(run(parameters))
        self.assertEqual(first, plain(run(parameters)))
        code = ("import json, sys\nfrom dataclasses import asdict\nfrom formalgen.solver_evidence import Claim\n"
                "from formalgen.solvers import clingo\n"
                "evidence = clingo.run(Claim('c1', 'a test', parameters=json.load(sys.stdin)))\n"
                "print(json.dumps(asdict(evidence), sort_keys=True, ensure_ascii=False))")
        fresh = subprocess.run([sys.executable, "-c", code], input=json.dumps(parameters), capture_output=True, text=True,
                               cwd=ROOT, check=True).stdout.strip()
        self.assertEqual(first, fresh)
        together = []
        workers = [threading.Thread(target=lambda: together.append(plain(run(parameters)))) for _ in range(3)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertEqual(together, [first] * 3)


@unittest.skipUnless(HAVE, "clingo is not installed")
class WorkedQuestionTests(unittest.TestCase):
    """Each worked question, case by case, beside a second method written without the rule engine."""

    def every_case(self, key, second, allowed=lambda so: True):
        """clingo's answer in every combination of the unknowns, against the second method's."""
        parameters = QUESTIONS[key]["binding"]
        names = [row["text"].split("}")[0].strip(" {") for row in parameters["unknowns"]]
        found = engine.answers_by_case(parameters)
        expected = {}
        for values in itertools.product((False, True), repeat=len(names)):
            so = frozenset(name for name, value in zip(names, values) if value)
            if allowed(so):
                answer = second(so)
                expected[so] = answer if answer is None or isinstance(answer, tuple) else (answer, answer)
        self.assertEqual(set(found), set(expected))
        for so, answer in expected.items():
            with self.subTest(so=sorted(so)):
                self.assertEqual(found[so], None if answer is None else tuple(map(frozenset, answer)))
        return found

    def says(self, key, *parts):
        evidence = run(QUESTIONS[key]["binding"])
        for part in parts:
            self.assertIn(part, evidence.details["says"])
        for word in ("chance", "probab", "likely", "%"):
            self.assertNotIn(word, evidence.details["says"])
        self.assertLessEqual(len(json.dumps(evidence.details["shows"]).encode()), 256 << 10)
        return evidence

    def test_inheritance_from_an_aunt_without_a_will(self):
        found = self.every_case("inheritance", inheritance, allowed=lambda so: "adopted(aunt,son)" not in so or "step(aunt,son)" in so)
        self.assertEqual(len(found), 24)
        usual = found[frozenset()][0]
        self.assertEqual(usual, {"gets(husband,366000)", "gets(son,22000)", "gets(granddaughter,11000)", "gets(grandson,11000)"})
        self.assertEqual(found[frozenset({"court_separation"})][0],
                         {"gets(son,205000)", "gets(granddaughter,102500)", "gets(grandson,102500)"})
        evidence = self.says("inheritance", "husband gets £366,000 and son gets £22,000, as in 4 of the 24 cases",
                             "It turns most on whether the son is her husband's son from before the marriage")
        self.assertEqual(evidence.status, "supported")
        self.assertEqual(evidence.details["turns"]["she lived with someone new when she died"], [0, 12])
        self.assertIn("the daughter is her husband's child, not hers", [row["says"] for row in evidence.details["silent"] if row["changes"]])

    def test_the_quarrel_over_mum_s_house(self):
        found = self.every_case("house", house)
        self.assertEqual(sum("ends_in(court)" in answer[0] for answer in found.values()), 2)
        self.says("house", "If none of the 4 unknowns is so, it ends in nothing changing", "as in 6 of the 16 cases",
                  "It turns most on whether my brother would rather go to court")

    def test_the_cafe_rota_that_never_works_out(self):
        parameters = QUESTIONS["cafe"]["binding"]
        self.assertEqual(engine.answers_by_case(parameters), {frozenset(): None})
        self.assertFalse(rota_exists(CAFE))
        evidence = self.says("cafe", "These rules cannot all hold at once. Giving up any one of these would let the rest hold")
        self.assertEqual(evidence.status, "counterexample")
        rule = {row["means"]: f"r{n}" for n, row in enumerate(parameters["rules"], 1)}
        give_up = {rule[means] for (means,) in evidence.counterexample["give_up"]}
        self.assertEqual(give_up, {"r3", "r7", "r8"})
        self.assertEqual(give_up, {name for name in CAFE if rota_exists(CAFE - {name})})
        clash = {rule[means] for means in evidence.counterexample["clash"]}
        self.assertFalse(rota_exists(clash))
        for name in clash:
            self.assertTrue(rota_exists(clash - {name}), name)

    def test_taking_a_jacket_back(self):
        found = self.every_case("returns", returns)
        self.assertEqual(sum(answer[0] == {"gets(nothing_by_right)"} for answer in found.values()), 6)
        self.says("returns", "If none of the 5 unknowns is so, you can get nothing by right, as in 6 of the 32 cases")

    def test_whether_headaches_meet_the_criteria_for_migraine(self):
        found = self.every_case("migraine", migraine)
        self.assertEqual(sum("migraine" in answer[0] for answer in found.values()), 3)
        evidence = self.says("migraine", "are met in 3 of the 8 cases", "It turns most on whether another headache disorder accounts for it better")
        self.assertEqual(evidence.status, "counterexample")
        self.assertEqual(evidence.counterexample["claim"], "no")

    def test_which_blood_groups_a_child_could_have(self):
        found = self.every_case("blood", blood)
        self.assertEqual(found[frozenset({"carries(mother,o)", "carries(father,o)"})][1],
                         {'child_group("AB")', 'child_group("A")', 'child_group("B")', 'child_group("O")'})
        self.says("blood", "If none of the 2 unknowns is so, the child is group AB")

    def test_wearing_cream_to_a_wedding(self):
        found = self.every_case("wedding", wedding)
        self.assertEqual(sum(answer is None for answer in found.values()), 4)
        evidence = self.says("wedding", "It turns most on whether the couple asked guests to wear white",
                             "The rules rule out 4 of the 16 combinations")
        self.assertEqual(evidence.details["ruled"][0]["give_up"], [["a wedding is not both a Hindu and a traditional Chinese one"]])

    def test_whether_a_king_can_castle(self):
        found = self.every_case("castle", castle)
        self.assertEqual(sum("can_castle(queenside)" in answer[0] for answer in found.values()), 2)
        evidence = self.says("castle", "If none of the 3 unknowns is so, you can castle queenside, as in 2 of the 8 cases",
                             "if it were so that a piece stands on b1, the answer would change")
        self.assertEqual(evidence.details["turns"]["the rook on h1 has moved earlier"], [0, 4])


@unittest.skipUnless(HAVE, "clingo is not installed")
class LivingFormTests(unittest.TestCase):
    """The living form only looks up what the run returned, so in every combination it shows what the engine read."""

    def test_the_living_form_shows_each_case_as_the_engine_read_it(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        # Besides the worked questions, an unknown that never arises, beside facts nobody stated that would change it.
        never = dict(facts=[dict(text="child(aunt,(son;daughter)).", source="the question"),
                            dict(text="step(uncle,niece).", source="the question")],
                     unknowns=[dict(text="{ will }.", means="she left a will"),
                               dict(text="{ adopted(aunt,son) } :- step(aunt,son).", means="she adopted the son")],
                     rules=[dict(text="heir(C) :- child(aunt,C), not step(aunt,C), not will.", means="her children inherit",
                                 source="the act"),
                            dict(text="heir(C) :- adopted(aunt,C), not will.", means="so does a child she adopted", source="the act"),
                            dict(text="heir(charity) :- will.", means="the will leaves it all to charity", source="the will")],
                     ask=["heir/1"], words={"heir/1": "{0} inherits"})
        # And a search for what to give up that ran out before it reached the combination the rules rule out, as one that
        # grounds terms nested deep can (SixthReviewTests), where the answer says so.
        ran_out = binding(["go."], ["q :- go.", ":- late."], ["{ late }."], ask=["q/0"])
        results = {}
        for key, parameters in [*((key, QUESTIONS[key]["binding"]) for key in ("inheritance", "cafe", "migraine", "wedding", "castle")),
                                ("never", never), ("ran_out", ran_out)]:
            job = engine.binding(parameters)
            got = engine._isolated(job)
            if key == "ran_out":
                got = {**got, "ruled": [], "give_up_left": "stopped"}
            details = engine.read(job, got)[1]
            reading = engine._Reading(job, got)
            expected = {}
            for mask in reading.combos:
                answer = reading.answer(mask)
                if answer is None:
                    expected[mask] = dict(headline=None, detail=engine._RAN_OUT if got.get("give_up_left") else None)
                    continue
                words = reading.claimed(answer) if reading.claim else reading.told(answer)
                besides = reading.besides(answer) if reading.claim else ""
                expected[mask] = dict(headline=engine._upper(words) + ".", open=len(reading.cases),
                                      alike=sum(reading.outcome(other) == reading.outcome(mask) for other in reading.cases),
                                      besides=engine._upper(besides) + "." if besides else "")
            results[key] = dict(check=dict(solver="clingo", details=details), expected=expected)
        with tempfile.TemporaryDirectory() as box:
            path = Path(box, "results.json")
            path.write_text(json.dumps(results, ensure_ascii=False))
            done = subprocess.run([node, str(ROOT / "tests" / "solver_clingo_form.mjs"), str(path)], capture_output=True,
                                  text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "0 problems"), done.stdout + done.stderr)


    def test_what_the_form_needs_is_measured_as_milfoil_measures_it(self):
        from formalgen import milfoil
        job = engine.binding(QUESTIONS["inheritance"]["binding"])
        got = engine._isolated(job)
        full = engine.read(job, got)[1]["shows"]
        size = len(json.dumps(full, allow_nan=False))
        self.assertGreater(size, len(json.dumps(full, separators=(",", ":"), ensure_ascii=False).encode()),
                           "Milfoil counts escapes and spaces that a compact count leaves out")
        lean = {**full, "answers": [{key: value for key, value in row.items() if key not in ("holds", "may")} for row in full["answers"]]}
        for limit, want in ((size, full), (size - 1, lean), (len(json.dumps(lean, allow_nan=False)) - 1, None)):
            with self.subTest(limit=limit), patch.object(engine, "SHOWS", limit), patch.object(milfoil, "SHOWS", limit):
                details = engine.read(job, got)[1]
                self.assertEqual(details["shows"], want)
                milfoil._shows(Evidence("clingo", "c1", "consequence", "supported", details))  # Milfoil lets it through.


@unittest.skipUnless(HAVE, "clingo is not installed")
class PushTests(unittest.TestCase):
    """A doubt worked in from what a run returned: the program reruns with it and says whether the answer held."""

    def test_a_silent_fact_from_the_result_can_be_worked_in(self):
        parameters = QUESTIONS["castle"]["binding"]
        silent = run(parameters).details["silent"]
        doubt = next(row for row in silent if row["atom"] == "occupied(b1)")
        pushed = engine.push(parameters, dict(fact=doubt["fact"], source="the stranger"))
        self.assertTrue(pushed["held"])
        self.assertEqual((pushed["width"], pushed["earned"]), (75, 25))
        self.assertIn("none of what was asked holds", pushed["after"])

    def test_a_declared_unknown_can_be_taken_as_usual(self):
        parameters = QUESTIONS["migraine"]["binding"]
        pushed = engine.push(parameters, dict(usual=["symptom(noise_hurts)"]))
        self.assertTrue(pushed["held"])
        self.assertEqual((pushed["width"], pushed["earned"]), (38, 62))
        self.assertIn("as it is if noise bothers her during an attack", pushed["after"])
        with self.assertRaisesRegex(ValueError, "not a declared unknown"):
            engine.pushed(parameters, dict(usual=["symptom(fever)"]))

    def test_what_the_closed_world_took_already_changes_nothing(self):
        parameters = QUESTIONS["inheritance"]["binding"]
        pushed = engine.push(parameters, dict(unchanged="the daughter is her own child"))
        self.assertEqual((pushed["held"], pushed["earned"], pushed["before"]), (True, 17, pushed["after"]))

    def test_an_answer_outside_the_room_earns_nothing(self):
        parameters = QUESTIONS["cafe"]["binding"]
        pushed = engine.push(parameters, dict(fact="trained(dina).", source="the stranger"))
        self.assertFalse(pushed["held"])
        self.assertEqual((pushed["earned"], pushed["label"]), (0, "leans on trained(dina)."))
        self.assertIn("The rules can all hold together", pushed["after"])

    # Without a claim, each outcome is a number, and the push sets the two runs' numbers beside each other. They are
    # one outcome only where they come from one table: numbered by each run apart, the first answer of the second run
    # took the number of the first answer of the first, whatever it said (#221's review).

    SICK = binding(["person(anna)."], ["home(anna) :- sick(anna).", "works(anna) :- person(anna), not sick(anna)."],
                   ["{ sick(anna) }."], ask=["home/1", "works/1"])

    def test_an_answer_unlike_every_one_before_lands_outside_the_room(self):
        parameters = binding(["bird(tweety).", "penguin(pingu)."], ["flies(X) :- bird(X), not penguin(X)."], ask=["flies/1"])
        pushed = engine.push(parameters, dict(fact="penguin(tweety).", source="the stranger"))
        self.assertEqual((pushed["held"], pushed["outside"], pushed["earned"]), (False, 1, 0))

    def test_a_new_answer_beside_an_old_one_is_counted_outside(self):
        pushed = engine.push(self.SICK, dict(rule="works(anna) :- sick(anna).", means="anna works even when sick"))
        self.assertIn("home(anna) and works(anna)", pushed["after"])
        self.assertEqual((pushed["held"], pushed["outside"]), (True, 1))

    def test_the_same_answers_met_in_another_order_stay_inside(self):
        # Taken as usually so, sick(anna) is where the second run reads its answer first, so it meets them the other way
        # round. Each run numbering them apart got this one right only by chance.
        pushed = engine.push(self.SICK, dict(usual=["sick(anna)"]))
        self.assertEqual((pushed["held"], pushed["outside"]), (True, 0))


if __name__ == "__main__":
    unittest.main()
