"""AEON as a solver: arrows in, loops and lasting changes out, each count checked by hand a second way."""

import contextlib
import copy
import itertools
import json
import os
from pathlib import Path
import random
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import tracemalloc
import types
import unittest
from unittest.mock import patch

from formalgen import milfoil
from formalgen.solver_evidence import Claim
from formalgen.solvers import _aeon_run, aeon, cards

import aeon_by_hand

HERE = Path(__file__).parent
WORKED = json.loads((HERE / "fixtures" / "aeon_worked.json").read_text())
DENSE = json.loads((HERE / "fixtures" / "aeon_dense.json").read_text())["dense"]
COUNTS = ("ways", "keeps", "lasts", "comes_back", "calm_lasts", "calm_anywhere", "both")
HAVE_AEON = aeon.util.find_spec(aeon.ENGINE) is not None


def climbed(arrows, rules):
    """A drawing from the review's climbs, written "9>0 8|1 6>?9": t9 -> t0, t8 -| t1, t6 ->? t9. Each arrow and rule is
    told by x, and the trouble is t0 and t1 on, calm both off."""
    rows = [re.fullmatch(r"(\d+)([>|])(\??)(\d+)", text).groups() for text in arrows.split()]
    return dict(arrows=[dict(arrow=f"t{a} {'->' if sign == '>' else '-|'}{doubt} t{b}", basis="told", source="x")
                        for a, sign, doubt, b in rows],
                trouble=dict(called="the trouble", when={"t0": True, "t1": True}), calm=dict(called="calm", when={"t0": False, "t1": False}),
                rules={f"t{i}": dict(rule=rule, basis="told", source="x") for i, rule in rules.items()}, outside={})


# The second review's drawing of 12 things and 826,686 ways, where its climb on AEON's control stopped: its single changes
# take 73.8M nodes of work, under the control's 80M gate, and two held together 47.4M more, or 24.5M without the pairs
# that hold t10, which leads nowhere near calm.
PAST_ONE_BUDGET = climbed("9>0 0>0 6>0 0>1 8|1 7>1 9>2 5>2 6>2 7|3 3>3 11|3 5|4 3>4 11>4 3>5 6|5 11>5 2|6 6>6 9|6 3|7 5|7 6>7 4>8 "
                          "7|8 11>8 6>?9 3|9 0>?9 2|10 6>10 7>10 1|11 2>11 7>11", {0: "all", 1: "any", 10: "all", 11: "any", 2: "all", 3: "all"})
# The same with one arrow changed: point 30 of that climb. Its single changes take 71.1M.
POINT_30 = copy.deepcopy(PAST_ONE_BUDGET)
POINT_30["arrows"][11]["arrow"] = "t1 -| t3"


def with_leaves(binding, *arrows):
    """binding with a thing added for each arrow, pushed by it alone, given the rule "all" and read by nothing: the third
    review's leaves. Each adds no way, as its rule has one form."""
    grown = copy.deepcopy(binding)
    for text in arrows:
        grown["arrows"].append(dict(arrow=text, basis="told", source="x"))
        grown["rules"][text.split()[-1]] = dict(rule="all", basis="told", source="x")
    return grown


def claim(binding, name="c"):
    return Claim(id=name, statement="it keeps going", parameters=binding)


def arrow(text, **more):
    return dict(arrow=text, basis="told", source="said so", **more)


def small(*arrows, outside=None, rules=None, trouble=None, calm=None):
    binding = dict(arrows=[arrow(a) if isinstance(a, str) else a for a in arrows],
                   trouble=dict(called="the trouble", when=trouble or {"x": True}), calm=dict(called="calm", when=calm or {"x": False}))
    if outside:
        binding["outside"] = outside
    if rules:
        binding["rules"] = rules
    return binding


QUARREL = WORKED["quarrel"]["binding"]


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


class CardTests(unittest.TestCase):
    """Milfoil finds AEON by its card, and still loads where AEON is not installed."""

    def test_the_card_names_what_aeon_answers(self):
        card = cards()["aeon"]
        self.assertEqual((card.kind, card.order, card.library, card.hosted, card.offered, card.packages),
                         ("dynamics", 90, "AEON", False, True, ("biodivine_aeon",)))
        self.assertIs(card.run, aeon.run)
        self.assertIsNone(card.model)
        self.assertEqual((card.asks, card.cannot), ("Why does it keep happening?", "Can't give a chance."))
        self.assertNotIn("_aeon_run", cards())

    def test_without_aeon_milfoil_still_loads_and_says_so(self):
        code = ("import json, sys\nsys.modules['biodivine_aeon'] = None\n"
                "from formalgen.solver_evidence import Claim\nfrom formalgen.solvers import cards\n"
                "found = cards()['aeon'].run(Claim(id='c', statement='the fight keeps going', parameters=json.load(sys.stdin)))\n"
                "print(json.dumps([list(cards()), found.status, found.details]))")
        run = subprocess.run([sys.executable, "-c", code], input=json.dumps(QUARREL), capture_output=True, text=True, timeout=120,
                             cwd=HERE.parent)
        names, status, details = json.loads(run.stdout)
        self.assertIn("aeon", names)
        self.assertEqual(status, "unavailable")
        self.assertEqual(details, {"reason": "AEON (biodivine_aeon) is not installed. Install Milfoil with its solvers extra"})


class BindingTests(unittest.TestCase):
    """What the agent sends is read strictly, before anything runs, and every mistake says what to do instead."""

    def refused(self, binding, words):
        with self.assertRaisesRegex(ValueError, words):
            aeon.binding(binding)

    def test_the_quarrel_is_read_as_told(self):
        drawing = aeon.binding(QUARREL)
        self.assertEqual(len(drawing.things), 6)
        self.assertEqual(aeon.ways(drawing), 16)
        self.assertEqual(drawing.called, dict(trouble="the fight", calm="calm"))

    def test_a_thing_with_a_rule_has_no_arrow_into_it_marked_and_the_guide_says_so(self):
        # In the fourth blind round, four of six first drawings gave a thing a rule and also marked arrows into it alone
        # or needed. AEON refuses that with what to do, and the guide and the binding now say it before anyone writes.
        either, facts = {"x": dict(rule="any", basis="told", source="either is enough")}, {"a": "open", "b": "open"}
        marks = "already says how every arrow into it combines, so no arrow into it can be marked alone or needed"
        for marked, words in [(arrow("a -> x", alone=True), marks), (arrow("a -> x", needed=True), marks),
                              ("a ->? x", r"rests on an arrow marked \? \(it may not matter\)\. Drop the \? or leave the rule out")]:
            with self.subTest(marked=marked):
                self.refused(small(marked, "b -> x", outside=facts, rules=either), "The rule for x " + words)
        self.assertEqual(aeon.ways(aeon.binding(small("a -> x", "b -> x", outside=facts, rules=either))), 4)
        self.assertIn("no arrow into a thing with a rule is marked alone, needed or ?", " ".join(aeon.GUIDE.split()))
        self.assertIn("and then no arrow into that thing is marked ?, alone or needed", aeon.BINDING)

    def test_a_name_that_would_read_as_another_thing_off_is_refused(self):
        # The review's drawing: no_rain pushes x up and rain holds it down, so both read "no rain" in every form of x.
        both = small("no_rain ->? x", "rain -|? x", "x -> y", "y -> x", outside={"no_rain": "open", "rain": "open"})
        self.refused(both, 'no_rain would read the same as rain off, which is written "no rain". Name no_rain for what it is when on')
        self.refused(small("No_Rain ->? x", "rain -|? x", outside={"No_Rain": "open", "rain": "open"}), "No_Rain would read the same")
        alone = small("no_rain ->? x", "x -> x", outside={"no_rain": "open"})  # Without rain drawn it reads as itself.
        self.assertEqual(aeon.ways(aeon.binding(alone)), aeon_by_hand.from_binding(alone, changes=False)["ways"])
        # The guide says so before anyone draws it.
        self.assertIn("named for its on side (shut_down, not mood; dry_spell, not no_rain)", " ".join(aeon.GUIDE.split()))

    def test_every_mistake_is_refused_with_what_to_do(self):
        def change(edit):
            binding = copy.deepcopy(QUARREL)
            edit(binding)
            return binding
        for edit, words in [
            (lambda b: b.pop("calm"), "needs arrows, trouble, calm"),
            (lambda b: b.update(code="print(1)"), "needs arrows, trouble, calm"),
            (lambda b: b.update(arrows=[]), "Draw 1 to 40 arrows"),
            (lambda b: b["arrows"].append(arrow("a pushes b")), "must read like shut_down -> left_out"),
            (lambda b: b["arrows"].append(dict(arrow="a -> b")), "needs arrow, basis, source"),
            (lambda b: b["arrows"].append(dict(arrow="a -> b", basis="hearsay", source="x")), "needs basis: told"),
            (lambda b: b["arrows"].append(dict(arrow="a -> b", basis="told", source="")), "source must be text"),
            (lambda b: b["arrows"].append(arrow("pushing -> criticised")), "two arrows from pushing to criticised"),
            (lambda b: b["arrows"][0].update(alone="yes"), "alone must be true or false"),
            (lambda b: b["arrows"][1].update(needed=True), "needed is for an arrow that pushes up"),
            (lambda b: b["arrows"][0].update(alone=True, needed=True), "both alone and needed"),
            (lambda b: b.update(outside={}), "Nothing points into long_hours. Say in outside"),
            (lambda b: b.update(outside={"long_hours": "maybe"}), 'outside long_hours must be "open"'),
            (lambda b: b.update(outside={"long_hours": {"is": 1, "basis": "told", "source": "x"}}), "must be true .on. or false"),
            (lambda b: b["outside"].update(pushing="open"), "Arrows point into pushing"),
            (lambda b: b.update(rules={"long_hours": dict(rule="all", basis="told", source="x")}), "Nothing points into long_hours"),
            (lambda b: b.update(rules={"pushing": dict(rule="left_out & criticised", basis="told", source="x")}),
             "criticised has no arrow into this thing"),
            (lambda b: b.update(rules={"shut_down": dict(rule="criticised", basis="told", source="x")}), "never uses long_hours"),
            (lambda b: b.update(rules={"shut_down": dict(rule="!criticised | long_hours", basis="told", source="x")}),
             "lets criticised hold it down"),
            (lambda b: b["trouble"].update(when={"nobody": True}), "trouble names nobody"),
            (lambda b: b["calm"].update(when=b["trouble"]["when"]), "calm must differ from the trouble"),
        ]:
            with self.subTest(words=words):
                self.refused(change(edit), words)

    def test_nothing_an_agent_writes_reaches_aeon_as_text(self):
        for text in ["a -> b\n$b: true", "a -> b # c", "a$ -> b", "f_a -> b", "a -> true", "../etc -> b", "a -> b; c -> d",
                     "a ->> b", "a -|? -> b", "ä -> b", "a" * 41 + " -> b", "a -> f_x(b)"]:
            with self.subTest(text=text):
                self.refused(small(text), "must read like|cannot be a name")
        for rule in ["f_x(left_out)", "left_out ^ shut_down", "left_out => shut_down", "true", "left_out & (shut_down",
                     "import os", "left_out;shut_down", "left_out | |"]:
            with self.subTest(rule=rule):
                self.refused(dict(QUARREL, rules={"pushing": dict(rule=rule, basis="told", source="x")}), "rule")

    def test_milfoil_writes_the_aeon_text_from_the_checked_binding(self):
        binding = small("a -> x", arrow("b -> x", needed=True), arrow("c -| x", alone=True), "x -> y", "y -| a",
                        arrow("d -> y", alone=True), outside={"b": "open", "c": {"is": False, "basis": "told", "source": "x"},
                                                              "d": "open"})
        self.assertEqual(aeon.aeon_text(aeon.binding(binding)).splitlines(), [
            "a -> x", "b -> x", "c -| x", "x -> y", "y -| a", "d -> y",
            "$x: b & !c & f_x(a)", "$c: false", "$y: d | f_y(x)"])

    def test_rule_counts_agree_with_every_rule_tried_by_hand(self):
        signs = ["->", "-|"]
        for k in (1, 2, 3):
            for pattern in range(4 ** k):
                kinds = [signs[pattern >> (2 * i) & 1] + ("?" if pattern >> (2 * i + 1) & 1 else "") for i in range(k)]
                for mark in (None, "alone", "needed"):
                    rows = [arrow(f"s{i} {kind} x") for i, kind in enumerate(kinds)]
                    if mark:
                        if "?" in kinds[0] or (mark == "needed" and kinds[0] != "->"):
                            continue
                        rows[0][mark] = True
                    binding = small(*rows, outside={f"s{i}": "open" for i in range(k)})
                    with self.subTest(kinds=kinds, mark=mark):
                        expected = aeon_by_hand.from_binding(binding, changes=False)["ways"]
                        self.assertEqual(aeon.ways(aeon.binding(binding)), expected)
        # Four arrows in: 114 rules when each must matter, 168 when none must.
        given = {f"s{i}": {"is": True, "basis": "told", "source": "x"} for i in range(4)}
        self.assertEqual(aeon.ways(aeon.binding(small(*[f"s{i} -> x" for i in range(4)], outside=given))), 114)
        self.assertEqual(aeon.ways(aeon.binding(small(*[f"s{i} ->? x" for i in range(4)], outside=given))), 168)

    def test_a_rule_is_worked_out_once_on_every_row_of_its_inputs(self):
        # The review's drawing: two things with 14 arrows in, each with a rule of 400 characters. Each arrow was checked
        # by working the rule out afresh on every row, 4.4 seconds of computing outside the watched process. Now each
        # rule is worked out once on each of its 16,384 rows, and every arrow is read from that table.
        names = [f"s{i}" for i in range(12)] + ["x", "y"]

        def written(inputs):
            terms = []
            while True:
                term = [inputs[(len(terms) + j) % len(inputs)] for j in range(3)]
                text = " | ".join("(" + " & ".join(part) + ")" for part in terms + [term])
                if len(text) > 400 or len(aeon._TOKEN.findall(text)) > 200:
                    return " | ".join("(" + " & ".join(part) + ")" for part in terms)
                terms.append(term)
        wide = small(*[f"{name} -> x" for name in names], *[f"{name} -> y" for name in names],
                     outside={name: "open" for name in names[:12]},
                     rules={"x": dict(rule=written(names), basis="told", source="x"), "y": dict(rule=written(names[::-1]), basis="told", source="y")})
        calls, depth, real = [0], [0], aeon._evaluate

        def evaluate(tree, values):
            calls[0] += depth[0] == 0
            depth[0] += 1
            try:
                return real(tree, values)
            finally:
                depth[0] -= 1
        with patch.object(aeon, "_evaluate", evaluate):
            drawing = aeon.binding(wide)
        self.assertEqual((len(drawing.arrows), aeon.ways(drawing), calls[0]), (28, 4096, 2 * 2 ** 14))
        # The table reads each arrow's sign as before: a rule that lets an input hold it down is still refused.
        self.refused(dict(wide, rules={"x": dict(rule="s0 & !s1", basis="told", source="x")}), "The rule for x lets s1 hold it down")

    def test_a_drawing_beyond_the_limits_is_refused_with_what_to_change(self):
        many = small(*[f"t{i} -> t{i + 1}" for i in range(14)], "t14 -> t0", trouble={"t0": True}, calm={"t0": False})
        self.refused(many, "join 15 things. AEON takes up to 14")
        wide = small(*[f"s{i} ->? x" for i in range(5)], outside={f"s{i}": "open" for i in range(5)})
        self.refused(wide, "5 arrows go into x with how they combine left open. AEON takes up to 4")
        crowd = small(*[f"t{i} -> t{(i + 1) % 9}" for i in range(9)], *[f"t{i} -| t{(i + 3) % 9}" for i in range(9)],
                      *[f"t{i} ->? t{(i + 5) % 9}" for i in range(9)], trouble={"t0": True}, calm={"t0": False})
        self.refused(crowd, "could combine in .* ways, more than the 1,048,576 AEON takes here. Give the rule for t0")


@unittest.skipUnless(HAVE_AEON, "biodivine_aeon is not installed")
class RunTests(unittest.TestCase):
    """What AEON finds, checked against the study, against the hand, and against itself."""

    def test_the_quarrel_gives_the_study_s_figures(self):
        found = aeon.run(claim(QUARREL))
        details = found.details
        self.assertEqual((details["ways"], details["keeps"], details["calm_lasts"]), (16, 12, 12))
        ends = {f"{row['hold']} {row['to']}": row["ends"] for row in details["changes"]}
        self.assertEqual([ends[key] for key in ("pushing off", "left_out off", "shut_down off", "criticised off",
                                                "evenings_together on", "long_hours off")], [12, 12, 12, 9, 8, 6])
        self.assertEqual(found.status, "inconclusive")
        self.assertTrue(details["checked_by_control"])
        self.assertIn("12 of 16", details["says"])
        self.assertTrue(details["says"].endswith(aeon.RISK))

    def test_every_worked_question_agrees_with_the_hand(self):
        for name, worked in WORKED.items():
            with self.subTest(name=name, field=worked["field"]):
                found = aeon.run(Claim(id=name, statement=worked["statement"], parameters=worked["binding"]))
                details, expect = found.details, worked["expect"]
                hand = aeon_by_hand.from_binding(worked["binding"])
                self.assertEqual(found.status, expect["status"])
                self.assertEqual({key: details[key] for key in COUNTS}, {key: expect[key] for key in COUNTS})
                self.assertEqual({key: hand[key] for key in COUNTS}, {key: expect[key] for key in COUNTS})
                ends = {f"{row['hold']}={row['to']}": row["ends"] for row in details["changes"]}
                self.assertEqual(ends, expect["ends"])
                self.assertEqual({key: row["ends"] for key, row in hand["changes"].items()}, expect["ends"])
                self.assertEqual((details["best"], details["pairs"]), (expect["best"], expect["pairs"]))

    def test_a_trouble_that_dies_down_by_itself_is_a_counterexample_with_a_witness(self):
        found = aeon.run(claim(small("rain -> x", outside={"rain": {"is": False, "basis": "told", "source": "a dry week"}})))
        self.assertEqual(found.status, "counterexample")
        self.assertIn("dies down by itself", found.counterexample["note"])
        self.assertIn("In it the trouble cannot keep going", found.details["says"])

    def test_arrows_that_decide_on_their_own_combine_as_the_story_says(self):
        # The class: he acts up only with an audience laughing, and a job settles him whatever else happens.
        binding = small("disrupting -> told_off", "told_off -> laughter", arrow("laughter -> disrupting", needed=True),
                        arrow("has_job -| disrupting", alone=True), "told_off ->? disrupting",
                        outside={"has_job": "open"}, trouble={"disrupting": True}, calm={"disrupting": False})
        found, hand = aeon.run(claim(binding)), aeon_by_hand.from_binding(binding)
        self.assertEqual({key: found.details[key] for key in COUNTS}, {key: hand[key] for key in COUNTS})
        self.assertEqual({f"{row['hold']}={row['to']}": row["ends"] for row in found.details["changes"]},
                         {key: row["ends"] for key, row in hand["changes"].items()})
        self.assertEqual(found.details["ways"], 4)

    def test_the_same_answer_here_in_a_fresh_process_and_on_a_busy_computer(self):
        first = json.dumps(aeon.run(claim(QUARREL)).details, sort_keys=True)
        self.assertEqual(json.dumps(aeon.run(claim(QUARREL)).details, sort_keys=True), first)
        code = ("import json, sys; from formalgen.solver_evidence import Claim; from formalgen.solvers import aeon; "
                "b = json.load(sys.stdin); print(json.dumps(aeon.run(Claim(id='c', statement='it keeps going', parameters=b)).details, "
                "sort_keys=True))")
        busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(2)]
        try:
            fresh = subprocess.run([sys.executable, "-c", code], input=json.dumps(QUARREL), capture_output=True, text=True,
                                   timeout=600, cwd=HERE.parent)
        finally:
            for process in busy:
                process.kill()
                process.wait()
        self.assertEqual(fresh.stdout.strip(), first, fresh.stderr[-500:])

    def test_a_rerun_from_what_was_returned_gives_the_same_answer(self):
        first = aeon.run(claim(QUARREL)).details
        again = aeon.run(claim(first["binding"])).details
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(first, sort_keys=True))

    def test_a_doubt_worked_in_lands_outside_the_room_where_the_answer_leans_on_it(self):
        fines = WORKED["fines"]["binding"]
        first = aeon.run(claim(fines)).details
        self.assertEqual(first["room"]["change"], "unpaid fines off")
        self.assertEqual(first["room"]["ends"], [1.0, 1.0])
        doubted = copy.deepcopy(first["binding"])
        doubted["arrows"].append(dict(arrow="drives_anyway -> suspended", basis="usual",
                                      source="Driving while suspended usually lengthens the suspension"))
        after = aeon.run(claim(doubted)).details
        held = next(row for row in after["changes"] if (row["hold"], row["to"]) == ("unpaid_fines", "off"))
        self.assertEqual((held["ends"], after["ways"]), (18, 36))

    def test_no_result_ever_speaks_of_chance(self):
        for name, worked in WORKED.items():
            found = aeon.run(claim(worked["binding"], name))
            # The main risk and the limits name chance only to say a count is never one.
            text = json.dumps([found.details, found.limitations, found.counterexample]).replace(aeon.RISK, "")
            text = text.replace("never a chance", "")
            with self.subTest(name=name):
                self.assertNotRegex(text, r"(?i)chance|probab|likel|odds|percent|%")
                self.assertTrue(found.details["says"].endswith(aeon.RISK))
                self.assertIn(aeon.RISK, json.dumps(found.details["shows"]))
                self.assertLess(len(json.dumps(found.details["shows"])), 256_000)

    def test_names_and_open_facts_read_well_inside_a_sentence(self):
        binding = dict(arrows=[arrow("rain -> flooding"), arrow("flooding -> flooding")], outside={"rain": "open"},
                       trouble=dict(called="The flooding", when={"flooding": True}),
                       calm=dict(called="A dry cellar", when={"flooding": False}))
        found = aeon.run(claim(binding))
        self.assertTrue(found.details["says"].startswith("Of the 4 ways these arrows could combine, the flooding can keep going in 3, "
                                                         "and a dry cellar can last in 3."), found.details["says"])
        self.assertEqual(found.details["open"][0], dict(thing="rain", forms=["rain is off", "rain is on"]))
        binding["trouble"]["called"] = "NHS waiting lists"
        self.assertEqual(aeon.binding(binding).called["trouble"], "NHS waiting lists")

    def test_nothing_is_offered_as_a_change_that_changes_nothing(self):
        dry = small("rain -> x", outside={"rain": {"is": False, "basis": "told", "source": "a dry week"}})
        found = aeon.run(claim(dry))
        self.assertIn("With nothing held, every start can already come to rest in calm.", found.details["says"])
        self.assertEqual(found.details["best"], [])
        self.assertEqual([(row["hold"], row["to"]) for row in found.details["changes"] if row["as_given"]], [("rain", "off")])
        worry = small("x -> x", "stress -> x", outside={"stress": {"is": True, "basis": "told", "source": "a hard month"}})
        found = aeon.run(claim(worry))
        self.assertEqual(found.details["best"], [dict(hold="stress", to="off", ends=1)])
        self.assertIn("works where x needs both x already on and stress", found.details["says"])
        keeps = small(arrow("restart -| x", alone=True), "x ->? x", "x -> y", "y -> restart", trouble={"x": False}, calm={"x": True})
        self.assertEqual(aeon.run(claim(keeps)).details["open"],
                         [dict(thing="x", forms=["x needs no restart; then x stays as it is", "x whenever there is no restart"])])

    def test_without_a_loop_through_it_the_trouble_is_driven_by_what_leads_into_it(self):
        found = aeon.run(claim(small("a ->? x", "b ->? x", outside={"a": "open", "b": "open"}))).details
        self.assertIn("These arrows have no loop, so the trouble cannot keep itself going: where it keeps going, what leads into "
                      "it drives it.", found["says"])
        # A loop that only leads into the trouble is what holds it there, so it is never said to be outside the loops.
        upstream = aeon.run(claim(small("a -> b", "b -> a", "a -> x"))).details
        self.assertEqual((upstream["ways"], upstream["keeps"], upstream["loops_found"]), (1, 1, 1))
        self.assertIn("No loop runs through the trouble, so it cannot keep itself going: where it keeps going, what leads into "
                      "it drives it.", upstream["says"])

    def test_pairs_that_tie_are_all_counted_and_the_one_named_is_not_the_only_one(self):
        found = aeon.run(claim(small("a ->? x", "b ->? x", "c ->? x", outside={name: "open" for name in "abc"}))).details
        # The second way, by hand: every table for x in which turning a fact on never turns x off, with each fact on or off.
        # Nothing feeds back, so a way ends the trouble from anywhere exactly where its table leaves x off.
        points = list(itertools.product((0, 1), repeat=3))
        tables = [dict(zip(points, bits)) for bits in itertools.product((0, 1), repeat=8)
                  if all(bits[i] <= bits[j] for i, p in enumerate(points) for j, q in enumerate(points)
                         if all(u <= v for u, v in zip(p, q)))]

        def ends(held):
            return sum(not table[tuple(held.get(name, given[k]) for k, name in enumerate("abc"))]
                       for table in tables for given in points)
        self.assertEqual((len(tables), found["ways"], found["calm_anywhere"]), (20, 160, ends({})))
        self.assertEqual(found["best"], [dict(hold=name, to="off", ends=ends({name: 0})) for name in "abc"])
        self.assertEqual([(row["things"], row["on"], row["ends"]) for row in found["pairs"]],
                         [([p, q], [False, False], ends({p: 0, q: 0})) for p, q in itertools.combinations("abc", 2)])
        self.assertEqual((ends({"a": 0}), ends({"a": 0, "b": 0})), (106, 132))
        self.assertIn("Holding a, b or c off for good ends it from anywhere in 106 of 160, but no one change does in all 160, and "
                      "no two together do; holding a off and b off together comes closest, in 132 of 160, as do two other pairs.",
                      found["says"])

    def test_every_form_is_counted_and_no_two_read_alike(self):
        # by_rule gives each open rule's counts in the order its forms are listed in open, so forms that read alike can no
        # longer fold into one and drop their ways. Nor do any read alike: where names would make two forms the same words
        # (rain_and_wind beside rain and wind, x_already_on beside x's own arrow), that rule writes its names as drawn.
        weather = small("rain ->? x", "wind ->? x", "rain_and_wind ->? x", "x -> y", "y -> x",
                        outside={"rain": "open", "wind": "open", "rain_and_wind": "open"})
        itself = small("x ->? x", "x_already_on ->? x", "x -> y", "y -> x", outside={"x_already_on": "open"})
        for binding, count, apart in [(weather, 148, ("x when rain and wind and y", "x when rain_and_wind and y")),
                                      (itself, 14, ("x when x already on and y", "x when x_already_on and y"))]:
            found = aeon.run(claim(binding)).details
            forms = {row["thing"]: row["forms"] for row in found["open"]}
            with self.subTest(count=count):
                self.assertEqual((len(forms["x"]), len(set(forms["x"]))), (count, count))
                self.assertLessEqual(set(apart), set(forms["x"]))
                for row in found["changes"]:
                    self.assertEqual([len(counts) for counts in row["by_rule"].values()], [len(words) for words in forms.values()])
                    self.assertEqual({sum(counts) for counts in row["by_rule"].values()}, {row["ends"]})
                grid = found["shows"]["grid"]
                self.assertEqual(grid and {row["thing"]: row["forms"] for row in grid}, grid and forms)

    def test_what_the_agent_reads_stays_small_at_the_limits(self):
        # The review's largest drawing: 14 things named with 40 characters, two of them with 168 forms each, a chain of 7
        # with the rule "all", 903,168 ways. With every form written out for every change, the agent read 3,065,333 bytes.
        def name(stem, i):
            return (stem + str(i) + "_" * 40)[:39] + "z"
        s, x, y, r = [name("S", i) for i in range(5)], name("X", 0), name("Y", 0), [name("R", i) for i in range(7)]
        rows = [f"{s[i]} ->? {x}" for i in range(4)] + [f"{s[i]} -|? {y}" for i in range(1, 5)] + [f"{x} -> {r[0]}"] + \
            [f"{r[i]} -> {r[i + 1]}" for i in range(6)]
        big = small(*rows, outside={name: "open" for name in s}, trouble={x: True, y: True}, calm={x: False},
                    rules={name: dict(rule="all", basis="told", source="said so") for name in r})
        found = aeon.run(claim(big))
        self.assertEqual((found.status, found.details["ways"]), ("inconclusive", 903_168))
        self.assertLess(len(json.dumps({key: value for key, value in found.details.items() if key != "shows"})), 200_000)

    def test_what_the_change_hangs_on_is_weighed_by_share_and_agrees_with_the_room(self):
        # The review's drawing: t0's 3 forms swing holding t1 on between 0 and 27 of 54 ways each, t2's 6 forms between 0
        # and 18 of 27. Counted raw, t0 moved most; by share, t2 does, 0 to two thirds, and that is the room given.
        binding = small("t0 -> t3", "t1 ->? t0", "t1 -|? t2", "t3 ->? t2", "t3 ->? t3", "t3 ->? t1",
                        trouble={"t0": True, "t1": True, "t2": True}, calm={"t0": True, "t1": True, "t2": False})
        found = aeon.run(claim(binding)).details
        self.assertEqual((found["room"]["change"], found["hangs_on"]["thing"]), ("t1 on", "t2"))
        self.assertIn("Whether holding t1 on for good works hangs most on how t2 combines its arrows", found["says"])
        held = next(row for row in found["changes"] if (row["hold"], row["to"]) == ("t1", "on"))
        shares = {thing: [count / (found["ways"] // len(counts)) for count in counts] for thing, counts in held["by_rule"].items()}
        self.assertEqual(max(shares, key=lambda thing: max(shares[thing]) - min(shares[thing])), "t2")
        self.assertEqual(found["room"]["ends"], [round(min(shares["t2"]), 6), round(max(shares["t2"]), 6)])
        # t2 reaches both ends, so the room is its own: t0's forms reach 0 too, but not two thirds.
        self.assertEqual(found["room"]["ends_from"], ["t2", "t2"])

    def test_the_room_says_which_rule_each_end_comes_from(self):
        # The second review's drawing: holding t2 on ends it in 0.056 of the ways at t0's strictest form and in 0.726 at
        # one of t3's, while it hangs most on t0. No one rule moves it that far alone, so the room names the rule of each
        # end, and the agent never reads the two as the range of the rule it hangs on.
        binding = small("t3 -|? t1", arrow("t1 -| t2", alone=True), "t5 -|? t3", "t0 -|? t2", "t1 ->? t0", "t0 -> t5", "t4 -> t1", "t3 -| t5",
                        "t2 -|? t0", "t4 -| t0", "t5 -| t4", rules={"t4": dict(rule="all", basis="told", source="as told")},
                        trouble={"t4": False, "t2": True, "t0": False}, calm={"t4": True, "t2": True, "t0": False})
        found = aeon.run(claim(binding)).details
        room = found["room"]
        self.assertEqual((room["change"], found["hangs_on"]["thing"]), ("t2 on", "t0"))
        self.assertEqual((room["ends"], room["ends_from"]), ([0.055556, 0.72619], ["t0", "t3"]))
        held = next(row for row in found["changes"] if (row["hold"], row["to"]) == ("t2", "on"))
        shares = {thing: [count / (found["ways"] // len(counts)) for count in counts] for thing, counts in held["by_rule"].items()}
        self.assertEqual([round(min(shares["t0"]), 6), round(max(shares["t3"]), 6)], room["ends"])
        self.assertFalse([thing for thing, own in shares.items() if [round(min(own), 6), round(max(own), 6)] == room["ends"]])
        # Keeping it going is t0's alone, from none of its ways to four ninths.
        self.assertEqual((room["keeps"], room["keeps_from"]), ([0.0, 0.444444], ["t0", "t0"]))

    def test_two_held_together_are_named_only_where_they_do_better_than_any_one(self):
        self.assertIn("it says so, and names the best two together where they do better", " ".join(aeon.GUIDE.split()))
        # The review's two drawings: a pair that only added a hold that changes nothing to the best single change, and a
        # pair that held a fact the story gives. A pair is named only where it ends it in more ways than the best fair
        # single change and than holding nothing, and never holds an outside fact as it is given.
        def fact(value, why):
            return {"is": value, "basis": "told", "source": why}
        any_one = {"t1": dict(rule="any", basis="told", source="as told")}
        no_better = small("t1 ->? t2", "t0 -| t1", rules=any_one, outside={"t0": fact(True, "as told")},
                          trouble={"t0": True, "t2": True}, calm={"t0": False, "t2": True})
        damp = small("rain -> damp", "heating -| damp", "damp -> damp", outside={"rain": fact(False, "a dry month"), "heating": "open"},
                     trouble={"damp": True}, calm={"damp": False})
        for binding, change in [(no_better, "Holding t0 off for good ends it from anywhere in 2 of 3, but no one change does in all 3"),
                                (damp, "Holding heating on for good ends it from anywhere in 14 of 18, but no one change does in all 18")]:
            with self.subTest(change=change):
                found = aeon.run(claim(binding)).details
                self.assertEqual((found["pairs"], aeon_by_hand.from_binding(binding, pairs=True)["pairs"]), ([], []))
                self.assertIn(f"{change}, and no two together do better.", found["says"])
                self.assertNotIn("comes closest", found["says"])
        # Where no one thing held ends it in any way, a pair that ends it in some is counted in words of its own.
        either = small("a -> a", "b -> b", "a -> x", "b -> x", "c -> x", outside={"c": "open"},
                       rules={"x": dict(rule="any", basis="told", source="any one is enough")})
        found = aeon.run(claim(either)).details
        self.assertEqual(found["pairs"], aeon_by_hand.from_binding(either, pairs=True)["pairs"])
        self.assertIn("No one thing held on or off for good ends it from anywhere, in any of the 2 ways; holding a off and b off "
                      "together does in 1 of 2.", found["says"])

    def test_two_held_together_agree_with_the_hand_on_random_drawings(self):
        # The second way for the pairs: every pair held by hand in every way, for drawings made at random, with some
        # outside facts given, so that a pair holding one as given would show.
        rng, checked, named, none_better = random.Random(5), 0, 0, 0
        while checked < 40:
            names = [f"t{i}" for i in range(rng.randint(2, 5))]
            rows = {(rng.choice(names), rng.choice(names)) for _ in range(rng.randint(2, 7))} | (
                {("t0", "t0")} if rng.random() < 0.5 else set())
            arrows = [arrow(f"{s} {rng.choice(['->', '->', '-|'])}{'?' if rng.random() < 0.3 else ''} {t}") for s, t in sorted(rows)]
            drawn = list(dict.fromkeys(name for row in arrows for name in (row["arrow"].split()[0], row["arrow"].split()[2])))
            into = {row["arrow"].split()[2] for row in arrows}
            outside = {t: rng.choice(["open", {"is": True, "basis": "told", "source": "x"}, {"is": False, "basis": "told", "source": "x"}])
                       for t in drawn if t not in into}
            trouble = {drawn[0]: True}
            calm = {drawn[0]: False} | ({drawn[-1]: rng.random() < 0.5} if rng.random() < 0.4 and len(drawn) > 1 else {})
            binding = small(*arrows, outside=outside or None, trouble=trouble, calm=calm)
            try:
                if aeon.ways(aeon.binding(binding)) > 200:
                    continue
            except ValueError:
                continue
            checked += 1
            found, hand = aeon.run(claim(binding)).details, aeon_by_hand.from_binding(binding, pairs=True)
            with self.subTest(binding=binding):
                self.assertEqual(found["pairs"], hand["pairs"])
                named, none_better = named + bool(found["pairs"]), none_better + (found["pairs"] == [])
        # Both kinds are there: pairs that do better, and pairs tried where none does.
        self.assertGreaterEqual(named, 5)
        self.assertGreaterEqual(none_better, 20)

    def test_pairs_holding_what_leads_nowhere_near_calm_agree_with_every_pair_by_hand(self):
        # The pairs that hold a thing with no path of arrows to calm's things are not worked out, as they can never be
        # named. Quarrel with two such things, silence on a doubted arrow, so that its forms count among the ways, and
        # resentment: by hand, where every pair is worked out, the same pairs come back.
        import biodivine_aeon as ba
        binding = copy.deepcopy(QUARREL)
        binding["arrows"] += [arrow("shut_down ->? silence"), arrow("criticised -> resentment")]
        job = aeon._job(aeon.binding(binding))[0]
        moving = _aeon_run._leading_to(ba.BooleanNetwork.from_aeon(job["aeon"]), job["calm"])
        self.assertEqual(sorted(set(job["order"]) - moving), ["resentment", "silence"])
        found, hand = aeon.run(claim(binding)).details, aeon_by_hand.from_binding(binding, pairs=True)
        self.assertEqual((found["ways"], found["pairs"]), (hand["ways"], hand["pairs"]))
        self.assertGreater(found["ways"], aeon.run(claim(QUARREL)).details["ways"])
        self.assertTrue(found["pairs"])

    def test_a_long_list_of_loops_keeps_the_main_one_and_those_through_the_trouble(self):
        # Five things that each push every other make 84 loops; x and a push each other, one loop more and the only one
        # through x. The search finds it 65th, so a list cut at the first 40 found would leave it out.
        five = [f"{p} -> {q}" for p in "abcde" for q in "abcde" if p != q]
        binding = small(*five, "a -> x", "x -> a", rules={name: dict(rule="any", basis="told", source="said so") for name in "abcde"})
        found = aeon.run(claim(binding)).details
        self.assertEqual((found["loops_found"], found["loops_complete"], len(found["loops"])), (85, True, aeon.LOOPS))
        self.assertEqual((found["main_loop"], found["loops"][0]["runs"]), ("x → a → x", "x → a → x"))
        self.assertEqual([row["through_trouble"] for row in found["loops"]], [1] + [0] * (aeon.LOOPS - 1))
        self.assertEqual((found["shows"]["main"], found["shows"]["all_loops"], found["shows"]["complete"]), (0, 85, True))
        self.assertIn("One loop feeds the trouble, x → a → x.", found["says"])
        # Through a run 65 loops, more than are listed, so the page is told that not every one of them is there.
        binding.update(trouble=dict(called="the trouble", when={"a": True}), calm=dict(called="calm", when={"a": False}))
        found = aeon.run(claim(binding)).details
        self.assertTrue(found["loops_complete"])
        self.assertEqual((found["shows"]["main"], found["shows"]["complete"]), (0, False))
        self.assertTrue(all(row["through_trouble"] for row in found["loops"]))
        self.assertIn("65 loops feed the trouble, the main one a → b → a.", found["says"])

    def test_what_the_page_needs_is_dropped_rather_than_sent_too_big(self):
        with patch.object(aeon, "_shows", return_value={"too": "x" * 300_000}):
            self.assertIsNone(aeon.run(claim(QUARREL)).details["shows"])

    def test_the_aeon_it_ran_on_is_named_and_pinned(self):
        root = HERE.parent
        self.assertIn(f'"{aeon.ENGINE}=={aeon.VERSION}"', (root / "pyproject.toml").read_text())
        self.assertIn(f"{aeon.ENGINE}=={aeon.VERSION}\n", (root / "constraints.txt").read_text())
        found = aeon.run(claim(QUARREL))
        self.assertEqual(found.details["engine"], f"biodivine_aeon {aeon.metadata.version(aeon.ENGINE)}")
        with patch.object(aeon.metadata, "version", return_value="9.9.9"):
            other = aeon.run(claim(QUARREL))
        self.assertEqual(other.details["engine"], "biodivine_aeon 9.9.9")
        self.assertIn(f"AEON 9.9.9 is installed, but this solver was tested with {aeon.VERSION}.", other.limitations)
        self.assertNotIn("tested with", " ".join(found.limitations) if aeon.metadata.version(aeon.ENGINE) == aeon.VERSION else "")

    def test_without_aeon_installed_it_says_so(self):
        with patch.object(aeon.util, "find_spec", return_value=None):
            self.assertEqual(aeon.run(claim(QUARREL)).status, "unavailable")


@unittest.skipUnless(HAVE_AEON, "biodivine_aeon is not installed")
class GuardTests(unittest.TestCase):
    """Limits count steps and sizes, never seconds; AEON runs in a process of its own, watched from outside."""

    def job(self, binding=QUARREL, **more):
        return aeon._job(aeon.binding(binding))[0] | more

    def test_each_limit_stops_the_run_the_same_way_every_time(self):
        for more, words in [(dict(steps=5), "stopped after 5 steps"), (dict(nodes=10), "grew past 10 symbolic nodes"),
                            (dict(work=1_000), "worked through 1,000 symbolic nodes")]:
            with self.subTest(more=more):
                messages = set()
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, words + ".*too big to work through: draw fewer things") as caught:
                        aeon._isolated(self.job(**more))
                    messages.add(str(caught.exception))
                self.assertEqual(len(messages), 1)

    def test_a_loop_search_stopped_at_its_limit_keeps_what_it_found_and_says_so(self):
        three = small("x -> y", "y -> x", "y -> z", "z -> y", "z -> x")
        whole = aeon.run(claim(three))
        self.assertEqual((whole.details["loops_found"], whole.details["loops_complete"]), (3, True))
        self.assertIn("Two loops feed the trouble, the main one x → y → x.", whole.details["says"])
        with patch.object(aeon, "SEARCH", 5):
            part = aeon.run(claim(three))
        self.assertNotEqual(part.status, "error", part.details)
        self.assertEqual((part.details["loops_found"], part.details["loops_complete"], part.details["shows"]["complete"]),
                         (2, False, False))
        self.assertEqual({key: part.details[key] for key in COUNTS}, {key: whole.details[key] for key in COUNTS})
        self.assertIn("At least two loops feed the trouble, the main one x → y → x; the search for loops stopped before it had "
                      "them all.", part.details["says"])
        self.assertIn("The search for loops stopped after 5 steps, so the loops named may not be all of them.", part.limitations)
        self.assertNotIn("search for loops", " ".join(whole.limitations))
        with patch.object(aeon, "SEARCH", 1):
            none = aeon.run(claim(three))
        self.assertEqual((none.status, none.details["loops_found"], none.details["main_loop"]), (whole.status, 0, None))
        self.assertIn("The search for loops stopped before it found one through the trouble.", none.details["says"])
        self.assertNotIn("No loop", none.details["says"])

    def test_the_hardest_search_for_loops_found_within_the_limits_runs_to_its_end(self):
        # The search for loops stops after SEARCH steps and then says "at least". No drawing within the limits is known to
        # take that many. The review's searches reached 78,323 steps. Annealing over drawings of 14 things and 40 arrows,
        # with every rule given so that a thing may have more than four arrows in, reached 132,617, with this drawing: one
        # thing outside leads in, so the search from each of the first few things goes through the rest again. So the
        # wording is shown here on it, one step short.
        arrows = [f"t{a} -> t{b}" for a, b in (pair.split(">") for pair in (
            "0>1 1>2 2>3 1>3 3>4 5>6 6>7 3>7 3>8 5>9 3>10 4>11 3>12 4>13 4>12 5>8 6>8 6>10 7>4 7>10 7>12 8>6 8>7 8>10 "
            "9>5 9>6 9>8 10>4 10>7 10>12 10>13 11>5 11>9 11>13 12>4 12>11 12>13 13>5 13>9 13>11").split())]
        told = dict(basis="told", source="said so")
        hardest = small(*arrows, outside={"t0": dict(told, **{"is": False})}, trouble={"t13": True}, calm={"t13": False},
                        rules={f"t{i}": dict(told, rule="any") for i in range(1, 14)})
        drawing = aeon.binding(hardest)
        self.assertEqual((drawing.things, len(drawing.arrows)), (tuple(f"t{i}" for i in range(14)), aeon.ARROWS))
        self.assertLess(132_617, aeon.SEARCH)
        for limit, complete in [(aeon.SEARCH, True), (132_617, True), (132_616, False)]:
            with patch.object(aeon, "SEARCH", limit):
                self.assertEqual(aeon.loops(drawing)[1], complete)
        whole = aeon.run(claim(hardest))
        self.assertEqual((whole.details["loops_found"], whole.details["loops_complete"]), (1125, True))
        self.assertIn("865 loops feed the trouble, the main one t13 → t11 → t13.", whole.details["says"])
        with patch.object(aeon, "SEARCH", 132_616):
            short = aeon.run(claim(hardest))
        self.assertIn("At least 865 loops feed the trouble, the main one t13 → t11 → t13; the search for loops stopped before it "
                      "had them all.", short.details["says"])
        self.assertIn("The search for loops stopped after 132,616 steps, so the loops named may not be all of them.",
                      short.limitations)

    def changed_job(self, **more):
        made = aeon._job
        return patch.object(aeon, "_job", lambda drawing: (lambda job, texts: (job | more, texts))(*made(drawing)))

    def test_aeon_s_own_control_runs_only_where_the_work_stayed_small(self):
        school = WORKED["school_refusal"]
        with self.changed_job(control=0):
            details = aeon.run(claim(school["binding"])).details
        self.assertFalse(details["checked_by_control"])
        # The pairs no longer come from AEON's control, so they are there all the same.
        self.assertEqual(details["pairs"], school["expect"]["pairs"])

    def test_two_held_together_take_their_steps_from_the_counted_budget(self):
        # The review found AEON's own control working out the pairs, uncounted: 18 seconds of computing on one drawing
        # whose counted work stayed under the gate. AEON's control now only cross-checks one thing held, and the pairs
        # count their steps like everything else. Where the budget runs out, no pair is named and the sentence says why.
        import biodivine_aeon as ba
        school = WORKED["school_refusal"]
        job, sizes, real = self.job(school["binding"]), [], ba.Control.phenotype_permanent

        def control(*args, **options):
            sizes.append(options.get("size_limit"))
            return real(*args, **options)
        with patch.object(ba.Control, "phenotype_permanent", control):
            whole = _aeon_run.run(job)
        self.assertEqual(sizes, [1])
        self.assertEqual(whole["pairs"], school["expect"]["pairs"])
        # One node of work fewer for the pairs: every single change still fits, the pairs do not.
        part = _aeon_run.run(job | dict(pair_work=whole["pair_work"] - 1))
        self.assertEqual((part.get("pairs"), part.get("pairs_stopped"), part["changes"], part["work"]),
                         (None, True, whole["changes"], whole["work"]))
        with self.changed_job(pair_work=whole["pair_work"] - 1):
            details = aeon.run(claim(school["binding"])).details
        self.assertEqual((details["ways"], details["pairs"]), (18, None))
        self.assertIn("two held together were not tried, as the drawing is too big for that", details["says"])
        # And the single changes, however much of their own budget they take, leave the pairs theirs.
        self.assertEqual(_aeon_run.run(job | dict(work=whole["work"]))["pairs"], whole["pairs"])
        with self.assertRaisesRegex(_aeon_run.Stopped, "worked through"):
            _aeon_run.run(job | dict(work=whole["work"] - 1))

    # Holding t9 off and t1 off together ends it in every way in each drawing below, as does t6 off with t1 off.
    BOTH_PAIRS = [dict(things=[thing, "t1"], on=[False, False], ends=826_686) for thing in ("t9", "t6")]
    SAID = ("Holding t6 off for good ends it from anywhere in 290,934 of 826,686, but no one change does in all 826,686; holding "
            "t9 off and t1 off together does, as does one other pair.")

    def test_two_held_together_have_a_budget_of_their_own(self):
        # The second review's drawings ran out when the single changes and the pairs shared the job's 120M, and the answer
        # said the pairs were not tried. Since the pairs holding a thing that leads nowhere near calm are known without being
        # worked out, those fit even a shared budget; point 30 with the third review's leaf, which t1 pushes, still does
        # not. Its single changes take 94.3M nodes of work, and its pairs 35.7M more: 130M in all.
        found = aeon.run(claim(with_leaves(POINT_30, "t1 -> s0"))).details
        self.assertEqual(found["pairs"], self.BOTH_PAIRS)
        self.assertIn(self.SAID, found["says"])
        self.assertEqual(found["ways"], 826_686)
        self.assertGreater(found["work"] + found["pair_work"], _aeon_run.WORK)
        self.assertLessEqual(found["pair_work"], _aeon_run.PAIRS)

    def test_pairs_holding_what_leads_nowhere_near_calm_are_known_without_being_worked_out(self):
        # The third review's: point 30 with two things that nothing reads, pushed by t1 and t9. Working out every pair took
        # 255M nodes, past the pairs' 120M, so the answer said they were not tried. A thing with no path of arrows to calm's
        # things cannot change whether every start comes to rest in calm, so each of the pairs holding one ends it just as
        # its other thing held alone does, and is never named. The rest take 36.1M.
        found = aeon.run(claim(with_leaves(POINT_30, "t1 -> s0", "t9 -> s1"))).details
        self.assertEqual(found["pairs"], self.BOTH_PAIRS)
        self.assertIn(self.SAID, found["says"])
        self.assertLessEqual(found["pair_work"], _aeon_run.PAIRS)

    def test_leaving_each_arrow_out_has_a_budget_of_its_own(self):
        job = self.job()
        whole = _aeon_run.run(job)
        part = _aeon_run.run(job | dict(work=whole["work"] * 2))
        self.assertFalse(whole["variants_stopped"])
        self.assertTrue(part["variants_stopped"])
        self.assertLess(len(part["variants"]), len(whole["variants"]))
        self.assertEqual(part["changes"], whole["changes"])

    def test_a_process_that_takes_too_much_memory_is_stopped(self):
        with patch.object(aeon, "MEMORY", 1 << 20):
            found = aeon.run(claim(DENSE))
        self.assertEqual(found.status, "error")
        self.assertIn("needed more than 1 MB of memory", found.details["error"])

    def test_memory_is_watched_where_ps_cannot_run(self):
        # On macOS the watch read memory and computing through ps, which a sandbox refuses to start. libproc is read instead.
        with patch.object(aeon, "MEMORY", 1 << 20), refused_ps(aeon):
            found = aeon.run(claim(DENSE))
        self.assertEqual(found.status, "error")
        self.assertIn("needed more than 1 MB of memory", found.details["error"])

    def test_computing_has_a_ceiling_behind_the_counted_limits(self):
        with patch.object(aeon, "SECONDS", 2):
            found = aeon.run(claim(DENSE))
        self.assertEqual(found.status, "error")
        self.assertIn("stopped after two seconds of computing", found.details["error"])

    def test_aeon_runs_without_this_process_s_settings(self):
        seen = {}

        def start(command, **options):
            seen.update(options["env"], command=command, cwd=options["cwd"])
            raise ValueError("enough")
        with patch.dict(os.environ, SECRET_KEY="hidden"), patch.object(aeon.subprocess, "Popen", start):
            self.assertIn("enough", aeon.run(claim(QUARREL)).details["error"])
        self.assertNotIn("SECRET_KEY", seen)
        self.assertNotEqual(seen["HOME"], os.environ.get("HOME"))
        self.assertEqual(seen["HOME"], seen["cwd"])
        self.assertIn("-P", seen["command"])
        self.assertEqual(seen["RAYON_NUM_THREADS"], "1")


class DeskTests(unittest.TestCase):
    """What the desk makes of a process that does not behave as AEON's does, shown with stand-ins put in its place. None
    of these can be reached from what an agent draws; each is a fault, and each must end in an error that says which."""

    def stand_in(self, code):
        """The desk, running a stand-in written here in place of _aeon_run.py."""
        box = Path(tempfile.mkdtemp(prefix="aeon-stand-in-"))
        self.addCleanup(shutil.rmtree, box, ignore_errors=True)
        (box / "_aeon_run.py").write_text("import json, os, resource, signal, sys, time\njob = json.load(sys.stdin)\n" +
                                          textwrap.dedent(code))
        return patch.object(aeon, "__file__", str(box / "aeon.py"))

    def stopped(self, code, words, **limits):
        """Runs the stand-in, and returns the error it ended in and the seconds the desk waited."""
        started = time.monotonic()
        with self.stand_in(code), patch.multiple(aeon, **{"SECONDS": aeon.SECONDS} | limits), \
                self.assertRaisesRegex(ValueError, words) as caught:
            aeon._isolated(aeon._job(aeon.binding(QUARREL))[0])
        return str(caught.exception), time.monotonic() - started

    def gone(self, pid):
        """Fails unless the process pid, a helper the stand-in left, is gone within five seconds."""
        for _ in range(50):
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        self.fail(f"the helper {pid} is still there")

    def test_what_the_process_writes_is_read_only_so_far(self):
        # The review's stand-ins drove the desk to a 1,554 MB peak with a 300 MB error, which then came back whole, and to
        # 746 MB with 200 MB on the error stream. Now the answer is read up to its limit and the error stream's end kept.
        for code, words in [('sys.stdout.write(json.dumps({"error": "y" * (40 << 20)}))', "^AEON wrote more than 1 MB, far more "
                             "than any answer it gives, so it was stopped and none of it was read$"),
                            ('sys.stderr.write("x" * (40 << 20)); sys.exit(1)', "^AEON could not run. x{300}$")]:
            with self.subTest(code=code):
                tracemalloc.start()
                try:
                    self.stopped(code, words, ANSWER=1 << 20)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertLess(peak, 4 << 20)

    def test_an_answer_that_is_not_what_aeon_gives_is_refused_and_says_why(self):
        shaped = dict(ways=1, lasts=0, keeps=0, comes_back=0, calm_lasts=0, calm_anywhere=0, both=0, sure=0, starts=2, steps=0,
                      work=0, pair_work=0, changes=[], forms=[], variants=[], split=dict(lasts={}, keeps={}, calm_lasts={}),
                      marks=None, checked=True, variants_stopped=False)
        unread = "^AEON's answer could not be read"
        for answer, words in [("[]", ": it is a list, not an object$"), ('"done"', ": it is text, not an object$"),
                              ("{\"error\": 5}", ": its error is not text$"),
                              ("{}", ": ways, lasts, keeps and 16 more are missing or of the wrong kind$"),
                              ('{"ways": NaN}', r" \(NaN is not a number\)$"), ("not an answer", r" \(Expecting value"),
                              (json.dumps(shaped | dict(ways="many")), ": ways is missing or of the wrong kind$"),
                              (json.dumps(shaped | dict(checked=1)), ": checked is missing or of the wrong kind$"),
                              (json.dumps(shaped | dict(starts=True)), ": starts is missing or of the wrong kind$"),
                              (json.dumps(shaped | dict(pairs="none")), ": pairs is missing or of the wrong kind$")]:
            with self.subTest(answer=answer[:40]):
                self.stopped(f"sys.stdout.write({answer!r})", unread + words)
        message, _ = self.stopped('print(json.dumps({"error": "x" * 5000}))', "^x+$")
        self.assertEqual(len(message), 400)
        self.assertEqual(aeon._read(json.dumps(shaped).encode()), shaped)

    def test_each_part_of_the_answer_is_read_before_it_is_used(self):
        # The review's stand-ins: a change with nothing in it raised KeyError, and an answer nested 100,000 deep raised
        # RecursionError, each caught only by Milfoil's catch-all. Now every part is read as the desk reads it, against
        # what was asked, and each fault ends in the one error that names it.
        job = aeon._job(aeon.binding(QUARREL))[0]
        real = _aeon_run.run(job)
        unread = "^AEON's answer could not be read: "
        for answer, words in [('"[" * 100_000', "it is nested too deep$"),
                              ("json.dumps(dict(real, changes=[{}]))",
                               r"changes\[0\]\.thing, changes\[0\]\.on, changes\[0\]\.ends and 8 more are missing or of the wrong kind$")]:
            with self.subTest(answer=answer), self.stand_in(f"real = json.loads({json.dumps(real)!r})\nsys.stdout.write({answer})"):
                found = aeon.run(claim(QUARREL))
                self.assertEqual(found.status, "error")
                self.assertRegex(found.details["error"], unread + words)
        # What AEON does give is read whole; each part of it changed, it is not.
        self.assertEqual(aeon._read(json.dumps(real).encode(), job), real)
        n, first, asked = real["ways"], real["forms"][0]["thing"], len(job["variants"])

        def changed(change):
            answer = copy.deepcopy(real)
            change(answer)
            return json.dumps(answer).encode()
        for change, words in [
                (lambda a: a["changes"].reverse(), "its changes do not hold each thing off and on, in the order asked$"),
                (lambda a: a.update(ways=0), "it counts 0 ways$"),
                (lambda a: a.update(keeps=n + 1), f"keeps counts {n + 1} of {n} ways$"),
                (lambda a: a.update(sure=a["starts"] + 1), f"sure counts {real['starts'] + 1:,} of {real['starts']:,} starts$"),
                (lambda a: a.update(starts=a["starts"] * 2), f"starts is {real['starts'] * 2:,}, not {real['starts']:,}$"),
                (lambda a: a["forms"][0].update(inputs=["nobody"]), rf"forms\[0\]\.inputs are not arrows into {first}$"),
                (lambda a: a["forms"].append(a["forms"][0]), rf"forms\[0\] is for {first}, which is not one thing asked about, once$"),
                (lambda a: a["forms"][0]["tables"].append([1]), rf"forms\[0\]\.tables are not 1 to {n} rules of \d+ ones and zeros$"),
                (lambda a: a["split"]["keeps"].clear(), "its split does not count each form of every open rule$"),
                (lambda a: a.update(lasts=a["lasts"] - 1 if a["lasts"] else 1), "its split does not count each form of every open rule$"),
                (lambda a: a["marks"].update(keeps="1"), "its marks are not one 0 or 1 for each way$"),
                (lambda a: a["changes"][3].update(ends=n + 1), rf"changes\[3\]\.ends counts {n + 1} of {n} ways$"),
                (lambda a: a["changes"][3]["split"][first].append(0), r"changes\[3\]\.split does not count each form of every open rule$"),
                (lambda a: a["changes"][3].update(lasting="01"), r"changes\[3\] marks are not one 0 or 1 for each way$"),
                (lambda a: a["variants"].append(a["variants"][0]), f"it has {asked + 1} drawings with an arrow left out, of {asked} asked$"),
                (lambda a: a["variants"][0]["changes"].pop(), r"variants\[0\] does not hold each thing off and on as the changes do$"),
                (lambda a: a["variants"][0].update(keeps=-1), r"variants\[0\]\.keeps counts -1 of \d+ ways$"),
                (lambda a: a["variants"][0]["changes"][0].update(on="off"), r"variants\[0\]\.changes\[0\]\.on is missing or of the wrong kind$"),
                (lambda a: a["pairs"][0].update(things=["shut_down"]), r"pairs\[0\] is not two things asked about, each held on or off$"),
                (lambda a: a["pairs"][0].update(things=["shut_down", "nobody"]),
                 r"pairs\[0\] is not two things asked about, each held on or off$"),
                (lambda a: a["pairs"][0].update(ends=n + 1), rf"pairs\[0\]\.ends counts {n + 1} of {n} ways$"),
                (lambda a: a["pairs"].append([]), r"pairs\[4\] is missing or of the wrong kind$")]:
            with self.subTest(words=words):
                with self.assertRaisesRegex(ValueError, unread + words):
                    aeon._read(changed(change), job)

    def test_only_what_is_read_of_each_pair_and_of_the_marks_reaches_the_evidence(self):
        # The third review's: quarrel's real answer with one key more in its marks or in a pair, holding a value nested
        # 2,000 deep or the number 1e400, which reads as infinite. Both parts were passed on whole, and Milfoil's catch-all
        # gave the bare error of writing the evidence out: "maximum recursion depth exceeded", or "Out of range float
        # values are not JSON compliant: inf". Each is now rebuilt from the keys read, and the evidence is as without it.
        real = _aeon_run.run(aeon._job(aeon.binding(QUARREL))[0])
        asked = Claim(id="c", statement="it keeps going", parameters={"aeon": QUARREL})
        with self.stand_in(f"sys.stdout.write({json.dumps(real)!r})"):
            plain = milfoil._evaluate_backend("aeon", asked)
        self.assertEqual(plain.status, "inconclusive")
        for where, value in itertools.product(("marks", "pairs"), ("[" * 2_000 + "]" * 2_000, "1e400")):
            answer = copy.deepcopy(real)
            (answer["marks"] if where == "marks" else answer["pairs"][0])["zz"] = "zz-in-place"
            text = json.dumps(answer)
            self.assertEqual(text.count('"zz-in-place"'), 1)
            text = text.replace('"zz-in-place"', value)
            with self.subTest(where=where, value=value[:5]), self.stand_in(f"sys.stdout.write({text!r})"):
                found = milfoil._evaluate_backend("aeon", asked)
                self.assertEqual((found.status, found.details), (plain.status, plain.details))

    def test_a_stop_says_whether_it_was_the_limit_on_computing_or_something_else(self):
        # Before, any kill read as the limit: "AEON was stopped after 120 seconds of computing".
        for code, words in [("os.kill(os.getpid(), signal.SIGKILL)", r"^AEON was stopped by a signal from outside Milfoil "
                             r"\(SIGKILL\) after \d+\.\d seconds of computing. Run the check again$"),
                            ("os.kill(os.getpid(), signal.SIGXCPU)", r"from outside Milfoil \(SIGXCPU\)"),
                            ("resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); os.kill(os.getpid(), signal.SIGSEGV)",
                             r"^AEON broke \(SIGSEGV\) after \d+\.\d seconds of computing, and gave no answer$"),
                            ("os.kill(os.getpid(), signal.SIGTERM)", r"from outside Milfoil \(SIGTERM\)")]:
            with self.subTest(code=code):
                self.stopped(code, words)
        # A process that ignores the first stop is stopped all the same, GRACE seconds later; macOS itself does not.
        message, waited = self.stopped("""
            signal.signal(signal.SIGXCPU, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_CPU, (job["seconds"], job.get("hard", job["seconds"] + 1)))
            while sum(resource.getrusage(resource.RUSAGE_SELF)[:2]) < 8:
                pass
            print(json.dumps({"error": "nobody stopped it"}))
            """, "^AEON was stopped after one second of computing. Draw fewer things", SECONDS=1, GRACE=1)

    def test_only_a_process_that_is_blocked_is_stopped_by_the_clock(self):
        # The review's stand-in slept 25 s and held the desk 25 s: one that blocked for good would hold it for good.
        message, waited = self.stopped('time.sleep(20); print(json.dumps({"error": "woke"}))', "^AEON was blocked for two seconds, "
                                       "neither computing nor waiting to, so it was taken to be stuck and stopped. Run the check "
                                       "again$", IDLE=2)
        self.assertLess(waited, 10)
        # One that computes is never cut short by the clock, however long it takes.
        self.stopped("""
            end = time.monotonic() + 5
            while time.monotonic() < end:
                pass
            print(json.dumps({"error": "computed for five seconds"}))
            """, "^computed for five seconds$", IDLE=2)
        # Nor is one that waits its turn to compute without getting it, as on a busy machine at background priority, where
        # starting Python alone took two minutes. Here the process sleeps, but the desk is told it is waiting to run.
        sleeping = "time.sleep(4); print(json.dumps({'error': 'had its turn'}))"
        with patch.object(aeon, "_usage", lambda pid: (1 << 20, 0.0, True)):
            self.stopped(sleeping, "^had its turn$", IDLE=1)
        with patch.object(aeon, "_usage", lambda pid: (1 << 20, 0.0, False)):
            self.stopped(sleeping, "^AEON was blocked for one second", IDLE=1)

    def test_the_desk_sees_whether_a_process_computes_or_is_blocked(self):
        for code, runnable in [("while True: pass", True), ("import time; time.sleep(30)", False)]:
            with self.subTest(runnable=runnable):
                process = subprocess.Popen([sys.executable, "-c", code])
                try:
                    time.sleep(1.5)
                    seen = [aeon._usage(process.pid) for _ in range(3)]
                finally:
                    process.kill()
                    process.wait()
                self.assertEqual([state for _, _, state in seen], [runnable] * 3)
                self.assertTrue(all(memory > 1 << 20 for memory, _, _ in seen))
                if runnable:
                    self.assertGreater(seen[-1][1], 0)
        self.assertIsNone(aeon._usage(process.pid))

    def test_a_helper_left_holding_the_streams_is_not_waited_for(self):
        # The review's stand-in left a helper holding its streams, and the desk waited 20 s for it. Now the desk stops
        # reading once the process has ended, and whatever is left of its process group goes with it.
        message, waited = self.stopped("""
            helper = os.fork()
            if helper == 0:
                time.sleep(15)
                os._exit(0)
            print(json.dumps({"error": str(helper)}))
            """, r"^\d+$")
        self.assertLess(waited, 10)
        self.gone(message)

    def test_a_helper_left_writing_is_read_no_further_once_the_process_has_ended(self):
        # Issue 201: once the process had ended, its streams were read while more was waiting, but only the answer was
        # capped. A helper left writing to the error stream kept the desk reading for as long as it wrote, and what was
        # left of the process group was stopped only after that. Here each read waits until something is there, as a busy
        # desk finds it, and the helper writes to the error stream for 20 seconds: 64 KB at a time, one byte at a time,
        # or one byte every 50 ms. Read for 16 MB more, one byte at a time held the desk until 16 MB had come, 12 to
        # 20 s (the fourth review's), and one byte every 50 ms for all 20; read for 1 MB more, one byte every 50 ms
        # still held it for all 20. Each stream is now read 16 times more at most, which takes whole all a pipe holds.
        read = os.read

        def waiting(fd, size):
            select.select([fd], [], [], 1)
            return read(fd, size)
        for write in ['os.write(2, b"z" * 65536)', 'os.write(2, b"z")', 'os.write(2, b"z"); time.sleep(0.05)']:
            with self.subTest(write=write), \
                    patch.object(aeon, "os", types.SimpleNamespace(**vars(os) | dict(read=waiting))):
                message, waited = self.stopped(f"""
                    helper = os.fork()
                    if helper == 0:
                        os.close(1)
                        ends = time.monotonic() + 20
                        while time.monotonic() < ends:
                            {write}
                        os._exit(0)
                    time.sleep(0.5)
                    print(json.dumps({{"error": str(helper)}}))
                    """, r"^\d+$")
                self.assertLess(waited, 5)
                self.gone(message)


if __name__ == "__main__":
    unittest.main()
