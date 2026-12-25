"""The worlds a guard review built to break the pyAgrum card, each now a test of what the answer must say: a strength for
what is not drawn that never leaves the truth out, margins only where the redraws hold, the work counted before anything
runs, where a failed fix turns the first step, the shortest threads first, one fix, a tie in waiting, and what comes back
from its process. Each input is made as the review's own probe made it."""

from contextlib import contextmanager
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

from formalgen.solvers import pyagrum as engine
from formalgen.solvers import _pyagrum_run as work

sys.path.insert(0, str(Path(__file__).parent))
from test_pyagrum import ask, refused, simple  # noqa: E402
from test_pyagrum_questions import berkeley, boiler, car, oak, stones, ticket, whickham, wifi  # noqa: E402


# ---------------------------------------------------------------- the review's inputs

def strength_world():
    """strength2.json: u makes x yes 0.9 against 0.45 and y yes 0.4 against 0.2, and x does nothing to y. A million people,
    counted exactly as the chances say. The review's strength was the one number 2, which is now refused; here it is 2 for
    each part."""
    joint = {}
    for u, x, y in product((0, 1), repeat=3):
        px, py = (Fraction(9, 20), Fraction(9, 10))[u], (Fraction(1, 5), Fraction(2, 5))[u]
        joint[x, y] = joint.get((x, y), 0) + Fraction(1, 2) * (px if x else 1 - px) * (py if y else 1 - py)
    return {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
            "hidden": {"u": {"affects": ["x", "y"], "strength": {"common": 2, "changes": 2}}},
            "counts": [{"x": ("no", "yes")[x], "y": ("no", "yes")[y], "n": int(joint[x, y] * 1_000_000)} for x, y in sorted(joint)],
            "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}


def two_hidden():
    """two_hidden.py: two hidden causes, each doubling the chance of x and of y, and x doing nothing to y. Its chances, and
    the binding the review sent, each cause with its strength of 2, here 2 for each part."""
    chances = {}
    for u1, u2 in product((0, 1), repeat=2):
        chances[u1, u2] = (Fraction(1, 5) * 2 ** (u1 + u2), Fraction(1, 10) * 2 ** (u1 + u2))
    joint = {}
    for (px, py), x, y in product(chances.values(), (0, 1), (0, 1)):
        joint[x, y] = joint.get((x, y), 0) + Fraction(1, 4) * (px if x else 1 - px) * (py if y else 1 - py)
    return chances, {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
                     "hidden": {name: {"affects": ["x", "y"], "strength": {"common": 2, "changes": 2}} for name in ("u1", "u2")},
                     "counts": [{"x": ("no", "yes")[x], "y": ("no", "yes")[y], "n": int(joint[x, y] * 10**6)} for x, y in sorted(joint)],
                     "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}


def worlds(seed, n):
    """dv_search.py's worlds: one hidden cause u of x and of y, every chance drawn at random. For each: at most how many
    times as common each level of u is among x yes as among x no, once one way only and once either way round; at most how
    many times u changes the chance of y; the two chances as seen; and the two true ones, had everybody been put in each."""
    rng = random.Random(seed)
    for _ in range(n):
        pi, a, b = rng.random(), rng.random(), rng.random()
        y = {(x, u): rng.random() for x in (0, 1) for u in (0, 1)}
        px1 = pi * a + (1 - pi) * b
        if not 0.01 < px1 < 0.99:
            continue
        pu1, pu0 = pi * a / px1, pi * (1 - a) / (1 - px1)
        if not (0 < pu0 < 1 and 0 < pu1 < 1):
            continue
        one_way = max(pu1 / pu0, (1 - pu1) / (1 - pu0))
        yield dict(one_way=one_way, common=max(one_way, pu0 / pu1, (1 - pu0) / (1 - pu1)),
                   changes=max(max(y[x, 1] / y[x, 0], y[x, 0] / y[x, 1]) for x in (0, 1)), px1=px1,
                   seen=(pu1 * y[1, 1] + (1 - pu1) * y[1, 0], pu0 * y[0, 1] + (1 - pu0) * y[0, 0]),
                   true=(pi * y[1, 1] + (1 - pi) * y[1, 0], pi * y[0, 1] + (1 - pi) * y[0, 0]))


def worst_world(claim):
    """The world dv_search.py found worst for the old bound, given as its chances: the old answer put the difference at
    -0.695 to -0.629 points of a share where the truth is -0.815. Its strength, rounded up, in the terms the binding asks."""
    pi, a, b = 0.13128900146743017, 0.2512195986962763, 0.8669521001936692
    y = {(0, 0): 0.982791985948493, (0, 1): 0.5418610738033017, (1, 0): 0.11454533256673605, (1, 1): 0.082613169047009}
    px1 = pi * a + (1 - pi) * b
    pu1, pu0 = pi * a / px1, pi * (1 - a) / (1 - px1)
    p1, p0 = pu1 * y[1, 1] + (1 - pu1) * y[1, 0], pu0 * y[0, 1] + (1 - pu0) * y[0, 0]
    common = max(pu1 / pu0, (1 - pu1) / (1 - pu0), pu0 / pu1, (1 - pu0) / (1 - pu1))
    changes = max(max(y[x, 1] / y[x, 0], y[x, 0] / y[x, 1]) for x in (0, 1))
    true = (pi * y[1, 1] + (1 - pi) * y[1, 0], pi * y[0, 1] + (1 - pi) * y[0, 0])

    def row(p):
        return {"no": round(1 - round(p, 6), 6), "yes": round(p, 6)}

    binding = {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
               "hidden": {"u": {"affects": ["x", "y"], "strength": {"common": math.ceil(common * 100) / 100,
                                                                     "changes": math.ceil(changes * 100) / 100}}},
               "chances": [{"of": "x", "chances": row(px1)}, {"of": "y", "given": {"x": "yes"}, "chances": row(p1)},
                           {"of": "y", "given": {"x": "no"}, "chances": row(p0)}],
               "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": claim}}
    return true, binding


def sparse_effect():
    """sparse.py: 24 people, in each of 12 groups of z one with x yes, who had y yes, and one with x no, who did not."""
    groups = [f"g{i}" for i in range(12)]
    return {"things": {"z": groups, "x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["z -> x", "z -> y", "x -> y"],
            "counts": [{"z": z, "x": x, "y": y, "n": int((x == "yes") == (y == "yes"))} for z in groups for x in ("no", "yes")
                       for y in ("no", "yes")],
            "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0.5]}}


def sparse_groups():
    """sparse2.py: one person in each group of z, w and x, 288 people, and y a coin toss: x does nothing to y. The fair
    difference by hand is the mean of the 144 differences within groups."""
    zs, ws = [f"z{i}" for i in range(12)], [f"w{i}" for i in range(12)]

    def made(seed):
        rng, rows, gaps = random.Random(seed), [], []
        for z, w in product(zs, ws):
            ys = {x: rng.random() < 0.5 for x in ("no", "yes")}
            gaps.append(ys["yes"] - ys["no"])
            rows += [{"z": z, "w": w, "x": x, "y": y, "n": int(ys[x] == (y == "yes"))} for x in ("no", "yes") for y in ("no", "yes")]
        return gaps, {"things": {"z": zs, "w": ws, "x": ["no", "yes"], "y": ["no", "yes"]},
                      "arrows": ["z -> x", "z -> y", "w -> x", "w -> y", "x -> y"], "counts": rows,
                      "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}

    return made(next(seed for seed in range(1000) if 0.10 <= sum(made(seed)[0]) / 144 <= 0.13))


def sparse_records():
    """sparse_diag.py: 13 records, one for each of 12 faults and one more for f0, with what two signs showed."""
    faults = [f"f{i}" for i in range(12)]
    seen = {("f0", "yes", "no"): 2, **{(f, "no", "yes" if i % 2 else "no"): 1 for i, f in enumerate(faults) if i}}
    return {"things": {"fault": faults, "k0": ["no", "yes"], "k1": ["no", "yes"]}, "arrows": ["fault -> k0", "fault -> k1"],
            "counts": [{"fault": f, "k0": a, "k1": b, "n": seen.get((f, a, b), 0)} for f, a, b in product(faults, ("no", "yes"), ("no", "yes"))],
            "diagnose": {"cause": "fault", "seen": {"k0": "yes"}, "checks": {"k1": 5},
                         "fixes": {"reset": {"takes": 5, "works": {f: 0.5 for f in faults}},
                                   "replace": {"takes": 20, "works": {f: 1 for f in faults}}},
                         "if_it_fails": 30, "unit": "minutes", "claim": ["f0", ">", 0.9]}}


def big_diagnosis(ranges):
    """make_diag.py: a cause with 12 states, 8 checks, 8 fixes, about 200,000 records, and the first `ranges` of 6 ranges.
    Within every size limit the card checks."""
    rng = random.Random(7)
    causes = [f"c{i}" for i in range(12)]
    things = {"f": causes, **{f"k{k}": [chr(97 + j) for j in range(4 if k in (0, 1, 2, 5, 6) else 2)] for k in range(8)}}
    counted = ["f", "k0", "k1", "k2", "k3", "k4"]
    arrows = [f"f -> k{k}" for k in range(8)] + ["k0 -> k1", "k1 -> k2", "k2 -> k3", "k3 -> k4", "k0 -> k5", "k5 -> k6", "k6 -> k7"]
    parents = {name: sorted(a for a, b in (arrow.split(" -> ") for arrow in arrows) if b == name) for name in things}
    tables = {}
    for name in things:
        tables[name] = {}
        for combo in product(*(things[p] for p in parents[name])):
            weights = [rng.uniform(0.5, 2.0) for _ in things[name]]
            tables[name][combo] = [w / sum(weights) for w in weights]
    rows = []
    for combo in product(*(things[n] for n in counted)):
        at, p = dict(zip(counted, combo)), 1.0
        for n in counted:
            p *= tables[n][tuple(at[q] for q in parents[n])][things[n].index(at[n])]
        rows.append({**at, "n": max(1, round(200_000 * p))})
    chances = []
    for name in ("k5", "k6", "k7"):
        for combo, ps in tables[name].items():
            shown = [round(p, 3) for p in ps]
            shown[-1] = round(1 - sum(shown[:-1]), 3)
            chances.append({"of": name, "given": dict(zip(parents[name], combo)), "chances": dict(zip(things[name], shown))})
    checks = {f"k{k}": 1 + k for k in range(8)}
    fixes = {f"fix {i}": {"takes": 5 + 3 * i, "works": {c: 0.95 if j % 8 == i else 0.05 for j, c in enumerate(causes)}} for i in range(8)}
    for where, key in [("checks", "k0"), ("checks", "k1"), ("checks", "k2"), ("fixes", "fix 0"), ("fixes", "fix 1"), ("checks", "k3")][:ranges]:
        if where == "checks":
            checks[key] = {"low": checks[key] * 0.5, "high": checks[key] * 2}
        else:
            fixes[key]["takes"] = {"low": fixes[key]["takes"] * 0.5, "high": fixes[key]["takes"] * 2}
    return {"things": things, "arrows": arrows, "counts": rows, "chances": chances,
            "diagnose": {"cause": "f", "checks": checks, "fixes": fixes, "if_it_fails": 30, "unit": "minutes", "claim": ["c0", ">", 0.05]}}


def unseen(ranges):
    """make_unseen.py: an effect over 82,944 combinations. Nobody was counted with x past its first two states, which
    changes nothing, nor with x s0 and z s11, which leaves the fair comparison unknown. The first `ranges` of 12 rows of
    stated chances hold a range."""
    states = [f"s{i}" for i in range(12)]
    rows = [{"x": states[x], "z": states[z], "y": states[y], "n": 0 if x >= 2 or x == 0 and z == 11 else 3 + (x * 7 + z * 3 + y) % 5}
            for x, z, y in product(range(12), repeat=3)]
    chances = []
    for x in range(12):
        row = {s: round(1 / 12, 6) for s in states}
        row[states[-1]] = round(1 - sum(list(row.values())[:-1]), 6)
        if x < ranges:
            row[states[0]] = {"low": 0.05, "high": 0.12, "best": row[states[0]]}
        chances.append({"of": "w", "given": {"x": states[x]}, "chances": row})
    chances += [{"of": "v", "given": {"x": states[x]}, "chances": {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}} for x in range(12)]
    return {"things": {"x": states, "z": states, "y": states, "w": states, "v": ["a", "b", "c", "d"]},
            "arrows": ["z -> x", "z -> y", "x -> y", "x -> w", "x -> v"], "counts": rows, "chances": chances,
            "effect": {"of": "x", "doing": "s0", "instead": "s1", "on": "y", "outcome": "s3", "claim": [">", 0]}}


def hidden_check(fails=30):
    """flips_hidden.json: checking k0 first pays only while a failed fix costs between about 67 and 229 minutes."""
    signs = {"k0": (0.23, 0.34, 0.94), "k1": (0.75, 0.36, 0.24), "k2": (0.66, 0.8, 0.89)}
    return {"things": {"f": ["a", "b", "c"], "k0": ["no", "yes"], "k1": ["no", "yes"], "k2": ["no", "yes"]},
            "arrows": ["f -> k0", "f -> k1", "f -> k2"],
            "chances": [{"of": "f", "chances": {"a": 0.419, "b": 0.087, "c": 0.494}},
                        *({"of": k, "given": {"f": f}, "chances": {"no": round(1 - p, 2), "yes": p}} for k, ps in signs.items()
                          for f, p in zip("abc", ps))],
            "diagnose": {"cause": "f", "checks": {"k0": 3, "k1": 1, "k2": 2},
                         "fixes": {"fix 0": {"takes": 40, "works": {"a": 0.9, "b": 1, "c": 0.1}},
                                   "fix 1": {"takes": 2, "works": {"a": 0, "b": 0, "c": 0.1}},
                                   "fix 2": {"takes": 5, "works": {"a": 0.1, "b": 1, "c": 0.1}}},
                         "if_it_fails": fails, "unit": "minutes", "claim": ["a", ">", 0.5]}}


def first_by_hand(binding, fails):
    """The first step by plain enumeration: (a check to do first, None) where one pays for itself, else (None, the fix to
    make at once). Of two that cost the same, the first by name."""
    ask, states, rows = binding["diagnose"], binding["things"]["f"], binding["chances"]
    prior = rows[0]["chances"]

    def sign(check, state, answer):
        return next(row["chances"][answer] for row in rows if row["of"] == check and row["given"]["f"] == state)

    def at_once(belief):
        costs = {name: sum(belief[s] * (fix["takes"] + (1 - fix["works"][s]) * fails) for s in states)
                 for name, fix in sorted(ask["fixes"].items())}
        return min((cost, name) for name, cost in costs.items())

    now, fix = at_once(prior)
    first = {}
    for check, price in sorted(ask["checks"].items()):
        first[check] = price
        for answer in ("no", "yes"):
            joint = {s: prior[s] * sign(check, s, answer) for s in states}
            first[check] += sum(joint.values()) * at_once({s: j / sum(joint.values()) for s, j in joint.items()})[0]
    best = min(first, key=lambda check: (first[check], check))
    return (best, None) if first[best] < now - 1e-9 * now else (None, fix)


def dense_threads():
    """make_threads.py: 12 things joined by 30 arrows drawn at random, and 4 hidden causes of 6 things each."""
    rng, names, edges = random.Random(1), [f"t{i:02d}" for i in range(12)], set()
    while len(edges) < 30:
        i, j = sorted(rng.sample(range(12), 2))
        edges.add((names[i], names[j]))
    hidden = {f"h{k}": sorted(rng.sample(names, 6)) for k in range(4)}
    parents = {n: sorted(a for a, b in edges if b == n) for n in names}
    stated, chances = random.Random(9), []
    for n in names:
        for combo in product(("a", "b"), repeat=len(parents[n])):
            p = round(stated.uniform(0.1, 0.9), 2)
            chances.append({"of": n, "chances": {"a": round(1 - p, 2), "b": p}} | ({"given": dict(zip(parents[n], combo))} if parents[n] else {}))
    return {"things": {n: ["a", "b"] for n in names}, "arrows": [f"{a} -> {b}" for a, b in sorted(edges)], "hidden": hidden,
            "chances": chances, "effect": {"of": "t00", "doing": "b", "instead": "a", "on": "t11", "outcome": "b", "claim": [">", 0]}}


def tie(after):
    """tie_wait.py: buying the ticket now costs exactly what waiting a week does on average."""
    return {"wait": {"act": "buy the ticket", "risk": "it sells out", "periods": ["week 1", "week 2"], "act_cost": [80, 60],
                     "chance": [0.5, 0.0], "wrong_cost": 100, "gain": 0, "after": after, "unit": "euros", "claim": [">", 0]}}


@contextmanager
def child(source):
    """Run `source` in place of pyAgrum's own process, with everything about how it is run kept."""
    with tempfile.TemporaryDirectory() as box, patch.object(engine, "__file__", str(Path(box, "pyagrum.py"))):
        Path(box, "_pyagrum_run.py").write_text(source, encoding="utf-8")
        yield


# ---------------------------------------------------------------- the tests

class Strength(unittest.TestCase):
    """Must fix 1. A strength is asked in the E-value's own terms, as one strength for everything not drawn, and bounds the
    ratio of the two chances, Ding and VanderWeele's bound. The truth is inside in every world the review tried. It is two
    numbers, never one, and the sentence states both."""

    def test_the_review_s_world_with_its_strength_in_those_terms_holds_the_truth(self):
        # Each level of u is at most 4.33 times as common among x yes as among x no, the other way round included, and
        # changes the chance of y 2-fold. Read as "makes x twice as likely", the review's 2 was no bound on the first.
        common = max(Fraction(2, 3) / Fraction(2, 13), Fraction(11, 13) / Fraction(1, 3))
        self.assertEqual(common, Fraction(13, 3))
        binding = strength_world()
        binding["hidden"]["u"]["strength"] = {"common": 4.34, "changes": 2}
        found = ask(binding)
        low, high = found.details["bounded"]
        self.assertTrue(low < 1 < high, found.details["bounded"])  # x does nothing to y: the true ratio is 1.
        self.assertTrue(found.details["room"][0] < 0 < found.details["room"][1])  # And the true difference 0.
        self.assertEqual(found.status, "inconclusive")
        # A million people put both ends of the margin at 10 points, said once.
        self.assertEqual([engine._points(end) for end in found.details["margins"]["fair"]], ["10", "10"])
        self.assertIn("so that is already the fair comparison: 10 points higher for those with x yes (10 in 95% of 1,000 redraws "
                      "of the counts).", found.details["says"])
        self.assertIn("If everything not drawn were at most 4.3 times as common among those with x yes as among those with x no, "
                      "or the other way round, and changed the chance that they had y yes at most 2-fold, that chance would be from "
                      "0.88 to 2.4 times as high among those with x yes as among those with x no, so it could be the same.",
                      found.details["says"])

    def test_one_number_is_refused_with_the_two_it_hides_and_what_each_means(self):
        # The review sent the one number 2. Read as both parts, it hid two assumptions, and the first was false of the world.
        for sent in (2, [4.34, 2], {"common": 4.34}, {"common": 4.34, "changes": 2, "fitness": 2}, "strong"):
            binding = strength_world()
            binding["hidden"]["u"]["strength"] = sent
            refused(self, binding, 'The strength of u is two numbers, as {"common":3,"changes":2}: common is at most how many '
                    "times as common everything not drawn is among those with x yes as among those with x no, or the other way "
                    "round, and changes is at most how many times it changes the chance that they had y yes, each from 1.01 to "
                    "100. One number would hide two separate assumptions, and a reader should be able to judge each on its own")
        self.assertIn('as two numbers, never one, from 1.01 to 100: "fitness":{"affects":["exercises","died"],"strength":'
                      '{"common":3,"changes":2}}, common at most how many times as common it is among doing as among instead, or '
                      "the other way round, and changes how many times it changes the chance of outcome.", engine.FORMAT)
        self.assertIn("A strength is two guesses, asked apart: how much more common it is in one group, and how much it changes "
                      "the outcome.", engine.GUIDE)

    def test_a_bound_whose_two_ends_read_the_same_is_said_once(self):
        binding = {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
                   "hidden": {"u": {"affects": ["x", "y"], "strength": {"common": 1.01, "changes": 1.01}}},
                   "chances": [{"of": "x", "chances": {"no": 0.5, "yes": 0.5}},
                               {"of": "y", "given": {"x": "yes"}, "chances": {"no": 0.6, "yes": 0.4}},
                               {"of": "y", "given": {"x": "no"}, "chances": {"no": 0.8, "yes": 0.2}}],
                   "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}
        found = ask(binding)
        low, high = found.details["bounded"]
        self.assertAlmostEqual(low, 2 / work.factor(1.01, 1.01), places=4)  # 1.9998 and 2.0002: both 2.
        self.assertAlmostEqual(high, 2 * work.factor(1.01, 1.01), places=4)
        self.assertIn("that chance would be 2 times as high among those with x yes as among those with x no.", found.details["says"])
        self.assertEqual(found.status, "supported")

    def test_several_hidden_strengths_are_refused_and_one_for_them_together_holds_the_truth(self):
        chances, binding = two_hidden()
        refused(self, binding, "u1 and u2 each give a strength", "Give one, on one hidden cause, for everything not drawn",
                "the largest of them is no bound")
        # Together the two are one cause of four levels: at most 4.89 times as common, either way, and 4 times the chance.
        x_yes = sum(Fraction(1, 4) * px for px, _ in chances.values())
        among = {u: (Fraction(1, 4) * px / x_yes, Fraction(1, 4) * (1 - px) / (1 - x_yes)) for u, (px, _) in chances.items()}
        common = max(max(yes / no, no / yes) for yes, no in among.values())
        changes = max(py for _, py in chances.values()) / min(py for _, py in chances.values())
        self.assertEqual((common, changes), (Fraction(44, 9), 4))
        p1 = sum(yes * py for (yes, _), (_, py) in zip(among.values(), chances.values()))
        p0 = sum(no * py for (_, no), (_, py) in zip(among.values(), chances.values()))
        low, high = work.bounded([float(p1 / p0)], 4.89, 4)
        self.assertTrue(low < 1 < high, (low, high))
        low, high = work.bounded([float(p1 / p0)], 2, 2)  # Either cause's own strength leaves the truth out.
        self.assertGreater(low, 1)

    def test_in_the_review_s_random_worlds_the_truth_is_always_inside(self):
        tried, missed, one_way = 0, [], 0
        for world in worlds(1, 100_000):
            common, changes = (max(1.01, math.ceil(world[key] * 100) / 100) for key in ("common", "changes"))
            if common > 100 or changes > 100:  # Past what the binding takes.
                continue
            tried += 1
            (p1, p0), (t1, t0) = world["seen"], world["true"]
            low, high = work.bounded([p1 / p0], common, changes)
            if not (low * (1 - 1e-12) <= t1 / t0 <= high * (1 + 1e-12)
                    and min(0, low - 1) - 1e-12 <= t1 - t0 <= max(0, 1 - 1 / high) + 1e-12):
                missed.append(world)
            if world["one_way"] <= 2 and world["changes"] <= 2:  # Read one way only, as the review read it.
                low, high = work.bounded([p1 / p0], 2, 2)
                one_way += not low * (1 - 1e-12) <= t1 / t0 <= high * (1 + 1e-12)
        self.assertGreater(tried, 50_000)
        self.assertEqual(missed, [])
        self.assertGreater(one_way, 0)  # Why the binding says "or the other way round".

    def test_the_world_worst_for_the_old_bound_is_inside_and_decided_only_where_it_must_be(self):
        (t1, t0), binding = worst_world([">", -0.7])
        found = ask(binding)
        low, high = found.details["bounded"]
        self.assertTrue(low < t1 / t0 < high, (found.details["bounded"], t1 / t0))
        self.assertTrue(found.details["room"][0] < t1 - t0 < found.details["room"][1], (found.details["room"], t1 - t0))
        self.assertEqual(found.status, "inconclusive")  # It is -0.815, so above -0.7 is wrong; only with the chance left free is that seen.
        self.assertIn("That bounds only the ratio: how many points apart they are also depends on the chance among those with x no, "
                      "which such a cause could move too.", found.details["says"])
        _, binding = worst_world(["<", 0])
        self.assertEqual(ask(binding).status, "supported")  # Against 0 the ratio decides: below 1 throughout.


class Margins(unittest.TestCase):
    """Must fix 2. From counts, an answer rests on its margins only where at least 950 of the 1,000 redraws kept somebody in
    every group it needs. Otherwise it is inconclusive, says why, and says how many redraws were used."""

    def few(self, found):
        used = found.details["margins"]["used"]
        self.assertLess(used, 950)
        self.assertEqual(found.status, "inconclusive")
        self.assertIn(f"Too few were counted in some groups to say how sure this is: only {used:,} of the 1,000 redraws of the "
                      "counts kept somebody in every group the answer needs.", found.details["says"])
        self.assertIn(f"Margins come from redrawing the counts 1,000 times, of which {used:,} kept somebody in every group the "
                      "answer needs and were used.", found.limitations[1])
        self.assertNotIn("in 95% of", found.details["says"])
        if found.details["question"] == "effect":  # The form gives no margin either, and says how many redraws were used.
            self.assertTrue(found.details["shows"]["few"])
            self.assertIsNone(found.details["shows"]["margins"])
            self.assertEqual(found.details["shows"]["redraws"], used)

    def test_one_person_in_each_group_leaves_the_effect_undecided(self):
        gaps, binding = sparse_groups()
        found = ask(binding)
        self.few(found)
        self.assertAlmostEqual(found.details["difference"], sum(gaps) / 144, places=5)  # 11 points, by hand.
        spread = 1.96 * (sum((g - sum(gaps) / 144) ** 2 for g in gaps) / 143) ** 0.5 / 12
        self.assertLess(sum(gaps) / 144 - spread, 0)  # By hand its 95% margin reaches below 0: it was never "supported".

    def test_twenty_four_people_never_make_a_margin(self):
        self.few(ask(sparse_effect()))

    def test_a_diagnosis_from_thirteen_records_is_undecided(self):
        found = ask(sparse_records())
        self.few(found)
        self.assertEqual(found.details["belief"]["f0"], 1.0)

    def test_where_most_redraws_keep_every_group_the_margins_stand(self):
        found = ask(whickham())
        self.assertEqual(found.details["margins"]["used"], 1000)
        self.assertFalse(found.details["shows"]["few"])
        self.assertIn("in 95% of 1,000 redraws of the counts", found.details["says"])

    def test_two_ends_that_read_the_same_are_said_once(self):
        said = {((0.1007, 0.1044), 0.1026): " (10 in 95% of 1,000 redraws of the counts)",
                ((-0.1044, -0.1007), -0.1026): " (10 in 95% of 1,000 redraws of the counts)",
                ((-0.0004, 0.0004), 0.0002): " (no different in 95% of 1,000 redraws of the counts)",
                ((0.093, 0.117), 0.1): " (9.3 to 12 in 95% of 1,000 redraws of the counts)",
                ((-0.0099, 0.12), 0.044): " (from 1 point lower to 12 points higher in 95% of 1,000 redraws of the counts)"}
        for (span, gap), words in said.items():
            self.assertEqual(engine._margin(span, gap, 1000), words)


class Work(unittest.TestCase):
    """Must fix 3. The work is counted when the binding is checked, before anything runs, and a question past one fixed
    budget is refused with what to cut. The 300 seconds only catch faults."""

    def test_the_review_s_largest_diagnoses_are_refused_with_what_to_cut(self):
        refused(self, big_diagnosis(6), "times the most work one question may take", "redrawing the counts 1,000 times",
                "give chances worked out from the counts instead of the counts", "settle some ranges on one number")
        refused(self, big_diagnosis(0), "times the most work one question may take", "redrawing the counts 1,000 times",
                "or fewer checks or fixes")

    def test_the_review_s_largest_effect_is_counted_and_answered(self):
        job = engine.check(unseen(6))
        self.assertLessEqual(job["work"]["steps"], engine.WORK)
        self.assertGreater(job["work"]["parts"]["ranges"], job["work"]["parts"]["redraws"])  # 729 corners of a large model.
        found = ask(unseen(6))
        self.assertEqual(found.status, "inconclusive")
        self.assertEqual(found.details["work"], job["work"])

    def test_each_person_drawn_again_is_counted(self):
        crowd = simple()
        crowd["counts"][0]["n"] = 999_930  # A million people, against the 100 of the same question.
        more = engine.check(crowd)["work"]["parts"]["redraws"] - engine.check(simple())["work"]["parts"]["redraws"]
        self.assertEqual(more, work.REDRAWS * (1_000_000 - 100))

    def test_every_question_the_tests_ask_is_inside_the_budget(self):
        for binding in (whickham(), stones(), berkeley(), oak(), wifi(), car(), boiler(), ticket(), hidden_check(), sparse_groups()[1],
                        dense_threads(), unseen(0), strength_world()):
            self.assertLessEqual(engine.check(binding)["work"]["steps"], engine.WORK)


class Turns(unittest.TestCase):
    """Must fix 4. Where a failed fix turns the first step, the first step is the check and the fix together, tried on a
    counted grid each side of the cost given and halved toward the first change; only what was tried is said."""

    def test_a_check_that_pays_only_between_two_costs_is_found(self):
        found = ask(hidden_check())
        flips = found.details["flips"]
        self.assertEqual([(f["side"], f["first"], f["fix"]) for f in flips], [("under", None, "fix 1"), ("over", "k0", "fix 2")])
        under, over = (30 * flip["scale"] for flip in flips)
        self.assertAlmostEqual(under, 23.27, delta=0.01)
        self.assertAlmostEqual(over, 67.18, delta=0.01)
        binding = hidden_check()
        for fails, step in ((under * 0.999, (None, "fix 1")), (under * 1.001, (None, "fix 2")), (30, (None, "fix 2")),
                            (66, (None, "fix 2")), (over * 0.999, (None, "fix 2")), (over * 1.001, ("k0", None)),
                            (67.5, ("k0", None)), (150, ("k0", None)), (300, (None, "fix 0"))):
            self.assertEqual(first_by_hand(binding, fails), step, fails)
        self.assertIn("That stays best at every cost tried for a fix that does not work, from 23.3 minutes to 67.2 minutes on "
                      "top: with less, fix 1 at once; with more, check k0 first.", found.details["says"])

    def test_from_inside_that_window_both_ends_are_found_by_hand(self):
        found = ask(hidden_check(69))
        self.assertEqual(found.details["first"], "k0")
        under, over = (69 * flip["scale"] for flip in found.details["flips"])
        binding = hidden_check(69)
        self.assertEqual((first_by_hand(binding, under * 0.999), first_by_hand(binding, under * 1.001)), ((None, "fix 2"), ("k0", None)))
        self.assertEqual((first_by_hand(binding, over * 0.999), first_by_hand(binding, over * 1.001)), (("k0", None), (None, "fix 0")))
        self.assertIn("Checking k0 first stays best at every cost tried for a fix that does not work, from 67.2 minutes to 229 "
                      "minutes on top: with less, fix 2 at once; with more, fix 0 at once.", found.details["says"])

    def test_where_nothing_turns_only_what_was_tried_is_said(self):
        binding = hidden_check()
        binding["diagnose"]["fixes"] = {"mend": {"takes": 1, "works": {"a": 1, "b": 1, "c": 1}},
                                        "try": {"takes": 2, "works": {"a": 0.5, "b": 0.5, "c": 0.5}}}
        found = ask(binding)
        self.assertEqual(found.details["flips"], [])
        self.assertIn("That stays best at every cost tried for a fix that does not work, from nothing to 300 minutes on top.",
                      found.details["says"])

    def test_two_turns_that_read_as_one_cost_are_said_once(self):
        flips = [dict(side="under", scale=0.9996, first="cable", fix=None), dict(side="over", scale=1.0004, first=None, fix="reset")]
        self.assertEqual(engine._turns({"if_it_fails": 60, "unit": "minutes"}, "router", flips, str),
                         "Checking router first stays best for a fix that does not work only at 60 minutes on top: with less, "
                         "check cable first; with more, reset at once.")

    def test_a_turn_at_the_cost_given_is_said_as_the_tie_it_is(self):
        found = ask(sparse_records())  # Replacing takes 20 minutes; resetting 5, and half the time 30 more: 20 too.
        self.assertIn("That stays best at every cost tried for a fix that does not work, from 30 minutes to 300 minutes on top, "
                      "the most tried; with less, reset at once. At the 30 minutes given, reset at once costs as much.",
                      found.details["says"])


class Threads(unittest.TestCase):
    """Must fix 5. The walk along the drawing goes shortest first, so the direct arrow and the short paths are always in,
    and where it is cut short the form and the sentence say so."""

    def edges(self, binding):
        return (sorted(tuple(arrow.split(" -> ")) for arrow in binding["arrows"])
                + [(h, c) for h, affects in sorted(binding["hidden"].items()) for c in affects])

    def by_hand(self, edges, x, y):
        """Every arrow on a path from x to y with no arrows meeting head to head, by plain enumeration of every path: with
        nothing held equal, just those paths link them. 'causal' where the path runs along the arrows from x."""
        near, taut = {}, {}
        for a, b in edges:
            near.setdefault(a, []).append((b, 1))
            near.setdefault(b, []).append((a, -1))

        def walk(path, ways):
            for nxt, way in near.get(path[-1], []):
                if nxt in path or ways and ways[-1] == 1 and way == -1:
                    continue
                if nxt != y:
                    walk(path + [nxt], ways + [way])
                    continue
                for (a, b), along in zip(zip(path + [y], path[1:] + [y]), ways + [way]):
                    arrow = (a, b) if along == 1 else (b, a)
                    taut[arrow] = "causal" if all(w == 1 for w in ways + [way]) or taut.get(arrow) == "causal" else "link"

        walk([x], [])
        return sorted([a, b, kind] for (a, b), kind in taut.items())

    def test_the_dense_drawing_draws_every_thread_and_the_direct_arrow(self):
        binding = dense_threads()
        everything = self.by_hand(self.edges(binding), "t00", "t11")
        self.assertEqual(len(everything), 26)
        threads = ask(binding).details["shows"]["threads"]
        self.assertEqual(threads["seen"], everything)
        self.assertIn(["t00", "t11", "causal"], threads["seen"])
        self.assertFalse(threads["cut_short"])

    def test_a_walk_cut_short_keeps_the_shortest_and_says_so(self):
        binding = dense_threads()
        edges = self.edges(binding)
        with patch.object(work, "PATHS", 10**6), patch.object(work, "STEPS", 10**8):
            every, _ = work._paths(edges, "t00", "t11")
        with patch.object(work, "PATHS", 3):
            some, cut = work._paths(edges, "t00", "t11")
            job = engine.check(binding)
            got = json.loads(json.dumps(work.solve(json.loads(json.dumps(job)))))
        self.assertTrue(cut)
        self.assertEqual(sorted(len(p["path"]) for p in some), sorted(len(p["path"]) for p in every)[:3])
        self.assertEqual(some[0]["path"], ["t00", "t11"])
        _, _, details, shows, _ = engine._effect_evidence(job, got)
        self.assertTrue(shows["threads"]["cut_short"])
        self.assertIn(["t00", "t11", "causal"], shows["threads"]["seen"])
        self.assertTrue(details["says"].endswith("The drawing links t00 and t11 in too many ways to follow them all, so only the "
                                                 "shortest are drawn."), details["says"])
        self.assertTrue(all("cut_short" in pull for pull in got["pulls"]))


class OneFix(unittest.TestCase):
    """Then 6. One fix is answered directly: there is nothing to choose, and no check can change what you do."""

    def test_one_fix_costs_what_plain_arithmetic_says(self):
        binding = wifi()
        binding["diagnose"]["fixes"] = {"change the channel": binding["diagnose"]["fixes"]["change the channel"]}
        found = ask(binding)
        prior = binding["chances"][0]["chances"]
        fix = binding["diagnose"]["fixes"]["change the channel"]
        cost = sum(p * (fix["takes"] + (1 - fix["works"][fault]) * 180) for fault, p in prior.items())
        self.assertEqual(found.status, "supported")
        self.assertEqual(found.details["now"], {"cost": float(f"{cost:.6g}"), "fix": "change the channel"})
        self.assertEqual((found.details["first"], found.details["flips"]), (None, []))
        self.assertTrue(all(row["changes_nothing"] for row in found.details["checks"].values()))
        self.assertIn("No check pays for itself: change the channel at once, 127 minutes on average.", found.details["says"])
        self.assertNotIn("stays best", found.details["says"])


class Tie(unittest.TestCase):
    """Then 7. Where acting now and waiting cost the same, that is said once, from where the best plan is worked out, and no
    turn is reported at the numbers as given."""

    def test_a_tie_never_turns_at_the_numbers_given(self):
        found = ask(tie("act anyway"))
        self.assertEqual((found.details["plans"], found.details["plan"], found.details["flips"]), ([80.0, 80.0, 80.0], ["act"], []))
        self.assertEqual(found.details["says"], "Best to buy the ticket now: 80 euros on average, against 80 euros at best by waiting.")

    def test_what_it_turns_to_comes_from_the_best_plan(self):
        found = ask(tie("nothing"))
        self.assertEqual(found.details["plan"], ["wait", "wait"])
        self.assertTrue(all(abs(flip["scale"] - 1) > 1e-6 for flip in found.details["flips"]))
        # Three turns are as near, at 0.625 and 1.6 times: the first by name is said, whatever the last bits of each.
        self.assertEqual(sorted(round(max(f["scale"], 1 / f["scale"]), 6) for f in found.details["flips"]), [1.6, 1.6, 1.6])
        self.assertIn("It turns to acting now if the cost of acting were 0.63 times what it is in every period.", found.details["says"])


class Process(unittest.TestCase):
    """Smaller a, b and f. What the process writes is read only so far, an answer must be an object, and a stop at its own
    limit is told from a stop from outside."""

    def test_what_the_process_writes_is_read_only_so_far(self):
        with child("import sys; sys.stdin.read(); sys.stdout.write('x' * (4 << 20))"), patch.object(engine, "READ", 1 << 20, create=True):
            found = ask(simple())
        self.assertEqual(found.details["reason"], "pyAgrum wrote more than 1 MB and was stopped")
        with child("import json, sys; sys.stdin.read(); print(json.dumps({'error': 'y ' * 200_000}))"):
            found = ask(simple())
        self.assertEqual((found.status, len(found.details["reason"])), ("error", 1000))

    def test_an_answer_that_is_not_an_object_is_no_answer(self):
        with child("import sys; sys.stdin.read(); print('[]')"):
            found = ask(simple())
        self.assertEqual((found.status, found.details["reason"]), ("error", "pyAgrum gave back no answer"))

    def test_a_stop_from_outside_is_told_from_its_own_limit(self):
        for name in ("SIGKILL", "SIGTERM"):
            with child(f"import os, signal, sys; sys.stdin.read(); os.kill(os.getpid(), signal.{name})"):
                found = ask(simple())
            self.assertEqual(found.status, "error")
            self.assertRegex(found.details["reason"], f"^pyAgrum was stopped from outside, by {name}, after [01] seconds? of "
                                                      "computing, short of its own limit of 300 seconds$")


class Says(unittest.TestCase):
    """Smaller d and e, and a sign: what cannot be seen is named with what to drop, the group nobody was counted in that
    matters is named, and nothing is never minus nothing."""

    def test_seen_signs_that_cannot_happen_are_named_with_what_to_drop(self):
        binding = wifi()  # The review's: no fault ever makes the router hot, yet it was seen hot.
        binding["chances"] = [row if row["of"] != "router_hot" else {**row, "chances": {"no": 1.0, "yes": 0.0}} for row in binding["chances"]]
        binding["diagnose"]["seen"] = {"router_hot": "yes"}
        binding["diagnose"]["checks"].pop("router_hot")
        found = ask(binding)
        self.assertEqual(found.details["reason"], "By the chances given, router_hot is never yes, so it cannot be seen. Drop "
                                                  "router_hot from seen, or give it a chance above 0")
        binding = hidden_check()  # Each sign alone can be seen, but a fault making both never is.
        for row in binding["chances"][1:]:
            if row["of"] in ("k0", "k1"):
                row["chances"] = {"no": 1.0, "yes": 0.0} if (row["of"], row["given"]["f"]) not in (("k0", "a"), ("k1", "b")) else {"no": 0.0, "yes": 1.0}
        binding["diagnose"]["seen"] = {"k0": "yes", "k1": "yes"}
        binding["diagnose"]["checks"] = {"k2": 2}
        found = ask(binding)
        self.assertEqual(found.details["reason"], "By the chances given, k0 yes and k1 yes never happen together, so they cannot "
                                                  "all be seen. Drop k0 or k1 from seen, or check the chances")

    def test_the_group_nobody_was_counted_in_that_matters_is_named(self):
        found = ask(unseen(0))  # 121 groups nobody was counted in; only x s0 with z s11 is ever compared.
        self.assertEqual(found.details["unseen"], [{"thing": "y", "given": {"z": "s11", "x": "s0"}}])
        self.assertIn("nobody was counted with z s11 and x s0, and what happens there changes the answer.", found.details["says"])
        self.assertEqual(found.status, "inconclusive")

    def test_nothing_is_never_minus_nothing(self):
        binding = boiler()
        binding["wait"].update(periods=["winter 1"], chance=[0.0])
        says = ask(binding).details["says"]
        self.assertIn("Best to wait through winter 1: 0 pounds on average", says)
        self.assertNotIn("-0 ", says)


if __name__ == "__main__":
    unittest.main()
