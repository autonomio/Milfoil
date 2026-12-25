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


def rare_sign():
    """Made up: a thousand records of two faults, of which just two showed the sign that is seen, one for each fault."""
    n = {("a", "no", "yes"): 420, ("a", "no", "no"): 180, ("b", "no", "yes"): 120, ("b", "no", "no"): 280, ("a", "yes", "yes"): 1,
         ("b", "yes", "no"): 1}
    return {"things": {"fault": ["a", "b"], "sign": ["no", "yes"], "light": ["no", "yes"]}, "arrows": ["fault -> sign", "fault -> light"],
            "counts": [{"fault": f, "sign": s, "light": k, "n": n.get((f, s, k), 0)}
                       for f, s, k in product(("a", "b"), ("no", "yes"), ("no", "yes"))],
            "diagnose": {"cause": "fault", "seen": {"sign": "yes"}, "checks": {"light": 5},
                         "fixes": {"mend a": {"takes": 10, "works": {"a": 1, "b": 0}}, "mend b": {"takes": 12, "works": {"a": 0, "b": 1}}},
                         "if_it_fails": 30, "unit": "minutes", "claim": ["a", ">", 0.5]}}


def ranged_sign(a, b, prior=None):
    """Made up: a fault, a sign that was seen, and the chance of the sign under each fault, as a number, [low, high] or
    [low, high, best], the rest going to no."""
    def row(fault, chance):
        best = chance if not isinstance(chance, list) else chance[2] if len(chance) > 2 else sum(chance) / 2
        yes = chance if not isinstance(chance, list) else dict(zip(("low", "high", "best"), chance))
        return {"of": "sign", "given": {"fault": fault}, "chances": {"no": round(1 - best, 10), "yes": yes}}

    return {"things": {"fault": ["a", "b"], "sign": ["no", "yes"], "light": ["no", "yes"]}, "arrows": ["fault -> sign", "fault -> light"],
            "chances": [{"of": "fault", "chances": prior or {"a": 0.6, "b": 0.4}}, row("a", a), row("b", b),
                        {"of": "light", "given": {"fault": "a"}, "chances": {"no": 0.3, "yes": 0.7}},
                        {"of": "light", "given": {"fault": "b"}, "chances": {"no": 0.7, "yes": 0.3}}],
            "diagnose": {"cause": "fault", "seen": {"sign": "yes"}, "checks": {"light": 5}, "claim": ["a", ">", 0.5]}}


def ranged_signs(a, b, light=0.3):
    """Made up: as ranged_sign, with the light seen yes as well and a buzz to check instead, and the light's chance under fault
    b as a number, [low, high] or [low, high, best]."""
    binding = ranged_sign(a, b)
    best = light if not isinstance(light, list) else light[2] if len(light) > 2 else sum(light) / 2
    binding["chances"][-1]["chances"] = {"no": round(1 - best, 10),
                                         "yes": light if not isinstance(light, list) else dict(zip(("low", "high", "best"), light))}
    binding["things"]["buzz"] = ["no", "yes"]
    binding["arrows"].append("fault -> buzz")
    binding["chances"] += [{"of": "buzz", "given": {"fault": fault}, "chances": {"no": 0.5, "yes": 0.5}} for fault in ("a", "b")]
    binding["diagnose"].update(seen={"sign": "yes", "light": "yes"}, checks={"buzz": 5})
    return binding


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
        self.assertIn("If everything not drawn were at most 4.34 times as common among those with x yes as among those with x no, "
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
                      "the other way round, and changes how many times it changes the chance of outcome, both within each group of "
                      "what is held equal.", engine.FORMAT)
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
        shares = [(float(x_yes), float(1 - x_yes))]  # Nothing else is drawn: one group, everybody.
        low, high = work.bounded([float(p1 / p0)], 4.89, 4, shares)
        self.assertTrue(low < 1 < high, (low, high))
        low, high = work.bounded([float(p1 / p0)], 2, 2, shares)  # Either cause's own strength leaves the truth out.
        self.assertGreater(low, 1)

    def test_in_the_review_s_random_worlds_the_truth_is_always_inside(self):
        tried, missed, one_way = 0, [], 0
        for world in worlds(1, 100_000):
            common, changes = (max(1.01, math.ceil(world[key] * 100) / 100) for key in ("common", "changes"))
            if common > 100 or changes > 100:  # Past what the binding takes.
                continue
            tried += 1
            (p1, p0), (t1, t0) = world["seen"], world["true"]
            shares = [(world["px1"], 1 - world["px1"])]  # Nothing else is drawn: one group, everybody.
            low, high = work.bounded([p1 / p0], common, changes, shares)
            if not (low * (1 - 1e-12) <= t1 / t0 <= high * (1 + 1e-12)
                    and min(0, low - 1) - 1e-12 <= t1 - t0 <= max(0, 1 - 1 / high) + 1e-12):
                missed.append(world)
            if world["one_way"] <= 2 and world["changes"] <= 2:  # Read one way only, as the review read it.
                low, high = work.bounded([p1 / p0], 2, 2, shares)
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

    def test_a_redraw_where_what_is_seen_never_happens_is_left_out_and_counted(self):
        # Issue 191, which main already meets: a redraw where neither of the two records with the sign comes up again, while
        # each fault keeps its hundreds, is left out and counted. Asked to believe what such counts never show, pyAgrum would
        # refuse the evidence, and the whole answer would be an error. Drawing 1,002 people 1,002 times misses both of two of
        # them about e^-2 of the time.
        found = ask(rare_sign())
        self.assertNotEqual(found.status, "error", found.details)
        self.few(found)
        self.assertEqual(found.details["belief"], {"a": 0.5, "b": 0.5})
        self.assertAlmostEqual(1 - found.details["margins"]["used"] / 1000, math.exp(-2), delta=0.03)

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
        self.assertEqual(more, work.REDRAWS * (2 ** 20 - 2 ** 7))  # As the words drawn for them: 1,048,576 against 128.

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

    def test_a_combination_of_the_ranges_where_what_is_seen_cannot_happen_is_left_out_and_counted(self):
        # The sign's chance under each fault reaches 0, so at both lows nothing could show it. The whole answer was an error,
        # in words wrong about the chances given: "By the chances given, sign is never yes, so it cannot be seen".
        found = ask(ranged_sign([0.0, 0.2], [0.0, 0.4]))
        self.assertEqual(found.status, "inconclusive", found.details)
        self.assertAlmostEqual(found.details["belief"]["a"], 0.06 / 0.14, places=5)  # 0.6 x 0.1 against 0.4 x 0.2, at the bests.
        self.assertEqual(found.details["room"], [0.0, 1.0])  # Where only a can show it, a; where only b, b.
        self.assertIn("At 1 of the 9 combinations of the ranges' lows, middles and highs, sign yes could not be seen, so that one "
                      "was left out.", found.details["says"])
        self.assertIn("At 1 of those 9 combinations, sign yes could not be seen, and it was left out.", found.limitations[-1])
        # Where a range for the fault itself reaches 0, and only that fault shows the sign: one of 3 is left out.
        found = ask(ranged_sign(0.0, 0.3, prior={"a": 0.6, "b": {"low": 0.0, "high": 0.8}}))
        self.assertEqual((found.status, found.details["belief"]["b"]), ("counterexample", 1.0))
        self.assertIn("At 1 of the 3 combinations", found.details["says"])
        # Where every combination can show it, none is.
        self.assertNotIn("left out", ask(ranged_sign([0.0, 0.2], [0.1, 0.3])).details["says"])

    def test_what_cannot_be_seen_with_ranges_is_refused_in_words_true_of_them(self):
        found = ask(ranged_sign([0.0, 0.2, 0.0], [0.0, 0.4, 0.0]))  # Not at the bests, but at the highs.
        self.assertEqual(found.details["reason"], "At the best of each range, sign yes cannot be seen, though at some of their lows "
                                                  "or highs it can. Move a best to where it can be seen, or drop sign from seen")
        found = ask(ranged_sign(0.0, 0.0, prior={"a": 0.55, "b": {"low": 0.1, "high": 0.8}}))  # At none.
        self.assertEqual(found.details["reason"], "By the chances given, at every low, middle and high of the ranges, sign is never "
                                                  "yes, so it cannot be seen. Drop sign from seen, or give it a chance above 0")

    def test_a_sign_that_can_never_be_seen_is_named_first_whatever_the_ranges(self):
        # Issue 217: with any range, even one only on a check's cost or a fix's time, two signs seen of which one can never be
        # seen were refused as "cable_slow yes and router_hot yes never happen together", with "Drop some of them from seen":
        # which one to drop went unsaid. It is named first, as without ranges.
        def never_hot():
            binding = wifi()  # The review's: no fault ever makes the router hot, yet it was seen hot, and the cable slow.
            binding["chances"] = [row if row["of"] != "router_hot" else {**row, "chances": {"no": 1.0, "yes": 0.0}}
                                  for row in binding["chances"]]
            binding["diagnose"]["seen"] = {"router_hot": "yes", "cable_slow": "yes"}
            for name in binding["diagnose"]["seen"]:
                binding["diagnose"]["checks"].pop(name)
            return binding

        named = ("By the chances given, router_hot is never yes, so it cannot be seen. Drop router_hot from seen, or give it a "
                 "chance above 0")
        self.assertEqual(ask(never_hot()).details["reason"], named)
        binding = never_hot()
        binding["diagnose"]["checks"]["fine_alone"] = {"low": 10, "high": 20}  # A range only on a check's cost.
        self.assertEqual(ask(binding).details["reason"], named)
        binding = never_hot()
        binding["diagnose"]["fixes"]["buy a new router"]["takes"] = {"low": 90, "high": 150}  # Only on a fix's time.
        self.assertEqual(ask(binding).details["reason"], named)
        binding = never_hot()  # A range of a chance, at no low, middle or high of which is the router ever hot.
        next(row for row in binding["chances"] if row["of"] == "cable_slow")["chances"]["yes"] = {"low": 0.01, "high": 0.09}
        self.assertEqual(ask(binding).details["reason"], "By the chances given, at every low, middle and high of the ranges, "
                                                         "router_hot is never yes, so it cannot be seen. Drop router_hot from "
                                                         "seen, or give it a chance above 0")

    def test_with_ranges_of_chances_a_sign_never_seen_is_named_before_signs_never_seen_together(self):
        def reason(*given):
            return ask(ranged_signs(*given)).details["reason"]

        # Issue 217 at the bests and at every combination: the sign and the light were seen, and the sign cannot be. Both were
        # said only never to happen together, with "drop some of them".
        self.assertEqual(reason([0.0, 0.2, 0.0], [0.0, 0.4, 0.0]),  # The sign at no best, but at the highs.
                         "At the best of each range, sign yes cannot be seen, though at some of their lows or highs it can. "
                         "Move a best to where it can be seen, or drop sign from seen")
        self.assertEqual(reason(0.0, 0.0, [0.1, 0.5]),  # At no low, middle or high of the light's range.
                         "By the chances given, at every low, middle and high of the ranges, sign is never yes, so it cannot be "
                         "seen. Drop sign from seen, or give it a chance above 0")
        # Where each can be seen but never with the other, that is still what is said, now with which to drop, as without
        # ranges.
        self.assertEqual(reason([0.0, 0.2, 0.0], 0.4, 0.0),  # Together at a high, not at the bests.
                         "At the best of each range, light yes and sign yes cannot be seen together, though at some of their "
                         "lows or highs they can. Move a best to where they can be seen, or drop light or sign from seen")
        self.assertEqual(reason(0.0, [0.1, 0.5], 0.0),  # Together nowhere.
                         "By the chances given, at every low, middle and high of the ranges, light yes and sign yes never happen "
                         "together, so they cannot all be seen. Drop light or sign from seen, or check the chances")
        # A combination left out names the sign that could not be seen there, where it is the same at each one left out.
        found = ask(ranged_signs([0.0, 0.2], [0.0, 0.4]))
        self.assertEqual(found.status, "inconclusive", found.details)
        self.assertIn("At 1 of the 9 combinations of the ranges' lows, middles and highs, sign yes could not be seen, so that one "
                      "was left out.", found.details["says"])
        self.assertIn("At 1 of those 9 combinations, sign yes could not be seen, and it was left out.", found.limitations[-1])
        found = ask(ranged_signs([0.0, 0.2], 0.4, 0.0))
        self.assertEqual(found.status, "supported", found.details)
        self.assertIn("At 1 of the 3 combinations of the ranges' lows, middles and highs, light yes and sign yes could not be seen "
                      "together, so that one was left out.", found.details["says"])

    def test_a_combination_of_the_ranges_where_a_group_an_effect_needs_is_empty_is_said(self):
        # Nobody has x yes at the low of its range. That combination was left out without a word; now it is counted.
        found = ask({"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
                     "chances": [{"of": "x", "chances": {"no": 0.8, "yes": {"low": 0.0, "high": 0.4}}},
                                 {"of": "y", "given": {"x": "no"}, "chances": {"no": 0.8, "yes": 0.2}},
                                 {"of": "y", "given": {"x": "yes"}, "chances": {"no": 0.4, "yes": 0.6}}],
                     "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}})
        self.assertEqual((found.status, found.details["room"]), ("supported", [0.4, 0.4]))
        self.assertIn("At 1 of the 3 combinations of the ranges' lows, middles and highs, a group the answer needs would be "
                      "empty, so that one was left out.", found.details["says"])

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


# ---------------------------------------------------------------- the review's second pass

def built_within(common=2, changes=2):
    """strength_built.py's world at 2 and 2, made into bindings/strength_within.json by built_binding.py. In z1 nearly
    everybody does x, in z2 nearly nobody; within each group of z, u is 2 times as common either way round among those who
    do as among those who do not, and changes y at most 2-fold. Its chances as seen, given to 9 decimals as the review gave
    them, and the true chances had everybody been put in each group."""
    q, eps, p1, s1, t, r, w = common / (common + 1), 1e-3, 0.3354140071296229, 0.05703377780937494, 0.37326742526761436, \
        0.21399590717946096, 0.02041851456632103
    pu, pz = [1 - q, q], [p1, 1 - p1]
    px = [[1 - eps * common, 1 - eps / common], [eps * common, eps / common]]  # P(x yes | z, u)
    py = [[[t, t * changes], [s1, s1]], [[w, w], [r * changes, r]]]  # P(y yes | z, x, u)
    rows, seen = [{"of": "z", "chances": {"z1": round(pz[0], 9), "z2": round(1 - round(pz[0], 9), 9)}}], {}
    for z in range(2):
        doing = sum(px[z][u] * pu[u] for u in range(2))
        rows.append({"of": "x", "given": {"z": f"z{z + 1}"}, "chances": {"no": round(1 - doing, 9), "yes": round(doing, 9)}})
        for x in (0, 1):
            among = [(px[z][u] if x else 1 - px[z][u]) * pu[u] for u in range(2)]
            seen[z, x] = (sum(among[u] * py[z][x][u] for u in range(2)) / sum(among), [a / sum(among) for a in among])
            p = seen[z, x][0]
            rows.append({"of": "y", "given": {"z": f"z{z + 1}", "x": ("no", "yes")[x]}, "chances": {"no": round(1 - p, 9), "yes": round(p, 9)}})
    true = [sum(pz[z] * sum(pu[u] * py[z][x][u] for u in range(2)) for z in range(2)) for x in (0, 1)]
    stated = dict(common=max(max(seen[z, 1][1][u] / seen[z, 0][1][u], seen[z, 0][1][u] / seen[z, 1][1][u])
                             for z in range(2) for u in range(2)),
                  changes=max(max(py[z][x]) / min(py[z][x]) for z in range(2) for x in (0, 1)))
    binding = {"things": {"z": ["z1", "z2"], "x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["z -> x", "z -> y", "x -> y"],
               "hidden": {"u": {"affects": ["x", "y"], "strength": {"common": 2.01, "changes": 2.0}}}, "chances": rows,
               "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}
    return true[1] / true[0], stated, binding


def over_everybody(strength):
    """strength_over.py's world, sent as over_binding.py sent it: x does nothing to y, so the true ratio is 1. Over
    everybody, u is at most 1.39 times as common either way and changes y 1.36-fold; within each group of z it is 13.75 and
    15.12, as its pull on x turns round from one group to the other."""
    pu, pz = [0.5397568568636832, 0.4602431431363168], [0.4126967545800756, 0.5873032454199245]
    px = [[0.07420115574486946, 0.913735264161685], [0.9450263994621874, 0.0992068107190991]]
    py = [[0.08710242610037695, 0.8693429848847463], [0.937822571784946, 0.062048047008741704]]  # The same for each x.
    rows = [{"of": "z", "chances": {"z0": round(pz[0], 6), "z1": round(1 - round(pz[0], 6), 6)}}]
    for z in range(2):
        doing = sum(px[z][u] * pu[u] for u in range(2))
        rows.append({"of": "x", "given": {"z": f"z{z}"}, "chances": {"no": round(1 - doing, 6), "yes": round(doing, 6)}})
        for x in (0, 1):
            among = [(px[z][u] if x else 1 - px[z][u]) * pu[u] for u in range(2)]
            p = sum(a * py[z][u] for u, a in enumerate(among)) / sum(among)
            rows.append({"of": "y", "given": {"z": f"z{z}", "x": ("no", "yes")[x]}, "chances": {"no": round(1 - p, 6), "yes": round(p, 6)}})
    return {"things": {"z": ["z0", "z1"], "x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["z -> x", "z -> y", "x -> y"],
            "hidden": {"u": {"affects": ["x", "y"], "strength": strength}}, "chances": rows,
            "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}


def third_state():
    """A third state of x: u is as common among a as among b, so the stated 1.01 is true, and changes y 2-fold, while
    nearly everybody is in c, where u is rare. Comparing a with b, a looks better; put everybody in each, b is."""
    pu1, px = 0.1, {1: [0.45, 0.45, 0.10], 0: [0.005, 0.005, 0.99]}
    py = {("a", 1): 0.4, ("b", 1): 0.2, ("a", 0): 0.2, ("b", 0): 0.4, ("c", 1): 0.3, ("c", 0): 0.3}
    states, rows, true = ["a", "b", "c"], [], {}
    share = [pu1 * px[1][k] + (1 - pu1) * px[0][k] for k in range(3)]
    rows.append({"of": "x", "chances": {s: round(p, 9) for s, p in zip(states, share)}})
    for k, s in enumerate(states):
        among = pu1 * px[1][k] / share[k]  # The share with u among those in s.
        p = among * py[s, 1] + (1 - among) * py[s, 0]
        rows.append({"of": "y", "given": {"x": s}, "chances": {"no": round(1 - p, 9), "yes": round(p, 9)}})
        true[s] = pu1 * py[s, 1] + (1 - pu1) * py[s, 0]
    return true["a"] / true["b"], {
        "things": {"x": states, "y": ["no", "yes"]}, "arrows": ["x -> y"],
        "hidden": {"u": {"affects": ["x", "y"], "strength": {"common": 1.01, "changes": 2}}}, "chances": rows,
        "effect": {"of": "x", "doing": "a", "instead": "b", "on": "y", "outcome": "yes", "claim": [">", 0]}}


def napkin():
    """The napkin, w -> r -> x -> y, with w sharing one hidden cause with x and another with y, and u of x and y alone given
    a strength that is true of everybody: 1.01 and 3. A million people, counted as a world found by climbing makes them,
    in which x lowers y: the true ratio is 0.707. pyAgrum's formula for it is neither holding things equal nor going
    through something, and u moves it to 1.43."""
    n = [2812, 1948, 8719, 10436, 9871, 15748, 354271, 369930, 23588, 103422, 43016, 23406, 8779, 2051, 9035, 12968]
    two = ["no", "yes"]
    return 0.7066, {"things": {"w": two, "r": two, "x": two, "y": two}, "arrows": ["w -> r", "r -> x", "x -> y"],
                    "hidden": {"h1": ["w", "x"], "h2": ["w", "y"], "u": {"affects": ["x", "y"], "strength": {"common": 1.01, "changes": 3.0}}},
                    "counts": [{"w": w, "r": r, "x": x, "y": y, "n": n[i]} for i, (w, r, x, y) in enumerate(product(two, repeat=4))],
                    "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}


def diagnosis(faults, checks, fixes, ranges, records=None):
    """shares_lib.py's diagnoses, of any size the binding allows: from chances, or from records spread over every
    combination, with the first `ranges` fixes taking 20% more or less."""
    causes, signs = [f"fault{i}" for i in range(faults)], [f"check{j}" for j in range(checks)]
    binding = {"things": {"fault": causes, **{k: ["no", "yes"] for k in signs}}, "arrows": [f"fault -> {k}" for k in signs]}
    if records:
        combos = list(product(causes, *[["no", "yes"]] * checks))
        binding["counts"] = [dict(zip(["fault", *signs], c), n=records // len(combos) + (i < records % len(combos)))
                             for i, c in enumerate(combos)]
    else:
        share = round(1 / faults, 6)
        binding["chances"] = [{"of": "fault", "chances": {f: share if i else round(1 - (faults - 1) * share, 6) for i, f in enumerate(causes)}}] + [
            {"of": k, "given": {"fault": f}, "chances": {"no": 0.3, "yes": 0.7} if (i + j) % 2 else {"no": 0.8, "yes": 0.2}}
            for j, k in enumerate(signs) for i, f in enumerate(causes)]
    fix = {f"fix {i}": {"takes": 10 + 5 * i, "works": {f: 1 if (i + m) % faults == 0 else 0.1 for m, f in enumerate(causes)}}
           for i in range(fixes)}
    for name in list(fix)[:ranges]:
        fix[name]["takes"] = {"low": round(fix[name]["takes"] * 0.8, 4), "high": round(fix[name]["takes"] * 1.2, 4)}
    binding["diagnose"] = {"cause": "fault", "checks": {k: 2 + j for j, k in enumerate(signs)}, "fixes": fix, "if_it_fails": 30,
                           "unit": "minutes", "claim": ["fault0", ">", 0.5]}
    return binding


def ranged_wait(periods, ranges):
    """A wait of so many periods, with ranges on the cost of acting in each period first, then on the cost of it going
    wrong, the gain and the discount."""
    ask = {"act": "buy it", "risk": "it sells out", "periods": [f"week {i + 1}" for i in range(periods)],
           "act_cost": [100 + i for i in range(periods)], "chance": [0.05 + 0.01 * i for i in range(periods)], "wrong_cost": 300,
           "gain": 2, "after": "act anyway", "unit": "euros", "discount": 0.01, "claim": [">", 0]}
    for key, i in ([("act_cost", i) for i in range(periods)] + [("wrong_cost", None), ("gain", None), ("discount", None)])[:ranges]:
        value = ask[key] if i is None else ask[key][i]
        ranged = {"low": round(value * 0.8, 6), "high": round(value * 1.2, 6)}
        if i is None:
            ask[key] = ranged
        else:
            ask[key][i] = ranged
    return {"wait": ask}


def heaped(heap, others, fixes, ranges=0):
    """A diagnosis from chances whose tables are as large as the binding allows: a cause of two states, `others` things
    beside it, 8 checks, two states to each, and arrows into the last checks from the things just before each, as many
    as `heap` says, last check first. With the first `ranges` fixes taking 20% more or less."""
    causes, beside, signs = ["a", "b"], [f"a{i}" for i in range(others)], [f"k{j}" for j in range(8)]
    names = ["f", *beside, *signs]
    things = {"f": causes, **{name: ["n", "y"] for name in beside + signs}}
    arrows = [f"{p} -> {signs[j]}" for j, many in zip(range(7, -1, -1), heap) for p in names[:names.index(signs[j])][-many:]]
    parents = {name: [a.split(" -> ")[0] for a in arrows if a.endswith(f" -> {name}")] for name in names}
    chances = [{"of": name, **({"given": dict(zip(parents[name], combo))} if parents[name] else {}),
                "chances": dict(zip(things[name], (0.3, 0.7) if i % 2 else (0.8, 0.2)))}
               for name in names for i, combo in enumerate(product(*(things[p] for p in parents[name])))]
    fix = {f"x{i}": {"takes": 10 + 5 * i, "works": {f: 1 if (i + m) % 2 == 0 else 0.1 for m, f in enumerate(causes)}}
           for i in range(fixes)}
    for name in list(fix)[:ranges]:
        fix[name]["takes"] = {"low": round(fix[name]["takes"] * 0.8, 4), "high": round(fix[name]["takes"] * 1.2, 4)}
    return {"things": things, "arrows": arrows, "chances": chances,
            "diagnose": {"cause": "f", "checks": {k: 2 + j for j, k in enumerate(signs)}, "fixes": fix, "if_it_fails": 30,
                         "unit": "minutes", "claim": ["a", ">", 0.5]}}


def counted(binding):
    """The work counted for a binding, in seconds at 25 nanoseconds a step, whether or not it is inside the budget."""
    with patch.object(engine, "_too_much", lambda job: None):
        return engine.check(binding)["work"]


class HeldEqual(unittest.TestCase):
    """N1. With something held equal, the bias of a cause not drawn can sit in those doing in one group and in those
    instead in another, so the two arms of the comparison move apart by up to the factor squared. Each arm is bounded with
    the shares doing and instead in each group, and the strength is said to hold with what is held equal held equal."""

    def test_the_review_s_built_world_with_z_held_equal_holds_the_truth(self):
        truth, stated, binding = built_within()
        self.assertAlmostEqual(truth, 0.9393, places=4)  # x lowers y.
        self.assertLessEqual(stated["common"], 2.01)  # The strength given is true within each group of z.
        self.assertLessEqual(stated["changes"], 2.0 + 1e-12)
        found = ask(binding)
        low, high = found.details["bounded"]
        self.assertTrue(low < truth < high, (low, high, truth))  # It was [1.063, 1.895]: supported, with the wrong sign.
        self.assertEqual(found.status, "inconclusive")
        self.assertIn("If, with z held equal, everything not drawn were at most 2.01 times as common among those with x yes as "
                      "among those with x no, or the other way round, and changed the chance that they had y yes at most 2-fold, "
                      "that chance would be from 0.8 to 2.5 times as high", found.details["says"])
        self.assertIn("both within each group of what is held equal", engine.FORMAT)

    def test_with_one_group_and_two_states_it_is_ding_and_vanderweele_s_own(self):
        for share in (0.001, 0.2, 0.5, 0.97):
            for common, changes in ((1.01, 1.01), (2, 2), (4.34, 2), (100, 1.5)):
                least, most = work.arms([(share, 1 - share)], common, changes)
                self.assertAlmostEqual(least * work.factor(common, changes), 1, places=12)
                self.assertAlmostEqual(most / work.factor(common, changes), 1, places=12)

    def test_held_equal_it_is_never_wider_than_the_factor_squared(self):
        rng = random.Random(5)
        for _ in range(2_000):
            shares = [(d, rng.uniform(0, 1 - d)) if rng.random() < 0.3 else (d, 1 - d) for d in (rng.random() for _ in range(3))]
            common, changes = rng.uniform(1.01, 10), rng.uniform(1.01, 10)
            least, most = work.arms(shares, common, changes)
            times = work.factor(common, changes)
            if all(abs(d + i - 1) < 1e-12 for d, i in shares):  # Two states only.
                self.assertGreaterEqual(least * times ** 2, 1 - 1e-12)
                self.assertLessEqual(most / times ** 2, 1 + 1e-12)
            self.assertTrue(least <= 1 / times + 1e-12 and most >= times - 1e-12)

    def test_whickham_at_its_smallest_strength_stays_supported(self):
        binding = whickham()
        binding["hidden"] = {"other": {"affects": ["smokes", "died"], "strength": {"common": 1.2, "changes": 1.1}}}
        found = ask(binding)
        self.assertEqual(found.status, "supported")
        self.assertTrue(1 < found.details["bounded"][0] < 1.004, found.details["bounded"])  # The review's arms gave about 1.004.

    def test_a_strength_read_over_everybody_is_no_strength_with_z_held_equal(self):
        found = ask(over_everybody({"common": 1.39, "changes": 1.36}))
        # True of everybody, false within each group of z: the sentence now says which it means.
        self.assertIn("If, with z held equal, everything not drawn were at most 1.39 times as common among those with x yes as "
                      "among those with x no, or the other way round, and changed the chance that they had y yes at most "
                      "1.36-fold", found.details["says"])
        found = ask(over_everybody({"common": 13.75, "changes": 15.12}))  # Within each group of z: the truth, 1, is inside.
        low, high = found.details["bounded"]
        self.assertTrue(low < 1 < high, (low, high))
        self.assertEqual(found.status, "inconclusive")

    def test_a_third_state_of_x_is_bounded_by_the_changes_alone(self):
        truth, binding = third_state()
        self.assertAlmostEqual(truth, 0.5789, places=4)  # b, not a, raises y.
        found = ask(binding)
        low, high = found.details["bounded"]
        self.assertTrue(low < truth < high, (low, high, truth))  # It was [1.741, 1.759]: supported, the wrong way round.
        self.assertEqual(found.status, "inconclusive")

    def test_a_longer_formula_is_not_bounded_by_a_strength(self):
        truth, binding = napkin()
        found = ask(binding)
        self.assertEqual(found.details["way"], "formula")
        self.assertGreater(found.details["fair"]["yes"] / found.details["fair"]["no"], 1.4)  # Against a true 0.707.
        self.assertIsNone(found.details["bounded"])  # It was [1.397, 1.456]: supported, with the wrong sign.
        self.assertEqual(found.status, "inconclusive")
        self.assertIn("A strength bounds only an answer worked out by holding things equal or by going through something. This "
                      "one comes from a longer formula, which something not drawn that influences both x and y could move much "
                      "further, so the strength cannot settle it.", found.details["says"])

    @staticmethod
    def nothing_leads(claim, strength, counts=False):
        """The review's z -> x -> y asked of y on x, from chances; or z driving x and y, asked of x on y, from counts. Either
        way nothing leads from what is done to what it is asked about."""
        two = ["no", "yes"]
        if counts:
            binding = {"things": {"z": two, "x": two, "y": two}, "arrows": ["z -> x", "z -> y"],
                       "counts": [{"z": z, "x": x, "y": y, "n": round(n * (0.7 if (x == "yes") == (z == "yes") else 0.3) * (0.8 if y == x else 0.2))}
                                  for z, n in (("no", 600), ("yes", 400)) for x in two for y in two],
                       "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": claim}}
        else:
            binding = {"things": {"z": two, "x": two, "y": two}, "arrows": ["z -> x", "x -> y"],
                       "chances": [{"of": "z", "chances": {"no": 0.6, "yes": 0.4}},
                                   {"of": "x", "given": {"z": "no"}, "chances": {"no": 0.7, "yes": 0.3}},
                                   {"of": "x", "given": {"z": "yes"}, "chances": {"no": 0.2, "yes": 0.8}},
                                   {"of": "y", "given": {"x": "no"}, "chances": {"no": 0.9, "yes": 0.1}},
                                   {"of": "y", "given": {"x": "yes"}, "chances": {"no": 0.4, "yes": 0.6}}],
                       "effect": {"of": "y", "doing": "yes", "instead": "no", "on": "x", "outcome": "yes", "claim": claim}}
        if strength:
            binding["hidden"] = {"u": {"affects": ["x", "y"], "strength": {"common": 1.5, "changes": 1.5}}}
        return binding

    def test_a_strength_beside_an_answer_doing_cannot_change_changes_nothing(self):
        # (j). Doing what nothing leads from changes nothing, whatever influences both: the answer is exact. With the strength
        # it was inconclusive, from 0.111 lower to 0.111 higher, while it said doing it changes nothing.
        for counts in (False, True):
            for claim, status in (([">", 0], "counterexample"), (["<=", 0], "supported"), ([">", -0.05], "supported")):
                plain, given = ask(self.nothing_leads(claim, False, counts)), ask(self.nothing_leads(claim, True, counts))
                self.assertEqual((plain.status, given.status), (status, status), (counts, claim))
                self.assertIsNone(given.details["bounded"])
                self.assertEqual(given.details["room"], plain.details["room"])
            self.assertIn("so doing it changes nothing. Something not drawn that influences both can make them go together, but "
                          f"cannot make doing it change {'y' if counts else 'x'}, so the strength is not needed.", given.details["says"])
            self.assertNotIn("strength is not needed", plain.details["says"])


class Counted(unittest.TestCase):
    """N2. The work counted stays at or above the work measured: each thing and each number of its tables in a plan for a
    diagnosis, once more for each thing the number names, each word drawn to draw the people again, up to two a person
    just past a power of two, and each plan a wait solves, acting now among them. What main answered is answered again up
    to 125 seconds counted, as more would let in questions that take more than a third of SECONDS here."""

    # Child CPU seconds through Milfoil's own path on a busy computer: the review's second pass, then again before the fix.
    MEASURED = {(6, 8, 8, 6, 20_000): (66.6, 61.8), (12, 8, 8, 6, None): (43.5,), (8, 6, 6, 6, None): (20.4,),
                (8, 6, 6, 0, 50_000): (27.9, 31.0), (6, 8, 8, 6, None): (25.2,), (2, 8, 8, 6, 20_000): (40.0, 36.65)}
    # The same, for diagnoses from chances with tables as large as the binding allows (heaped). Main counted each at 1.8 to
    # 22 seconds, and counting each number once, whatever it names, counted six of them below what they took.
    HEAPED = {((9, 8, 7, 6), 2, 8, 0): 41.62, ((9, 8, 7, 6), 2, 2, 0): 38.59, ((8, 8, 8, 6), 2, 2, 3): 38.95,
              ((9, 8, 7, 6), 2, 2, 3): 47.2, ((8, 8, 8, 6), 2, 8, 3): 51.23, ((4,) * 7, 3, 8, 6): 57.62,
              ((9, 8, 7, 6), 2, 8, 3): 60.0, ((5,) * 5, 2, 8, 6): 79.13, ((5,) * 6, 3, 8, 6): 96.24, ((6,) * 5, 2, 8, 6): 164.7}

    def test_every_diagnosis_the_review_measured_is_counted_at_least_as_long_and_answered(self):
        for sizes, seconds in self.MEASURED.items():
            steps = counted(diagnosis(*sizes))["steps"]
            self.assertGreaterEqual(steps * 25e-9, max(seconds), sizes)  # Down to 0.47 of it before.
            self.assertLessEqual(steps, engine.WORK, sizes)  # Main answered each. 6, 8, 8, 6 was refused before.

    def test_every_diagnosis_with_tables_as_large_as_allowed_is_counted_at_least_as_long(self):
        for sizes, seconds in self.HEAPED.items():
            self.assertGreaterEqual(counted(heaped(*sizes))["steps"] * 25e-9, seconds, sizes)

    def test_one_check_of_the_largest_diagnosis_is_counted_at_least_as_long(self):
        # One _checks of 12 faults, 8 checks and 2 fixes took 49.5 ms here, against 17.9 ms counted before.
        work_ = counted(diagnosis(12, 8, 2, 0))
        answers = 8 * 2 + 2 * 12  # Each answer of each check, and each fault ruled out or known, worked out in advance.
        self.assertGreaterEqual(work_["parts"]["pulls"] / answers * 25e-9, 0.0495 + 0.0004)
        # With tables as large as allowed, one took 700 ms, against 368 ms counted with each number counted once.
        work_ = counted(heaped((9, 8, 7, 6), 2, 2, 0))
        self.assertGreaterEqual(work_["parts"]["pulls"] / (8 * 2 + 2 * 2) * 25e-9, 0.700 + 0.0004)

    def test_the_largest_questions_inside_take_at_most_a_third_of_seconds(self):
        # Child CPU seconds through Milfoil's own path here, for questions of each kind near the budget, or as large as the
        # binding allows. With records and ranges the count is 1.55 to 1.6 times what they take, and a wait 1.43.
        for binding, seconds in ((diagnosis(6, 8, 6, 6, 1_000_000), 77.23), (diagnosis(12, 6, 6, 6, 1_000_000), 75.17),
                                 (diagnosis(6, 8, 8, 6, 50_000), 65.57), (heaped((4,) * 7, 3, 8, 6), 57.62),
                                 (ranged_wait(12, 6), 53.57), (heaped((9, 8, 7, 6), 2, 8, 0), 41.62)):
            steps = counted(binding)["steps"]
            self.assertLessEqual(steps, engine.WORK)
            self.assertGreaterEqual(steps * 25e-9, seconds)
            self.assertLessEqual(seconds, engine.SECONDS / 3)

    def test_what_took_main_more_than_a_third_of_seconds_is_refused_with_what_to_cut(self):
        # Main answered it in 164.7 seconds here. A computer three times slower would have been stopped.
        refused(self, heaped((6,) * 5, 2, 8, 6), "times the most work one question may take", "goes on every combination of "
                "the low, middle and high of the 6 ranges, 729 in all", "settle some ranges on one number")
        # Main answered this one in 60 seconds, but it counts at 152, and a budget that let in 152 would let in others that
        # take more than 100.
        refused(self, heaped((9, 8, 7, 6), 2, 8, 3), "where a failed fix would make another first step best",
                "give fewer checks or fixes, or draw fewer arrows into each check; or settle some ranges")

    def test_the_largest_waits_are_counted_at_least_as_long(self):
        # Child CPU seconds through Milfoil's own path here, with the budget set aside: 12 periods and 5 ranges were
        # counted at 18.9 seconds, and 6 ranges at 52.1.
        for (periods, ranges), seconds in {(12, 6): 53.57, (12, 5): 19.84, (8, 5): 9.98, (4, 5): 3.28, (2, 5): 1.46,
                                           (12, 0): 1.70}.items():
            self.assertGreaterEqual(counted(ranged_wait(periods, ranges))["steps"] * 25e-9, seconds, (periods, ranges))
        self.assertLessEqual(counted(ranged_wait(12, 6))["steps"], engine.WORK)  # The largest the binding allows is asked.

    def test_people_just_past_a_power_of_two_count_the_words_drawn_for_them(self):
        plain = {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
                 "counts": [{"x": "no", "y": "no", "n": 200_000}, {"x": "no", "y": "yes", "n": 62_144},
                            {"x": "yes", "y": "no", "n": 150_000}, {"x": "yes", "y": "yes", "n": 112_145}],
                 "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}
        self.assertEqual(sum(row["n"] for row in plain["counts"]), 2 ** 19 + 1)
        work_ = counted(plain)
        # Measured 15.24 to 15.80 s of child CPU, against 14.6 s counted before.
        self.assertGreaterEqual(work_["steps"] * 25e-9, 15.8 * 1.25)
        plain["counts"][0]["n"] -= 1  # Exactly a power of two: every word names somebody.
        self.assertEqual(work_["parts"]["redraws"] - counted(plain)["parts"]["redraws"], work.REDRAWS * 2 ** 19)


class AsGiven(unittest.TestCase):
    """N3. Each part of a strength is said as it was given: 1.36 rounded to 1.4 stated a premise that does not give the
    conclusion, since 1.4 itself leaves the claim undecided."""

    def binding(self, part):
        return {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
                "hidden": {"u": {"affects": ["x", "y"], "strength": {"common": part, "changes": part}}},
                "chances": [{"of": "x", "chances": {"no": 0.5, "yes": 0.5}},
                            {"of": "y", "given": {"x": "no"}, "chances": {"no": 0.5, "yes": 0.5}},
                            {"of": "y", "given": {"x": "yes"}, "chances": {"no": 0.46, "yes": 0.54}}],
                "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}

    def test_each_part_is_said_as_given(self):
        found = ask(self.binding(1.36))
        self.assertEqual(found.status, "supported")
        self.assertIn("at most 1.36 times as common among those with x yes as among those with x no, or the other way round, "
                      "and changed the chance that they had y yes at most 1.36-fold, that chance would be from 1.004 to 1.2 "
                      "times as high", found.details["says"])
        found = ask(self.binding(1.4))
        self.assertEqual(found.status, "inconclusive")
        self.assertIn("at most 1.4 times as common", found.details["says"])
        self.assertEqual(engine._as_given(2.0), "2")
        self.assertEqual(engine._as_given(4.34), "4.34")
        self.assertEqual(engine._as_given(1.0123456), "1.0123456")


class Vanishing(unittest.TestCase):
    """N4 and g. A wait reports no turn at a vanishing multiple, where both plans cost nothing and a tie goes to acting now;
    and its claim is about what the best wait saves against acting now, below 0 where acting now is best."""

    def wait(self, **change):
        return {"wait": {"act": "buy it", "risk": "it sells out", "wrong_cost": 100, "gain": 0, "unit": "euros", "claim": [">", 0],
                         **change}}

    def test_a_wait_without_risk_where_it_would_turn_has_no_turn(self):
        found = ask(self.wait(periods=["week 1", "week 2", "week 3", "week 4"], act_cost=[70, 30, 80, 60],
                              chance=[0, 0.1, 0.4, 0.3], after="act anyway"))
        self.assertEqual(found.details["flips"], [])  # It was the cost of acting at 0.000000000025 times what it is.
        self.assertEqual(found.details["says"], "Best to wait and buy it in week 2, unless it sells out first: 30 euros on "
                                                "average, against 70 euros to buy it now.")
        found = ask(self.wait(periods=["week 1"], act_cost=90, chance=[0], after="nothing"))
        self.assertEqual(found.details["flips"], [])  # It was "under 1.02e-09 euros instead of 90".
        self.assertNotIn("turns", found.details["says"])
        # One of the review's random waits: it turned at 1.7e-11 times the cost of acting.
        found = ask(self.wait(periods=["week 1", "week 2"], act_cost=[100, 40], chance=[0.0, 0.2], wrong_cost=140,
                              after="act anyway"))
        self.assertEqual(found.details["flips"], [])

    def test_the_saving_is_what_the_best_wait_saves_and_below_0_where_acting_now_is_best(self):
        found = ask(self.wait(periods=["week 1", "week 2"], act_cost=[20, 30], chance=[0, 0], after="act anyway"))
        self.assertEqual(found.details["saving"], -10)  # 20 to buy it now, 30 at best by waiting.
        self.assertEqual(found.status, "counterexample")
        # One of the review's: 40 now, and at best 15 + 27 = 42 by waiting through both weeks.
        found = ask(self.wait(periods=["week 1", "week 2"], act_cost=[40, 90], chance=[0.1, 0.2], wrong_cost=150, after="nothing"))
        self.assertAlmostEqual(found.details["saving"], -2, places=9)
        self.assertIn("claim compares what the best wait saves against acting now, below 0 where acting now is best, with a "
                      "number.", engine.FORMAT)


class AnyUnit(unittest.TestCase):
    """(i). Two costs tie only within CLOSE of the larger, so costs in any unit tie and turn alike: with every cost and time
    scaled by 1e-10 or by 1e10, the plan, the first step, the fix, each turn and the status stay the same, and the amounts
    scale with them. Below 1, a tie was within CLOSE of 1 itself."""

    @staticmethod
    def one_week(scale):
        return {"wait": {"act": "buy it", "risk": "it sells out", "periods": ["week 1"], "act_cost": [scale], "chance": [0.5],
                         "wrong_cost": scale, "gain": 0, "after": "nothing", "unit": "billion euros", "claim": [">", 0]}}

    @staticmethod
    def three_weeks(scale):
        return {"wait": {"act": "buy it", "risk": "it sells out", "periods": ["week 1", "week 2", "week 3"],
                         "act_cost": [90 * scale, 60 * scale, 80 * scale], "chance": [0.1, 0.3, 0.2], "wrong_cost": 95 * scale,
                         "gain": 2 * scale, "after": "act anyway", "unit": "euros", "discount": 0.01, "claim": [">", 0]}}

    @staticmethod
    def diagnosis(scale):
        binding = hidden_check(30 * scale)
        ask_ = binding["diagnose"]
        ask_["checks"] = {name: price * scale for name, price in ask_["checks"].items()}
        for fix in ask_["fixes"].values():
            fix["takes"] *= scale
        return binding

    def test_the_review_s_wait_in_billionths_waits(self):
        found = ask(self.one_week(1e-10))
        self.assertEqual(found.details["plan"], ["wait"])  # It said "Best to buy it now", against a status from the saving.
        self.assertTrue(found.details["says"].startswith("Best to wait through week 1: 5e-11 billion euros on average, against "
                                                         "1e-10 billion euros to buy it now"), found.details["says"])
        self.assertEqual(found.status, "supported")
        # At 1e-8 it turned under 6e-09.
        self.assertIn("if the cost of acting were under 5e-09 billion euros instead of 1e-08", ask(self.one_week(1e-8)).details["says"])

    def test_every_cost_and_time_scaled_keeps_the_plan_the_turns_and_the_status(self):
        for build in (self.one_week, self.three_weeks, self.diagnosis):
            base = ask(build(1.0))
            for scale in (1e-10, 1e10):
                found, where = ask(build(scale)), (build.__name__, scale)
                self.assertEqual(found.status, base.status, where)
                self.assertEqual((found.details.get("plan"), found.details.get("first")),
                                 (base.details.get("plan"), base.details.get("first")), where)
                if base.details.get("now"):
                    self.assertEqual(found.details["now"]["fix"], base.details["now"]["fix"], where)
                    self.assertAlmostEqual(found.details["now"]["cost"] / scale, base.details["now"]["cost"],
                                           delta=1e-5 * base.details["now"]["cost"], msg=where)
                else:
                    self.assertAlmostEqual(found.details["saving"] / scale, base.details["saving"],
                                           delta=1e-5 * abs(base.details["saving"]), msg=where)
                self.assertEqual([{k: v for k, v in flip.items() if k != "scale"} for flip in found.details["flips"]],
                                 [{k: v for k, v in flip.items() if k != "scale"} for flip in base.details["flips"]], where)
                for flip, was in zip(found.details["flips"], base.details["flips"]):
                    self.assertAlmostEqual(flip["scale"], was["scale"], delta=1e-6, msg=where)
            self.assertTrue(base.details["flips"])  # Each has a turn to keep.


class ExactlyAtTheMost(unittest.TestCase):
    """h. A walk that finds exactly as many paths as it follows has found them all: it is cut short only at one more."""

    def test_four_hundred_paths_are_all_there_are(self):
        edges = [edge for i in range(work.PATHS) for edge in (("x", f"m{i}"), (f"m{i}", "y"))]
        every, cut = work._paths(edges, "x", "y")
        self.assertEqual((len(every), cut), (400, False))  # It was cut short at exactly 400.
        every, cut = work._paths(edges + [("x", "m400"), ("m400", "y")], "x", "y")
        self.assertEqual((len(every), cut), (400, True))

    def test_exactly_the_most_paths_is_not_cut_short(self):
        binding = dense_threads()
        edges = (sorted(tuple(arrow.split(" -> ")) for arrow in binding["arrows"])
                 + [(h, c) for h, affects in sorted(binding["hidden"].items()) for c in affects])
        every, cut = work._paths(edges, "t00", "t11")
        self.assertFalse(cut)
        with patch.object(work, "PATHS", len(every)):
            self.assertEqual(work._paths(edges, "t00", "t11"), (every, False))
        with patch.object(work, "PATHS", len(every) - 1):
            some, cut = work._paths(edges, "t00", "t11")
        self.assertTrue(cut)
        self.assertEqual(some, every[:-1])


if __name__ == "__main__":
    unittest.main()
