"""Ten worked questions for pyAgrum, each answered a second way without it: hand counting, plain arithmetic, a
published figure, or two made-up worlds that fit the same counts. Made-up numbers are marked as such."""

from fractions import Fraction
from itertools import product
import random
import unittest

from formalgen.solver_evidence import Claim
from formalgen.solvers import pyagrum as engine


def ask(binding):
    return engine.run(Claim("question", "Worked question", parameters=binding))


# ---------------------------------------------------------------- 1 health: Whickham

# 1,314 women in Whickham, England, asked in 1972-74 whether they smoked and looked up 20 years later
# (Appleton, French and Vanderpump, The American Statistician 1996). Smokers dead, smokers alive, others dead, others alive.
WHICKHAM = {"18-24": (2, 53, 1, 71), "25-34": (3, 122, 4, 152), "35-44": (10, 95, 7, 104), "45-54": (28, 103, 12, 66),
            "55-64": (52, 64, 41, 81), "65-74": (31, 6, 101, 28), "75 or more": (13, 0, 64, 0)}


def whickham(with_age=True):
    rows = [{"age": age, "smokes": smokes, "died": died, "n": n} for age, (sd, sa, nd, na) in WHICKHAM.items()
            for smokes, died, n in (("yes", "yes", sd), ("yes", "no", sa), ("no", "yes", nd), ("no", "no", na))]
    binding = {"things": {"age": list(WHICKHAM), "smokes": ["no", "yes"], "died": ["no", "yes"]},
               "labels": {"smokes": "smoking", "died": "dying within 20 years"},
               "arrows": ["age -> smokes", "age -> died", "smokes -> died"], "counts": rows,
               "effect": {"of": "smokes", "doing": "yes", "instead": "no", "on": "died", "outcome": "yes", "claim": [">", 0],
                          "words": {"doing": "smokers", "instead": "non-smokers", "outcome": "died within 20 years"}}}
    if not with_age:
        total = {}
        for row in rows:
            total[row["smokes"], row["died"]] = total.get((row["smokes"], row["died"]), 0) + row["n"]
        del binding["things"]["age"]
        binding.update(arrows=["smokes -> died"], hidden={"age": ["smokes", "died"]},
                       counts=[{"smokes": s, "died": d, "n": n} for (s, d), n in total.items()])
    return binding


def by_hand_whickham(table):
    smokers = sum(sd + sa for sd, sa, _, _ in table.values())
    others = sum(nd + na for _, _, nd, na in table.values())
    plain = (sum(row[0] for row in table.values()) / smokers, sum(row[2] for row in table.values()) / others)
    everyone = smokers + others
    fair = (sum((sum(row) / everyone) * row[0] / (row[0] + row[1]) for row in table.values()),
            sum((sum(row) / everyone) * row[2] / (row[2] + row[3]) for row in table.values()))
    return plain, fair


def bootstrap_whickham(draws=1000, seed=1):
    """The study's own redraw: the same 1,314 women drawn again with replacement, in plain Python."""
    women = [(age, smokes, died) for age, (sd, sa, nd, na) in WHICKHAM.items()
             for smokes, died, n in ((1, 1, sd), (1, 0, sa), (0, 1, nd), (0, 0, na)) for _ in range(n)]
    rng, gaps = random.Random(seed), []
    for _ in range(draws):
        table = {age: [0, 0, 0, 0] for age in WHICKHAM}
        for age, smokes, died in (rng.choice(women) for _ in women):
            table[age][(0 if died else 1) if smokes else (2 if died else 3)] += 1
        if any(row[0] + row[1] == 0 or row[2] + row[3] == 0 for row in table.values()):
            continue
        fair = by_hand_whickham(table)[1]
        gaps.append(fair[0] - fair[1])
    gaps.sort()
    return gaps[int(0.025 * len(gaps))], gaps[int(0.975 * len(gaps)) - 1]


class Whickham(unittest.TestCase):
    """Health. Real counts. Plainly, smokers died less often; at equal age, more often. Without ages it cannot be known."""

    @classmethod
    def setUpClass(cls):
        cls.found, cls.without = ask(whickham()), ask(whickham(False))

    def test_both_comparisons_match_hand_counting_and_the_published_figures(self):
        plain, fair = by_hand_whickham(WHICKHAM)
        details = self.found.details
        self.assertEqual((round(plain[0], 4), round(plain[1], 4)), (0.2388, 0.3142))  # 24% against 31%, as published.
        self.assertAlmostEqual(details["plain"]["yes"], plain[0], places=5)
        self.assertAlmostEqual(details["plain"]["no"], plain[1], places=5)
        self.assertAlmostEqual(details["fair"]["yes"], fair[0], places=5)  # 30% against 26% at equal age.
        self.assertAlmostEqual(details["fair"]["no"], fair[1], places=5)
        self.assertEqual((details["way"], details["hold"]), ("hold", ["age"]))
        self.assertEqual(self.found.status, "supported")
        self.assertIn("Just comparing, 24% of smokers against 31% of non-smokers died within 20 years. With age held equal, "
                      "it is 30% against 26%: 4.4 points higher for smokers", details["says"])

    def test_margins_agree_with_the_study_s_own_redraw_in_plain_python(self):
        low, high = bootstrap_whickham()
        margins = self.found.details["margins"]
        self.assertEqual(margins["used"], 1000)
        self.assertAlmostEqual(margins["fair"][0], low, delta=0.005)  # The study printed 0.7% to 8.1%.
        self.assertAlmostEqual(margins["fair"][1], high, delta=0.005)
        self.assertGreater(margins["fair_above"], 0.98)

    def test_how_strong_a_forgotten_cause_must_be_follows_vanderweele_and_ding(self):
        ratio = self.found.details["fair"]["yes"] / self.found.details["fair"]["no"]
        self.assertAlmostEqual(self.found.details["tipping"], ratio + (ratio * (ratio - 1)) ** 0.5, places=4)

    def test_without_ages_it_cannot_be_known_and_measuring_age_would_let_it(self):
        details = self.without.details
        self.assertEqual(self.without.status, "inconclusive")
        self.assertEqual((details["way"], details["fair"], details["knowable_if_measured"]), ("cannot", None, [["age"]]))
        self.assertIn("These numbers cannot say what smoking does to dying within 20 years: age could drive both", details["says"])
        self.assertAlmostEqual(details["plain"]["yes"], 0.238832, places=5)


# ---------------------------------------------------------------- 2 medicine: kidney stones

# 700 patients with kidney stones (Charig and others, BMJ 1986, as in Julious and Mullee, BMJ 1994). Cured, treated.
STONES = {("small", "open surgery"): (81, 87), ("small", "keyhole"): (234, 270),
          ("large", "open surgery"): (192, 263), ("large", "keyhole"): (55, 80)}


def stones():
    rows = [{"size": size, "treatment": treatment, "success": result, "n": n}
            for (size, treatment), (good, total) in STONES.items() for result, n in (("yes", good), ("no", total - good))]
    return {"things": {"size": ["small", "large"], "treatment": ["open surgery", "keyhole"], "success": ["no", "yes"]},
            "labels": {"size": "stone size", "treatment": "open surgery", "success": "a cure"},
            "arrows": ["size -> treatment", "size -> success", "treatment -> success"], "counts": rows,
            "effect": {"of": "treatment", "doing": "open surgery", "instead": "keyhole", "on": "success", "outcome": "yes",
                       "claim": [">", 0], "words": {"doing": "patients given open surgery", "instead": "patients given keyhole surgery",
                                                     "outcome": "were cured"}}}


class Stones(unittest.TestCase):
    """Medicine, real counts. Keyhole surgery looks better until stone size is held equal, and then the counts are too few."""

    @classmethod
    def setUpClass(cls):
        cls.found = ask(stones())

    def test_holding_size_equal_reverses_the_comparison_as_published(self):
        details = self.found.details
        self.assertAlmostEqual(details["plain"]["open surgery"], 273 / 350, places=5)  # 78% against 83%, as published.
        self.assertAlmostEqual(details["plain"]["keyhole"], 289 / 350, places=5)
        small, large = 357 / 700, 343 / 700
        self.assertAlmostEqual(details["fair"]["open surgery"], small * 81 / 87 + large * 192 / 263, places=5)
        self.assertAlmostEqual(details["fair"]["keyhole"], small * 234 / 270 + large * 55 / 80, places=5)

    def test_its_margins_match_the_textbook_interval_so_it_stays_undecided(self):
        small, large = 357 / 700, 343 / 700
        variance = sum(w * w * sum(p * (1 - p) / n for p, n in groups) for w, groups in (
            (small, [(81 / 87, 87), (234 / 270, 270)]), (large, [(192 / 263, 263), (55 / 80, 80)])))
        gap = self.found.details["difference"]
        low, high = self.found.details["margins"]["fair"]
        self.assertAlmostEqual(low, gap - 1.96 * variance ** 0.5, delta=0.01)
        self.assertAlmostEqual(high, gap + 1.96 * variance ** 0.5, delta=0.01)
        self.assertEqual(self.found.status, "inconclusive")
        self.assertIn("from 1.2 points lower to 13 points higher", self.found.details["says"])

    def test_its_margins_are_the_same_on_every_computer(self):
        # Redrawn with whole numbers only. NumPy's multinomial gave -0.00918 to 0.123 on a Mac, and from 1 point lower on
        # Linux, as its binomials go through each platform's logarithms.
        self.assertEqual(self.found.details["margins"], {
            "used": 1000, "tried": 1000, "plain": [-0.110137, 0.0150412], "plain_above": 0.062, "fair": [-0.0123391, 0.125602],
            "fair_above": 0.928, "ratio": [0.98507, 1.17287], "ratio_above": 0.928})


# ---------------------------------------------------------------- 3 rules and law: Berkeley admissions

# Graduate admissions at Berkeley in 1973, the six largest departments (Bickel, Hammel and O'Connell, Science 1975; R's
# UCBAdmissions). Men admitted, men rejected, women admitted, women rejected.
BERKELEY = {"A": (512, 313, 89, 19), "B": (353, 207, 17, 8), "C": (120, 205, 202, 391), "D": (138, 279, 131, 244),
            "E": (53, 138, 94, 299), "F": (22, 351, 24, 317)}


def berkeley():
    rows = [{"sex": sex, "dept": dept, "admitted": admitted, "n": n} for dept, (ma, mr, fa, fr) in BERKELEY.items()
            for sex, admitted, n in (("man", "yes", ma), ("man", "no", mr), ("woman", "yes", fa), ("woman", "no", fr))]
    return {"things": {"sex": ["man", "woman"], "dept": list(BERKELEY), "admitted": ["no", "yes"]},
            "labels": {"dept": "department", "admitted": "admission"},
            "arrows": ["sex -> dept", "sex -> admitted", "dept -> admitted"], "counts": rows,
            "effect": {"of": "sex", "doing": "woman", "instead": "man", "on": "admitted", "outcome": "yes", "claim": ["<", 0],
                       "words": {"doing": "women", "instead": "men", "outcome": "were admitted"}}}


class Berkeley(unittest.TestCase):
    """Rules and law, real counts. All told women were admitted less often; department must not be held equal for that."""

    @classmethod
    def setUpClass(cls):
        cls.found = ask(berkeley())

    def test_all_told_the_comparison_is_the_plain_one(self):
        details = self.found.details
        self.assertAlmostEqual(details["plain"]["woman"], 557 / 1835, places=5)  # 30% against 45%.
        self.assertAlmostEqual(details["plain"]["man"], 1198 / 2691, places=5)
        self.assertEqual(details["fair"], details["plain"])
        self.assertEqual((details["way"], details["hold"], details["never_hold"]), ("hold", [], [{"name": "dept", "why": "caused"}]))
        self.assertEqual(self.found.status, "supported")
        self.assertIn("Do not hold department equal: sex influences it", details["says"])

    def test_at_equal_department_women_did_better_as_bickel_found(self):
        pull = next(p for p in self.found.details["shows"]["pulls"] if p["pull"] == "hold" and p["held"] == ["dept"])
        size = {dept: sum(row) for dept, row in BERKELEY.items()}
        women = sum(size[d] / 4526 * fa / (fa + fr) for d, (_, _, fa, fr) in BERKELEY.items())
        men = sum(size[d] / 4526 * ma / (ma + mr) for d, (ma, mr, _, _) in BERKELEY.items())
        self.assertAlmostEqual(pull["compare"]["woman"], women, places=3)  # 43% against 39%.
        self.assertAlmostEqual(pull["compare"]["man"], men, places=3)
        self.assertFalse(pull["fair"])


# ---------------------------------------------------------------- 4 business: a loyalty app

def loyalty_world():
    """Made up: keen 40%; the app 70% if keen, 20% if not; coupons used 80% with the app, 10% without; spending more 30%,
    plus 20 points with coupons, plus 30 points if keen. The chance of every combination, keen added up."""
    world = {}
    for app, coupons, more in product((0, 1), repeat=3):
        total = Fraction(0)
        for keen, pk in ((1, Fraction(2, 5)), (0, Fraction(3, 5))):
            pa = (Fraction(7, 10) if keen else Fraction(1, 5)) if app else (Fraction(3, 10) if keen else Fraction(4, 5))
            pc = (Fraction(4, 5) if app else Fraction(1, 10)) if coupons else (Fraction(1, 5) if app else Fraction(9, 10))
            py = Fraction(3, 10) + Fraction(1, 5) * coupons + Fraction(3, 10) * keen
            total += pk * pa * pc * (py if more else 1 - py)
        world[app, coupons, more] = total
    return world


def loyalty():
    yes = ("no", "yes")
    rows = [{"app": yes[a], "coupons": yes[c], "spends_more": yes[m], "n": round(2000 * p)} for (a, c, m), p in loyalty_world().items()]
    return {"things": {"app": ["no", "yes"], "coupons": ["no", "yes"], "spends_more": ["no", "yes"]},
            "labels": {"app": "the app", "coupons": "using its coupons", "spends_more": "spending more", "keen": "keenness"},
            "arrows": ["app -> coupons", "coupons -> spends_more"], "hidden": {"keen": ["app", "spends_more"]}, "counts": rows,
            "effect": {"of": "app", "doing": "yes", "instead": "no", "on": "spends_more", "outcome": "yes", "claim": [">", 0.05],
                       "words": {"doing": "app users", "instead": "the others", "outcome": "spent more"}}}


class Loyalty(unittest.TestCase):
    """Business, made up. Keen customers both install the app and spend more, but the app works only through its coupons."""

    @classmethod
    def setUpClass(cls):
        cls.found = ask(loyalty())

    def test_the_front_door_by_hand_and_the_world_the_counts_came_from(self):
        n = {(r["app"] == "yes", r["coupons"] == "yes", r["spends_more"] == "yes"): r["n"] for r in loyalty()["counts"]}
        total = sum(n.values())

        def chance(**fixed):
            keys = ("app", "coupons", "more")
            return sum(v for k, v in n.items() if all(k[keys.index(name)] == value for name, value in fixed.items())) / total

        def by_hand(app):  # Sum over coupons of P(coupons | app), times sum over app' of P(more | coupons, app') P(app').
            return sum(chance(app=app, coupons=c) / chance(app=app) * sum(
                chance(app=a, coupons=c, more=True) / chance(app=a, coupons=c) * chance(app=a) for a in (0, 1)) for c in (0, 1))

        fair = self.found.details["fair"]
        self.assertAlmostEqual(fair["yes"], by_hand(1), places=5)
        self.assertAlmostEqual(fair["no"], by_hand(0), places=5)
        self.assertAlmostEqual(fair["yes"], 0.58, delta=0.005)  # The world the counts were drawn from: 58% against 44%.
        self.assertAlmostEqual(fair["no"], 0.44, delta=0.005)
        self.assertAlmostEqual(self.found.details["plain"]["yes"], 0.67, delta=0.005)  # Plainly 67% against 38%.
        self.assertEqual((self.found.details["way"], self.found.details["through"]), ("through", ["coupons"]))
        self.assertEqual(self.found.status, "supported")


# ---------------------------------------------------------------- 5 everyday life: the Wi-Fi fault

FAULTS = ["neighbours crowd the channel", "router overheats", "provider's line is overloaded", "one device hogs the line"]
PRIOR = [.35, .15, .30, .20]
SIGNS = {"cable_slow": ([.05, .60, .95, .90], 5), "better_5ghz": ([.90, .15, .05, .10], 3), "router_hot": ([.10, .85, .10, .15], 1),
         "fine_alone": ([.10, .10, .10, .92], 15)}
FIXES = {"change the channel": ([1, 0, 0, 0], 10), "buy a new router": ([.6, 1, 0, 0], 120),
         "complain to the provider": ([0, 0, 1, 0], 60), "limit that device": ([0, 0, 0, 1], 15)}


def wifi():
    """The study's evening Wi-Fi fault (made up)."""
    return {"things": {"fault": FAULTS, **{name: ["no", "yes"] for name in SIGNS}},
            "labels": {"fault": "the fault", "cable_slow": "whether the cable is slow in the evening too",
                       "better_5ghz": "whether it is better on the 5 GHz band", "router_hot": "whether the router is hot to the touch",
                       "fine_alone": "whether it is fine with every other device off"},
            "arrows": [f"fault -> {name}" for name in SIGNS],
            "chances": [{"of": "fault", "chances": dict(zip(FAULTS, PRIOR))}] + [
                {"of": name, "given": {"fault": fault}, "chances": {"no": round(1 - p, 2), "yes": p}}
                for name, (ps, _) in SIGNS.items() for fault, p in zip(FAULTS, ps)],
            "diagnose": {"cause": "fault", "checks": {name: cost for name, (_, cost) in SIGNS.items()},
                         "fixes": {fix: {"takes": takes, "works": dict(zip(FAULTS, works))} for fix, (works, takes) in FIXES.items()},
                         "if_it_fails": 180, "unit": "minutes", "claim": ["neighbours crowd the channel", "<", 0.5]}}


def by_hand_wifi(belief, fails=180):
    """The cheapest fix and what it costs on average: what it takes, and 180 minutes more when it does not work."""
    return min((sum(p * (takes + (1 - w) * fails) for p, w in zip(belief, works)), fix) for fix, (works, takes) in FIXES.items())


def by_hand_check(check, fails=180):
    yes, price = SIGNS[check]
    total, after = price, {}
    for answer in ("no", "yes"):
        joint = [p * (y if answer == "yes" else 1 - y) for p, y in zip(PRIOR, yes)]
        cost, fix = by_hand_wifi([j / sum(joint) for j in joint], fails)
        total, after[answer] = total + sum(joint) * cost, fix
    return total, after


def first_by_hand(fails):
    """The check to do first when a fix that fails costs this much more, or None to act at once."""
    now = by_hand_wifi(PRIOR, fails)[0]
    costs = {check: by_hand_check(check, fails)[0] for check in SIGNS}
    best = min(costs, key=lambda check: (costs[check], check))
    return best if costs[best] < now - 1e-9 * max(1.0, now) else None


class Wifi(unittest.TestCase):
    """Everyday life. Check the cable first: 106 minutes against 127. Feeling the router is worth nothing."""

    @classmethod
    def setUpClass(cls):
        cls.found = ask(wifi())

    def test_acting_now_and_each_check_first_match_plain_enumeration(self):
        details = self.found.details
        now, fix = by_hand_wifi(PRIOR)
        self.assertEqual((round(now, 1), fix), (127.0, "change the channel"))
        self.assertEqual(details["now"], {"cost": 127.0, "fix": "change the channel"})
        for check in SIGNS:
            cost, after = by_hand_check(check)
            self.assertAlmostEqual(details["checks"][check]["cost"], cost, delta=0.001)  # Six significant digits.
            self.assertEqual(details["checks"][check]["after"], after)
        self.assertEqual(details["first"], "cable_slow")
        self.assertAlmostEqual(details["checks"]["cable_slow"]["cost"], 105.6, places=1)
        self.assertEqual(by_hand_check("router_hot")[1], {"no": "change the channel", "yes": "change the channel"})
        self.assertEqual([name for name, row in details["checks"].items() if row["changes_nothing"]], ["router_hot"])
        self.assertIn("Checking whether the router is hot to the touch is worth nothing", details["says"])
        self.assertEqual(self.found.status, "supported")

    def test_where_another_check_comes_first_matches_plain_enumeration(self):
        # By hand on a grid of tenths of a minute: below 42.4 act at once, then the 5 GHz band first, from 98.6 the cable.
        flips = self.found.details["flips"]
        self.assertEqual([(f["side"], f["first"]) for f in flips], [("under", "better_5ghz")])
        at = 180 * flips[0]["scale"]
        self.assertAlmostEqual(at, 98.6, delta=0.1)
        self.assertEqual(first_by_hand(at * 1.0001), "cable_slow")
        self.assertEqual(first_by_hand(at * 0.9999), "better_5ghz")
        self.assertEqual(first_by_hand(180 * 10), "cable_slow")  # Ten times as much changes nothing.
        self.assertIn("Checking whether the cable is slow in the evening too first stays best at every cost tried for a fix that "
                      "does not work, from 98.6 minutes to 1,800 minutes on top, the most tried; with less, check whether it is "
                      "better on the 5 GHz band first.",
                      self.found.details["says"])

    def test_what_the_cable_answer_tells_matches_bayes_by_hand(self):
        pull = next(p for p in self.found.details["shows"]["pulls"] if p.get("check") == "cable_slow" and p["answer"] == "yes")
        joint = [p * y for p, y in zip(PRIOR, SIGNS["cable_slow"][0])]
        for fault, share in zip(FAULTS, joint):
            self.assertAlmostEqual(pull["belief"][fault], share / sum(joint), places=3)

    def test_with_the_fault_known_the_fix_is_the_cheapest_for_it_and_no_check_pays(self):
        known = {p["cause"]: p for p in self.found.details["shows"]["pulls"] if p["pull"] == "known"}
        self.assertEqual(sorted(known), sorted(FAULTS))
        for k, fault in enumerate(FAULTS):
            cost, fix = by_hand_wifi([1.0 if i == k else 0.0 for i in range(len(FAULTS))])
            self.assertEqual(known[fault]["now"], {"cost": round(cost, 1), "fix": fix})
            self.assertEqual(known[fault]["belief"], {other: 1.0 if other == fault else 0.0 for other in FAULTS})
            self.assertEqual((known[fault]["first"], known[fault]["next"]), (None, None))
        self.assertEqual(known["router overheats"]["now"], {"cost": 120.0, "fix": "buy a new router"})


# ---------------------------------------------------------------- 6 engineering and money: the boiler

def boiler(after="nothing"):
    """The study's boiler (made up): replace now for 2,900, or risk an emergency replacement for 3,700."""
    return {"wait": {"act": "replace the boiler", "risk": "it breaks down", "periods": ["winter 1", "winter 2", "winter 3", "winter 4"],
                     "act_cost": 2900, "chance": [.03, .05, .12, .30], "wrong_cost": 3700, "gain": 130, "after": after,
                     "unit": "pounds", "claim": [">", 0]}}


def plan_by_hand(ask, k):
    """Expected cost of acting in period k unless it went wrong first. k past the last period never acts."""
    n, total, waiting = len(ask["periods"]), 0.0, 1.0
    each = {key: ask[key] if isinstance(ask[key], list) else [ask[key]] * n for key in ("act_cost", "wrong_cost")}
    for t in range(n):
        weight = (1 - ask.get("discount", 0)) ** t
        total -= weight * ask["gain"] * (1 - waiting)
        if t < k:
            total += weight * waiting * ask["chance"][t] * each["wrong_cost"][t]
            waiting *= 1 - ask["chance"][t]
        elif t == k:
            total += weight * waiting * (each["act_cost"][t] - ask["gain"])
            waiting = 0.0
    if ask["after"] == "act anyway":
        total += (1 - ask.get("discount", 0)) ** n * waiting * each["act_cost"][-1]
    return total


def look_ahead(ask, t=0):
    """Backward induction: the best expected cost from period t on, still not done, acting or waiting each period."""
    n = len(ask["periods"])
    each = {key: ask[key] if isinstance(ask[key], list) else [ask[key]] * n for key in ("act_cost", "wrong_cost")}
    if t == n:
        return each["act_cost"][-1] if ask["after"] == "act anyway" else 0.0
    weight = 1 - ask.get("discount", 0)
    gains = sum(ask["gain"] * weight ** s for s in range(1, n - t))  # From the next period to the last.
    act = each["act_cost"][t] - ask["gain"] - gains
    wait = ask["chance"][t] * (each["wrong_cost"][t] - gains) + (1 - ask["chance"][t]) * weight * look_ahead(ask, t + 1)
    return min(act, wait)


class Boiler(unittest.TestCase):
    """Engineering and money. Waiting wins only because nothing is paid after the fourth winter."""

    def test_every_plan_matches_plain_arithmetic_and_look_ahead(self):
        for after, best in (("nothing", 1561.03), ("act anyway", 2380.0)):
            found = ask(boiler(after))
            plans = [plan_by_hand(boiler(after)["wait"], k) for k in range(5)]
            for engine_cost, hand in zip(found.details["plans"], plans):
                self.assertAlmostEqual(engine_cost, hand, places=2)
            self.assertAlmostEqual(found.details["cost"], look_ahead(boiler(after)["wait"]), places=2)
            self.assertAlmostEqual(found.details["cost"], best, places=2)
        self.assertEqual(ask(boiler()).status, "supported")
        self.assertEqual(ask(boiler("act anyway")).status, "counterexample")

    def test_where_it_turns_matches_solving_by_hand(self):
        found = ask(boiler())
        flip = next(f for f in found.details["flips"] if f["of"] == "act_cost")
        never = plan_by_hand(boiler()["wait"], 4)  # Waiting all four winters does not depend on the price of acting.
        self.assertAlmostEqual(flip["scale"] * 2900, never + 4 * 130, places=1)  # Acting now costs price less four gains.
        self.assertIn("It turns to acting now if the cost of acting were under 2,081 pounds instead of 2,900.", found.details["says"])
        self.assertEqual(found.details["shows"]["flips"], found.details["flips"])  # The form writes its amounts from these.


# ---------------------------------------------------------------- 7 relationships, where the topic resists

def therapy():
    """Made up: of 400 couples in therapy, 220 were together three years later; of 1,600 others, 1,120."""
    return {"things": {"therapy": ["no", "yes"], "together": ["no", "yes"]},
            "labels": {"therapy": "couples therapy", "together": "staying together", "trouble": "how troubled the couple was"},
            "arrows": ["therapy -> together"], "hidden": {"trouble": ["therapy", "together"]},
            "counts": [{"therapy": "yes", "together": "yes", "n": 220}, {"therapy": "yes", "together": "no", "n": 180},
                       {"therapy": "no", "together": "yes", "n": 1120}, {"therapy": "no", "together": "no", "n": 480}],
            "effect": {"of": "therapy", "doing": "yes", "instead": "no", "on": "together", "outcome": "yes", "claim": [">", 0],
                       "words": {"doing": "couples in therapy", "instead": "the others", "outcome": "were together three years later"}}}


def world(helps):
    """A world with a hidden trouble that fits the counts exactly: 30% troubled, half of them and 1 in 14 others in therapy,
    and therapy changing the chance of staying together by `helps` for every couple. Solved by hand for that."""
    troubled, therapy_if = Fraction(3, 10), {1: Fraction(1, 2), 0: Fraction(1, 14)}
    in_therapy = {t: (troubled if t else 1 - troubled) * therapy_if[t] for t in (0, 1)}
    out = {t: (troubled if t else 1 - troubled) * (1 - therapy_if[t]) for t in (0, 1)}
    # Solve for the chance of staying together without therapy, troubled or not, from the two seen shares.
    a1, a0 = in_therapy[1] / sum(in_therapy.values()), in_therapy[0] / sum(in_therapy.values())
    b1, b0 = out[1] / sum(out.values()), out[0] / sum(out.values())
    seen_in, seen_out = Fraction(220, 400) - helps, Fraction(1120, 1600)
    stay1 = (seen_in * b0 - seen_out * a0) / (a1 * b0 - b1 * a0)
    stay0 = (seen_out - b1 * stay1) / b0
    stays = {(t, th): (stay1 if t else stay0) + (helps if th else 0) for t in (0, 1) for th in (0, 1)}
    counts = {(th, tog): sum((in_therapy if th else out)[t] * (stays[t, th] if tog else 1 - stays[t, th]) for t in (0, 1)) * 2000
              for th in (0, 1) for tog in (0, 1)}
    effect = sum((troubled if t else 1 - troubled) * (stays[t, 1] - stays[t, 0]) for t in (0, 1))
    return counts, effect, stays


class Therapy(unittest.TestCase):
    """Relationships, made up. It cannot be known: two worlds fit the counts exactly, one where therapy helps and one where it harms."""

    def test_two_worlds_fit_the_same_counts_with_opposite_effects(self):
        found = ask(therapy())
        self.assertEqual((found.status, found.details["way"], found.details["knowable_if_measured"]), ("inconclusive", "cannot", [["trouble"]]))
        for helps in (Fraction(1, 10), Fraction(-1, 20)):
            counts, effect, stays = world(helps)
            self.assertEqual(counts, {(1, 1): 220, (1, 0): 180, (0, 1): 1120, (0, 0): 480})
            self.assertEqual(effect, helps)
            self.assertTrue(all(0 <= share <= 1 for share in stays.values()))
        self.assertIn("These numbers cannot say what couples therapy does to staying together: how troubled the couple was "
                      "could drive both", found.details["says"])

    def test_once_trouble_is_measured_the_fair_comparison_finds_each_world_again(self):
        for helps in (Fraction(1, 10), Fraction(-1, 20)):
            _, effect, stays = world(helps)
            troubled, therapy_if = Fraction(3, 10), {1: Fraction(1, 2), 0: Fraction(1, 14)}
            rows = []
            for t, th, tog in product((0, 1), repeat=3):
                p = (troubled if t else 1 - troubled) * (therapy_if[t] if th else 1 - therapy_if[t]) * (stays[t, th] if tog else 1 - stays[t, th])
                rows.append({"trouble": ("calm", "troubled")[t], "therapy": ("no", "yes")[th], "together": ("no", "yes")[tog],
                             "n": round(p * 1_000_000)})
            binding = therapy()
            binding.pop("hidden")
            binding["labels"].pop("trouble")
            binding.update(things={**binding["things"], "trouble": ["calm", "troubled"]}, counts=rows,
                           arrows=["trouble -> therapy", "trouble -> together", "therapy -> together"])
            found = ask(binding)
            self.assertEqual(found.details["hold"], ["trouble"])
            self.assertAlmostEqual(found.details["difference"], float(effect), delta=0.003)


# ---------------------------------------------------------------- 8 taste, where the topic resists

# Made up: 1,200 wines scored by critics. Dearer wines are aged in oak more often and score higher anyway, and no wine over
# 30 euros went without oak. Scored 90 or more, scored less.
OAK = {("under 15", "no"): (40, 360), ("under 15", "yes"): (30, 170), ("15 to 30", "no"): (45, 155),
       ("15 to 30", "yes"): (90, 210), ("over 30", "no"): (0, 0), ("over 30", "yes"): (110, 90)}


def oak():
    rows = [{"price": price, "oak": oaked, "score": score, "n": n} for (price, oaked), (high, low) in OAK.items()
            for score, n in (("90 or more", high), ("under 90", low))]
    return {"things": {"price": ["under 15", "15 to 30", "over 30"], "oak": ["no", "yes"], "score": ["under 90", "90 or more"]},
            "labels": {"price": "the price in euros", "oak": "ageing in oak", "score": "the critics' score"},
            "arrows": ["price -> oak", "price -> score", "oak -> score"], "counts": rows,
            "effect": {"of": "oak", "doing": "yes", "instead": "no", "on": "score", "outcome": "90 or more", "claim": [">", 0],
                       "words": {"doing": "oaked wines", "instead": "unoaked wines", "outcome": "scored 90 or more"}}}


class Oak(unittest.TestCase):
    """Taste, made up. No unoaked wine over 30 euros was scored, and what such a wine would score decides even the sign."""

    def test_the_missing_group_decides_the_answer_by_hand(self):
        found = ask(oak())
        weight = {price: sum(sum(OAK[price, o]) for o in ("no", "yes")) / 1200 for price in ("under 15", "15 to 30", "over 30")}
        oaked = sum(weight[p] * OAK[p, "yes"][0] / sum(OAK[p, "yes"]) for p in weight)

        def unoaked(guess):
            return sum(weight[p] * (OAK[p, "no"][0] / sum(OAK[p, "no"]) if sum(OAK[p, "no"]) else guess) for p in weight)

        self.assertGreater(oaked - unoaked(0), 0.14)  # If such a wine never scored 90, oak looks good.
        self.assertLess(oaked - unoaked(1), 0)  # If it always did, oak looks bad.
        self.assertEqual(found.status, "inconclusive")
        self.assertEqual(found.details["unseen"], [{"thing": "score", "given": {"price": "over 30", "oak": "no"}}])
        self.assertIsNone(found.details["fair"])
        self.assertIn("nobody was counted with the price in euros over 30 and ageing in oak no", found.details["says"])
        # Cutting any arrow would need what such a wine scores, so no cut can be worked out either.
        cuts = [p for p in found.details["shows"]["pulls"] if p["pull"] == "cut"]
        self.assertEqual(len(cuts), 3)
        self.assertTrue(all(p["unseen"] and p["compare"] is None for p in cuts))


# ---------------------------------------------------------------- 9 everyday fault from records: a car that will not start

CAUSES = ["battery is flat", "starter motor failed", "immobiliser blocks it"]
CARS = {"battery is flat": (240, {"lights_dim": .85, "clicks": .70}),
        "starter motor failed": (110, {"lights_dim": .10, "clicks": .60}),
        "immobiliser blocks it": (50, {"lights_dim": .10, "clicks": .10})}
CHECKS = ("lights_dim", "clicks")
# Trying the spare key is a fix, not a check: when it starts the car, nothing more is needed.
CAR_FIXES = {"jump start it": ([.9, 0, 0], 20), "try the spare key": ([.05, .05, .9], 20),
             "call the breakdown service": ([1, .8, .7], 90)}


def car_counts():
    """Made up: a garage's records of 401 cars whose engine would not turn (400 shared out, then rounded)."""
    rows = []
    for cause, (count, shares) in CARS.items():
        for answers in product(("no", "yes"), repeat=len(CHECKS)):
            p = 1.0
            for name, answer in zip(CHECKS, answers):
                p *= shares[name] if answer == "yes" else 1 - shares[name]
            rows.append({"cause": cause, **dict(zip(CHECKS, answers)), "n": round(count * p)})
    return rows


def car():
    return {"things": {"cause": CAUSES, **{name: ["no", "yes"] for name in CHECKS}},
            "labels": {"cause": "the cause", "lights_dim": "whether the dashboard lights dim as you turn the key",
                       "clicks": "whether it clicks as you turn the key"},
            "arrows": [f"cause -> {name}" for name in CHECKS], "counts": car_counts(),
            "diagnose": {"cause": "cause", "checks": {"lights_dim": 1, "clicks": 1},
                         "fixes": {fix: {"takes": takes, "works": dict(zip(CAUSES, works))} for fix, (works, takes) in CAR_FIXES.items()},
                         "if_it_fails": 120, "unit": "minutes", "claim": ["battery is flat", ">", 0.5]}}


class Car(unittest.TestCase):
    """Everyday fault from records. Look at the dashboard lights first; listening for the click is worth nothing."""

    @classmethod
    def setUpClass(cls):
        cls.found = ask(car())
        rows = car_counts()
        n = {c: sum(r["n"] for r in rows if r["cause"] == c) for c in CAUSES}
        cls.yes = {(c, k): sum(r["n"] for r in rows if r["cause"] == c and r[k] == "yes") / n[c] for c in CAUSES for k in CHECKS}
        cls.prior = [n[c] / sum(n.values()) for c in CAUSES]

    @staticmethod
    def best(belief, fails=120):
        return min((sum(p * (takes + (1 - w) * fails) for p, w in zip(belief, works)), fix) for fix, (works, takes) in CAR_FIXES.items())

    def by_hand(self, check, fails=120):
        """Looking first, then the best fix after each answer, counted from the records."""
        total, after = 1, {}
        for answer in ("no", "yes"):
            joint = [p * (self.yes[c, check] if answer == "yes" else 1 - self.yes[c, check]) for p, c in zip(self.prior, CAUSES)]
            cost, fix = self.best([j / sum(joint) for j in joint], fails)
            total, after[answer] = total + sum(joint) * cost, fix
        return total, after

    def first_by_hand(self, fails):
        now = self.best(self.prior, fails)[0]
        costs = {check: self.by_hand(check, fails)[0] for check in CHECKS}
        best = min(costs, key=lambda check: (costs[check], check))
        return best if costs[best] < now - 1e-9 * max(1.0, now) else None

    def test_the_plan_matches_counting_the_records_by_hand(self):
        found = self.found
        self.assertAlmostEqual(found.details["now"]["cost"], self.best(self.prior)[0], places=3)
        for check in CHECKS:
            cost, after = self.by_hand(check)
            self.assertAlmostEqual(found.details["checks"][check]["cost"], cost, delta=0.001)
            self.assertEqual(found.details["checks"][check]["after"], after)
        self.assertEqual(found.details["first"], "lights_dim")
        self.assertIn("If no, try the spare key; if yes, jump start it.", found.details["says"])
        self.assertEqual([k for k, row in found.details["checks"].items() if row["changes_nothing"]], ["clicks"])
        self.assertAlmostEqual(found.details["belief"]["battery is flat"], self.prior[0], places=4)
        low, high = found.details["margins"]["belief"]
        self.assertLess(low, self.prior[0])
        self.assertGreater(high, self.prior[0])
        self.assertEqual(found.status, "supported")

    def test_where_acting_at_once_comes_first_matches_counting_by_hand(self):
        # By hand on a grid of tenths of a minute: the lights first from 27.1 minutes to 451.1, acting at once outside.
        under, over = self.found.details["flips"]
        self.assertEqual((under["side"], under["first"], under["fix"]), ("under", None, "jump start it"))
        self.assertEqual((over["side"], over["first"], over["fix"]), ("over", None, "call the breakdown service"))
        for flip, inside in ((under, 1.0001), (over, 0.9999)):
            at = 120 * flip["scale"]
            self.assertEqual(self.first_by_hand(at * inside), "lights_dim")
            self.assertIsNone(self.first_by_hand(at / inside))
        self.assertIn("at every cost tried for a fix that does not work, from 27 minutes to 451 minutes on top: with less, jump "
                      "start it at once; with more, call the breakdown service at once.", self.found.details["says"])


# ---------------------------------------------------------------- 10 money: a ticket now or later

def ticket():
    """Made up: a concert ticket costs 80 this week and 5 less each week after, but may sell out; resale then costs 150."""
    return {"wait": {"act": "buy the ticket", "risk": "it sells out", "periods": ["week 1", "week 2", "week 3", "week 4"],
                     "act_cost": [80, 75, 70, 65], "chance": [.05, .10, .20, .35], "wrong_cost": 150, "gain": 0,
                     "after": "act anyway", "unit": "euros", "claim": [">", 0]}}


class Ticket(unittest.TestCase):
    """Money. Wait one week, then buy: 78.75 euros on average against 80 now."""

    def test_the_plan_matches_backward_induction(self):
        found = ask(ticket())
        plans = [plan_by_hand(ticket()["wait"], k) for k in range(5)]
        self.assertEqual([round(p, 2) for p in plans], [80.0, 78.75, 81.6, 91.86, 112.21])
        for engine_cost, hand in zip(found.details["plans"], plans):
            self.assertAlmostEqual(engine_cost, hand, places=2)
        self.assertAlmostEqual(found.details["cost"], look_ahead(ticket()["wait"]), places=6)
        self.assertEqual(found.details["plan"], ["wait", "act"])
        self.assertIn("Best to wait and buy the ticket in week 2, unless it sells out first: 78.8 euros on average", found.details["says"])
        flip = next(f for f in found.details["flips"] if f["of"] == "act_cost")
        # Acting now (80 s) against waiting a week (0.05 x 150 + 0.95 x 75 s) trade places where 8.75 s = 7.5.
        self.assertAlmostEqual(flip["scale"], 7.5 / 8.75, places=5)


if __name__ == "__main__":
    unittest.main()
