"""Eight worked questions for SymPy, from eight fields, two of which resist numbers. For each, SymPy reads the shared
formula and works the law out again from SymPy code beside it, and a second method that uses neither SymPy nor that
formula checks what it brings back: the value at the best guess, where it tips, and what it comes down to.

The questions are in tests/fixtures/sympy_worked.json. Run with PYTHONPATH=. so that this checkout's formalgen is read."""

import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from formalgen import milfoil as solving
from formalgen.milfoil import Claim, Stage, evaluate
from formalgen.solvers import _sympy_rule as R

ROOT = Path(__file__).parents[1]
QUESTIONS = json.loads((ROOT / "tests" / "fixtures" / "sympy_worked.json").read_text())


def _evidence(name, code=False):
    question = QUESTIONS[name]
    fuller = dict(code=question["code"]) | ({"quantities": question["code_quantities"]} if "code_quantities" in question else {})
    parameters = dict(model=question["model"]) | (dict(fuller=dict(sympy=fuller)) if code else {})
    with patch.object(solving, "FULLER", solving.CODE):
        (found,) = evaluate(Claim(id=name, statement="A worked question.", parameters=parameters), [Stage(("sympy",))])["evidence"]
    return found


def _law(found, values):
    """The result SymPy's rule gives in one world, worked out as the page works it out."""
    rule = found["details"]["shows"]["rule"]
    return R.work(rule["gives"][rule["result"]][0], {**rule.get("fixed", {}), **values})


def _worlds(name, count, seed=5):
    rows = QUESTIONS[name]["model"]["quantities"]
    rng = np.random.default_rng(seed)
    return [{key: float(rng.uniform(row["low"], row["high"])) for key, row in rows.items()} for _ in range(count)]


def _close(test, found, expected, within=2e-6):
    """Details keep six digits, so a second method agrees to within that."""
    test.assertLess(abs(found / expected - 1), within, (found, expected))


def _bisect(f, low, high, steps=80):
    """Where f changes sign between low and high, by halving."""
    below = f(low) > 0
    for _ in range(steps):
        middle = (low + high) / 2
        low, high = (middle, high) if (f(middle) > 0) == below else (low, middle)
    return (low + high) / 2


# ---------------------------------------------------------------- Second methods. None uses SymPy or the shared formula.


def queue_simulated(minutes_between, seconds, customers=1_000_000, seed=1):
    """Lindley's recursion: each customer waits for the one before, less the gap between them."""
    rng = np.random.default_rng(seed)
    gaps, serve = rng.exponential(minutes_between, customers), rng.exponential(seconds / 60, customers)
    wait = total = 0.0
    for k in range(1, customers):
        wait = max(0.0, wait + serve[k - 1] - gaps[k])
        total += wait
    return total / (customers - 1)


def queue_mean_value(minutes_between, seconds):
    """Pollaczek and Khinchine's mean wait for any service time: the arrival rate times the mean square of a service, over
    twice the time the till stands idle. An exponential service has a mean square of twice its mean squared."""
    arrive, mean = 1 / minutes_between, seconds / 60
    return arrive * 2 * mean**2 / (2 * (1 - arrive * mean))


def cars(speed, reaction, grip, gap=2.0, dt=1e-3):
    """Both cars stepped through time, each braking as hard as the road lets it once it brakes. The closest they come
    and where they rest, in metres."""
    speed, reaction, grip = (np.asarray(v, float) for v in (speed, reaction, grip))
    brake = grip * 9.81
    lead_x, lead_v = speed / 3.6 * gap, speed / 3.6
    me_x, me_v = np.zeros_like(speed), speed / 3.6
    closest, t = lead_x - me_x, 0.0

    def step(x, v, braking):
        a = np.where(braking, brake, 0.0)
        stops = braking & (v <= a * dt)
        moved = np.where(stops, np.divide(v**2, 2 * a, out=np.zeros_like(v), where=a > 0), v * dt - a * dt**2 / 2)
        return x + moved, np.where(stops, 0.0, v - a * dt)

    while (me_v > 0).any():
        lead_x, lead_v = step(lead_x, lead_v, np.ones(speed.shape, bool))
        me_x, me_v = step(me_x, me_v, t >= reaction)
        t += dt
        closest = np.minimum(closest, lead_x - me_x)
    return closest, lead_x - me_x


def caffeine_stepped(half_life, hours=8.0, steps=8000):
    """The body clears caffeine in proportion to what is left, stepped with Runge and Kutta's rule."""
    k, c, h = math.log(2) / half_life, 120.0, hours / steps
    for _ in range(steps):
        k1 = -k * c
        k2 = -k * (c + h * k1 / 2)
        k3 = -k * (c + h * k2 / 2)
        k4 = -k * (c + h * k3)
        c += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return c


def loan_amortized(rate, years, principal=200_000.0):
    """The payment that brings the balance to nothing, month by month, found by halving."""
    def left(payment):
        balance = principal
        for _ in range(round(12 * years)):
            balance = balance * (1 + rate / 12) - payment
        return balance

    return _bisect(left, 0.0, principal)


def ice_stepped(degrees, days, k=2.2, density=917.0, latent=334_000.0):
    """The ice thickened in small steps, each freezing what the heat leaving up through it allows. In cm."""
    h, t, end = 1e-4, 0.0, days * 86400

    def rate(thick):
        return k * degrees / (density * latent * thick)

    while t < end:
        dt = min(1e-3 * h / rate(h), end - t)
        h += dt * rate(h + dt * rate(h) / 2)
        t += dt
    return 100 * h


def quarrel_stepped(cool_1, cool_2, answer_1, answer_2, start=(5.0, 5.0), days=400.0, dt=0.01):
    """Two angers stepped through time: the share of the anger left at the end."""
    x, y = start
    for _ in range(int(days / dt)):
        x, y = x + dt * (-cool_1 * x + answer_1 * y), y + dt * (answer_2 * x - cool_2 * y)
        if abs(x) + abs(y) > 1e6:
            break
    return (abs(x) + abs(y)) / sum(start)


def song_table(catchiness, wears_off, listens=np.arange(0, 80, 0.001)):
    """Liking after each number of listens, as a table: where it is highest."""
    liking = catchiness * listens * np.exp(-listens / wears_off)
    return float(listens[np.argmax(liking)])


def ladder_balanced(angle, grip, ladder_kg, me_kg, length, g=9.81):
    """The ladder's three balances solved as numbers: across, up, and turning about its foot. The grip to spare."""
    a = math.radians(angle)
    # Unknowns: the floor's friction, the floor's push and the wall's push.
    forces = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, length * math.sin(a)]])
    loads = np.array([0.0, (ladder_kg + me_kg) * g, (ladder_kg / 2 + me_kg) * g * length * math.cos(a)])
    friction, push, _ = np.linalg.solve(forces, loads)
    return grip - friction / push


class WorkedQuestions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.formula = {name: _evidence(name) for name in QUESTIONS}
        cls.code = {name: _evidence(name, code=True) for name in QUESTIONS}

    def details(self, name):
        return self.formula[name]["details"]

    def test_eight_fields_two_of_which_resist_numbers(self):
        self.assertEqual(len({question["field"] for question in QUESTIONS.values()}), 8)
        self.assertGreaterEqual(sum(question["resists"] for question in QUESTIONS.values()), 2)
        for name, found in self.formula.items():
            with self.subTest(name):
                self.assertEqual(found["status"] in ("supported", "inconclusive", "counterexample"), True, found)
                self.assertLessEqual(len(json.dumps(found["details"]["shows"])), 256 << 10)

    def test_from_the_code_sympy_works_out_the_law_the_formula_writes(self):
        for name, found in self.code.items():
            with self.subTest(name):
                details = found["details"]
                self.assertTrue(details["says"].startswith("From the code, SymPy works out "), details.get("says", details))
                self.assertTrue(details["compared"]["same"], details["says"])
                self.assertIn("The formula is the same law, written another way.", details["says"])
                self.assertEqual(found["status"], self.formula[name]["status"])
                self.assertEqual(details["flips"].keys(), self.details(name)["flips"].keys())
                for quantity, places in details["flips"].items():
                    np.testing.assert_allclose(places, self.details(name)["flips"][quantity], rtol=1e-9)

    def test_till(self):
        details = self.details("till")
        self.assertIn("It comes down to seconds_to_serve*(seconds_to_serve + 180) < 10800*minutes_between_customers.",
                      details["says"])
        self.assertLess(abs(queue_simulated(2.5, 92.5) / details["at_best"] - 1), 0.04)
        _close(self, _bisect(lambda s: queue_mean_value(2.5, s) - 3, 75, 110), details["flips"]["seconds_to_serve"][0])
        _close(self, _bisect(lambda m: queue_mean_value(m, 92.5) - 3, 2, 3), details["flips"]["minutes_between_customers"][0])
        for world in _worlds("till", 300):
            s, m = world["seconds_to_serve"], world["minutes_between_customers"]
            if s / 60 < m and abs(queue_mean_value(m, s) - 3) > 1e-3:
                self.assertEqual(s * (s + 180) < 10800 * m, queue_mean_value(m, s) < 3, world)
        self.assertIn("It holds where seconds to serve/minutes between customers < 60, the case at your best guess.",
                      self.code["till"]["details"]["says"])

    def test_two_seconds(self):
        details = self.details("two_seconds")
        # The third review's: what it comes down to names reaction time's one flip, so the line of flips leaves it out, and
        # the core then said it as reaction_time < 2, with neither the reader's words nor the seconds. It says it in words.
        self.assertIn("room_left = 5*speed*(gap_seconds - reaction_time)/18. Grip drops out altogether: the law does not depend on it. "
                      "It comes down to reaction time below 2 seconds. Speed drops out: it changes how big room left is, never "
                      "whether it is above 0 m.", details["says"])
        self.assertEqual((details["comes_down_to"]["text"], details["shows"]["told"]["reaction_time"]), ("reaction_time < 2", ["2"]))
        worlds = [w for w in _worlds("two_seconds", 40) if abs(w["reaction_time"] - 2) > 0.02]
        closest, rest = cars(*(np.array([w[key] for w in worlds]) for key in ("speed", "reaction_time", "grip")))
        for world, near, there in zip(worlds, closest, rest):
            self.assertEqual(near > 0, world["reaction_time"] < 2, world)
            self.assertAlmostEqual(there, _law(self.formula["two_seconds"], world), delta=0.1)
        # The speed and the grip change how close they come, never whether they touch.
        near, _ = cars([50, 130, 130, 50], [1.9, 1.9, 2.1, 2.1], [0.9, 0.3, 0.9, 0.3])
        self.assertEqual(list(near > 0), [True, True, False, False])

    def test_caffeine(self):
        details = self.details("caffeine")
        # The tip, 5.047436..., to six digits on the side where the claim holds: it holds at 5.04743 and fails at 5.04744.
        self.assertIn("It comes down to half life at most 5.04743 hours.", details["says"])
        _close(self, caffeine_stepped(5.0), details["at_best"])
        _close(self, _bisect(lambda h: caffeine_stepped(h, steps=2000) - 40, 3, 7), details["flips"]["half_life"][0])

    def test_loan(self):
        details = self.details("loan")
        _close(self, loan_amortized(0.04, 20), details["at_best"])
        _close(self, _bisect(lambda r: loan_amortized(r, 20) - 1200, 0.02, 0.06), details["flips"]["rate"][0])
        (years,) = details["flips"]["years"]
        self.assertTrue(loan_amortized(0.04, math.floor(years)) > 1200 > loan_amortized(0.04, math.ceil(years)))
        self.assertIn("It takes 200,000 as given.", details["says"])

    def test_ice(self):
        details = self.details("ice")
        self.assertIn("ice = 3.5231*sqrt(days)*sqrt(degrees_below_freezing). It comes down to "
                      "days*degrees_below_freezing >= 8.05656.", details["says"])
        self.assertLess(abs(ice_stepped(5.5, 3.75) / details["at_best"] - 1), 2e-3)
        self.assertLess(abs(_bisect(lambda d: ice_stepped(5.5, d) - 10, 0.5, 7) / details["flips"]["days"][0] - 1), 2e-3)
        for world in _worlds("ice", 40):
            degrees, days = world["degrees_below_freezing"], world["days"]
            if abs(degrees * days / 8.05656 - 1) > 0.01:
                self.assertEqual(ice_stepped(degrees, days) >= 10, degrees * days >= 8.05656, world)
        self.assertIn("It takes 2.2, 917 and 334,000 as given.", details["says"])
        self.assertIn("It takes 2.2, 917 and 334,000 as given.", self.code["ice"]["details"]["says"])

    def test_quarrel(self):
        details = self.details("quarrel")
        self.assertIn("It comes down to cool_1*cool_2 > answer_1*answer_2.", details["says"])
        self.assertIn("Anger 1 and anger 2 drop out of it.", self.code["quarrel"]["details"]["says"])
        for world in _worlds("quarrel", 30):
            margin = world["cool_1"] * world["cool_2"] - world["answer_1"] * world["answer_2"]
            if abs(margin) > 0.02:
                for start in ((5.0, 5.0), (1.0, 9.0)):
                    self.assertEqual(quarrel_stepped(*world.values(), start=start) < 1e-3, margin > 0, (world, start))

    def test_song(self):
        details = self.details("song")
        self.assertIn("It comes down to listens < wears_off_after. Catchiness drops out: it changes how big liking gained is, "
                      "never whether it is above 0.", details["says"])
        for catchiness in (1, 5, 10):
            for wears_off in (5, 12.5, 30):
                self.assertAlmostEqual(song_table(catchiness, wears_off), wears_off, delta=0.001)
        _close(self, details["flips"]["listens"][0], 17.5)

    def test_ladder(self):
        details = self.details("ladder")
        self.assertIn("Length drops out altogether: the law does not depend on it. It comes down to "
                      "2*grip*(ladder_kg + me_kg)*sin(pi*angle/180) >= (ladder_kg + 2*me_kg)*cos(pi*angle/180).", details["says"])
        for world in _worlds("ladder", 40):
            spare = ladder_balanced(**world)
            self.assertAlmostEqual(spare, _law(self.formula["ladder"], world), 9)
            a = math.radians(world["angle"])
            side = 2 * world["grip"] * (world["ladder_kg"] + world["me_kg"]) * math.sin(a) - (world["ladder_kg"] + 2 * world["me_kg"]) * math.cos(a)
            if abs(spare) > 1e-6:
                self.assertEqual(spare >= 0, side >= 0, world)
        _close(self, _bisect(lambda g: ladder_balanced(70, g, 14, 77.5, 5.5), 0.2, 0.6), details["flips"]["grip"][0])


if __name__ == "__main__":
    unittest.main()
