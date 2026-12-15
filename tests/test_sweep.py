from collections import Counter
from itertools import product
import json
from math import inf, nextafter
import unittest
from unittest.mock import patch

from formalgen.phenomena import predict
from milfoil.sweep import Sweep, Thresholds


class SweepTests(unittest.TestCase):
    def test_profile_is_lazy_even_when_execution_would_exceed_budget(self):
        axis = {"start": "-1/2", "step": "1e-6", "count": 1_000_001}
        args = ({"b": axis, "a": axis}, {"x": {"terms": {"a": 1, "b": -1}}})
        plan = Sweep(*args, budget=10)
        profile = plan.profile()
        self.assertEqual(profile["logical_points"], 1_000_001 ** 2)
        self.assertEqual(profile["evaluations"], 2_000_001)
        self.assertEqual(profile["covered_points"], profile["logical_points"])
        self.assertEqual(profile["coverage"], "exact")
        profile["cardinalities"].clear()
        self.assertEqual(list(plan.profile()["cardinalities"]), ["a", "b"])
        with self.assertRaisesRegex(ValueError, "budget"):
            plan.points()
        exact = Sweep(*args, budget=2_000_001)
        self.assertEqual(next(exact.points()), ({"a": -0.5, "b": 0.5}, {"x": -1}, 1))

    def test_proportional_columns_match_literal_enumeration(self):
        for m, n, p, q in product((1, 2, 5), (1, 3, 6), (-3, -1, 1, 2), (-2, 1, 3)):
            with self.subTest(m=m, n=n, p=p, q=q):
                axes = {"a": {"start": 2, "step": -2, "count": m}, "b": list(range(n))}
                projection = {
                    "x": {"offset": 1, "terms": {"a": p, "b": q}},
                    "y": {"terms": {"a": -2 * p, "b": -2 * q}},
                }
                expected = Counter(p * (2 - 2 * i) + q * j for i, j in product(range(m), range(n)))
                sweep = Sweep(axes, projection, budget=len(expected))
                self.assertEqual(sweep.profile()["evaluations"], len(expected))
                actual = Counter()
                for controls, inputs, weight in sweep.points():
                    key = p * controls["a"] + q * controls["b"]
                    self.assertEqual(inputs, {"x": key + 1, "y": -2 * key})
                    actual[key] += weight
                self.assertEqual(actual, expected)

    def test_signed_sum_multiplicities_and_bounded_grouping(self):
        for counts in ((3, 5, 2), (2, 4, 3, 5), (2,) * 8, (2,) * 10):
            terms = {f"x{i}": (-1) ** i for i in range(len(counts))}
            axes = {k: list(range(n)) for k, n in zip(terms, counts)}
            expected = Counter(sum(a * b for a, b in zip(terms.values(), values))
                               for values in product(*axes.values()))
            sweep = Sweep(axes, {"x": {"terms": terms}}, budget=100)
            actual = Counter()
            for controls, inputs, weight in sweep.points():
                self.assertEqual(inputs["x"], sum(v * controls[k] for k, v in terms.items()))
                actual[inputs["x"]] += weight
            self.assertEqual(actual, expected)
            if len(counts) <= 8:
                self.assertEqual(sweep.profile()["evaluations"], len(expected))

    def test_independent_groups_multiply_with_implicit_and_constant_inputs(self):
        axes = {k: [0, 1, 2] for k in "abcdef"}
        projection = {
            "x": {"terms": {"a": 1, "b": 1}},
            "y": {"terms": {"c": 1, "d": -1}},
            "z": {"offset": 7, "terms": {"e": 0}},
        }
        sweep = Sweep(axes, projection, budget=75)
        points = list(sweep.points())
        self.assertEqual(len(points), 75)
        self.assertEqual(sum(w for _, _, w in points), 3 ** 6)
        for controls, inputs, weight in points:
            x, y = inputs["x"], inputs["y"]
            self.assertEqual(inputs["f"], controls["f"])
            self.assertEqual(inputs["z"], 7)
            self.assertEqual(weight, 3 * (3 - abs(x - 2)) * (3 - abs(y)))

    def test_other_inputs_and_irregular_axes_prevent_unsafe_folding(self):
        axes = {"c": [2, -1, 8], "b": [0, 1, 2], "a": [0, 1, 2]}
        projection = {
            "sum": {"terms": {"a": 1, "b": 1, "c": 1}},
            "diff": {"terms": {"a": 1, "b": -1}},
        }
        sweep = Sweep(axes, projection, budget=27)
        for point, ticks in zip(sweep.points(), product(range(3), repeat=3), strict=True):
            controls, inputs, weight = point
            a, b, c = controls.values()
            self.assertEqual(tuple(sweep.witness(controls).values()), ticks)
            self.assertEqual(inputs, {"sum": a + b + c, "diff": a - b})
            self.assertEqual(weight, 1)

    def test_direct_numeric_inputs_keep_native_representation(self):
        levels = [1.0, 2, -0.0, 1e23]
        plan = Sweep({"inflow": levels}, {}, budget=4)
        fixed = dict(initial=2**53, outflow=0, duration=1, capacity=10**24)
        for i, (controls, inputs, _) in enumerate(plan.points()):
            native = {"inflow": levels[i]}
            self.assertEqual(json.dumps(controls), json.dumps(native))
            self.assertEqual(json.dumps(inputs), json.dumps(native))
            self.assertEqual(plan.witness(controls), {"inflow": i})
            self.assertEqual(predict("balance", fixed | inputs), predict("balance", fixed | native))

    def test_decimal_ticks_and_affine_cancellation_survive_json(self):
        axes = {"a": {"start": "1/3", "step": "-1/3", "count": 3}, "b": [0.1, 0.2, 0.3]}
        projection = {"x": {"offset": "-1/10", "terms": {"b": 1, "a": "3/10"}}}
        sweep = Sweep(axes, projection, budget=5)
        points = json.loads(json.dumps(list(sweep.points()), allow_nan=False))
        self.assertEqual(Counter((v["x"], w) for _, v, w in points),
                         Counter([(-0.1, 1), (0, 2), (0.1, 3), (0.2, 2), (0.3, 1)]))
        for controls, inputs, _ in points:
            i, j = sweep.witness(controls).values()
            self.assertEqual(inputs["x"], (1 - i + j) / 10)
        for invalid in ({}, {"a": True, "b": 0.2}, {"a": 0, "b": 0.211}):
            with self.assertRaises(ValueError):
                sweep.witness(invalid)

    def test_seeded_sampling_covers_logical_coordinates_without_replacement(self):
        axis = {"start": 0, "step": 1, "count": 10 ** 12}
        axes = {"a": axis, "b": axis}
        projection = {"x": {"terms": {"a": 1, "b": -1}}}
        sweep = Sweep(axes, projection, budget=47, mode="sample", seed=3)
        profile = sweep.profile()
        self.assertEqual(profile["coverage"], "sampled")
        self.assertEqual(profile["logical_points"], 10 ** 24)
        self.assertEqual(profile["exact_evaluations"], 2 * 10 ** 12 - 1)
        self.assertEqual(profile["covered_points"], 47)
        self.assertEqual(profile["evaluations"], 47)
        points = list(sweep.points())
        self.assertEqual(points, list(sweep.points()))
        other = Sweep(axes, projection, budget=47, mode="sample", seed=4)
        self.assertNotEqual(points, list(other.points()))
        self.assertEqual(len({tuple(c.values()) for c, _, _ in points}), 47)
        self.assertTrue(all(w == 1 and x["x"] == c["a"] - c["b"] for c, x, w in points))
        dense = Sweep({"a": list(range(50))}, {}, budget=49, mode="sample")
        self.assertEqual(len({c["a"] for c, _, _ in dense.points()}), 49)

    def test_empty_grid_and_exact_when_sample_budget_suffices(self):
        self.assertEqual(list(Sweep({}, {}, budget=1).points()), [({}, {}, 1)])
        sweep = Sweep({"x": [1, 2]}, {"z": {"terms": {"x": 0}}}, budget=1, mode="sample")
        self.assertEqual(sweep.profile()["coverage"], "exact")
        self.assertEqual(list(sweep.points()), [({"x": 1}, {"z": 0}, 2)])

    def test_rejects_bad_specs_and_numeric_aliasing(self):
        grid = {"start": 0, "step": 1, "count": 3}
        for invalid in (
            [], [1, "1.0"], [True], [None], [float("inf")], ["NaN"], ["1/0"],
            [1, "1.00000000000000001"], {"count": 2}, dict(grid, extra=True),
            dict(grid, count=0), dict(grid, count=True), dict(grid, step=0),
            dict(grid, start=1, step="1e-20"), dict(grid, start="1e500"),
            ["1e1000000000"], ["1e-1000000000"], ["0." + "0" * 5000],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Sweep({"x": invalid}, {}, budget=2)
        for projection in (
            {"x": {"terms": {}}}, {"y": {"terms": {"z": 1}}}, {"": {"terms": {}}},
            {"y": {"terms": [], "offset": 1}}, {"y": {"terms": {}, "other": 1}},
            {"y": {"terms": {"x": True}}}, {"y": {"offset": 1}},
        ):
            with self.subTest(projection=projection), self.assertRaises(ValueError):
                Sweep({"x": [1]}, projection, budget=1)
        for options in ({"budget": True}, {"budget": 0}, {"mode": "auto"},
                        {"seed": 1.1}, {"seed": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Sweep({}, {}, **({"budget": 1} | options))
        projection = {"y": {"terms": {"x": "1e-20"}, "offset": 1}}
        with self.assertRaisesRegex(ValueError, "precision"):
            list(Sweep({"x": [0, 1]}, projection, budget=2).points())
        adjacent = [nextafter(1.0, 0), 1.0]
        sweep = Sweep({"x": adjacent}, {}, budget=2)
        self.assertEqual([sweep.witness(c)["x"] for c, _, _ in sweep.points()], [0, 1])


class ThresholdTests(unittest.TestCase):
    def test_rounding_warning_preserves_cutoff_membership_without_retained_ranges(self):
        cutoffs = Thresholds(dict(start=1, step=1, count=7), retain=0)
        value = nextafter(5, -inf)
        cutoffs.add(value, 7)
        cutoffs.add(5, 1)
        cutoffs.add(nextafter(4, inf), 3)
        self.assertEqual(cutoffs.report()["near_cutoffs"], [dict(index=4, bound=5, value=value),
                                                            dict(index=3, bound=4, value=nextafter(4, inf))])
        self.assertEqual(cutoffs.report()["hit_pairs"], 7 * 4 + 5 + 3 * 4)

    def test_billions_of_cutoffs_with_retained_prefix(self):
        count = 10 ** 10
        cutoffs = Thresholds({"start": 0, "step": "1/10", "count": count}, retain=2)
        for value, weight in [(-1, 3), (0, 2), (0.1, 1), (0.15, 3), (count, 4)]:
            cutoffs.add(value, weight)
        self.assertEqual(cutoffs.report(), {
            "thresholds": count, "covered_points": 13, "hit_pairs": 4 * count + 10,
            "range_count": 3, "omitted_ranges": 1,
            "ranges": [{"first": 0, "last": 0, "hits": 10}, {"first": 1, "last": 1, "hits": 8}],
        })

    def test_rational_boundaries_match_numeric_comparisons(self):
        for step in (3, 10):
            grid = {"start": -1, "step": f"1/{step}", "count": 2 * step + 1}
            ticks = [(i - step) / step for i in range(grid["count"])]
            observations = [(nextafter(t, d), w) for t in ticks
                            for d, w in [(-inf, 1), (t, 2), (inf, 4)]]
            cutoffs = Thresholds(grid, retain=len(ticks))
            for value, weight in observations:
                cutoffs.add(value, weight)
            report = cutoffs.report()
            expected = [sum(w for v, w in observations if v >= t) for t in ticks]
            self.assertEqual(report["ranges"], [
                {"first": i, "last": i, "hits": n} for i, n in enumerate(expected)
            ])
            self.assertEqual(report["hit_pairs"], sum(expected))

    def test_validation_and_hard_limit_leave_counts_intact(self):
        grid = {"start": 0, "step": 1, "count": 5}
        for spec in ([], dict(grid, step=-1), dict(grid, count=0)):
            with self.assertRaises(ValueError):
                Thresholds(spec, retain=1)
        with self.assertRaises(ValueError):
            Thresholds(grid, retain=-1)
        cutoffs = Thresholds(grid, retain=0)
        for args in [(inf, 1), (float("nan"), 1), (True, 1), (2, 0), (3, True)]:
            with self.assertRaises(ValueError):
                cutoffs.add(*args)
        with patch("milfoil.sweep._MAX_BREAKS", 1):
            cutoffs.add(1, 1)
            cutoffs.add(1, 2)
            with self.assertRaisesRegex(ValueError, "breaks"):
                cutoffs.add(2, 1)
        self.assertEqual(cutoffs.report(), {
            "thresholds": 5, "covered_points": 3, "hit_pairs": 6,
            "range_count": 2, "omitted_ranges": 2, "ranges": [],
        })
