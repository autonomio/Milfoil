"""Streaming summaries of regular and weighted experiment designs."""

from itertools import product
import json
import unittest

from solvergen.surface import Surface
from solvergen.sweep import Sweep


class SurfaceTests(unittest.TestCase):
    def test_inclusive_conjunction_and_single_point_regions(self):
        targets = {"a": {"min": 1, "max": 2}, "b": {"max": 4}, "c": {"min": 3}}
        surface = Surface(["a", "b", "c"], targets, {"x": 7}, regular=True, retain=4)
        readings = [(0, 4, 3), (1, 4, 3), (2, 4, 3), (1, 5, 3),
                    (1, 4, 3), (1, 4, 2), (3, 4, 3)]
        for i, (a, b, c) in enumerate(readings):
            surface.add(i, {"x": 10 - i}, dict(a=a, b=b, c=c), 1)
        result = surface.report()
        self.assertEqual((result["count"], result["hits"]), (7, 3))
        self.assertEqual(result["scan_axis"], "x")
        self.assertEqual(result["boundary_count"], 4)
        self.assertEqual([(edge["to"]["index"], edge["entering"]) for edge in result["boundaries"]],
                         [(1, True), (3, False), (4, True), (5, False)])
        self.assertEqual(result["region_count"], 2)
        self.assertEqual(result["minimum_region_size"], 1)
        self.assertEqual([(r["start"]["index"], r["end"]["index"], r["size"])
                          for r in result["regions"]], [(1, 2, 2), (4, 4, 1)])
        self.assertEqual(result["ranges"]["a"]["max"], dict(value=3, index=6, controls={"x": 4}))
        self.assertEqual(result["ranges"]["b"]["min"]["index"], 0)

    def test_never_connect_rows_or_columns_across_a_wrap(self):
        grid = {"row": 3, "column": 3, "constant": 1}
        surface = Surface(["v"], {"v": {"min": 1}}, grid, regular=True, retain=4)
        for i, v in enumerate([0, 0, 1, 1, 1, 1, 0, 0, 0]):
            surface.add(i, dict(row=i // 3, column=i % 3, constant=42), {"v": v}, 1)
        result = surface.report()
        self.assertEqual(result["scan_axis"], "column")
        self.assertEqual(result["boundary_count"], 1)
        self.assertEqual([r["size"] for r in result["regions"]], [1, 3])
        self.assertNotIn("constant", result["sensitivity"])

    def test_single_setting_is_a_region_without_sensitivity(self):
        surface = Surface(["v"], {"v": {"max": 2}}, {"x": 1}, regular=True, retain=0)
        surface.add(0, {"x": 4}, {"v": 2}, 1)
        result = surface.report()
        self.assertEqual((result["region_count"], result["boundary_count"]), (1, 0))
        self.assertEqual(result["minimum_region_size"], 1)
        self.assertIsNone(result["effect_basis"])

    def test_totals_and_narrowest_region_survive_truncation(self):
        for retain in (0, 1):
            with self.subTest(retain=retain):
                surface = Surface(["v"], {"v": {"min": 1}}, {"x": 10}, regular=True, retain=retain)
                for i, v in enumerate([1, 1, 1, 0, 1, 1, 0, 0, 0, 1]):
                    surface.add(i, {"x": i}, {"v": v}, 1)
                result = surface.report()
                self.assertEqual((result["count"], result["hits"]), (10, 6))
                self.assertEqual((result["boundary_count"], result["region_count"]), (4, 3))
                self.assertEqual(result["minimum_region_size"], 1)
                self.assertEqual(len(result["boundaries"]), retain)
                self.assertEqual(len(result["regions"]), retain)

    def test_weighted_points_do_not_imply_neighbors_or_effects(self):
        size = 10**12
        surface = Surface(["v"], {"v": {"max": 5}}, {"x": size}, regular=False, retain=2)
        surface.add(0, {"x": 0}, {"v": 5}, size - 7)
        surface.add(1, {"x": 1}, {"v": 6}, 7)
        result = surface.report()
        self.assertEqual((result["count"], result["hits"]), (size, size - 7))
        self.assertEqual(result["ranges"]["v"]["min"]["controls"], {"x": 0})
        for key in ("boundary_count", "region_count", "scan_axis", "effect_basis", "reference"):
            self.assertIsNone(result[key])
        for key in ("sensitivity", "interactions", "boundaries", "regions"):
            self.assertFalse(result[key])

    def test_sweep_order_and_integer_precision(self):
        sweep = Sweep({"y": [2**55 + 1, 0], "a": [1, 2, 3]}, {}, budget=6)
        surface = Surface(["y"], {"y": {"min": 1}}, sweep.profile()["cardinalities"],
                          regular=True, retain=0)
        for i, (controls, outputs, weight) in enumerate(sweep.points()):
            surface.add(i, controls, outputs, weight)
        result = surface.report()
        self.assertEqual(result["scan_axis"], "y")
        self.assertEqual(result["boundary_count"], 3)
        self.assertEqual(result["sensitivity"]["y"]["delta"]["y"], -(2**55 + 1))

    def test_anchored_factorial_contrasts(self):
        grid = {"z": 2, "x": 3, "y": 2}
        surface = Surface(["linear", "product"], {}, grid, regular=True, retain=0)
        settings = product((4, 9), (3, 20, 1), (2, 6))
        for i, (z, x, y) in enumerate(settings):
            surface.add(i, dict(z=z, x=x, y=y), dict(linear=z + x + y, product=z * y), 1)
        result = surface.report()
        self.assertIsNone(result["hits"])
        self.assertEqual(result["reference"]["controls"], {"z": 4, "x": 3, "y": 2})
        self.assertEqual(result["sensitivity"]["x"],
                         {"from": 3, "to": 1, "delta": {"linear": -2, "product": 0}})
        self.assertEqual(result["sensitivity"]["z"]["delta"]["product"], 10)
        pairs = {tuple(pair["axes"]): pair["delta"] for pair in result["interactions"]}
        self.assertEqual(pairs, {("z", "x"): {"linear": 0, "product": 0},
                                 ("z", "y"): {"linear": 0, "product": 20},
                                 ("x", "y"): {"linear": 0, "product": 0}})
        self.assertEqual(result["omitted_pairs"], 0)

    def test_huge_cardinalities_and_bounded_pair_storage(self):
        grid = {f"x{i}": 10**12 for i in range(20)}
        surface = Surface(["v"], {}, grid, regular=True, retain=0)
        surface.add(0, dict.fromkeys(grid, 0), {"v": 42}, 1)
        self.assertEqual(surface.report()["omitted_pairs"], 190)
        grid = {f"x{i}": 2 for i in range(12)}
        surface = Surface(["v"], {}, grid, regular=True, retain=0)
        for i, levels in enumerate(product((0, 1), repeat=len(grid))):
            controls = dict(zip(grid, levels))
            surface.add(i, controls, {"v": sum(controls.values())}, 1)
        result = surface.report()
        self.assertEqual(len(result["sensitivity"]), 12)
        self.assertEqual(len(result["interactions"]), 64)
        self.assertEqual(result["omitted_pairs"], 2)

    def test_snapshots_and_large_finite_outputs(self):
        surface = Surface(["v"], {}, {"x": 2}, regular=True, retain=1)
        controls, outputs = {"x": 0}, {"v": -1e308}
        surface.add(0, controls, outputs, 1)
        controls["x"], outputs["v"] = 1, 1e308
        surface.add(1, controls, outputs, 1)
        result = surface.report()
        self.assertIsNone(result["sensitivity"]["x"]["delta"]["v"])
        self.assertEqual(result["ranges"]["v"]["min"]["controls"]["x"], 0)
        json.dumps(result, allow_nan=False)
        result["ranges"]["v"]["min"]["controls"].clear()
        self.assertEqual(surface.report()["reference"]["controls"], {"x": 0})
