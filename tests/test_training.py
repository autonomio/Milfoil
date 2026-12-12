import contextlib
from fractions import Fraction
from importlib.util import find_spec
from io import StringIO
import itertools
import json
import unittest

from formalgen.equation_catalog import check_equation, lookup
from formalgen.solvergen import main
from formalgen.training import _comparisons


def references(*args):
    with contextlib.redirect_stdout(StringIO()) as output:
        main(["training", *args])
    return {entry["id"]: entry for entry in json.loads(output.getvalue())}


class TrainingTests(unittest.TestCase):
    def test_matched_grid_and_device_filter(self):
        data = references()["m1-max"]
        rows = data["observations"]
        keys = [(r["device"], r["width"], r["seed"]) for r in rows]
        expected = itertools.product(("cpu", "gpu"), (64, 128, 256), (11, 23, 37))
        self.assertCountEqual(keys, expected)
        self.assertEqual(list(references("--device", "cpu")), ["m1-max"])
        self.assertEqual(references("--device", "gpu")["m1-max"]["observations"],
                         [r for r in rows if r["device"] == "gpu"])
        for row in rows:
            self.assertEqual(row["parameters"], {64: 107969, 128: 412481, 256: 1611329}[row["width"]])
            for name in ("background", "dense", "sparse"):
                sample = row[name]
                for key in ("elapsed_ns", "cpu_mj", "gpu_mj", "dram_mj"):
                    self.assertGreater(sample[key], 0)
                if name != "background":
                    self.assertGreater(sample["nll_micronats"], 0)
                    self.assertTrue(0 <= sample["correct"] <= data["protocol"]["test_targets"])

    def test_published_power_is_in_watts(self):
        rows = references("--device", "gpu")["efficientllm"]["observations"]
        self.assertCountEqual([(r["attention"], r["parameters_b"]) for r in rows],
                              itertools.product(("MQA", "GQA", "MLA", "NSA"), ("0.5", "1.5", "3")))
        nsa = next(r for r in rows if r["attention"] == "NSA" and r["parameters_b"] == "3")
        bounds = {"average_power": [nsa["power_w"]] * 2, "elapsed_time": [nsa["s_per_step"]] * 2}
        report = check_equation(lookup("ml-training/training-energy"), bounds, ["301.575648"] * 2)
        self.assertEqual(report["checks"][0]["status"], "supported")

    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_paired_results_and_tie(self):
        data = references("--check")
        self.assertNotIn("comparisons", data["efficientllm"])
        checks = data["m1-max"]["comparisons"]
        self.assertEqual(len(checks), 2 * 3 * 4)
        first = {c["claim"]["id"]: c["claim"]["domain"]["paired_gains"]["seed_11"] for c in checks}
        self.assertEqual(first["cpu-64-correct"], 37012 - 33088)
        self.assertEqual(first["cpu-64-energy_mj"], (146183 + 194939 + 51738) - (73267 + 99098 + 27453))
        self.assertEqual(first["gpu-64-elapsed_ns"], 7707358459 - 2191195875)
        self.assertEqual(first["gpu-64-nll_micronats"], 268606559531 - 254067712119)
        for check in checks:
            gains = check["claim"]["domain"]["paired_gains"]
            self.assertEqual(len(gains), 3)
            expected = "supported" if min(gains.values()) > 0 else "counterexample"
            self.assertEqual(check["evidence"][0]["status"], expected)

        rows = references("--device", "cpu")["m1-max"]["observations"]
        pair = rows[0]
        pair["sparse"]["correct"] = pair["dense"]["correct"]
        check = next(c for c in _comparisons(rows) if c["claim"]["id"] == "cpu-64-correct")
        evidence = check["evidence"][0]
        self.assertEqual(evidence["status"], "counterexample")
        witness = evidence["counterexample"]["assignments"]
        self.assertEqual(Fraction(witness["seed_11"]), 1)
