import contextlib
from importlib.util import find_spec
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from formalgen.equation_catalog import lookup
from formalgen.information import calculate
from formalgen.solver_evidence import Claim
from formalgen.solvergen import Stage, evaluate, main


def cli(*args):
    with contextlib.redirect_stdout(StringIO()) as output:
        main(["equations", *args])
    return json.loads(output.getvalue())


def measure(name, **args):
    return calculate(lookup("information/" + name), args)


class InformationCatalogTests(unittest.TestCase):
    def test_records_are_linked_and_examples_execute(self):
        names = next(c["equations"] for c in cli() if c["id"] == "information")
        self.assertEqual(len(names), len(set(names)))
        plan = Path(__file__).parents[1] / "examples/equations/information-proofs.json"
        proofs = {c["id"] for c in json.loads(plan.read_text())["claims"]}
        for name in names:
            with self.subTest(name=name):
                key = "information/" + name
                record = lookup(key)
                self.assertTrue(set(record["related"]) <= set(names))
                self.assertTrue(all(record[k] for k in ("formula", "unit", "domain", "conditions", "example")))
                self.assertTrue(all(record["source"][k] for k in ("locator", "url", "revision")))
                if "lean_claim" in record:
                    self.assertIn(record["lean_claim"], proofs)
                if "inputs" in record:
                    self.assertIn("calculation", cli(key, "--example"))
                if "binding" in record and find_spec("z3"):
                    self.assertEqual(cli(key, "--example")["checks"][0]["status"], "supported")

    def test_file_check_and_failed_dispatch(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "p.json"
            path.write_text('{"p":[0,0.5,0.5],"unit":"nats"}')
            result = cli("information/entropy", "--check", str(path))
            self.assertAlmostEqual(result["calculation"]["value"], math.log(2))
            self.assertNotIn("checks", result)
            for args in (("information/entropy", "--dimensions"), ("information/fano", "--example"),
                         ("information/data-processing", "--check", str(path)),
                         ("ml-training/mean-loss", "--example")):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(StringIO()):
                    cli(*args)

    def test_joint_laws_and_xor(self):
        for p, expected in (([[.25, .25], [.25, .25]], 0), ([[.5, 0], [0, .5]], 1)):
            for name in ("mutual-information", "information-gain"):
                self.assertAlmostEqual(measure(name, p=p, unit="bits")["value"], expected)
            self.assertAlmostEqual(measure("conditional-entropy", p=p, unit="bits")["value"], 1 - expected)
        xor = [[[.25, 0], [0, .25]], [[0, .25], [.25, 0]]]
        self.assertAlmostEqual(measure("conditional-mutual-information", p=xor, unit="bits")["value"], 1)
        p = [[int(x // 32 == y) / 256 for y in range(8)] for x in range(256)]
        self.assertAlmostEqual(measure("conditional-entropy", p=p, unit="bits")["value"], 5)

    def test_zero_mass_disjoint_support_and_prediction(self):
        p, q = [1, 0], [0, 1]
        for name in ("cross-entropy", "kl-divergence"):
            self.assertEqual(measure(name, p=p, q=q, unit="nats")["value"], "infinity")
            self.assertEqual(measure(name, p=p, q=p, unit="nats")["value"], 0)
        self.assertEqual(measure("perplexity", p=p, q=q)["value"], "infinity")
        self.assertEqual(measure("perplexity", p=p, q=[.5, .5])["value"], 2)
        self.assertEqual(measure("jensen-shannon-divergence", p=p, q=q, unit="bits")["value"], 1)
        self.assertFalse(measure("kraft-sum", lengths=[1, 1, 1000])["prefix_code_possible"])
        self.assertEqual(measure("expected-length", p=[.75, .25], lengths=[1, 2])["value"], 1.25)

    @unittest.skipUnless(find_spec("scipy"), "SciPy is not installed")
    def test_compare_to_scipy(self):
        from scipy.stats import entropy
        from scipy.spatial.distance import jensenshannon

        p, q = [.1, .2, .7], [.3, .3, .4]
        self.assertAlmostEqual(measure("entropy", p=p, unit="bits")["value"], entropy(p, base=2))
        self.assertAlmostEqual(measure("kl-divergence", p=p, q=q, unit="nats")["value"], entropy(p, q))
        self.assertAlmostEqual(measure("jensen-shannon-divergence", p=p, q=q, unit="bits")["value"],
                               jensenshannon(p, q, base=2) ** 2)

    def test_malformed_inputs(self):
        for p in ([.4, .4], [-1, 2], [], [True], ["1"], [float("nan")], [[1]], [float("inf")]):
            with self.assertRaises(ValueError):
                measure("entropy", p=p, unit="bits")
        for name, args in (("entropy", dict(p=[1], unit="1")),
                           ("surprisal", dict(probability=2, unit="bits")),
                           ("mutual-information", dict(p=[[0], [0, 1]], unit="bits")),
                           ("kl-divergence", dict(p=[1], q=[0, 1], unit="bits")),
                           ("channel-capacity", dict(channel=[[1, 0], [.2, .7]], unit="bits")),
                           ("rate-distortion", dict(p=[1], distortion=[[1, 2]], budget=.5, unit="bits"))):
            with self.assertRaises(ValueError):
                measure(name, **args)

    def assert_bounds(self, result, want):
        self.assertTrue(result["converged"])
        self.assertLessEqual(result["lower"], want + 1e-12)
        self.assertGreaterEqual(result["upper"], want - 1e-12)
        self.assertAlmostEqual(result["upper"] - result["lower"], result["gap"])
        self.assertLess(result["gap"], 2e-9)

    def test_capacity_bounds(self):
        for channel, want in (([[1, 0, 0], [0, 1, 0]], 1), ([[.5, .5], [.5, .5]], 0),
                              ([[1, 0], [.5, .5]], math.log2(1.25)),
                              ([[.9, .1], [.1, .9]], 1 + .1 * math.log2(.1) + .9 * math.log2(.9)),
                              ([[.75, 0, .25], [0, .75, .25]], .75)):
            self.assert_bounds(measure("channel-capacity", channel=channel, unit="bits"), want)

    def test_rate_distortion_bounds(self):
        for d, want in ((0, 1), (.25, 1 + .25 * math.log2(.25) + .75 * math.log2(.75)), (.5, 0)):
            self.assert_bounds(measure("rate-distortion", p=[.5, .5, 0], budget=d, unit="bits",
                                       distortion=[[0, 1], [1, 0], [1, 1]]), want)


def check(binding):
    claim = Claim("test", "Information bound", parameters={"information": binding})
    return evaluate(claim, (Stage(("information",)),))["evidence"][0]


def row(terms, op=">=", rhs=0):
    return {"coefficients": terms, "op": op, "rhs": rhs}


class ShannonTests(unittest.TestCase):
    def test_invalid_claims_and_missing_z3(self):
        plan = lookup("information/data-processing")["binding"]
        for change in ({"variables": "XX"}, {"variables": "ABCDEFG"}, {"unit": "bytes"},
                       {"target": row({"H(A)": 1})}, {"target": row({"I(XY)": 1})},
                       {"target": row({"H(YY)": 1})}, {"assumptions": "independent"}):
            self.assertEqual(check(plan | change)["status"], "error")
        with patch("formalgen.solver_bounds.import_module", side_effect=ImportError):
            self.assertEqual(check(plan)["status"], "unavailable")

    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_missing_assumption_requires_concrete_witness(self):
        plan = lookup("information/data-processing")["binding"]
        result = check(plan | {"assumptions": []})
        self.assertEqual(result["status"], "counterexample")
        self.assertEqual(result["counterexample"]["outcomes"][1]["values"], [1, 0, 1])
        self.assertEqual(check(plan | {"assumptions": [], "unit": "nats"})["status"], "inconclusive")
        bound = lookup("information/compression-bound")["binding"]
        result = check(bound | {"assumptions": bound["assumptions"][:1]})
        self.assertEqual(result["status"], "inconclusive")
        self.assertIsNone(result["counterexample"])
        bound["assumptions"].append(row({"H(X)": 1}, "<=", 0))
        self.assertEqual(check(bound)["status"], "inconclusive")

    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_zhang_yeung_is_not_refuted_by_an_abstract_vector(self):
        # Dougherty, Freiling and Zeger, arXiv:1104.3602, §III.
        target = row({"I(A;B)": 1, "I(A;CD)": 1, "I(C;D|A)": 3, "I(C;D|B)": 1, "I(C;D)": -2})
        result = check(dict(variables="ABCD", unit="bits", assumptions=[], target=target))
        self.assertEqual(result["details"]["z3"]["negated_target"], "sat")
        self.assertEqual(result["status"], "inconclusive")
        self.assertIsNone(result["counterexample"])

    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_six_variables(self):
        assumptions = [row({f"I(A;{z}|{y})": 1}, "==") for y, z in zip("BCDE", "CDEF")]
        target = row({"I(A;B)": "1/2", "I(A;F)": "-1/2"})
        result = check(dict(variables="ABCDEF", unit="nats", assumptions=assumptions, target=target))
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["details"]["elemental_count"], 246)
