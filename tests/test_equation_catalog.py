import contextlib
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import unittest

from formalgen.equation_catalog import check_equation, lookup
from formalgen.solvergen import main


PREFIX = "srsd-feynman/"


class EquationCatalogTests(unittest.TestCase):
    def test_lists_all_source_equations_with_revision_and_license(self):
        with contextlib.redirect_stdout(StringIO()) as output:
            main(["equations"])
        catalog = next(item for item in json.loads(output.getvalue()) if item["id"] == "srsd-feynman")
        self.assertEqual(len(set(catalog["equations"])), 120)
        self.assertEqual(catalog["source"]["license"], "MIT")
        record = lookup(PREFIX + "feynman-i.12.1")
        self.assertEqual(record["source"]["symbol"], "FeynmanICh12Eq1")
        self.assertEqual(record["source"]["revision"], catalog["source"]["revision"])

    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_affine_friction_and_gravitational_energy(self):
        fixtures = (
            ("feynman-i.12.1", {"x0": ["0.2", "0.3"], "x1": [1, 1]}, ["0.2", "0.3"]),
            ("feynman-i.14.3", {"x0": ["1/2", "1/2"], "x1": ["1/2", "1"]}, ["2.4516625", "4.903325"]),
        )
        for identifier, box, want in fixtures:
            with self.subTest(equation=identifier):
                result = check_equation(lookup(PREFIX + identifier), box, want)
                self.assertEqual([item["status"] for item in result["checks"]],
                                 ["supported", "supported", "supported"])
                self.assertEqual(result["checks"][0]["details"]["enclosure"], result["target"])

    def test_spring_power_has_interval_evidence_and_scoped_z3_status(self):
        result = check_equation(lookup(PREFIX + "feynman-i.14.4"),
                                {"x0": [100, 100], "x1": ["1/10", "1/5"]}, ["1/2", 2])
        self.assertEqual([item["status"] for item in result["checks"]], ["supported", "skipped"])
        self.assertEqual(result["checks"][0]["details"]["enclosure"], ["1/2", "2"])

    def test_incomplete_box_and_unsupported_expression(self):
        with self.assertRaisesRegex(ValueError, "each declared variable"):
            check_equation(lookup(PREFIX + "feynman-i.12.1"), {"x0": [0, 1]}, [0, 1])
        result = check_equation(lookup(PREFIX + "feynman-i.6.20a"), {"x0": [0, 1]}, [0, 1])
        self.assertEqual([item["status"] for item in result["checks"]], ["skipped", "skipped"])

    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_range_check_reports_a_counterexample(self):
        example = Path(__file__).parents[1] / "examples/equations/feynman-friction.json"
        fixture = json.loads(example.read_text())
        fixture["target"][1] = "0.25"
        result = check_equation(lookup(PREFIX + "feynman-i.12.1"), **fixture)
        self.assertEqual([item["status"] for item in result["checks"]],
                         ["counterexample", "supported", "counterexample"])


if __name__ == "__main__":
    unittest.main()
