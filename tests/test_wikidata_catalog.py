from importlib.util import find_spec
import json
from pathlib import Path
import unittest

from formalgen.equation_catalog import check_equation, lookup
from formalgen.unit_catalog import check_dimensions


class WikidataCatalogTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_pinned_formula_ranges(self):
        path = Path(__file__).parents[1] / "examples/equations/wikidata-ideal-gas.json"
        gas = json.loads(path.read_text())
        examples = (
            ("ideal-gas-pressure", gas["bounds"], gas["target"], ["supported"] * 3),
            ("ohm-current-from-resistance", {"V": [6, 12], "R": [3, 3]}, [2, 4], ["supported"] * 3),
            ("hooke-force", {"k": [5, 5], "delta_l": [1, 2]}, [5, 10], ["supported"] * 3),
            ("kinetic-energy", {"m": [2, 2], "v": [3, 4]}, [9, 16], ["supported", "skipped"]),
        )
        for slug, bounds, target, statuses in examples:
            with self.subTest(equation=slug):
                record = lookup("wikidata/" + slug)
                report = check_equation(record, bounds, target)
                self.assertEqual([item["status"] for item in report["checks"]], statuses)
                self.assertEqual(report["checks"][0]["details"]["enclosure"], report["target"])
                self.assertEqual(check_dimensions(record)["status"], "supported")
                source = record["source"]
                self.assertEqual(source["license"], "CC0-1.0")
                self.assertIn(f"oldid={source['revision']}", source["url"])
                self.assertTrue(source["statement"].startswith(source["entity"] + "$"))


if __name__ == "__main__":
    unittest.main()
