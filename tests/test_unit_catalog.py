import contextlib
from io import StringIO
import json
import unittest

from formalgen.equation_catalog import lookup
from formalgen.solvergen import main
from formalgen.unit_catalog import check_dimensions


class UnitCatalogTests(unittest.TestCase):
    def test_qudt_lookup_includes_all_seven_si_dimensions(self):
        with contextlib.redirect_stdout(StringIO()) as output:
            main(["units", "CD"])
        unit = json.loads(output.getvalue())
        self.assertEqual(unit["dimension"],
                         {"mol": "0", "A": "0", "m": "0", "cd": "1", "kg": "0", "K": "0", "s": "0"})
        self.assertEqual(unit["source"]["license"], "CC-BY-4.0")

    def test_catalog_examples_with_compound_units(self):
        examples = ("modelica-standard-library/translational-damper-force",
                    "modelica-standard-library/inductor-voltage",
                    "modelica-buildings/interior-fixed-convection-heat-flow")
        for name in examples:
            with self.subTest(equation=name):
                result = check_dimensions(lookup(name))
                self.assertEqual(result["status"], "supported")
                self.assertEqual(result["calculated"], result["declared"])

    def test_wrong_output_and_incompatible_operands(self):
        record = lookup("modelica-standard-library/thermal-conductor-heat-flow")
        self.assertEqual(check_dimensions(record | {"output": {"unit": "J"}})["status"], "incompatible")
        record["variables"]["T_b"]["unit"] = "s"
        with self.assertRaisesRegex(ValueError, "different dimensions"):
            check_dimensions(record)


if __name__ == "__main__":
    unittest.main()
