import contextlib
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from formalgen.solver_evidence import Claim
from formalgen.solver_thermo import coolprop
from formalgen.solvergen import main


class CoolPropTests(unittest.TestCase):
    def test_bad_input_and_unavailable_backend(self):
        binding = {"fluid": "Water", "output": "Dmass", "state": {"T": 450, "Q": 1}, "target": [4, 5]}
        with patch("formalgen.solver_thermo.import_module", side_effect=ImportError("missing")):
            self.assertEqual(coolprop(Claim("missing", "example", parameters=binding)).status, "unavailable")
            binding["state"]["T"] = True
            self.assertEqual(coolprop(Claim("invalid", "example", parameters=binding)).status, "error")

    @unittest.skipUnless(find_spec("CoolProp"), "CoolProp is not installed")
    def test_iapws_single_and_two_phase_references(self):
        plan = Path(__file__).parents[1] / "examples/equations/coolprop-water.json"
        with contextlib.redirect_stdout(StringIO()) as output:
            main([str(plan)])
        profiles = json.loads(output.getvalue())["profiles"]["physical_feasibility"]
        evidence = [item["evidence"][0] for item in profiles]
        self.assertEqual([item["status"] for item in evidence], ["supported"] * 3)
        self.assertEqual({item["details"]["unit"] for item in evidence}, {"Pa", "m/s", "kg/m^3"})

    @unittest.skipUnless(find_spec("CoolProp"), "CoolProp is not installed")
    def test_lists_fluids_and_can_check_a_second_fluid(self):
        with contextlib.redirect_stdout(StringIO()) as output:
            main(["fluids"])
        report = json.loads(output.getvalue())
        self.assertGreaterEqual(len(report["fluids"]), 137)
        self.assertIn("Nitrogen", report["fluids"])
        binding = {"fluid": "Nitrogen", "output": "Dmass", "state": {"T": 298.15, "P": 101325},
                   "target": [1.14, 1.15]}
        result = coolprop(Claim("nitrogen", "example", parameters=binding))
        self.assertEqual(result.status, "supported")
        binding["target"] = [2, 3]
        self.assertEqual(coolprop(Claim("wrong", "example", parameters=binding)).status, "inconclusive")


if __name__ == "__main__":
    unittest.main()
