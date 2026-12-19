from pathlib import Path
import unittest

from formalgen.lean_static import emit_lean
from formalgen.library import read_case
from formalgen.verification import categorical_contract


class CompositionDomainTests(unittest.TestCase):
    def test_require_a_state_for_every_valid_parameter_setting(self):
        case = read_case(Path(__file__).parents[1] / "examples/sunflower_bamboo")
        model = case["candidate"]
        source = emit_lean(model, case["reference"])
        required = categorical_contract(model, "static_maps")["declarations"]
        statements = {"nonempty_parameters": "∃ p : O0, ValidParameters p"}
        for i in range(1, len(model["objects"]) + 1):
            statements[f"nonempty_O{i}"] = f"∀ p : O0, ValidParameters p → ∃ x : O{i}, ValidO{i} p x"
        for name, statement in statements.items():
            with self.subTest(theorem=name):
                self.assertIn(f"theorem {name} : {statement} := by", source)
                self.assertIn(f"LeanStaticComposition.{name}", required)
                self.assertIn(f"LeanStaticComposition.{name}", case["proofs"]["proofs"])
