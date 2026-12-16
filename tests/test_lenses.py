"""Hold every lens to the bar in formalgen/phenomena/evidence.py."""

from importlib.resources import files
import json
from math import isclose
import re
from unittest import TestCase
from unittest.mock import patch

from formalgen import phenomena
from formalgen.phenomena import FAMILIES, MODELS, evidence, model, neutral, predict, standing
from formalgen.phenomena.interventions import intervention
from milfoil import agent
from milfoil.experiments import compile_experiment, run_experiment
from milfoil.inquiry import lens_spec
from milfoil.manifest import template


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return isclose(a, b, rel_tol=1e-5) if type(a) is float else a == b


class LensTests(TestCase):
    def test_own_test_and_invariants(self):
        for name in MODELS:
            module = model(name)
            laws = module.invariants()
            with self.subTest(name=name):
                self.assertEqual(laws[0]["name"], FAMILIES[name]["descriptors"]["Symmetry and invariants"])
                self.assertIn(module.SPEC["basis"], evidence.BASES)
                for outcome in [*module.own_test(), *laws]:
                    self.assertTrue(outcome["passed"], outcome)

    def test_a_wrong_output_is_caught(self):
        for name in MODELS:
            module = model(name)
            right = module.predict
            for key in module.SPEC["outputs"]:
                def wrong(*args, **kwargs):
                    result = right(*args, **kwargs)
                    return result | {key: result[key] + 1e-3 * (1 + abs(result[key]))}

                def passes(part):
                    try:
                        return all(outcome["passed"] for outcome in part())
                    except (ArithmeticError, ValueError, StopIteration):
                        return False

                with self.subTest(name=name, output=key), patch.object(module, "predict", wrong):
                    self.assertFalse(all(map(passes, (module.checks, module.own_test, module.invariants))))

    def test_stored_standings_match_a_fresh_measurement(self):
        for name in MODELS:
            with self.subTest(name=name):
                self.assertTrue(same(json.loads(json.dumps(evidence.measure(name))), standing(name)))

    def test_every_table_names_its_source_and_is_used(self):
        folder = files(phenomena)
        used = {table for name in MODELS for table in re.findall(r'table\("(\w+)"\)', folder.joinpath(f"{name}.py").read_text("utf-8"))}
        stored = {path.name.removesuffix(".json") for path in folder.joinpath("data").iterdir()}
        self.assertEqual(used, stored)
        for name in stored:
            with self.subTest(name=name):
                record = evidence.table(name)
                self.assertTrue(record["rows"] and record["locator"] and record["licence"] and record["retrieved"])
                self.assertRegex(record["source"], r"^https?://\S+$")

    def test_verdict_needs_many_sources_and_a_clear_gap(self):
        names = [f"source {i}" for i in range(40)]
        lens = dict(rival="a guess", unit="sources", error="off", source="", locator="", scope="")
        for other, verdict in ((2, "better"), (.5, "worse")):
            judged = evidence.versus({n: (1, other) for n in names}, **lens)
            self.assertEqual((judged["verdict"], judged["agree"]), (verdict, 1))
        split = evidence.versus({n: (1, 2 * (i % 2)) for i, n in enumerate(names)}, **lens)
        self.assertEqual(split["verdict"], "unclear")
        self.assertEqual(split["held_back"]["sources"] + split["chosen_on"]["sources"], 40)
        self.assertEqual(evidence.versus({n: (1, 2) for n in names[:9]}, **lens)["verdict"], "too few")

    def test_a_verdict_that_hangs_on_the_split_says_so(self):
        # A single outlier decides. It clouds the gap in whichever half it lands.
        names = [f"source {i}" for i in range(40)]
        lens = dict(rival="a guess", unit="sources", error="off", source="", locator="", scope="")
        judged = evidence.versus({n: (20 if n == names[0] else 1, 1.5) for n in names}, **lens)
        self.assertLess(judged["agree"], 2 / 3)
        self.assertIn("A close call", evidence._sentence(judged))


class NeutralTests(TestCase):
    def test_inputs_gained_later_leave_earlier_results_alone(self):
        for name in MODELS:
            later = neutral(name)
            example = model(name).SPEC["example"]
            short = {key: value for key, value in example.items() if key not in later}
            with self.subTest(name=name):
                self.assertEqual(predict(name, short), predict(name, short | later))

    def test_plans_state_them_without_changing_the_manifest(self):
        full = template("radiation") | dict(displays=["radiance"])
        short = full | dict(fixed={k: v for k, v in full["fixed"].items() if k != "scattering"})
        plan = compile_experiment(short)
        self.assertEqual(plan["neutral"], {"scattering": 0})
        self.assertNotIn("scattering", plan["manifest"]["fixed"])
        self.assertNotIn("neutral", compile_experiment(full))
        self.assertEqual(*(run_experiment(m)["result"]["rows"] for m in (short, full)))
        with self.assertRaisesRegex(ValueError, "Missing inputs"):
            compile_experiment(short | dict(fixed={}))


class StandingTests(TestCase):
    def test_desk_and_agent_see_the_same_grade(self):
        catalog = agent.run(dict(version="milfoil/v1", operation="catalog"))["result"]
        for name in MODELS:
            self.assertEqual(catalog["standing"][name], lens_spec(name)["standing"]["grade"])

    def test_examples_reach_the_phenomenon(self):
        def sweep(name):
            item = intervention(name)
            (axis, values), = item["controls"].items()
            return [predict(name, item["fixed"] | {axis: value}) for value in values]

        reacting, replaying = (row["final_K"] for row in sweep("feedback"))
        self.assertGreater(reacting - replaying, 5)
        self.assertEqual([row["largest"] > 0 for row in sweep("percolation")], [True, False, True])
        self.assertEqual([row["order"] > 0 for row in sweep("criticality")], [False, False, True])
        mild, none = (row["crowd_after"] - row["crowd_before"] for row in sweep("sorting"))
        self.assertEqual(none, 0)
        self.assertGreater(mild, .15)
