"""Model excerpts retain the evidence needed to interpret a real run."""

import json
import unittest

from milfoil import run_experiment
from milfoil.findings import excerpt
from milfoil.manifest import canonical
from milfoil.workbench import experiments


class FindingsTests(unittest.TestCase):
    def read(self, response):
        original = canonical(response)
        text = excerpt(response)
        self.assertLessEqual(len(text), 12000)
        self.assertEqual(original, canonical(response))
        return json.loads(text)

    def test_long_study_keeps_selected_probe_and_exploration(self):
        source = experiments()["Heat transfer"]
        source["controls"] = dict(time_s=list(range(100, 0, -1)))
        source["patterns"] = dict(warming=dict(display="temperature_K", ranks=[0, 1]))
        source["cutoffs"] = dict(outflow_W=dict(start=0, step="1/1000", count=80001))
        receipt = run_experiment(source)
        data = self.read(dict(ok=True, result=receipt))
        result = receipt["result"]
        study = result["design"]
        test = study["next_test"]
        self.assertEqual(data["design"]["next_test"], test)
        self.assertEqual(data["design"]["tests"][test], study["tests"][test])
        self.assertEqual(data["design"]["assumption"], study["assumption"])
        self.assertEqual(data["design"]["ranking"][0], study["ranking"][0])
        self.assertEqual(data["patterns"]["small"]["warming"]["count"], 99)
        self.assertEqual(data["cutoffs"]["large"]["outflow_W"]["thresholds"], 80001)
        self.assertEqual(data["surfaces"]["small"]["ranges"], result["surfaces"]["small"]["ranges"])
        self.assertEqual(data["roles"], receipt["plan"]["roles"])
        self.assertEqual(data["coverage"], receipt["plan"]["profile"])
        self.assertIn("design", data["abridged"])
        self.assertGreater(len(data["rows"]), 0)
        self.assertEqual(data["remaining_rows"] + data["omitted_rows"] + len(data["rows"]), 100)

    def test_oversized_claim_keeps_real_counterexample_and_limits(self):
        source = experiments()["Tank capacity"]
        source["claims"][0]["statement"] += " " * 12000
        receipt = run_experiment(source)
        evidence = receipt["result"]["evidence"]
        witness = evidence["profiles"]["mathematical_possibility"][0]["evidence"][0]
        for result in (receipt, evidence):
            report = self.read(dict(ok=True, result=result))
            self.assertEqual(report["evidence"]["checks"], [witness])
            self.assertEqual(report["evidence"]["status_counts"], {"counterexample": 1})

    def test_what_only_the_page_draws_never_reaches_the_agent(self):
        drawn = dict(draws=[[i / 7, i % 5] for i in range(4000)])
        claim = dict(id="answer", question="mathematical_possibility", statement="The tank holds a week of rain.",
                     assumptions=["rain = 40 mm a day."], domain={"rain": ["30", "50"]})
        check = dict(solver="pymc", claim_id="answer", kind="uncertainty", status="supported", limitations=[],
                     details=dict(says="It holds in 9 of 10 cases.", average=0.9, shows=drawn))
        response = dict(ok=True, result=dict(profiles={"mathematical_possibility": [dict(claim=claim, evidence=[check])]}))
        seen, = self.read(response)["result"]["profiles"]["mathematical_possibility"]
        self.assertEqual(seen["claim"], claim, "The claim was dropped to make room for the drawing")
        self.assertEqual(seen["evidence"][0]["details"], dict(says="It holds in 9 of 10 cases.", average=0.9))
        receipt = run_experiment(experiments()["Tank capacity"])
        witness = receipt["result"]["evidence"]["profiles"]["mathematical_possibility"][0]["evidence"][0]
        witness["details"]["shows"] = drawn
        report = self.read(dict(ok=True, result=receipt))
        kept, = (row for group in report["evidence"]["profiles"].values() for claim in group for row in claim["evidence"])
        self.assertEqual(kept["details"], {key: value for key, value in witness["details"].items() if key != "shows"})

    def test_wide_sweep_and_failure_messages_are_bounded(self):
        receipt = run_experiment(experiments()["Resonance sweep"])
        data = self.read(dict(ok=True, result=receipt))
        self.assertGreater(data["surfaces_omitted"], 0)
        self.assertEqual(len(data["surfaces"]) + data["surfaces_omitted"], len(receipt["result"]["surfaces"]))
        failure = dict(ok=False, error="invalid_request", message="Unknown lens")
        self.assertEqual(self.read(failure), failure)
        short = self.read(failure | dict(message="🌡" * 15000))
        self.assertFalse(short["ok"])
        self.assertTrue(short["omitted"])
