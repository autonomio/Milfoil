"""Exercise the same documents through Python and the public CLI."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import milfoil
from milfoil import agent
from milfoil.__main__ import main
from milfoil.skills import install_skill


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "milfoil"


def example(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def request(operation, **fields):
    return dict(version="milfoil/v1", operation=operation, **fields)


def cli(payload, *args):
    with patch("sys.stdin", io.StringIO(payload)), redirect_stdout(io.StringIO()) as output:
        code = main(["agent", *args])
    return code, json.loads(output.getvalue())


class AgentTests(unittest.TestCase):
    def test_discovery(self):
        code, schema = cli("", "--schema")
        self.assertEqual(code, 0)
        self.assertEqual(set(schema["request"]["discriminator"]["mapping"]),
                         {"catalog", "equation", "phenomenon", "investigate", "evaluate", "symbolic", "experiment", "behavior"})
        self.assertEqual(len(agent.run(request("catalog"))["result"]["behavior"]), 14)
        for variant in ("Success", "Failure"):
            self.assertTrue({"version", "ok"} <= set(schema["response"]["$defs"][variant]["required"]))
        catalog = agent.run(request("catalog"))["result"]
        self.assertEqual(catalog["package_version"], milfoil.__version__)
        self.assertIn("balance", catalog["phenomena"])
        self.assertIn("entropy", catalog["equations"]["information"])
        self.assertEqual(catalog["backends"]["interval"], "bound")
        self.assertEqual(catalog["statuses"], list(milfoil.STATUSES))

    def test_prediction_in_both_interfaces(self):
        document = example("agent")
        response = agent.run(document)
        self.assertEqual(cli(json.dumps(document)), (0, response))
        result = response["result"]
        self.assertEqual(result["prediction"]["outputs"], {"volume": 16, "change": 4, "lost": 0})
        self.assertEqual(milfoil.predict("01", document["inputs"]), result["prediction"]["outputs"])
        self.assertTrue(all(c["passed"] for c in result["reference_checks"]))
        self.assertEqual(document, example("agent"))

    def test_equation_cli_and_agent_agree_with_and_without_a_check_file(self):
        ref = "modelica-standard-library/thermal-conductor-heat-flow"
        fixture = EXAMPLES.parent / "equations/modelica-heat-flow.json"
        for args, fields in [([], {}), (["--check", str(fixture)], {"check": json.loads(fixture.read_text())})]:
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as output:
                main(["equations", ref, "--dimensions", *args])
                actual = json.loads(output.getvalue())
                result = agent.run(request("equation", reference=ref, dimensions=True, **fields))["result"]
                self.assertEqual(actual, result)
                self.assertEqual(actual["dimensions"]["status"], "supported")
                if args:
                    self.assertEqual(actual["checks"][0]["details"]["enclosure"], ["20", "50"])
                else:
                    self.assertNotIn("checks", actual)

    def test_information_example_and_investigation(self):
        entropy = agent.run(request("equation", reference="information/entropy", example=True))
        self.assertEqual(entropy["result"]["calculation"], {"unit": "bits", "value": 1.0})
        plan = example("investigation")
        design = agent.run(request("investigate", **plan))
        self.assertEqual(design["result"]["ranking"][0]["test"], "short")
        self.assertEqual(design["result"], milfoil.investigate(**plan))

    def test_evidence_keeps_counterexample_and_skipped_prerequisite(self):
        plan = example("tank")
        claim = plan["claims"][0]
        claim["parameters"]["interval"]["target"] = [16, 19]
        claim["parameters"]["z3"] = {}
        claim["stages"].append({"solvers": ["z3"], "requires_support": ["interval"]})
        response = agent.run(request("evaluate", **plan))
        self.assertTrue(response["ok"])
        engine = response["result"].pop("engine")  # An evaluation names the engine that ran it.
        self.assertEqual(engine["milfoil"], milfoil.__version__)
        self.assertEqual(response["result"], json.loads(json.dumps(milfoil.evaluate_plan(plan))))
        rows = response["result"]["profiles"]["mathematical_possibility"][0]["evidence"]
        self.assertEqual([row["status"] for row in rows], ["counterexample", "skipped"])
        self.assertEqual(rows[0]["counterexample"]["value"], "20")

    def test_native_authorization_is_host_only(self):
        doc = request("evaluate", **example("spring"))
        with patch("milfoil.agent.evaluate_plan", return_value={"profiles": {}}) as evaluate:
            self.assertFalse(agent.run(doc)["ok"])
            self.assertFalse(agent.run(doc | {"trusted_base": "."})["ok"])
            evaluate.assert_not_called()
            self.assertTrue(agent.run(doc, trusted_base=EXAMPLES)["ok"])
            self.assertEqual(evaluate.call_args.kwargs["base"], EXAMPLES)

    def test_an_evaluate_carries_at_most_32_claims_and_is_refused_plainly_past_them(self):
        claim = dict(parameters=dict(model=dict(quantities=dict(x=dict(low=0, high=1)), result="y", formula="2 * x", claim=["<", 3])),
                     stages=[dict(solvers=["sympy"])])
        claims = [dict(claim, id=f"c{i}") for i in range(agent.CLAIMS + 1)]
        with patch("milfoil.agent.evaluate_plan") as plan:
            response = agent.run(request("evaluate", claims=claims))
        plan.assert_not_called()  # Refused before anything runs.
        self.assertEqual((response["ok"], response["error"]), (False, "invalid_request"))
        self.assertEqual(response["message"], "evaluate.claims: 33 claims are more than the 32 one evaluate may carry. Send the rest in another evaluate")
        self.assertTrue(agent.run(request("evaluate", claims=claims[:agent.CLAIMS]))["ok"])
        self.assertEqual(agent.schema()["request"]["$defs"]["Evaluate"]["properties"]["claims"]["maxItems"], 32)

    def test_failure_contract(self):
        for invalid in ["{", "[]", '{"version":"milfoil/v1","operation":"catalog","operation":"catalog"}',
                        '{"version":"milfoil/v1","operation":"equation","reference":"x","check":{"x":NaN}}',
                        json.dumps(request("evaluate", claims=[])),
                        json.dumps(request("phenomenon", name="balance", inputs={"initial": True})),
                        json.dumps(request("equation", reference="unknown")),
                        json.dumps(request("catalog", extra=False)),
                        json.dumps(request("catalog") | {"version": "milfoil/v2"})]:
            with self.subTest(invalid=invalid):
                code, response = cli(invalid)
                self.assertEqual(code, 2)
                self.assertEqual(response["error"], "invalid_request")
                self.assertFalse(response["ok"])
                self.assertNotIn("result", response)
        with patch("milfoil.agent.report", side_effect=ImportError("optional dependency")):
            code, response = cli(json.dumps(example("agent")))
            self.assertEqual((code, response["error"]), (1, "execution_error"))

    def test_skills_are_separate_and_preserve_local_edits(self):
        with tempfile.TemporaryDirectory() as home, patch.dict("os.environ", CODEX_HOME=home):
            target = install_skill("milfoil")
            self.assertEqual(target, Path(home) / "skills/milfoil")
            self.assertTrue((target / "agents/openai.yaml").is_file())
            self.assertEqual(install_skill("milfoil"), target)
            self.assertFalse((target.parent / "world-model").exists())
            target.unlink()
            target.mkdir()
            with self.assertRaises(FileExistsError):
                install_skill("milfoil")
