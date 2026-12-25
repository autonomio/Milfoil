"""Cross-interface and end-to-end invariants for the experiment compiler."""

from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import StringIO
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import codex_world
from formalgen.phenomena import MODELS, model, predict
from milfoil.__main__ import main
from milfoil.agent import run
from milfoil.experiments import compare, compile_experiment, fork, replay, run_experiment
from milfoil.manifest import Manifest, digest, read_document, template

from test_inquiry import JOINED


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name):
    return read_document(EXAMPLES / "experiments" / f"{name}.yaml")


def cli(*args):
    with redirect_stdout(StringIO()) as out:
        main(list(args))
    return json.loads(out.getvalue())


def agent(action, **kw):
    return run(dict(version="milfoil/v1", operation="experiment", action=action, **kw))


class CompiledExperiments(unittest.TestCase):
    def test_full_catalog_compiles_runs_replays_and_matches_native(self):
        for name in MODELS:
            with self.subTest(model=name):
                document = template(name)
                plan = compile_experiment(document)
                self.assertEqual(plan, compile_experiment(dict(reversed(document.items()))))
                receipt = run_experiment(plan)
                self.assertEqual(receipt, replay(receipt))
                data = receipt["result"]
                self.assertEqual(data["evaluations"], plan["profile"]["logical_points"])
                for row in data["rows"]:
                    native = predict(name, document["fixed"] | row["controls"])
                    self.assertEqual(row["predictions"]["baseline"], {k: native[k] for k in document["displays"]})
                self.assertEqual(plan["inputs"], model(name).SPEC["inputs"])

    def test_public_paths_compile_to_the_same_plan_and_receipt(self):
        self.assertEqual(cli("experiment", "19"), agent("template", name="oscillation")["result"])
        self.assertEqual(cli("experiment", "--schema"), Manifest.model_json_schema())
        self.assertEqual(cli("experiment", "19", "--describe")["roles"]["drive"], "control")
        for name in ("oscillation", "heat", "controller", "tank"):
            path = str(EXAMPLES / "experiments" / f"{name}.yaml")
            document = example(name)
            with self.subTest(name=name):
                plan = compile_experiment(document)
                self.assertEqual(cli("validate", path)["manifest_id"], plan["manifest_id"])
                self.assertEqual(cli("profile", path), plan["profile"])
                self.assertEqual(cli("run", "--dry-run", path), plan)
                self.assertEqual(cli("compile", path), agent("compile", document=document)["result"])
                receipt = cli("run", path)
                self.assertEqual(receipt, run_experiment(document))
                self.assertEqual(receipt, agent("run", document=plan)["result"])
                self.assertEqual(receipt, agent("replay", document=receipt)["result"])
                self.assertEqual(receipt, replay(receipt))

    def test_assumptions_distinguish_measurement_from_information(self):
        for name, best, bits in (("oscillation", "0:lag_rad", .985185), ("heat", "0:outflow_W", .935360)):
            d = example(name)
            design = run_experiment(d)["result"]["design"]
            self.assertEqual(design["next_test"], best)
            self.assertAlmostEqual(design["ranking"][0]["expected_bits"], bits, places=5)
            self.assertEqual(design["ranking"][-1]["expected_bits"], 0)
            self.assertEqual(design["prior"], design["posterior"])
        d = example("heat")
        d["design"].update(observations=[dict(test="0:outflow_W", value=25)],
                           holdout=[dict(test="1:outflow_W", value=14)])
        study = run_experiment(d)["result"]["design"]
        self.assertGreater(study["posterior"]["small"], .99)
        self.assertGreater(study["holdout"]["saved_bits"], 0)
        self.assertTrue(all(not r["test"].startswith("1:") for r in study["ranking"]))

    def test_connections_compose_predictions_and_share_work(self):
        d = example("controller")
        result = run_experiment(d)["result"]
        self.assertLess(result["model_calls"], 30)
        self.assertEqual(result["patterns"]["baseline"]["reached_limit"]["count"], 2)
        for row in result["rows"]:
            values = d["fixed"] | row["controls"]
            command = predict("feedback", {k: values[k] for k in model("feedback").SPEC["inputs"] if k in values})["power_W"]
            room = predict("heat", {k.split(".")[1]: v for k, v in values.items() if "." in k} | {"power_W": command})
            self.assertEqual(row["predictions"]["baseline"]["room.temperature_K"], room["temperature_K"])
        for src in ("missing", "room.temperature_K", "room.outflow_W"):
            d["steps"][0]["links"]["power_W"] = src
            with self.assertRaises(ValueError):
                compile_experiment(d)
        d = example("controller")
        d["steps"][0]["links"] = {"bath_K": "power_W"}
        with self.assertRaisesRegex(ValueError, "preceding output in K"):
            compile_experiment(d)

    def test_a_translation_joins_lenses_in_different_units(self):
        d = deepcopy(JOINED)
        receipt = run_experiment(d)
        self.assertEqual(receipt, replay(receipt))
        water = {k.split(".")[1]: v for k, v in d["fixed"].items() if "." in k}
        tank = {k: v for k, v in d["fixed"].items() if "." not in k}
        for row in receipt["result"]["rows"]:
            volume = predict("balance", tank | row["controls"])["volume"]
            self.assertEqual(row["predictions"]["baseline"]["water.temperature_K"],
                             predict("heat", water | {"C": 4186 * volume})["temperature_K"])
        link = receipt["plan"]["manifest"]["steps"][0]["links"]["C"]
        self.assertEqual(link["reason"], "Each litre takes 4186 J to warm by one kelvin.")
        # An input that counts takes the nearest whole number.
        paths = d | dict(fixed=tank | {"net.p": .5, "net.length": 2, "net.links": 4}, displays=["volume", "net.connected"],
                         steps=[dict(name="net", model="percolation", links=dict(paths=dict(
                             output="volume", times=.5, plus=-4.5, whole=True, reason="Two litres fill one channel.")))])
        paths["displays"][1] = "net." + next(iter(model("percolation").SPEC["outputs"]))
        for row in run_experiment(paths)["result"]["rows"]:
            values = row["predictions"]["baseline"]
            count = math.floor(values["volume"] * .5 - 4.5 + .5)
            self.assertEqual(values[paths["displays"][1]], predict("percolation", dict(p=.5, length=2, links=4, paths=count))[
                paths["displays"][1].split(".")[1]])
        for change, error in [(dict(times=0), "times is not 0"), (dict(reason=" "), "reason"), (dict(output="level"), "Choose from"),
                              (dict(times=-1), "model heat fed C -12")]:
            wrong = deepcopy(d)
            wrong["steps"][0]["links"]["C"].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                run_experiment(wrong)
        # Without a translation nothing is converted in silence.
        d["steps"][0]["links"]["C"] = "volume"
        with self.assertRaisesRegex(ValueError, "preceding output in J/K. For one in another unit give a translation"):
            compile_experiment(d)

    def test_bounds_and_independent_claims_keep_witnesses(self):
        d = example("tank")
        receipt = run_experiment(d)
        result = receipt["result"]
        self.assertEqual(result["targets"]["cases"]["baseline"]["status"], "counterexample")
        surface = result["surfaces"]["baseline"]
        self.assertEqual((surface["hits"], surface["boundary_count"]), (7, 1))
        self.assertEqual(surface["boundaries"][0]["to"]["controls"], {"inflow": 3.875})
        claim, = result["evidence"]["profiles"]["mathematical_possibility"]
        self.assertEqual(claim["evidence"][0]["status"], "counterexample")
        self.assertEqual(claim["evidence"][0]["counterexample"]["value"], "20")
        child = fork(receipt)
        child["targets"]["volume"]["max"] = 20
        self.assertEqual(receipt["plan"]["manifest"]["targets"]["volume"]["max"], 19)
        revised = run_experiment(child)
        self.assertEqual(revised["result"]["targets"]["cases"]["baseline"]["status"], "supported")
        self.assertEqual(result["evidence"], revised["result"]["evidence"])
        self.assertEqual(compare(receipt, revised)["changed"], ["targets"])
        self.assertEqual(revised["plan"]["manifest"]["parent"], receipt["run_id"])
        self.assertNotEqual(revised["run_id"], receipt["run_id"])

    def test_large_grid_exact_budget_and_sampling(self):
        d = example("resonance")
        plan = compile_experiment(d)
        self.assertEqual(plan["profile"]["logical_points"], 1_000_002_000_001)
        self.assertEqual(plan["profile"]["evaluations"], 2_000_001)
        self.assertFalse(agent("run", document=d)["ok"])
        d["sweep"]["budget"] = 32
        with patch("formalgen.phenomena.predict") as predictor:
            self.assertFalse(compile_experiment(d)["profile"]["within_budget"])
            with self.assertRaisesRegex(ValueError, "budget"):
                run_experiment(d)
            predictor.assert_not_called()
        d["sweep"].update(mode="sample", seed=29)
        d["targets"]["amplitude_m"]["min"] = 0
        r = run_experiment(d)
        self.assertEqual(replay(r), r)
        self.assertEqual(r["result"]["covered_points"], 32)
        self.assertEqual(r["plan"]["profile"]["coverage"], "sampled")
        self.assertEqual(r["result"]["targets"]["cases"]["baseline"]["status"], "inconclusive")

    def test_projection_preserves_every_hit_and_the_extrema(self):
        d = example("resonance")
        for axis in d["controls"].values():
            axis.update(count=31, step="0.00001")
        d["projections"]["stiffness"]["offset"] = "1.5"
        r = run_experiment(d)["result"]
        self.assertEqual(r["model_calls"], 61)
        s = r["surfaces"]["baseline"]
        raw = [predict(d["model"], d["fixed"] | {"stiffness": (150000+i-j)/100000})["amplitude_m"]
               for i, j in product(range(31), repeat=2)]
        self.assertEqual((s["count"], s["hits"]), (len(raw), sum(x >= .5 for x in raw)))
        self.assertEqual(s["ranges"]["amplitude_m"]["max"]["value"], max(raw))
        self.assertIsNone(s["scan_axis"])
        self.assertEqual(r["omitted_rows"], 59)

    def test_reject_ambiguous_documents_and_inconsistent_roles(self):
        d = example("oscillation")
        for bad in [dict(extra=1), dict(version="v0"), dict(displays=["drive"]),
                    dict(displays=["lag_rad"]*2), dict(controls={"drive": [True]}),
                    dict(hypotheses={"a": {}, "b": {"stiffness": 2}}),
                    dict(fixed=d["fixed"] | {"drive": 1}), dict(fixed={}),
                    dict(targets={"lag_rad": {"min": 2, "max": 1}}),
                    dict(sweep={"budget": 0}), dict(targets={"lag_rad": {}}),
                    dict(design=d["design"] | {"prior": {"a": .1, "b": .9}})]:
            with self.subTest(change=bad):
                self.assertFalse(agent("compile", document=d | bad)["ok"])
        with tempfile.TemporaryDirectory() as temp:
            for ext, text in [("json", '{"x":1,"x":2}'), ("yaml", "name: a\nname: b"),
                              ("yaml", "x: &x [2]\ny: *x"), ("yaml", "!!python/tuple [1]")]:
                path = Path(temp) / f"bad.{ext}"
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_document(path)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                    cli("compile", str(path))
                self.assertEqual(exc.exception.code, 2)

    def test_host_authority_and_external_binding_identity(self):
        d = example("tank")
        d["claims"] = read_document(EXAMPLES / "milfoil/spring.json")["claims"]
        with self.assertRaisesRegex(ValueError, "trusted base"):
            compile_experiment(d)
        self.assertFalse(agent("compile", document=d)["ok"])
        base = EXAMPLES / "milfoil"
        with tempfile.TemporaryDirectory() as temp:
            certificate = Path(temp) / "spring_bound.lean"
            certificate.write_bytes((base / certificate.name).read_bytes())
            plan = compile_experiment(d, trusted_base=Path(temp))
            self.assertIn(certificate.name, plan["files"])
            certificate.write_text("-- changed")
            with self.assertRaisesRegex(ValueError, "differs"):
                compile_experiment(plan, trusted_base=Path(temp))

    def test_fixed_gaussian_detector_across_the_sweep(self):
        probe = dict(sigma=.07, cost=1, threshold=.5)
        document = dict(version="milfoil/experiment/v1", model="radiation", question="Which length is most informative?",
                        fixed=dict(incident=1, source=0, scattering=0), controls=dict(length=list(range(0, 151, 25))),
                        hypotheses=dict(low=dict(absorption=.008), high=dict(absorption=.016)), displays=["transmission"],
                        design=dict(prior=dict(low=.5, high=.5), cost_unit="reading", probes=dict(transmission=probe)))
        receipt = agent("run", document=document)["result"]
        study = receipt["result"]["design"]
        self.assertEqual({test["threshold"] for test in study["tests"].values()}, {.5})
        self.assertEqual(study["next_test"], "3:transmission")
        self.assertAlmostEqual(study["ranking"][0]["expected_bits"], .5464721022413779, places=14)
        self.assertEqual(replay(receipt), receipt)

        child = fork(receipt, observation=dict(test=study["next_test"], value=.5))
        observed = run_experiment(child)["result"]["design"]
        self.assertEqual(observed["history"][0]["outcome"], "at_or_above")
        child["design"]["probes"]["transmission"]["threshold"] = .4
        with self.assertRaisesRegex(ValueError, "basis"):
            compile_experiment(child)

        del probe["threshold"]
        midpoint = run_experiment(document)
        self.assertNotIn("threshold", midpoint["plan"]["manifest"]["design"]["probes"]["transmission"])
        self.assertAlmostEqual(midpoint["result"]["design"]["ranking"][0]["expected_bits"], .7647565547570676)

    def test_two_boundaries_on_one_reading_share_the_predictions(self):
        probe = dict(sigma=.1, cost=1, thresholds=[.30, .65])
        doc = dict(version="milfoil/experiment/v1", model="conversion", question="When to measure?",
                   fixed=dict(initial_a=1, initial_b=0, reverse=0), controls=dict(time=list(range(0, 22, 3))),
                   hypotheses=dict(slow=dict(rate=.06), fast=dict(rate=.125)), displays=["a"],
                   design=dict(prior=dict(slow=.6, fast=.4), cost_unit="reading", probes=dict(a=probe)))
        with patch("formalgen.phenomena.predict", wraps=predict) as calls:
            receipt = run_experiment(doc)
            self.assertEqual(calls.call_count, 16)
        study = receipt["result"]["design"]
        self.assertEqual(receipt["plan"]["profile"]["design_cells"], 32)
        self.assertEqual(study["next_test"], "4:a")
        self.assertAlmostEqual(study["ranking"][0]["expected_bits"], .4972668195293953)
        test = study["tests"]["4:a"]
        self.assertEqual(test["thresholds"], [.3, .65])
        self.assertAlmostEqual(test["likelihoods"]["slow"]["bin_1"], .9177962017175332)
        self.assertEqual(replay(receipt), receipt)
        for value, outcome in ((.29, "bin_0"), (.30, "bin_1"), (.65, "bin_2")):
            child = fork(receipt, observation=dict(test="4:a", value=value))
            self.assertEqual(run_experiment(child)["result"]["design"]["history"][0]["outcome"], outcome)
        child["design"]["probes"]["a"]["thresholds"][0] = .25
        with self.assertRaisesRegex(ValueError, "basis"):
            compile_experiment(child)

    def test_next_observation_is_bound_to_the_frozen_menu(self):
        study = run_experiment(example("heat"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.json"
            path.write_text(json.dumps(study))
            child = cli("fork", str(path), "--observe", "0:outflow_W", "25")
            observed = agent("fork", document=study, observation={"test": "0:outflow_W", "value": 25})
            self.assertEqual(child, observed["result"])
            self.assertEqual(cli("compare", str(path), str(path))["changed"], [])
        self.assertGreater(run_experiment(child)["result"]["design"]["posterior"]["small"], .99)
        with self.assertRaisesRegex(ValueError, "frozen next test"):
            fork(study, observation={"test": "1:outflow_W", "value": 25})
        changed = deepcopy(child)
        changed["design"]["prior"] = {"small": .6, "large": .4}
        with self.assertRaisesRegex(ValueError, "basis"):
            compile_experiment(changed)
        child["controls"]["time_s"].reverse()
        with self.assertRaisesRegex(ValueError, "basis"):
            compile_experiment(child)

    def test_repeats_and_earlier_proposals_stay_open(self):
        first = run_experiment(fork(run_experiment(example("heat")), observation=dict(test="0:outflow_W", value=25)))
        design = first["result"]["design"]
        self.assertEqual((design["next_test"], design["untried_test"]), ("0:outflow_W", "1:outflow_W"))
        rows = [dict(test="0:outflow_W", value=v) for v in (24, 26)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.json"
            path.write_text(json.dumps(first))
            child = cli("fork", str(path), "--observe", "0:outflow_W", "24", "--observe", "0:outflow_W", "26")
        self.assertEqual(child, agent("fork", document=first, observation=rows)["result"])
        self.assertEqual(child["design"]["observations"], [dict(test="0:outflow_W", value=25), *rows])
        self.assertEqual(child["design"]["proposed"], ["1:outflow_W"])
        second = run_experiment(child)
        self.assertEqual(replay(second), second)
        self.assertGreater(second["result"]["design"]["posterior"]["small"], design["posterior"]["small"])
        late = fork(second, observation=dict(test="1:outflow_W", value=20))
        self.assertNotIn("proposed", late["design"])
        run_experiment(late)
        for bad in (dict(test="2:outflow_W", value=9), [], [rows[0], dict(test="2:outflow_W", value=9)],
                    dict(rows[0], count=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fork(second, observation=bad)
        self.assertNotIn("proposed", first["plan"]["manifest"]["design"])

    def test_receipt_memory_is_opt_in_stale_aware_and_not_a_vote(self):
        def world(*args):
            with redirect_stdout(StringIO()) as output:
                codex_world.main(["private", *args])
            return json.loads(output.getvalue())

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, CODEX_WORLD_HOME=temp):
            path = Path(temp) / "heat.json"
            receipt = run_experiment(example("heat"))
            path.write_text(json.dumps(receipt))
            row = world("--experiment", str(path), "--key", "heat.study")
            summary = world("--receipt", str(row["receipt"]))["result"]["experiment"]
            self.assertEqual(summary["run_id"], receipt["run_id"])
            self.assertEqual(summary["next_test"], "0:outflow_W")
            self.assertNotIn("hypotheses", json.dumps(row))
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                world("--choose", "meter", "early", "late", "--checks", "heat.study", "other.study")
            self.assertEqual(world("--contexts"), [])
            path.write_text("{}")
            self.assertEqual(world("--state")["heat.study"]["stale"], row["receipt"])
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                world("--experiment", str(path), "--key", "heat.study")

    def test_numeric_identity_and_measurement_resolution(self):
        spec = template("balance")
        spec.update(fixed=dict(initial=2**53, outflow=0, duration=1, capacity=2**54), controls={"inflow": [1]},
                    displays=["volume"], targets={"volume": {"max": 2**53}})
        a = run_experiment(spec)
        b = run_experiment(spec | {"controls": {"inflow": [1.0]}})
        self.assertEqual(compare(a, b)["changed"], ["controls"])
        self.assertEqual(a["result"]["targets"]["cases"]["baseline"]["status"], "counterexample")
        self.assertEqual(b["result"]["targets"]["cases"]["baseline"]["status"], "supported")
        spec.update(controls={}, hypotheses={"lo": {"inflow": 0}, "hi": {"inflow": 1}},
                    design=dict(prior={"lo": .5, "hi": .5}, probes={"volume": {"cost": 1, "sigma": .1}},
                                cost_unit="reading"))
        with self.assertRaisesRegex(ValueError, "midpoint"):
            run_experiment(spec)
        probe = spec["design"]["probes"]["volume"]
        probe["threshold"] = 2**53 + 1
        test = run_experiment(spec)["result"]["design"]["tests"]["0:volume"]
        self.assertEqual(test["likelihoods"]["hi"]["below"], .5)
        self.assertGreater(test["likelihoods"]["lo"]["below"], .99)
        del probe["threshold"]
        spec["hypotheses"] = {"lo": {"inflow": 1}, "hi": {"inflow": 3}}
        spec["design"]["probes"]["volume"]["sigma"] = 1
        offset = run_experiment(spec)["result"]["design"]["ranking"]
        spec["fixed"]["initial"] = 0
        self.assertEqual(offset, run_experiment(spec)["result"]["design"]["ranking"])
        d = template("oscillation")
        d.update(controls={}, hypotheses=dict(minus=dict(drive=-0.0), plus=dict(drive=0.0)))
        r = run_experiment(d)["result"]["rows"][0]["predictions"]
        self.assertEqual([math.copysign(1, r[x]["lag_rad"]) for x in ("minus", "plus")], [-1, 1])

    def test_trillion_display_thresholds_share_four_predictions(self):
        r = run_experiment(example("oscillation"))["result"]
        self.assertEqual(r["model_calls"], 4)
        soft = r["cutoffs"]["soft"]["amplitude_m"]
        self.assertEqual(soft["thresholds"], 1_000_000_000_001)
        self.assertEqual([row["hits"] for row in soft["ranges"]], [2, 1, 0])
        self.assertEqual(soft["ranges"][-1]["last"], 10**12)
        self.assertEqual(soft["hit_pairs"], sum((row["last"]-row["first"]+1)*row["hits"]
                                                for row in soft["ranges"]))

    def test_tampering_and_source_mutation(self):
        d = example("heat")
        before = deepcopy(d)
        receipt = run_experiment(d)
        self.assertEqual(d, before)
        plan = deepcopy(receipt["plan"])
        plan["nodes"][0]["model"] = "balance"
        with self.assertRaisesRegex(ValueError, "differs"):
            run_experiment(plan)
        receipt["result"]["model_calls"] += 1
        with self.assertRaisesRegex(ValueError, "integrity"):
            replay(receipt)
        with self.assertRaises(ValueError):
            compare(receipt, receipt)
        receipt["result"]["design"] = None
        receipt["run_id"] = digest({k: v for k, v in receipt.items() if k != "run_id"})
        self.assertFalse(agent("compare", document=receipt, other=receipt)["ok"])
