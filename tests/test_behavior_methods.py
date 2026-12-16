"""Numerical checks of estimands, observation rules and assignment units."""

import unittest

import numpy as np
from scipy.linalg import expm

from milfoil import analyze_behavior
from milfoil.behavior.regression import glm
from milfoil.behavior.states import probability
from milfoil.behavior.events import Interval, incidence


def data(k):
    return analyze_behavior(k)["example"]


def calc(k, **overrides):
    return analyze_behavior(k, {**data(k), **overrides})["estimates"]


class Experiments(unittest.TestCase):
    def test_graph_and_assignment(self):
        self.assertEqual(calc("M01")["minimal_sets"], [["access"]])
        self.assertEqual(calc("M01")["standardized"][0]["means"], [0.5, 1.5])
        self.assertEqual(calc("M02")["tests"][0]["p"], 2 / 20)
        self.assertEqual(calc("M19")["assignment"]["difference"]["estimate"], 0)
        self.assertEqual(calc("M19")["selected"]["difference"]["estimate"], 0.5)
        self.assertAlmostEqual(calc("D02")["opened"]["pooled"]["ratio"][0], 0.5 / 0.2, places=6)

    def test_policies(self):
        self.assertEqual(calc("M04")["rules"]["change"]["matched"], 3)
        v = calc("M05")["cross_fit"]["policy"]
        for k in ("ips", "direct", "doubly_robust"):
            self.assertEqual(v[k]["mean"], 0.75)
        self.assertEqual(calc("M06")["regimes"]["switch"]["mean"], 1.0)
        self.assertEqual(calc("M07")["uncapped"]["contrast"]["mean"], -1.5)
        self.assertEqual(calc("M07", decrease=0)["uncapped"]["contrast"]["mean"], 0)
        rows = data("M07")["paths"]
        rows.pop(0)
        self.assertIsNone(calc("M07", paths=rows)["uncapped"]["contrast"])

    def test_uncertainty(self):
        self.assertEqual(calc("M17")["arms"]["baseline"]["prevalence_bounds"], [0.5, 0.5])
        self.assertEqual(calc("M18")["control"]["bounds"], [1 / 3, 2 / 3])
        self.assertEqual(sum(calc("M16")["parameters"]["enter"]["histogram"]), 150)
        for row in calc("M09")["not_yet"]["group_time"]:
            self.assertEqual(row["att"], int(row["event_time"] >= 0))

    def test_filter_has_no_lookahead(self):
        rows = data("M11")["blocks"]
        fit = calc("M11")
        rows[-1]["actions"] = 0
        changed = calc("M11", blocks=rows)
        self.assertEqual(fit["scale"], changed["scale"])
        self.assertEqual(fit["forecast"][-1]["p"], changed["forecast"][-1]["p"])
        self.assertNotEqual(fit["forecast"][-1]["standardized"], changed["forecast"][-1]["standardized"])

    def test_continuous_generator(self):
        for lag in (0.0, 0.1, 10.0):
            p = np.array([0.8, 0.2]) @ expm(lag * np.array([[-0.1, 0.1], [0.3, -0.3]]))
            self.assertAlmostEqual(probability(0.1, 0.3, lag, 0.2), p[1])
        self.assertEqual(calc("M12")["accuracy"]["default"]["sensitivity"], 6.5 / 7)

    def test_risk_sets(self):
        rows = [Interval(lower=1, upper=1, cause=c) for c in ("a", "b")] + [
            Interval(lower=1),
            Interval(lower=2, upper=2, cause="b"),
        ]
        table = incidence(rows, ["a", "b"])["curve"]
        self.assertEqual(table[0]["survival"], 0.5)
        self.assertEqual(table[1]["incidence"], dict(a=0.25, b=0.75))
        rows[0] = Interval(lower=0, upper=1, cause="a")
        em = incidence(rows, ["a", "b"])
        self.assertTrue(em["converged"])
        self.assertAlmostEqual(em["curve"][-1]["incidence"]["b"], 0.75)
        self.assertEqual(calc("M13")["gap_by_order"]["baseline"][0]["risk"], 10)
        rows = data("M13")["intervals"]
        rows[1]["start"] = 0
        with self.assertRaises(ValueError):
            calc("M13", intervals=rows)

    def test_linked_depth_and_catches(self):
        r = calc("B06")["patterns"][0]
        self.assertAlmostEqual(r["incidence_contribution"] + r["departure_contribution"], 0)
        self.assertEqual(r["depth_when_sustained"], (2 + 5 + 6) / 3)
        self.assertAlmostEqual(calc("P04")["pooled"]["detection"], 9 / (30 * 6 / 12), places=5)
        self.assertAlmostEqual(calc("A06")["returned"], 2 / 3)

    def test_response_models(self):
        rows = [dict(person=str(i), group=i % 2, y=i % 2 + 1, n=3) for i in range(10)]
        self.assertAlmostEqual(glm(rows, "y", "group")["coefficients"]["group"], 1.0)
        self.assertAlmostEqual(
            glm(rows, "y", "group", "binary", total="n")["coefficients"]["group"], np.log(4), places=5
        )
        self.assertAlmostEqual(
            glm(rows, "y", "group", "poisson", exposure="n")["coefficients"]["group"], np.log(2), places=5
        )
        self.assertAlmostEqual(glm(rows, "y", "group")["cluster_se"]["group"], 0)
        self.assertTrue(
            all(abs(sum(row) - 1) < 1e-10 for row in calc("B13")["models"]["tailored"]["probabilities"])
        )

    def test_sparse_participant_effects(self):
        # Within-person contrast is orthogonal to the pooled intercepts.
        rows = [dict(person=str(i), x=x, y=i % 5 + (i % 2 + 1) * x) for i in range(300) for x in (-1, 1)]
        fit = glm(rows, "y", "x @person")
        self.assertAlmostEqual(fit["coefficients"]["x"], 1.5)
        self.assertAlmostEqual(fit["cluster_se"]["x"], 0.5 / np.sqrt(300))
        self.assertEqual(len(fit["coefficients"]), 302)
        self.assertCountEqual(fit["covariance"], ["intercept", "x"])
        with self.assertRaisesRegex(ValueError, "eligible trials"):
            glm([dict(person="a", n=0, y=1)], "y", "", "binary", total="n")
        for family in ("binary", "poisson", "negative_binomial"):
            result = glm([dict(person="a", y=0)], "y", "", family, ridge=0.1)
            self.assertIn("no finite", result["status"])

    def test_attention_onset_and_component_assignment(self):
        r = calc("B02")["models"]
        self.assertEqual(r["onset"]["n"] + r["continuation"]["n"], r["forward"]["n"])
        rows = data("P03")["rows"]
        r = calc("P03", rows=[v for v in rows if v["monitor"] or not v["acceptance"]], ridge=0.0)
        self.assertIsNone(r["factorial"])
        self.assertIn("arm[combined]*period[post]", r["models"]["people"]["coefficients"])
        full = calc("P03")["factorial"]["interactions"]
        self.assertIn("monitor*acceptance*period[post]", full["coefficients"])

    def test_group_assignment(self):
        rows = data("B11")["rows"]
        rows[0]["offer"] = 1 - rows[0]["offer"]
        with self.assertRaisesRegex(ValueError, "cluster"):
            calc("B11", rows=rows)
        self.assertEqual(calc("B11")["models"]["continued"]["clusters"], 10)
        r = calc("B05")["models"]
        self.assertEqual(r["onset"]["n"] + r["change"]["n"], 96)

    def test_denominators(self):
        bell = calc("B18")
        self.assertEqual(bell["bell"]["prompted_path"], 0.25)
        self.assertIsNone(bell["silent"]["prompted_path"])
        self.assertEqual(bell["silent"]["all_practice"]["risk"], 0.25)
        self.assertEqual(calc("B16")["settings"][0]["penalty_effect"], -1)
        self.assertAlmostEqual(calc("I20")["reference"], 0.47676)
        r = calc("A13")["scenarios"]
        self.assertEqual([x["arms"][0]["unknown"] for x in r], [4, 5])
        self.assertEqual(r[0]["arms"][0]["bounds"], [36 / 120, 40 / 120])
        self.assertAlmostEqual(calc("I19")["retained"][1], 30)
        self.assertAlmostEqual(calc("I19")["transfers"][1], 15)

    def test_moderators_and_uncertainty(self):
        r = calc("I18")["after"]
        self.assertGreater(r["covariance"][0][1], 0)
        self.assertEqual(r["validation"]["shrunk"]["n"], 3)
        self.assertAlmostEqual(calc("P10")["state"]["effect"], 0.1)
        self.assertFalse(calc("P10", margins={"state": 0.01})["state"]["equivalent"])
        self.assertTrue(calc("P10", margins={"state": 1.0})["state"]["equivalent"])
        r = calc("I03")
        np.testing.assert_allclose(r["planned"]["coefficients"], [1, 2])
        self.assertEqual(r["delivered"]["coincident"], [["cue", "plan"]])
        self.assertIsNone(r["delivered"]["coefficients"])

    def test_item_models(self):
        r = calc("A12")["facets"]["0"]
        self.assertGreaterEqual(r["threshold_deviance"], -1.0e-5)
        self.assertEqual(len(r["equal_thresholds"]["thresholds"]), 1)
        self.assertEqual(len(r["equal_loadings"]["thresholds"]), 2)
        r = calc("B12")
        self.assertCountEqual(r["measurement"], ["correlated", "one_factor", "strict"])
        self.assertTrue(all(np.isfinite(v["heldout_log_density"]) for v in r["measurement"].values()))
        self.assertEqual(r["separate"]["heldout"]["n"], 20)
        self.assertEqual(len(r["lagged"]), 4)
        self.assertEqual(len(calc("P09")["facets"]), 5)
        rows = data("P08")["rows"]
        rows[-1]["speaker"] = rows[0]["speaker"]
        with self.assertRaisesRegex(ValueError, "speakers"):
            calc("P08", rows=rows)
        rows = data("P13")["rows"]
        rows[0]["holdout"] = True
        with self.assertRaisesRegex(ValueError, "participants"):
            calc("P13", rows=rows)

    def test_decision_rules(self):
        r = calc("B01")
        self.assertEqual(r["unrestricted"], ["a"])
        self.assertEqual(r["eligible"], ["b"])
        self.assertEqual(calc("B21")["eligible"], ["later"])
        rows = data("A11")["rows"]
        for r in rows:
            r["confidential"] = False
        self.assertEqual(calc("A11", rows=rows)["eligible"], [])
        r = calc("W06")
        self.assertEqual(r["observed"]["work_difference"], 3)
        self.assertEqual(r["observed"]["available_minutes_difference"], 0)
        self.assertGreaterEqual(r["adaptive"]["completed"], max(t["completed"] for t in r["fixed"]))
        r = calc("C09")
        self.assertTrue(all(not t["action"] for t in r["actual"]["path"][3:]))
        self.assertTrue(all(not t["action"] for t in r["no_intervention"]["path"]))

    def test_dynamics(self):
        self.assertLess(calc("C07")["joint"]["radius"], 1)
        rows = data("C08")["days"]
        before = calc("C08")
        for r in rows:
            if r["holdout"]:
                r["activity"] += 100
        after = calc("C08", days=rows)
        self.assertEqual(before["pooled"]["validation"], after["pooled"]["validation"])
        self.assertNotEqual(before["pooled"]["heldout"], after["pooled"]["heldout"])
        self.assertEqual(calc("P11")["smooth"]["return_hazard"]["n"], 20)

    def test_two_stage(self):
        from milfoil.behavior.twostep import TwoStage, hybrid, Log

        trials = [TwoStage(person="a", first=2, second=4, reward=1, schedule=[0.5] * 4)] * 2
        logits, _, _ = hybrid(trials, 0.7, [0.4, 2.0, 0.5, 2.0, 0.1, 0.5, 0.5])
        np.testing.assert_allclose(logits, [0, 0, 0.4, 1.0])
        history = Log(
            person="a",
            session=1,
            instruction=0,
            events=["trial-0/r:1/t:0", "triggered Up", "triggered Left", "ons_msReward"],
        ).parse()
        self.assertEqual((history[0].first, history[0].common, history[0].reward), (1, 0, 1))
        r = calc("Q17", replicates=2)
        actual = r["observed"]
        self.assertTrue(actual["heldout"])
        self.assertEqual(len(actual["fits"]), 6)
        trials = data("Q17")["observations"]
        for trial in trials:
            if trial["holdout"]:
                trial["first"] = 1 - trial["first"]
        changed = calc("Q17", replicates=2, observations=trials)
        self.assertEqual(changed["by_range"][0]["planning"]["selection"], r["by_range"][0]["planning"]["selection"])
        for name, fit in actual["fits"].items():
            self.assertEqual(changed["observed"]["fits"][name]["coefficient"], fit["coefficient"])
        for block in r["by_range"]:
            for name, run in block.items():
                self.assertEqual(len(run["first"]["fits"]), len(block))
                self.assertAlmostEqual(sum(run["selection"].values()), 1.0)

    def test_choice_and_recall(self):
        self.assertEqual(calc("Q05")["missing"], 4)
        self.assertAlmostEqual(calc("Q09")["a"]["sensitivity"], 1.0)
        self.assertAlmostEqual(calc("Q09")["a"]["matching"]["mse"], 0)
        self.assertAlmostEqual(
            calc("D08")["practice"]["probabilities"][0],
            2 ** (-1 / 24 / calc("D08")["practice"]["half_life_days"][0]),
        )
        r = calc("Q12")
        self.assertAlmostEqual(np.ptp(r["fixed_offer"][0]["hyperbolic"]), 0.0)
        rows = data("Q06")["rows"]
        rows[0]["chosen"] = "unavailable"
        with self.assertRaisesRegex(ValueError, "available"):
            calc("Q06", rows=rows)

    def test_time_and_signal_race(self):
        from milfoil.behavior.latency import survival
        from milfoil.behavior.choice import _log_first_passage
        from scipy.integrate import quad

        for drift in (0.0, 1.4, -0.7):

            def density(t):
                return (
                    np.exp(_log_first_passage(np.array([t]), 1.2)[0] - 0.5 * drift**2 * t)
                    * 2
                    * np.cosh(0.6 * drift)
                )

            self.assertAlmostEqual(survival(0.4, 1.2, drift), quad(density, 0.4, np.inf)[0], places=7)
        self.assertAlmostEqual(calc("Q15")["conditions"][0]["ssrt_seconds"], 0.25)
        r = calc("Q16")
        self.assertEqual(r["base"]["failure"], 0.0)
        # SSRTcalc 8749d9b / ssrt_single.stan, 100 quadrature nodes.
        # CmdStan optimize, jacobian=false, on the same 160 synthetic trials.
        self.assertAlmostEqual(r["base"]["mean_ssrt"], 309.40801, delta=0.1)
        self.assertAlmostEqual(r["trigger"]["mean_ssrt"], 251.38043, delta=0.1)
        self.assertAlmostEqual(r["trigger"]["failure"], 0.16126355, delta=0.001)
        self.assertGreater(r["trigger"]["rates"][-1]["predicted"], r["trigger"]["rates"][0]["predicted"])

    def test_logs(self):
        self.assertEqual(calc("D03")["paired"]["n"], 7)
        self.assertEqual(calc("D12")["absent"], 1)
        self.assertEqual(calc("D13")["unlocks"], 18)
        self.assertEqual(calc("D15")["all"]["invoices"], 40)
        r = calc("D10")
        self.assertEqual(r["ignored_click_rows"], 8)
        self.assertGreater(r["withdrawal"]["last"]["n"], r["activity"]["last"]["n"])


class Integration(unittest.TestCase):
    def test_entire_source_index(self):
        import json
        from milfoil import agent
        from milfoil.behavior import _methods
        from milfoil.inquiry import _request
        from milfoil.portable import _check_receipt
        from milfoil.manifest import digest

        index = analyze_behavior()["sources"]
        self.assertCountEqual(index, _methods())
        for key in index:
            with self.subTest(key=key):
                doc = analyze_behavior(key)
                self.assertTrue(doc["schema"]["properties"])
                self.assertEqual(doc["formula"], analyze_behavior(source=key)["model"])
                self.assertEqual(doc["sources"], [key])
                req = dict(version="milfoil/v1", operation="behavior", study=key, data=doc["example"])
                req = json.loads(json.dumps(req, sort_keys=True, allow_nan=False))
                res = agent.run(req)
                self.assertTrue(res["ok"], res.get("message"))
                self.assertEqual(res["result"]["estimates"], analyze_behavior(key, example=True)["estimates"])
                self.assertTrue(res["result"]["estimates"])
                check = dict(request=req, response=res, receipt_id=digest([req, res]))
                _check_receipt(check, dict(lenses=["behavior"]), [])
        with self.assertRaises(ValueError):
            _request(
                dict(version="milfoil/v1", operation="behavior", study="B12", data=data("B12")),
                dict(lenses=["renewal"]),
            )
