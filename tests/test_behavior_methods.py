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

    def test_group_assignment(self):
        rows = data("B11")["rows"]
        rows[0]["offer"] = 1 - rows[0]["offer"]
        with self.assertRaisesRegex(ValueError, "cluster"):
            calc("B11", rows=rows)
        self.assertEqual(calc("B11")["models"]["continued"]["clusters"], 10)
        r = calc("B05")["models"]
        self.assertEqual(r["onset"]["n"] + r["change"]["n"], 96)

    def test_denominators(self):
        bell=calc("B18")
        self.assertEqual(bell["bell"]["prompted_path"],.25)
        self.assertIsNone(bell["silent"]["prompted_path"])
        self.assertEqual(bell["silent"]["all_practice"]["risk"],.25)
        self.assertEqual(calc("B16")["settings"][0]["penalty_effect"],-1)
        self.assertAlmostEqual(calc("I20")["reference"],.47676)
        r=calc("A13")["scenarios"]
        self.assertEqual([x["arms"][0]["unknown"] for x in r],[4,5])
        self.assertEqual(r[0]["arms"][0]["bounds"],[36/120,40/120])
        self.assertAlmostEqual(calc("I19")["retained"][1],30)
        self.assertAlmostEqual(calc("I19")["transfers"][1],15)

    def test_moderators_and_uncertainty(self):
        r=calc("I18")["after"]
        self.assertGreater(r["covariance"][0][1],0)
        self.assertEqual(r["validation"]["shrunk"]["n"],3)
        self.assertAlmostEqual(calc("P10")["state"]["effect"],.1)
        self.assertFalse(calc("P10",margins={"state":.01})["state"]["equivalent"])
        self.assertTrue(calc("P10",margins={"state":1.})["state"]["equivalent"])
        r=calc("I03")
        np.testing.assert_allclose(r["planned"]["coefficients"],[1,2])
        self.assertEqual(r["delivered"]["coincident"],[["cue","plan"]])
        self.assertIsNone(r["delivered"]["coefficients"])

    def test_item_models(self):
        r=calc("A12")["facets"]["0"]
        self.assertGreaterEqual(r["threshold_deviance"],-1.e-5)
        self.assertEqual(len(r["equal_thresholds"]["thresholds"]),1)
        self.assertEqual(len(r["equal_loadings"]["thresholds"]),2)
        r=calc("B12")
        self.assertEqual(r["separate"]["heldout"]["n"],20)
        self.assertEqual(len(r["lagged"]),4)
        self.assertEqual(len(calc("P09")["facets"]),5)
        rows=data("P08")["rows"]
        rows[-1]["speaker"]=rows[0]["speaker"]
        with self.assertRaisesRegex(ValueError,"speakers"):calc("P08",rows=rows)
        rows=data("P13")["rows"]
        rows[0]["holdout"]=True
        with self.assertRaisesRegex(ValueError,"participants"):calc("P13",rows=rows)
