"""Independent counts, synthetic parameter recovery and domain failures for the 14 atlas questions."""

from contextlib import redirect_stdout
import io
from itertools import product
import json
from math import exp, log, tanh
import unittest

import numpy as np
from scipy.integrate import quad

from milfoil import agent, analyze_behavior, predict
from milfoil.__main__ import main
from milfoil.behavior.choice import _log_first_passage
from milfoil.execution import check_record
from milfoil.inquiry import _request, lens_spec, Inquiry
from milfoil.manifest import digest
from milfoil.portable import _check_receipt, pack, replay, unpack
from milfoil.workbench import experiments


def example(i):
    return analyze_behavior(f"R{i:02}")["example"]


def run(i, **data):
    return analyze_behavior(f"R{i:02}", data)["estimates"]


def request(**kwargs):
    return dict(version="milfoil/v1", operation="behavior", **kwargs)


class Access(unittest.TestCase):
    def test_atlas_links_and_round_trips(self):
        index = analyze_behavior()
        self.assertEqual(len(index["sources"]), 153)
        self.assertEqual(len(index["studies"]), 14)
        self.assertEqual(lens_spec("behavior")["behavior_studies"], index["studies"])
        layers = lens_spec("behavior")["canon"]
        self.assertCountEqual([v for layer in layers.values() for v in layer["studies"]], index["studies"])
        reverse = {key: [] for key in index["sources"]}
        for study in index["studies"]:
            info = analyze_behavior(study)
            self.assertIn(study, layers[info["layer"].lower()]["studies"])
            for source in info["sources"]:
                reverse[source].append(study)
            self.assertIn("properties", info["schema"])
            with self.subTest(study=study):
                doc = request(study=study, data=info["example"])
                answer = agent.run(doc)
                self.assertTrue(answer["ok"], answer.get("message"))
                self.assertEqual(answer, agent.run(json.loads(json.dumps(doc, sort_keys=True))))
                self.assertEqual(answer["result"]["estimates"], analyze_behavior(study, example=True)["estimates"])
                self.assertFalse(answer["result"]["example"])
        for key, ids in reverse.items():
            self.assertTrue(ids)
            self.assertEqual(ids, analyze_behavior(source=key)["routes"])
        self.assertIn("SN 12.2", analyze_behavior(source="B02")["locator"])

    def test_cli_and_desk(self):
        with redirect_stdout(io.StringIO()) as out:
            main(["behavior", "R04", "--example"])
        self.assertEqual(json.loads(out.getvalue()), analyze_behavior("R04", example=True))
        req = request(study="R04", data=example(4))
        design = dict(lenses=["behavior"])
        with self.assertRaises(ValueError):
            _request(req, dict(lenses=["switching"]))
        with self.assertRaises(ValueError):
            _request(request(study="R04", example=True), design)
        answer = agent.run(req)
        check = dict(request=req, response=answer, receipt_id=digest([req, answer]))
        _check_receipt(check, design, [])
        self.assertEqual(check_record(check)["analyses"], {"R04": "ran"})
        req["data"]["rows"].pop()
        check["receipt_id"] = digest([req, answer])
        with self.assertRaisesRegex(ValueError, "matching behavior"):
            _check_receipt(check, design, [])

    def test_invalid_inputs(self):
        for req in (
            request(study="R15"),
            request(study="R03", data=dict(reported=True)),
            request(study="R03", data=dict(reported=0.5, unknown=0.1)),
            request(study="R03", data=dict(reported=float("nan"))),
            request(study="R03", data=example(3), example=True),
        ):
            self.assertEqual(agent.run(req)["error"], "invalid_request")

    def test_inquiry_uses_estimate_in_a_lens_and_replays_both(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        # A research turn works a solver too: SymPy on how many urges go unreported when only some are noticed.
        design = dict(lenses=["behavior"], solvers=["sympy"], rubric="How often does an action follow?")
        desk.update(
            dict(action="turn", revision=desk.revision, text="Separate detection from response", design=design)
        )

        def send(partial, *docs):
            checks = [dict(purpose="Trace a report", request_json=json.dumps(doc)) for doc in docs]
            reply = dict(checks=checks, partial=partial, answer=None)
            desk.update(dict(action="respond", revision=desk.revision, reply=reply))

        send(True, request(study="R03", data=dict(reported=0.25, sensitivity=0.5, specificity=1)))
        doc = experiments()["Noticing an urge"]
        doc["hypotheses"]["reference"]["state"] = {"$check": 0, "path": ["estimates", "prevalence"]}
        unreported = dict(quantities=dict(reported=dict(low=0.2, high=0.3), sensitivity=dict(low=0.4, high=0.6)),
                          result="unreported", formula="reported / sensitivity - reported", claim=[">", 0])
        send(False, dict(version="milfoil/v1", operation="experiment", action="run", document=doc),
             dict(version="milfoil/v1", operation="evaluate", claims=[dict(
                 id="answer", parameters=dict(model=unreported), stages=[dict(solvers=["sympy"])])]))
        thread, _, report = unpack(pack(desk.book, desk.layout))
        self.assertEqual(report["checks"], 3)
        first, second, _ = thread["turns"][0]["checks"]
        self.assertEqual(second["request"]["document"]["hypotheses"]["reference"]["state"], 0.5)
        self.assertEqual(second["source_receipt_ids"], [first["receipt_id"]])
        self.assertTrue(all(r["matched"] for r in replay(thread)))


class Forecasts(unittest.TestCase):
    def test_forecasts_route_and_replay_through_the_agent(self):
        forecasts = analyze_behavior()["forecasts"]
        self.assertEqual(forecasts, lens_spec("behavior")["behavior_forecasts"])
        self.assertEqual(len(forecasts), 5)
        for key in forecasts:
            with self.subTest(key=key):
                info = analyze_behavior(key)
                self.assertIn(key, lens_spec(info["lens"])["behavior_forecasts"])
                self.assertTrue(set(info["sources"]) <= analyze_behavior()["sources"].keys())
                req = request(study=key, data=info["example"])
                design = dict(lenses=[info["lens"]])
                _request(req, design)
                with self.assertRaises(ValueError):
                    _request(req, dict(lenses=["switching"]))
                answer = agent.run(req)
                self.assertTrue(answer["ok"], answer)
                self.assertEqual(answer["result"]["estimates"], analyze_behavior(key, example=True)["estimates"])
                _check_receipt(dict(request=req, response=answer, receipt_id=digest([req, answer])), design, [])

    def test_agreement_or_abstention_on_intentions(self):
        from formalgen.phenomena.behavior import follow_through

        low, high = (.5, .1), (.9, .8)
        for pairs in ([], [low], [low, high]):
            self.assertEqual(follow_through(.7, pairs)["action"], .7)
        self.assertAlmostEqual(follow_through(.7, [low, (.6, .1)])["action"], .45)
        self.assertAlmostEqual(follow_through(.7, [high, (1, .9)])["action"], .87)

    def test_response_shift_preserves_gates(self):
        from formalgen.phenomena.behavior import transfer_response

        base = dict(opportunity=.6, if_present=.5, if_absent=.2)
        peers = [(base, dict(base, if_present=.75))]
        self.assertAlmostEqual(transfer_response(base, .8, .5, peers)["action"], .8 * (.75 + .2) / 2)
        self.assertEqual(transfer_response(base, 0, 1, peers)["action"], 0)
        self.assertEqual(transfer_response(dict(base, if_present=1), .8, 1, peers)["action"], .8)
        self.assertRaises(ValueError, transfer_response, base, .5, .5, [])

    def test_adaptive_score_equals_direct_late_error(self):
        from formalgen.phenomena import learning as m

        early = [[(.2, .1, 0, 0), (-.4, -.1, .2, .1)], [(.5, .15, 0, 0)]]
        late = [(.8, .4, -.4, -.1), (.3, .2, .8, .4), (.2, -.1, 0, 0)]
        fit = m.fit_updates(early)[0]
        test, _ = m._moments(late, fit["rms"])
        residual = [*fit["weights"], -1]
        direct = sum((y - m.next_move(g, a, b, **fit))**2 for g, y, a, b in late)
        self.assertAlmostEqual(residual @ m._matrix([test])[0] @ residual, direct / sum(t[0]**2 for t in late))
        doc = analyze_behavior("next_move")["example"]
        doc["histories"][0][1]["restart"] = True
        updated = analyze_behavior("next_move", doc)["estimates"]
        reset = m.fit_updates([[(.5, .2, 0, 0), (-.2, -.1, 0, 0), (.3, .15, -.2, -.1)]])[0]
        self.assertEqual(updated["weights"], reset["weights"])

    def test_renewal_uses_exposure_and_respects_time_units(self):
        from formalgen.phenomena.renewal import age_forecast

        counts = [(100, 8), (92, 0), (89.5, 20)]
        forecast = age_forecast([0, 1, 2, 4], counts)
        days = age_forecast([0, 86400, 172800, 345600], counts)
        self.assertEqual(forecast["direct"][1], 0)
        self.assertGreater(forecast["event"][1], 0)
        np.testing.assert_allclose(forecast["event"], days["event"])
        np.testing.assert_allclose(forecast["adjusted"], days["adjusted"])
        self.assertEqual(forecast["adjusted"][::2], forecast["direct"][::2])
        self.assertGreater(forecast["adjusted"][1], 0)
        for args in (([0, 1], [(1, 2)]), ([0, 1], [(1, 0)]), ([0, 0], [(4, 1)])):
            self.assertRaises(ValueError, age_forecast, *args)

    def test_selection_scenario_is_distinct_from_standardization(self):
        from formalgen.phenomena.causation import selection_sensitivity

        rows = [(80, .5, 20, .4), (20, .9, 80, .8)]
        estimate = selection_sensitivity(rows, .05)
        self.assertAlmostEqual(estimate["standardized"], .1)
        self.assertAlmostEqual(estimate["selection"], -.24)
        self.assertAlmostEqual(estimate["forecast"], (.34 + .05) / 2)
        self.assertAlmostEqual(estimate["bounded"], (.1 + .05) / 2)
        for sign in (-1, 1):
            strata = [(80, .9 * sign, 20, .8 * sign), (20, .5 * sign, 80, .4 * sign)]
            self.assertAlmostEqual(selection_sensitivity(strata, .05)["bounded"], .025)
        self.assertRaises(ValueError, selection_sensitivity, [(0, .5, 10, .2)], 0)


class Measurements(unittest.TestCase):
    def test_scheduled_windows_and_unvisited_branches(self):
        out = run(1, windows=[dict(eligible=1, state=1, action=1), dict(eligible=0)])
        self.assertEqual(out["all"]["reconstructed"], 0.5)
        self.assertIsNone(out["all"]["branches"]["0"]["risk"])
        x = run(1, **example(1))["all"]
        self.assertEqual(x["scheduled"]["bounds"], [2 / 7, 3 / 7])
        self.assertIsNone(x["reconstructed"])
        self.assertEqual(x["counts"]["completed_per_time"], 0.3)
        with self.assertRaises(ValueError):
            run(1, windows=[dict(eligible=0, action=1)])

    def test_fogg_recovery_and_post_assignment_measurements(self):
        rows = []
        # Cell odds are exactly 2^(m + z - f + m*f).
        for m, f, z in product((0, 1), repeat=3):
            b = m + z - f + m * f
            for y in [0] * 2 ** max(0, -b) + [1] * 2 ** max(0, b):
                rows.append(dict(person=str(len(rows) % 4), motivation=m, ease=f, assigned=z, action=y))
        fit = run(2, rows=rows)["models"]["interaction"]
        np.testing.assert_allclose(fit["coefficients"], np.array([0, 1, -1, 1, 1]) * log(2), atol=1e-8)
        after = [dict(r, noticed=r["action"], delivered=r["assigned"]) for r in rows]
        self.assertEqual(fit, run(2, rows=after)["models"]["interaction"])
        with self.assertRaises(ValueError):
            run(2, rows=rows[:3])

    def test_detection_identification(self):
        for se, sp, p in product((0.1, 0.5, 0.9), (0.1, 0.5, 0.9), (0, 0.3, 1)):
            f = predict(
                57, dict(opportunity=1, state=p, if_present=0.4, if_absent=0, sensitivity=se, false_positive=1 - sp)
            )["reported"]
            fit = run(3, reported=f, sensitivity=se, specificity=sp)
            if se + sp == 1:
                self.assertEqual(fit["prevalence_bounds"], [0, 1])
                self.assertIsNone(fit["prevalence"])
            else:
                self.assertAlmostEqual(fit["prevalence"], p)
        self.assertFalse(run(3, reported=0.99, sensitivity=0.7, specificity=0.9)["compatible"])
        np.testing.assert_allclose(run(3, **example(3))["prevalence_bounds"], [(0.32 - 0.05) / 0.85, 0.32 / 0.7])
        probes = [dict(report=1, criterion=1, lag=2), dict(report=0, criterion=0), dict(report=None)]
        self.assertEqual(run(3, probes=probes)["prevalence"], 0.5)

    def test_interruption_and_missing_counterfactual(self):
        doc = example(4)
        result = run(4, **doc)["arms"]["pause"]["all"]
        self.assertAlmostEqual(result["observed"]["risk"], 0.5)
        self.assertAlmostEqual(result["scenario"]["marginals"]["craving"]["1"], 0.5)
        self.assertAlmostEqual(result["scenario"]["marginals"]["clinging"]["1"], 0.1)
        self.assertAlmostEqual(result["scenario"]["action"], 0.325)
        doc["rows"] = doc["rows"][:1]
        scenario = run(4, **doc)["arms"]["pause"]["all"]["scenario"]
        self.assertIsNone(scenario["action"])
        self.assertEqual(scenario["missing"], dict(stage="intention", given=["0"]))

    def test_hidden_signal_against_enumeration(self):
        signal = dict(initial=0.3, enter=0.2, leave=0.1, observations=[1, None, 0])
        fit = run(3, sensitivity=0.8, specificity=0.9, signal=signal)["signal"]
        paths = []
        for a, b, c in product([0, 1], repeat=3):
            w = (
                [0.7, 0.3][a]
                * [0.1, 0.8][a]
                * [[0.8, 0.2], [0.1, 0.9]][a][b]
                * [[0.8, 0.2], [0.1, 0.9]][b][c]
                * [0.9, 0.2][c]
            )
            paths.append((w, np.array([a, b, c])))
        p = sum(w for w, _ in paths)
        np.testing.assert_allclose(fit["smoothed"], sum(w * x for w, x in paths) / p)
        self.assertAlmostEqual(fit["log_likelihood"], log(p))
        self.assertAlmostEqual(fit["filtered"][0], 0.24 / 0.31)
        with self.assertRaises(ValueError):
            run(3, sensitivity=0.6, specificity=0.4, signal=signal)

    def test_lagged_ordinal_and_training_only_centering(self):
        rng = np.random.default_rng(42)
        rows = []
        for j in range(10):
            for i in range(30):
                u, x = rng.normal(size=2)
                current = int(u + j / 4)
                y = int(np.digitize(x + rng.logistic(), [-1, 1]))
                rows.append(
                    dict(person=str(j), current=current, next_rating=y, predictors=[float(x)], holdout=i >= 25)
                )
        full = run(4, ratings=rows)["lagged"]["full"]
        self.assertGreater(full["coefficients"][-1], 0.5)
        self.assertLess(full["cuts"][0], full["cuts"][1])
        for r in rows:
            if r["holdout"]:
                r["current"] += 5
        self.assertEqual(full["coefficients"], run(4, ratings=rows)["lagged"]["full"]["coefficients"])


class Choice(unittest.TestCase):
    def test_first_passage_mass_and_mean(self):
        # Integrate each bound's joint density against independent analytic formulas.
        a = 1.4
        for v in (-1.25, 0, 0.8):

            def density(t, s):
                return exp(_log_first_passage(np.array([t]), a)[0] + s * a * v / 2 - v * v * t / 2)

            prob = quad(lambda t: density(t, 1), 0, np.inf)[0]
            self.assertAlmostEqual(prob, 1 / (1 + exp(-v * a)), places=7)
            time = quad(lambda t: t * (density(t, 1) + density(t, -1)), 0, np.inf)[0]
            self.assertAlmostEqual(time, a / (2 * v) * tanh(a * v / 2) if v else a * a / 4, places=7)

    def test_diffusion_symmetry_and_race(self):
        doc = example(5)
        first = run(5, **doc)
        race = first["independent_race"]
        self.assertAlmostEqual(race["ssrt_seconds"], 0.3)
        doc["stops"][0]["triggered"] = 0
        for row in doc["choices"]:
            row["upper"] = 1 - row["upper"]
        other = run(5, **doc)
        self.assertIsNone(other["independent_race"]["ssrt_seconds"])
        self.assertAlmostEqual(first["diffusion"]["all"]["drift"], -other["diffusion"]["all"]["drift"])

    def test_matching_and_discount_recovery(self):
        offers = []
        for d, r, n in [(1, 6, 50), (1, 7, 67), (2, 8, 73), (3, 7, 35), (5, 7, 14), (6, 11, 77)]:
            for i in range(100):
                offers.append(dict(delay=d, reward=r, alternative_delay=0, alternative=5, chosen=int(i < n)))
        result = run(6, offers=offers, allocations=example(6)["allocations"])
        self.assertAlmostEqual(result["matching"]["sensitivity"], 1)
        self.assertAlmostEqual(result["matching"]["log_bias"], 0)
        self.assertGreater(result["choice"]["hyperbolic"]["k"], 0)
        self.assertEqual(set(result["choice"]), {"hyperbolic", "exponential", "reward_per_time"})

    def test_reward_timing_alternatives_and_context(self):
        trials = [
            dict(person="a", cue=c, action=a, reward=r)
            for c, a, r in [("x", 0, -2), ("x", 1, 1), ("y", 0, 3), ("x", 0, 1)]
        ]
        paths = run(7, trials=trials, alternatives=2, alpha=0.5, eta=0.5)["before"]
        self.assertEqual(paths["probability"][0], [0.5, 0.5])
        self.assertEqual(paths["value"], [[0, 0], [-1, 0], [0, 0], [-1, 0.5]])
        self.assertEqual(paths["habit"][-1], [0.25, 0.5])
        self.assertEqual(paths["probability"][2], [0.5, 0.5])

    def test_simulation_refits_every_rival(self):
        doc = example(7)
        for i, row in enumerate(doc["trials"]):
            row["plan"] = [i % 2, (i + 1) % 2]
        doc.update(reward_schedule=[[0, 1], [1, 0]] * 6, plan_weight=1)
        y = run(7, **doc)
        for model in ("planning", "hybrid", "reward", "repetition"):
            self.assertEqual(set(y["recovery"][model]), set(y["models"]))

    def test_half_life_and_saturating_curve(self):
        result = run(8, **example(8))
        self.assertAlmostEqual(result["recall"]["half_life"], 2, places=5)
        self.assertEqual(result["recall"]["enacted_given_recall"], [0.5, 0.48])
        fits = result["automaticity"]
        self.assertLess(fits["repetitions"]["train"]["mse"], fits["flat"]["train"]["mse"])
        self.assertAlmostEqual(fits["repetitions"]["k"], 0.35, delta=0.07)
        self.assertGreater(fits["repetitions"]["person_variance"], 0)
        extra = run(8, recall=[dict(elapsed=2, earlier=[4], total=8, recalled=5)], half_life=2)["recall"]
        self.assertEqual(extra["accumulated"]["probabilities"], [0.625])


class Intervention(unittest.TestCase):
    def test_effort_censoring_and_stationary(self):
        params = dict(seconds=1, age=0, horizon=1, forecast_steps=2, initial=0.5)
        history = dict(
            pattern="rumination", direction="unwanted", known_start=True, states=[0, 0, 1, 1, None, 0, 1, 0]
        )
        x = run(9, histories=[history], **params)["patterns"][0]
        self.assertAlmostEqual(x["efforts"]["prevent"], 1 / 3)
        self.assertEqual(x["efforts"]["abandon"], 0.5)
        self.assertAlmostEqual(x["stationary"], 4 / 7)
        self.assertEqual(x["inactive"]["survival"], [dict(steps=2, events=1, at_risk=1, survival=0)])
        self.assertEqual(x["active"]["censored"], 1)
        self.assertEqual(x["active"]["events"], 1)
        self.assertEqual(x["forecast"], predict(29, dict(initial=0.5, enter=2 / 3, leave=0.5, steps=2)))
        flat = run(9, histories=[dict(history, states=[0, 0, 0])], **params)["patterns"][0]
        self.assertIsNone(flat["forecast"])
        self.assertIsNone(flat["leave"]["risk"])
        event = run(9, **example(9))["patterns"][0]["inactive"]["weibull"]
        self.assertAlmostEqual(
            event["event"],
            predict(30, dict(age=86400, horizon=86400, scale=event["scale"], shape=event["shape"]))["event"],
        )

    def test_regime_support_and_shared_paths(self):
        doc = example(10)
        out = run(10, **doc)
        self.assertEqual(out["rules"]["repeat"]["value"]["mean"], 0.5)
        self.assertEqual(out["rules"]["change"]["value"]["mean"], 1.0)
        self.assertEqual(out["contrasts"][0]["mean"], 0.5)
        self.assertEqual(out["contrasts"][0]["se"], 0.5)
        doc["rules"]["absent"] = dict(start="pause", miss="unavailable")
        rule = run(10, **doc)["rules"]["absent"]
        self.assertIsNone(rule["value"])
        self.assertEqual(rule["unsupported"], ["miss"])
        doc["participants"][0]["path"][0]["opted_out"] = True
        with self.assertRaises(ValueError):
            run(10, **doc)

    def test_control_identification_and_withdrawal(self):
        params = example(11)
        del params["dynamics"]
        rows = [
            dict(
                state=s,
                support=u,
                previous_support=lag,
                time=t,
                next_state=0.1 + 0.5 * s + 0.25 * u - 0.1 * lag + 0.01 * t - 0.02 * u * t,
            )
            for s, u, lag, t in product([0.0, 1.0], repeat=4)
        ]
        out = run(11, responses=rows, delayed=True, varying=True, **params)
        b = out["fits"]["varying"]["coefficients"]
        self.assertAlmostEqual(b["effect_trend"], -0.02)
        self.assertAlmostEqual(b["delayed"], -0.1)
        self.assertLessEqual(out["schedule"]["burden"], 2.0)
        self.assertLess(out["schedule"]["objective"], out["no_support"]["objective"])
        self.assertEqual(run(11, **(params | dict(consent=False)))["status"], "withdrawn")
        params = example(11) | dict(
            dynamics=dict(persistence=0, effect=0.3, delayed=-1, intercept=0.2), goals=[0.5]
        )
        self.assertEqual(run(11, **params)["schedule"]["support"], [0])
        self.assertIsNone(run(11, **(params | dict(cost_weight=None)))["schedule"])

    def test_exposure_design_and_staggered_rollout(self):
        doc = example(12)
        doc["members"].append(dict(person="isolated", neighbors={}, assigned=1, outcome=5, cluster="other"))
        result = run(12, **doc)
        self.assertEqual(result["direct_high"], 1)
        self.assertEqual(result["spillover_control"], 0.25)
        self.assertEqual(result["isolates"], ["isolated"])
        doc["members"][0]["neighbors"]["2"] = 3
        self.assertEqual(run(12, **doc)["exposures"][0]["share"], 0.75)
        self.assertEqual(run(12, **doc)["exposures"][0]["probability"], 0.25)
        del doc["independent"]
        for m in doc["members"]:
            m["joint"] = [0.25] * 4
        doc["members"][0]["joint"] = [0, 0.5, 0.5, 0]
        self.assertIsNone(run(12, **doc)["direct_low"])
        panel = [
            dict(unit=u, adoption=2 if u == "a" else None, time=t, outcome=t + int(t >= 2 and u == "a"))
            for u in ("a", "b")
            for t in (0, 1, 2)
        ]
        self.assertEqual([r["difference"] for r in run(12, rollout=panel)["rollout"]], [0, 1])

    def test_harm_in_one_subgroup_and_missing_outcomes(self):
        doc = example(13)
        doc["max_harm"] = 0.6
        for row in doc["rows"]:
            row["subgroup"] = "even" if int(row["person"]) % 2 == 0 else "odd"
            row["harm"] = int(row["person"] == "2")
        out = run(13, **doc)
        self.assertEqual(out["constraints"], "violated")
        work = out["comparisons"][0]["settings"]["work"]
        self.assertEqual(work["transfer_bounds"], [-1, -0.5])
        self.assertEqual(work["assigned"]["loss"], 0.5)
        self.assertFalse(work["assigned"]["violated"])
        doc["rows"].pop()
        with self.assertRaises(ValueError):
            run(13, **doc)

    def test_centered_estimation_and_cluster_uncertainty(self):
        doc = example(14)
        result = run(14, **doc)
        x = result["models"]["moderated"]
        np.testing.assert_allclose(x["coefficients"][-2:], [1, -0.5], atol=1e-10)
        self.assertAlmostEqual(x["mean_effect"], 0.75)
        self.assertAlmostEqual(x["holdout"]["mse"], 0.05)
        self.assertLess(result["holdout_difference_vs_constant"]["moderated"]["mean"], 0)
        self.assertAlmostEqual(x["person_se"][0], np.std([0, 0.2, 0.4, 0.6]) * 2 / 3)
        doc["points"][0]["probability"] = 0
        with self.assertRaises(ValueError):
            run(14, **doc)

    def test_binary_bounds_enclose_all_completions(self):
        no_response = [dict(person=str(i), probability=0.5, assigned=i, outcome=None) for i in [0, 1]]
        empty = run(14, points=no_response, endpoint="binary")["models"]["constant"]
        self.assertIsNone(empty["mean_effect"])
        self.assertEqual(empty["binary_missing_bounds"], [-1, 1])
        points = [
            dict(person=str(i), probability=0.2 if i % 2 else 0.8, target=0.5, assigned=i % 2, outcome=y)
            for i, y in enumerate([0, None, 1, 1, None, 1])
        ]

        def model():
            return run(14, points=points, endpoint="binary")["models"]["constant"]

        interval = model()["binary_missing_bounds"]
        values = []
        for a, b in product([0, 1], repeat=2):
            points[1]["outcome"], points[4]["outcome"] = a, b
            values.append(model()["mean_effect"])
        np.testing.assert_allclose(interval, [min(values), max(values)], atol=1e-12)

    def test_sequential_standardization(self):
        rows = [
            dict(baseline="a", first=z, history=h, second=s, outcome=z + s)
            for z, h, s in product([0, 1], ["yes", "no"], [0, 1])
        ]
        data = dict(
            observational=rows,
            adjustment="Baseline assignment stratum, then measured response",
            rules=dict(switch=dict(first=1, second=dict(yes=0, no=1))),
        )
        result = run(14, **data)["g_formula"]["switch"]
        self.assertEqual(result["value"], 1.5)
        rows.pop()
        self.assertIsNone(run(14, **data)["g_formula"]["switch"]["value"])
