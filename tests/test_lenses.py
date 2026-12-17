"""Hold every lens to the bar in formalgen/phenomena/evidence.py."""

from importlib.resources import files
import json
from math import isclose, log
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
    def test_equal_spreading_preserves_the_uniform_part_of_decay(self):
        m = model("pattern")
        # A coupled pair has a dominant uniform eigenvalue of -1. Both fields spread at 0.4.
        def decay(k):
            return -m.predict(-2, 1, 1, -2, .4, .4, k)["mode_rate"]

        for wave in (0, 1, 2, 3):
            self.assertAlmostEqual(m.decay_rate(0, decay(0), 3, decay(3), wave), decay(wave))
        self.assertAlmostEqual(m.decay_rate(1, 3, 3, 11, 2), 6)
        for args in [(1, 2, 1, 3, 1), (0, 1, 2, 4, 3), (0, -1, 2, 3, 1), (0, 3, 2, 2, 1),
                     (0, 1, 2, 3, float("nan"))]:
            with self.assertRaises(ValueError):
                m.decay_rate(*args)

    def test_pattern_anchors_are_excluded_and_papers_stay_together(self):
        rows = evidence.table("mode_rates")["rows"]
        self.assertEqual((len(rows), sum(len(r["points"]) for r in rows)), (51, 553))
        count = held = 0
        for r in rows:
            x = [k for k, _ in r["points"]]
            self.assertEqual(x, sorted(x))
            interior = sum(x[0] < k < x[-1] for k in x)
            count += interior
            if evidence.held_back(r["arxiv"]):
                held += interior
        self.assertEqual((count, held), (450, 334))
        study, = model("pattern").evidence()
        self.assertEqual((study["sources"], study["held_back"]["sources"]), (20, 11))
        self.assertEqual(study["held_back"]["average"], [2.54, 6.49])
        self.assertEqual(standing("pattern")["ranges"], [])

    def test_effort_cost_uses_the_extra_prize_and_only_past_choices(self):
        import numpy as np

        m = model("delegation")
        rows = evidence.table("hard_task")["rows"]
        self.assertEqual(len(rows), 94)
        self.assertEqual({len(r["hard"]) for r in rows}, {43})
        self.assertAlmostEqual(m._offers(rows)[0, 2], .12 * (3.04 - 1))
        history = [0, 1, 0, 1]
        forecast = m.next_effort(history)
        self.assertTrue(0 < forecast < 1)
        profiles = m._profiles(m._offers(rows), np.array([r["hard"] for r in rows if not evidence.held_back(r["participant"])]))
        for future in ([0] * 39, [1] * 39):
            self.assertAlmostEqual(m._sequence(profiles, history + future)[0, 4], forecast)
        for r in rows:
            if evidence.held_back(r["participant"]):
                r["hard"] = [0] * 43
        with patch.object(m, "table", return_value={"rows": rows}):
            self.assertAlmostEqual(m.next_effort(history), forecast)
        for invalid in ([2], [0] * 43):
            with self.assertRaises(ValueError):
                m.next_effort(invalid)

    def test_external_responses_use_only_development_people_and_past_choices(self):
        import numpy as np

        m = model("delegation")
        tables = {k: evidence.table(k) for k in ("hard_task", "familiar_offers", "effort_offers")}
        schedule = tables["familiar_offers"]["rows"][0]
        for r in tables["effort_offers"]["rows"]:
            for name in ("reward", "probability"):
                self.assertEqual(r[name][:43], schedule[name][:len(r[name])])
        history = [1, None, 0, 0, 1]
        for key, schedule in [("hard_task", "geaney"), ("familiar_offers", "shared")]:
            terms, choices, train = m._trials(tables[key]["rows"])
            donors = m._donors(tables["effort_offers"]["rows"])
            baseline = m._local_odds(np.vstack([choices, [np.nan] * 43]), train)[-1:]
            j = len(history)
            for future in (0, 1):
                full = np.array([history + [future] * (43 - j)], float)
                transferred = m._transfer(terms, full, baseline, donors)[0, j]
                local = m.next_effort(history, schedule=schedule)
                forecast = m.next_effort(history, schedule=schedule, transfer=True)
                self.assertAlmostEqual(forecast, (local + transferred) / 2)
            for table in (tables[key], tables["effort_offers"]):
                for r in table["rows"]:
                    if evidence.held_back(r["participant"]):
                        r["hard"] = [0] * len(r["hard"])
            with patch.object(m, "table", tables.__getitem__):
                self.assertAlmostEqual(m.next_effort(history, schedule=schedule, transfer=True), forecast)

    def test_effort_experiment_keeps_the_contract_comparison(self):
        original, extended, offers = model("delegation").evidence()
        combined = extended["previous"]
        for study, counts, average, luck, verdict in [
                (extended["replication"], (218, 113), [.368, .372], 0, "great"),
                (extended["forward"], (312, 166), [.369, .370], .0775, "level"),
                (extended["reverse"], (514, 260), [.345, .344], .558, "level"),
                (extended, (826, 426), [.354, .355], .305, "level")]:
            self.assertEqual((study["sources"], study["held_back"]["sources"]), counts)
            self.assertEqual(study["held_back"]["average"], average)
            self.assertEqual(study["held_back"]["luck"], luck)
            self.assertEqual(study["verdict"], verdict)
        self.assertEqual((original["sources"], original["held_back"]["sources"]), (14, 2))
        task, fresh, pooled = combined["original"], combined["replication"], combined["pooled"]
        self.assertEqual((task["sources"], task["held_back"]["sources"]), (94, 53))
        self.assertEqual(task["held_back"]["average"], [.374, .375])
        self.assertEqual(task["held_back"]["within"]["the earlier forecast"], .477)
        self.assertEqual(task["held_back"]["within"]["lens"], .462)
        self.assertGreater(task["held_back"]["luck"], .05)
        self.assertEqual(task["verdict"], "level")
        for study, counts, average, luck in [
                (fresh, (218, 113), [.379, .380], .612), (combined, (312, 166), [.378, .379], .162),
                (pooled["replication"], (218, 113), [.370, .370], .191), (pooled, (312, 166), [.371, .372], .118)]:
            self.assertEqual((study["sources"], study["held_back"]["sources"]), counts)
            self.assertEqual(study["held_back"]["average"], average)
            self.assertEqual(study["held_back"]["luck"], luck)
            self.assertEqual(study["verdict"], "level")
        self.assertEqual(pooled["held_back"]["within"]["fitting each cohort separately"], combined["held_back"]["within"]["lens"])
        self.assertAlmostEqual(fresh["transfer"]["cutoff"], offers["warning"]["cutoff"])
        for warning, counts in [(fresh["warning"], (81, 24, 7, 7)), (fresh["transfer"], (81, 24, 19, 16)),
                                (pooled["replication"]["transfer"], (81, 24, 17, 14))]:
            self.assertEqual(tuple(warning[k] for k in ("eligible", "flagged", "high_error", "caught")), counts)
        self.assertEqual((offers["sources"], offers["held_back"]["sources"]), (514, 260))
        self.assertEqual(offers["held_back"]["average"], [.341, .342])
        self.assertEqual(offers["held_back"]["within"]["the earlier forecast"], .460)
        self.assertEqual(offers["held_back"]["within"]["lens"], .448)
        self.assertEqual(offers["held_back"]["within"]["adapting only during a warning"], .458)
        self.assertLess(offers["held_back"]["luck"], .05)
        self.assertEqual(offers["verdict"], "great")
        for study, counts in [(task, (10, 19, 9)), (offers, (34, 40, 14))]:
            warning = study["warning"]
            self.assertEqual((warning["through"], warning["until"]), (17, 34))
            self.assertEqual((warning["flagged"], warning["high_error"], warning["caught"]), counts)
        self.assertEqual(standing("delegation")["grade"], "level")
        self.assertEqual(standing("delegation")["ranges"], [])

    def test_effort_warning_uses_only_the_common_opening(self):
        m = model("delegation")
        opening = evidence.table("hard_task")["rows"][0]
        for row in evidence.table("effort_offers")["rows"]:
            for key in ("probability", "reward"):
                self.assertEqual(opening[key][:17], row[key][:17])
            self.assertGreaterEqual(len(row["hard"]), 34)
        history = [0] * 12 + [1, 0, 0, 0]
        self.assertEqual(m.effort_warning(history + [0]), dict(pairs=98, reversals=10, elevated=True))
        self.assertEqual(m.effort_warning(history + [1]), dict(pairs=98, reversals=9, elevated=False))
        for invalid in [history, history + [0, 0], history + [2]]:
            with self.assertRaises(ValueError):
                m.effort_warning(invalid)

    def test_effort_replication_keeps_the_schedule_and_skips_missing_answers(self):
        import numpy as np

        m = model("delegation")
        rows = evidence.table("familiar_offers")["rows"]
        self.assertEqual(len({r["participant"] for r in rows}), 218)
        opening = evidence.table("hard_task")["rows"][0]
        for row in rows:
            self.assertEqual(row["probability"], opening["probability"][:19] + [.12] + opening["probability"][20:])
            self.assertEqual(row["reward"], opening["reward"])
        terms, choices, train = m._trials(rows)
        self.assertEqual((len(train), np.isfinite(choices).sum(), np.isfinite(choices[:, :34]).all(1).sum()), (105, 9220, 149))
        history = [1, None, 0, None]
        with self.assertRaises(ValueError):
            m.effort_warning(history + [0] * 13)
        profiles = m._profiles(terms, choices[train])
        past = np.array(history, dtype=float)
        np.testing.assert_array_equal(m._load(past[None, :]), [[0, 1, 1, 0, -1]])
        weights = profiles[:, 0] * (1 - profiles[:, 2])
        self.assertAlmostEqual(list(m._next(profiles, past))[-1], np.average(profiles[:, 4], weights=weights))
        forecast = m.next_effort(history, schedule="shared")
        self.assertAlmostEqual(m._sequence(profiles, past)[0, -1], forecast)
        for row in rows:
            if evidence.held_back(row["participant"]):
                row["hard"] = [0] * 43
        with patch.object(m, "table", return_value={"rows": rows}):
            self.assertAlmostEqual(m.next_effort(history, schedule="shared"), forecast)
        with self.assertRaises(ValueError):
            m.next_effort([], schedule="unknown")

    def test_adaptive_effort_replays_each_prefix_without_its_own_profile(self):
        import numpy as np

        m = model("delegation")
        profiles = np.array([[.2, .5, .8, .7, .3], [.8, .9, .3, .1, .6], [.75, .2, .6, .1, .8]])
        choices = np.array([[0, 1, 1, 0], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(m._load(choices), [[0, -1, 0, 1, 1], [0, 1, 2, 3, 3], [0, 1, 0, -1, -3]])
        for j in range(5):
            batch = m._adaptive(profiles[:, :j + 1], choices[:, :j], (np.array([0, 1]), np.array([1, 0])))
            for i, history in enumerate(choices):
                pool = profiles if i == 2 else np.delete(profiles, 1 - i, axis=0)
                np.testing.assert_allclose(batch[:, i], m._sequence(pool, history)[:, j])
                self.assertAlmostEqual(batch[1, i], list(m._next(pool, history))[j])

    def test_effort_on_a_new_offer_omits_the_person_and_every_answer_to_the_offer(self):
        import numpy as np

        m = model("delegation")
        rows = evidence.table("effort_offers")["rows"]
        terms, choices, train = m._trials(rows)
        self.assertEqual((len(terms), np.isfinite(choices).sum()), (70, 24290))
        self.assertEqual(len(set(map(tuple, terms[:, :2]))), len(terms))
        self.assertAlmostEqual(terms[19, 0], .12)
        self.assertEqual(np.isfinite(choices[:, 19]).sum(), len(rows))
        self.assertEqual(choices[:, 19].sum(), 208)
        self.assertEqual(choices[:, 13].sum(), 285)
        self.assertLess(np.isfinite(choices[:, -1]).sum(), len(rows))
        forecasts = m._unseen(terms, choices, train, adaptive=True)[0]
        i = next(i for i, row in enumerate(rows) if evidence.held_back(row["participant"]))
        row = rows[i]
        history = list(zip(row["probability"], row["reward"], row["hard"], strict=True))[:19]
        expected = forecasts[i, 19]
        self.assertAlmostEqual(m.offer_chance(history, .12, 4.12), expected)
        for r in rows:
            r["hard"][19] = 1 - r["hard"][19]
            if evidence.held_back(r["participant"]):
                r["hard"] = [0] * len(r["hard"])
        with patch.object(m, "table", return_value={"rows": rows}):
            self.assertAlmostEqual(m.offer_chance(history, .12, 4.12), expected)
        choices[train[0], 19:] = 1 - choices[train[0], 19:]
        rates = m._new_profiles(terms, choices[train], 19, terms[:20])
        self.assertAlmostEqual(m._sequence(rates[1:], choices[train[0], :19])[0, -1], forecasts[train[0], 19])

    def test_effort_offer_inputs_stay_in_the_studied_task(self):
        m = model("delegation")
        self.assertTrue(0 < m.offer_chance([], .5, 2.15) < 1)
        for args in [([], .3, 2), ([], .5, 1), ([], .5, float("nan")), ([(.5, 2, 2)], .5, 2),
                     ([(.5, 2, 1)] * 70, .5, 2)]:
            with self.assertRaises(ValueError):
                m.offer_chance(*args)

    def test_sending_by_type_uses_only_development_sessions(self):
        m = model("signaling")
        rates = m.session_rates("resource", 200 / 1200, 1500 / 1200)
        self.assertAlmostEqual(rates["high_sends"], .54507452)
        self.assertAlmostEqual(rates["low_sends"], .10381088)
        data = evidence.table("messages")
        for r in data["rows"]:
            if evidence.held_back(r["session"]):
                r.update(high_sent=0, low_sent=r["low_total"])
        with patch.object(m, "table", return_value=data):
            self.assertEqual(rates, m.session_rates("resource", 1 / 6, 1.25))
        with self.assertRaises(ValueError):
            m.session_rates("new", 0, 0)
        with self.assertRaises(ValueError):
            m.session_rates("lobbying", -1, 0)

    def test_messages_keep_both_types_and_all_blocks_together(self):
        data = evidence.table("messages")["rows"]
        self.assertEqual((len(data), sum(r["high_total"] + r["low_total"] for r in data)), (48, 6127))
        self.assertEqual(len({(r["session"], r["block"]) for r in data}), 48)
        study, = model("signaling").evidence()
        self.assertEqual((study["sources"], study["held_back"]["sources"]), (27, 19))
        self.assertEqual(study["rival"], "one cost for both types")
        self.assertEqual(study["held_back"]["average"], [10.7, 12.6])
        self.assertEqual(standing("signaling")["ranges"], [])

    def test_interference_scan_and_path_record(self):
        import numpy as np

        m = model("quantum")
        x = np.arange(32) / 8
        y = 8 + 4 * np.cos(np.pi * x - .8)
        readings = list(zip(x, y))
        target = [4, 4.5, 5]
        for period in (None, 2):
            np.testing.assert_allclose(m.fringe_scan(readings, target, period), 8 + 4 * np.cos(np.pi * np.array(target) - .8))
        np.testing.assert_allclose(m.fringe_scan(readings, target, marked=True), [8] * 3)
        for args in [(readings[:5], target), (readings[::-1], target), (readings, [np.nan]), (readings, target, 0)]:
            self.assertRaises(ValueError, m.fringe_scan, *args)

    def test_interference_papers_are_kept_together(self):
        m = model("quantum")
        rows = evidence.table("fringes")["rows"]
        self.assertEqual(len(rows), 103)
        self.assertEqual(sum(r["marked"] for r in rows), 24)
        self.assertEqual(sum(len(r["points"]) for r in rows), 6588)
        self.assertEqual(len({r["arxiv"] for r in rows}), 23)
        self.assertTrue(all(b[0] > a[0] for r in rows for a, b in zip(r["points"], r["points"][1:])))
        original, scans = m.evidence()
        self.assertEqual((original["sources"], original["held_back"]["sources"], original["verdict"]), (12, 5, "untested"))
        self.assertEqual((scans["sources"], scans["held_back"]["sources"]), (23, 15))
        self.assertEqual(standing("quantum")["ranges"], [])

    def test_spots_distinguish_a_half_period_from_rotation(self):
        import numpy as np

        m = model("synchronization")
        t = np.arange(3600) * .020434
        x = np.cos(2 * np.pi * t / 5) + 2 * np.sin(4 * np.pi * t / 5)
        self.assertAlmostEqual(m._spot_window(x, 22)[0], 2.5, delta=.01)
        self.assertAlmostEqual(m.spot_period(22, .1, x), 5, delta=.01)
        self.assertEqual(m.spot_period(22, .1, x), m.spot_period(22, .1, -3 * x))
        for args in [(0, 0, x), (1, -.1, x), (1, .1, x[:499]), (1, .1, np.zeros(900)),
                     (1, .1, x.reshape(2, -1)), (1, .1, np.full(900, np.nan))]:
            self.assertRaises(ValueError, m.spot_period, *args)

    def test_spot_orbit_preference_and_scope(self):
        m = model("synchronization")
        # Only the orbital preference changes the winner. A missing depth has the default preference.
        window = [3., 3., [.2] + [0.] * 8, [0.] * 9, [.1] + [0.] * 8]
        self.assertEqual(m._spot_estimates(8, 0., window)[0], 8)
        self.assertEqual(m._spot_estimates(8, .002, window)[0], 8)
        self.assertEqual(m._spot_estimates(8, .001, window)[0], 3)
        self.assertEqual(m._spot_estimates(12, .01, window)[0], 3)
        windows = evidence.table("spot_windows")["rows"]
        stars = evidence.table("synchronization")["rows"]
        self.assertEqual([r["star"] for r in stars], [r["star"] for r in windows])
        self.assertTrue(all(r["windows"] for r in windows))
        self.assertEqual(sum(len(r["windows"]) for r in windows), 8875)
        result, = m.evidence()
        self.assertEqual(result["sources"], 581)
        self.assertEqual(result["held_back"]["sources"], 298)
        self.assertEqual(result["forecast"]["verdict"], "level")
        self.assertIn("Kepler brightness", evidence._sentence(result))
        self.assertEqual(standing("synchronization")["ranges"], [])

    def test_choice_policy_conditions_on_history(self):
        choose = model("decision").next_choice
        here = [1, 2, 1, 4]
        train = [[[*here, 1]] * 4, [[*here, 0]] * 4]
        a, b = choose(train, [here, here])
        self.assertTrue(0 < b < .5 < a < 1)
        self.assertAlmostEqual(a + b, 1)
        self.assertEqual(choose(train[::-1], [here, here]), [b, a])
        self.assertAlmostEqual(choose(train, [[-x for x in here], here])[0], b)
        self.assertAlmostEqual(choose([train[0] + train[1]], [here])[0], .5)
        for h, s in [([], []), ([[]], [here]), (train, [here]), ([[here]], [here]),
                     ([[[*here, 2]]], [here]), (train, [here, [0, 0, 1, 1]]),
                     (train, [here, [1, 0, 1, float("inf")]]), (train, [here, [1, 0, 6, 1]])]:
            self.assertRaises(ValueError, choose, h, s)

    def test_next_choice_is_scored_after_prediction(self):
        import numpy as np

        m = model("decision")
        rows = evidence.table("horizon_steps")["rows"]
        people = {r["sample"]: r["people"] for r in evidence.table("horizons")["rows"]}
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(len(r["histories"]) for r in rows), 1236)
        self.assertEqual(sum(len(r["cells"]) for r in rows), 595)
        self.assertEqual(sum(len(b) for r in rows for a, b in r["histories"]), 97295)
        for r in rows:
            self.assertEqual(len(r["histories"]), people[r["sample"]])
        # Only the group outcomes change. All fitted predictions must stay put.
        row = rows[0]
        x = row["histories"]
        cells = row["cells"]
        other = np.full(len(cells), .5)
        y, p, _ = m._next_rates(x, cells, other)
        blank, q, _ = m._next_rates(x, [[i, 0, a, b] for i, n, a, b in cells], other)
        self.assertTrue(y.any() and not blank.any())
        np.testing.assert_array_equal(p, q)
        study, = m.evidence()
        self.assertEqual(study["sources"], 21)
        self.assertEqual(study["opening"]["verdict"], "level")
        self.assertEqual(study["opening"]["held_back"]["within"]["lens"], 8.66)
        self.assertIn("earlier games", evidence._sentence(study))
        self.assertEqual(standing("decision")["ranges"], [])

    def test_scaling_group_mean_needs_no_common_power(self):
        from math import prod
        from statistics import linear_regression

        recover = model("scaling").group_amount
        self.assertAlmostEqual(recover([1], [3], [2, 8], 1, 1), 12)
        sizes, amounts = [1, 2, 3, 5, 6, 8, 9], [55, 17, 6, 13, 30, 2, 4]
        for i in range(1, len(sizes) - 1):
            def fit(j):
                return linear_regression(list(map(log, sizes[j:])), list(map(log, amounts[j:]))).slope
            actual = prod(amounts[i:]) ** (1 / (len(sizes) - i))
            self.assertAlmostEqual(recover(sizes[:i], amounts[:i], sizes[i:], fit(0), fit(i)), actual)
            self.assertAlmostEqual(recover([2 * x for x in sizes[:i]], [3 * y for y in amounts[:i]],
                                            [2 * x for x in sizes[i:]], fit(0), fit(i)), 3 * actual)
        for args in [([], [], [1, 2], 1, 1), ([1], [0], [2, 8], 1, 1), ([2], [1], [1, 3], 1, 1),
                     ([1], [1], [2, 2], 1, 1), ([1], [1], [2, 3], 1, float("inf"))]:
            self.assertRaises(ValueError, recover, *args)

    def test_scaling_retains_the_original_half_split(self):
        lens = model("scaling")
        for table, city, count in [("metabolism", False, 460), ("cities", True, 193)]:
            data = evidence.table(table)
            cases = lens._groups(data, city)
            self.assertEqual(sum(map(len, cases.values())), count)
            for row in data["rows"]:
                name, x, y = row.values()
                self.assertEqual(len(cases[name]), len(x) - 2)
                ratio = lens._larger_half(x, y, 1.15 if city else .75)
                old = 100 * abs(ratio - 1) if city else abs(log(ratio, 2))
                self.assertAlmostEqual(cases[name][len(x) // 2 - 1][3 if city else 4], old)
        for study, original in zip(lens.evidence(), [.523, 31.3], strict=True):
            self.assertEqual(study["forecast"]["verdict"], "level")
            self.assertEqual(study["forecast"]["held_back"]["within"]["lens"], original)
            line = evidence._sentence(study)
            self.assertIn("two slopes fitted using the larger amounts", line)
            self.assertIn("original forecast alone scored level", line)
        self.assertEqual(standing("scaling")["ranges"], [])

    def test_second_round_only_cooperators_facing_defection_can_switch(self):
        forecast = model("strategy").second_round
        for yes in range(6):
            for mixed in range(6 - yes):
                p, c = (2 * yes + mixed) / 10, 2 * yes / 10
                self.assertAlmostEqual(forecast(p, c, 0), p)
                self.assertAlmostEqual(forecast(p, c, 1), c)
                self.assertAlmostEqual(forecast(p, c), (2 * yes + mixed / 2) / 10)
        for args in [(.7, .3), (.3, .7), (0, 0, 1.1), (float("nan"), 0), (.1, 0, float("inf"))]:
            self.assertRaises(ValueError, forecast, *args)

    def test_round_records_preserve_all_original_openings(self):
        lens = model("strategy")
        rows = evidence.table("second_rounds")["rows"]
        groups, history = lens._rounds(rows)
        self.assertEqual((len(rows), len(groups), sum(map(len, groups.values()))), (32, 12, 1574))
        self.assertEqual(sum(r[5] for row in rows for r in row["games"]), 25600)
        for original in evidence.table("strategy")["rows"]:
            games = history[original["treatment"]]
            sizes, starts = zip(*(pair for j in sorted(games)[-3:] for pair in games[j]))
            self.assertAlmostEqual(sum(starts) / sum(sizes), original["cooperate"], delta=1e-5)
        study, = lens.evidence()
        direct, = standing("strategy")["ranges"]
        self.assertEqual(direct["within"], study["held_back"]["within"]["trust uniformly distributed and no update"])

    def test_second_rounds_never_supply_features_or_held_back_fits(self):
        lens = model("strategy")
        groups, _ = lens._rounds(evidence.table("second_rounds")["rows"])
        key = next(k for k in groups if evidence.held_back(k))
        original = lens._second_errors(groups)
        p, c, trust, last, recent, _ = groups[key][0]
        groups[key][0] = (p, c, trust, last, recent, 0)
        changed = lens._second_errors(groups)
        self.assertAlmostEqual(changed[key][0][0], 100 * lens.second_round(p, c))
        self.assertEqual(changed[key][1:], original[key][1:])
        for k in groups.keys() - {key}:
            self.assertEqual(changed[k], original[k])

    def test_spectral_interpolation_tracks_the_relative_loss(self):
        lens = model("selection")
        top, bottom = [5, 4, 8, 4], [45, 1, 2, 4]
        # The violet band stays on the straight log-ratio path.
        self.assertAlmostEqual(lens.spectral_share(top, bottom, [25, 4, 4]), 1 / 3)
        # Its excess log loss is log(2), over 78 of the full 110 nm span.
        expected = 1 / (1 + 2 * 2 ** (110 / 78))
        self.assertAlmostEqual(lens.spectral_share(top, bottom, [25, 2, 4]), expected)
        self.assertAlmostEqual(lens.spectral_share([5, 8, 16, 8], bottom, [25, 20, 40]), expected)
        for missing in [[45, 2, 4], [4, 2, 4], [25, 0, 4], [25, 1, float("inf")]]:
            self.assertRaises(ValueError, lens.spectral_share, top, bottom, missing)

    def test_spectral_cases_preserve_floats_and_original_countries(self):
        lens = model("selection")
        rows = evidence.table("spectral_shares")["rows"]
        self.assertEqual(len(rows), 479)
        self.assertEqual(len({r["float"] for r in rows}), 278)
        self.assertEqual(sum(1 for r in rows for _ in lens._intervals(r)), 2513)
        self.assertTrue(all(r["float"] == r["profile"].split("/")[1] for r in rows))
        with patch.object(lens, "versus", lambda errors, **kwargs: errors):
            cases, = lens.evidence()
        self.assertEqual(len(cases), 302)
        for row in evidence.table("variants")["rows"]:
            values = cases[row["country"]]
            self.assertEqual(len(values), sum(len(w[-1]) for w in row["waves"]))
            self.assertTrue(all(all(v == case[0] for v in case[4:]) for case in values))
        row = rows[0]
        _, _, upper, lower, (p, uv, violet, blue) = next(lens._intervals(row))
        forecast = lens.spectral_share(upper, lower, [p, violet, blue])
        self.assertAlmostEqual(cases[row["float"]][0][0], 100 * abs(forecast - uv / (uv + blue)))
        study, = lens.evidence()
        self.assertEqual(standing("selection")["ranges"][0]["within"],
                         study["held_back"]["within"]["a constant advantage between the endpoints"])

    def test_revision_weights_respect_ties_units_and_direction(self):
        lens = model("consensus")
        # A quarter of four and half of two give the same move.
        for scale in [1, 1e-10, 1e10]:
            weights = lens.ranked_weights([4 * scale, 2 * scale], [0, 1], [1, 1], .375, .125, scale)
            self.assertTrue(same(weights, [.25, .5]))
        self.assertTrue(same(lens.ranked_weights([2, 4], [1, 1], [0, 1], .5, 0, 1.5), [.5, .5]))
        self.assertEqual(lens.ranked_weights([4], [0], [0], 2, 0, 8, away=True), [1])
        self.assertEqual(lens.ranked_weights([.00667260050555], [0], [0], 3, 0, .0200178015167, away=True), [1])
        for gaps, ranks, sd in [([0], [0], 0), ([1], [], 0), ([1], [0], .6), ([1], [float("nan")], 0)]:
            self.assertRaises(ValueError, lens.ranked_weights, gaps, ranks, [0], .5, sd, .5)

    def test_rank_pooling_respects_people_and_unequal_weights(self):
        import numpy as np

        order, _, _ = model("consensus")._ordering(np.array([0, 0, 0, 0, 1]), np.array([3, 1, 2, 2, 1]),
                                                 np.array([1., 1., 1., 2., 1.]))
        # Pool tied middle values, then the first three ranks. The last person stands alone.
        self.assertTrue(same(order(np.array([1., 4., 1., 2., -2.])).tolist(), [2., 2., 2., 2., -2.]))

    def test_ranked_revisions_separate_observations_from_estimates(self):
        lens = model("consensus")
        inputs = [[.2, .4], [1, 2], [1, 2], .5, .25, .175]
        for observed, expected in [([.25, .75], 0), ([.25, .5], 10)]:
            error = lens._advice_errors([[0, [inputs, observed], None]])
            self.assertAlmostEqual(error[0], expected)
        self.assertAlmostEqual(lens._advice_errors([[.04, None, None]])[0], 20)
        advice, revisions = (evidence.table(name)["rows"] for name in ("advice", "revisions"))
        self.assertEqual(len(revisions), 40)
        self.assertEqual(sum(len(row["people"]) for row in revisions), 2199)
        for a, b in zip(advice, revisions, strict=True):
            self.assertEqual((a["paper"], a["source"], len(a["late"])), (b["paper"], b["source"], len(b["people"])))
        self.assertFalse(standing("consensus")["ranges"])

    def test_sibling_moments_match_every_small_allocation(self):
        from itertools import combinations
        from math import comb
        from statistics import mean

        moments = model("branching")._occupancy
        for n, h in [(1, 3), (3, 1), (2, 2), (3, 4)]:
            for s in range(n * h + 1):
                counts, pairs = [], []
                for chosen in combinations(range(n * h), s):
                    sizes = [sum(i // h == j for i in chosen) for j in range(n)]
                    counts.append(sum(size > 0 for size in sizes))
                    pairs.append(sum(comb(size, 2) for size in sizes))
                c, p = mean(counts), mean(pairs)
                expected = c, p, mean((v - p)**2 for v in pairs), mean((c - u) * (v - p) for u, v in zip(counts, pairs))
                self.assertTrue(same(moments(h, n, s), expected), (h, n, s))

    def test_siblings_can_change_the_number_of_lines_that_end(self):
        estimate = model("branching").ended_chains
        # Three continuing children across three two-child families. A pair leaves just two families continuing.
        broods = [[0, 6, 0], [1, 3, 0], [2, 3, 3]]
        self.assertEqual(estimate(broods, 0, "school"), 9)
        self.assertEqual(estimate(broods, 1, "school"), 10)
        self.assertEqual(estimate([[0, 3, 0]], 0, "word"), 3)
        for rows, pairs in [(broods, 2), (broods, .5), (broods[1:], 0), (broods * 2, 0), ([[0, 3, 1]], 0)]:
            self.assertRaises(ValueError, estimate, rows, pairs, "school")
        self.assertRaises(ValueError, estimate, broods, 0, "unknown")

    def test_branching_separates_counts_from_scoring_and_preserves_prior_forecasts(self):
        lens = model("branching")
        rows = evidence.table("broods")["rows"]
        self.assertEqual(len({r["source"] for r in rows}), 698)
        row = next(r for r in rows if evidence.held_back(r["source"]) and r["kind"] == "forum")
        with patch.object(lens, "versus", lambda errors, **kw: errors):
            errors, = lens.evidence()
        self.assertEqual(len(errors), 747)
        n = sum(b[1] for b in row["broods"])
        guess = lens.ended_chains(row["broods"], row["pairs"], row["kind"])
        self.assertAlmostEqual(errors[row["source"]][0][0], 100 * abs(guess - row["ended"]) / n)
        altered = [r | {"ended": 0} if r is row else r for r in rows if r["kind"] == "forum"]
        changed = lens._forest_errors(altered)
        self.assertAlmostEqual(changed[row["source"]][0][0], 100 * guess / n)
        for key in changed:
            if key != row["source"]:
                self.assertEqual(errors[key], changed[key])
        for paper in evidence.table("branching")["rows"]:
            p = paper["first_spreaders"] / paper["first_cases"]
            m = paper["first_infected"] / paper["first_spreaders"]
            y = paper["other_without_grandchildren"] / paper["other_cases"]
            self.assertAlmostEqual(errors[paper["paper"]][0][0], 100 * abs(1 - p + p * (1 - p)**m - y))
        self.assertEqual(standing("branching")["ranges"][0]["within"], 10.4)

    def test_efficiencies_use_output_shares_and_sample_heat(self):
        lens = model("complementarity")
        # A makes 75% of the remaining electricity in half the hours. Its sample efficiency is half B's.
        pair = dict(first=["A", 500, 100, 1364.8, 300], second=["B", 500, 100, 682.4, 100])
        sites = [f"site {i}" for i in range(20)]
        held = next(k for k in sites if evidence.held_back(k))
        rows = [dict(pair, site=k, remaining_heat=3.412 * (300 / .25 + 100 / .5)) for k in sites]
        misses = lens._efficiencies(rows)
        self.assertAlmostEqual(misses[held][0][0], 0)
        for row in rows:
            if row["site"] == held:
                row["remaining_heat"] *= 1.1
        changed = lens._efficiencies(rows)
        self.assertAlmostEqual(changed[held][0][0], 10)
        self.assertEqual({k: v for k, v in changed.items() if k != held}, {k: v for k, v in misses.items() if k != held})

    def test_allocation_recovers_a_pair_from_the_whole_fit(self):
        from statistics import linear_regression

        recover = model("allocation").recover_pair
        self.assertEqual(recover([2, 4, 6, 8, 10], [1, 2, 3], 0, 1), [4, 5])
        self.assertRaises(ValueError, recover, [2, 4, 6, 8, 8 + 1e-10], [1, 2, 3], 0, 1)
        for size in (1, 1000):
            budgets = [size * v for v in (4, 6, 8, 12, 16)]
            food = [size * v for v in (1.7, 2.2, 2.5, 3.1, 3.3)]
            slope, intercept = linear_regression([log((b - a) / budgets[2]) for b, a in zip(budgets, food)],
                                                  [log(a / budgets[2]) for a in food])
            got = recover(budgets, food[:3], intercept, slope)
            for predicted, observed in zip(got, food[3:], strict=True):
                self.assertAlmostEqual(predicted / observed, 1)
        for args in [([1], [], 0, 1), ([2, 3, 5, 7, 7], [1, 1, 1], 0, 1), (budgets, [1, 0, 2], 0, 1),
                     (budgets, food[:3], 0, 0), (budgets, food[:3], float("nan"), 1), (budgets, food[:3], 0, -1)]:
            self.assertRaises(ValueError, recover, *args)

    def test_allocation_keeps_all_surveys_and_forecast_ranges(self):
        lens = model("allocation")
        study, = lens.evidence()
        self.assertEqual(study["forecast"]["verdict"], "level")
        self.assertEqual(study["sources"], 34)
        self.assertEqual([r["within"] for r in standing("allocation")["ranges"]], [9.72, 23.5])
        self.assertIn("both missing amounts", evidence._sentence(study))
        self.assertEqual(study["held_back"]["within"]["lens"], .0344)
        with patch.object(lens, "versus", lambda errors, **kwargs: dict(errors=errors)):
            cases = lens.evidence()[0]["errors"]
        self.assertEqual(sum(map(len, cases.values())), 324)
        # Malta 2005 has a negative slope. The measured method uses the old split for both fifths.
        self.assertEqual(sum(row[0] == row[1] for rows in cases.values() for row in rows), 2)

    def test_interaction_and_scatter_recover_the_fourth_mean(self):
        from math import sqrt
        from statistics import mean

        recover = model("complementarity").factorial_output
        self.assertAlmostEqual(recover([1, 1], [4, 4], [9, 9], 1, 2), 26)
        for groups in [([1], [2], [3], [4]), ([2, 0, 3], [9, 2, 4], [1, 2, 3], [1, 9, 0])]:
            roots = [[sqrt(x) for x in group] for group in groups]
            a, b, c, d = map(mean, roots)
            delta = d - b - c + a
            ss = sum((x - mean(group)) ** 2 for group in roots for x in group)
            self.assertAlmostEqual(recover(*groups[:3], delta, ss), mean(groups[3]))
            self.assertAlmostEqual(recover(groups[0], groups[2], groups[1], delta, ss), mean(groups[3]))
        for args in [([], [], [], 0, 0), ([1], [2, 3], [4], 0, 0), ([-1], [2], [4], 0, 0),
                     ([1], [2], [4], float("nan"), 0), ([1], [2], [4], 0, 1), ([0, 4], [1, 1], [1, 1], 0, 0)]:
            self.assertRaises(ValueError, recover, *args)

    def test_factorial_inputs_keep_the_same_grasslands_and_blocks(self):
        from statistics import mean

        plots = evidence.table("growth_contrasts")
        means = evidence.table("grasslands")
        self.assertEqual(plots["raw_sha256"], means["raw_sha256"])
        self.assertEqual(sum(r["blocks"] for r in means["rows"]), 70)
        for row, field in zip(plots["rows"], means["rows"], strict=True):
            self.assertEqual(row["site"], field["site"])
            for treatment, key in zip(("control", "first", "second"), ("neither", "nitrogen", "phosphorus")):
                self.assertEqual(len(row[treatment]), field["blocks"])
                self.assertAlmostEqual(mean(row[treatment]) / field[key], 1, delta=5e-5)
        study = model("complementarity").evidence()[0]
        self.assertEqual(study["forecast"]["verdict"], "level")
        self.assertEqual(study["forecast"]["held_back"]["within"]["lens"], 44.5)
        self.assertIn("joint treatment", evidence._sentence(study))
        ranges = standing("complementarity")["ranges"]
        self.assertEqual(next(r for r in ranges if r["on"] == "14 grasslands")["within"], 44.5)

    def test_complementarity_keeps_separate_measurements(self):
        meadows, plants = model("complementarity").evidence()
        self.assertEqual((meadows["sources"], plants["sources"]), (25, 916))
        self.assertEqual((meadows["verdict"], plants["verdict"]), ("great", "great"))
        for w, r, on in [(.5, .5, "14 grasslands"), (.7, -1, "443 power plants"), (.7, .5, None), (.5, 0, None)]:
            inputs = dict(weight_a=w, substitution=r, amount_a=.25, amount_b=.5)
            span = phenomena.report("complementarity", inputs)["prediction"]["give_or_take"]
            self.assertEqual(span.get("output", {}).get("on"), on)

    def test_shaft_estimate_uses_advance_and_thrust_but_no_faster_power(self):
        import numpy as np

        lens = model("dissipation")
        data = evidence.table("rotors")["rows"]
        held = next(r for r in data if evidence.held_back(r["design"]))
        slow, points, found = lens._operating_points(held["runs"])
        self.assertLess(max(slow[:, 0]), min(points[:, 0]))
        self.assertEqual(points.shape[1], 3)
        estimate = lens.shaft_power_coefficient(slow, *points[0])
        self.assertGreaterEqual(estimate, points[0, 1] * points[0, 2])
        errors = lens._shaft_errors(data)[held["design"]]
        self.assertAlmostEqual(errors[0][0], 100 * abs(estimate / found[0] - 1))
        for r in data:
            if evidence.held_back(r["design"]):
                for run in r["runs"]:
                    run[-1] *= 2
        with patch.object(lens, "table", return_value={"rows": data}):
            self.assertAlmostEqual(estimate, lens.shaft_power_coefficient(slow, *points[0]))
        slow2, points2, found2 = lens._operating_points(held["runs"])
        np.testing.assert_array_equal(points, points2)
        np.testing.assert_array_equal(found * 2, found2)
        self.assertEqual(slow2.shape, slow.shape)

    def test_rotor_power_scaling_and_positive_loading(self):
        import numpy as np

        lens = model("dissipation")
        # At J = .5 and CT = .1, useful power is .05. A further .03 goes into losses.
        slow = np.array([[2000, j, .1, j * .1 + .03] for j in (.3, .4, .5, .6, .7)])
        points = np.array([[4000, .5, .1]])
        base, scale, change = lens._load_curve(slow, points)
        self.assertAlmostEqual(base[0], .08, places=5)
        np.testing.assert_allclose(change[0, :3], 0, atol=1e-5)
        self.assertAlmostEqual(change[0, 3] * scale[0], .03 * log(2), places=5)
        power = lens.predict(0, 2, 1, quadratic=.03)["power"]
        self.assertAlmostEqual(power, .03 * 2 ** 3)
        for args in [(slow, 2000, .5, .1), (slow, 4000, .5, -1), (slow[:2], 4000, .5, .1),
                     (slow, 4000, float("nan"), .1), (slow[[0, 0, 0]], 4000, .5, .1)]:
            self.assertRaises(ValueError, lens.shaft_power_coefficient, *args)
        slow[0, 3] = .01
        self.assertRaises(ValueError, lens.shaft_power_coefficient, slow, 4000, .5, .1)

    def test_weekly_flow_respects_extrema_and_volume(self):
        recover = model("conversion").recession_week
        for total in (250, 420, 625):
            week = recover(108, 100, total, 25, 22)
            self.assertEqual((len(week), week[0], week[-1]), (7, 100, 25))
            self.assertEqual((min(week), max(week)), (25, 100))
            self.assertAlmostEqual(sum(week), total)
        for bad in ((-1, 100, 420, 25, 22), (108, 100, 249, 25, 22), (108, 100, 626, 25, 22),
                    (1, 1, 7, 1, 1), (2, 1, 2, 0, float("nan"))):
            self.assertRaises(ValueError, recover, *bad)

    def test_constant_daily_loss_fraction_and_time_reversal(self):
        import numpy as np

        flow = 2. ** np.arange(7, -2, -1, dtype=float)
        lens = model("conversion")
        for series in (flow, 129 - flow[::-1]):
            features, (adjusted, plain, *_) = lens._profiles(*np.array([
                series[0], series[1], series[2:-2].mean(), series[-2], series[-1]])[:, None, None])
            expected = [lens.predict(64, 0, log(2), day)["a"] for day in range(1, 6)]
            np.testing.assert_allclose(1 + 63 * plain[0], expected)
            np.testing.assert_allclose(adjusted, plain)
            np.testing.assert_allclose(features[:, 2:4], 0, atol=1e-8)

    def test_weekly_flow_uses_only_the_reported_total_and_development_regions(self):
        import numpy as np

        lens = model("conversion")
        daily = [11, 10, 9, 8, 6, 4, 3, 2, 1]
        changed = daily[:2] + daily[2:-2][::-1] + daily[-2:]
        names = [f"region {i}" for i in range(40)]
        dev, held = (next(k for k in names if evidence.held_back(k) == side) for side in (False, True))

        def row(region, recent, readings):
            return dict(region=region, since_2000=recent, weeks=[(.0864 * np.array(readings)).tolist()] * 160)

        bank = row(dev, True, daily)
        other = row(held, True, changed)
        _, inputs, curves, truth, *_ = lens._weeks([bank, other])
        for observed in (inputs, *curves):
            np.testing.assert_allclose(observed[0], observed[-1], atol=1e-8)
        self.assertFalse(np.allclose(truth[0], truth[-1]))
        with patch.object(lens, "table", return_value={"rows": [bank, other, row(dev, False, changed)]}):
            estimate = lens.recession_week(*(.0864 * np.array([11, 10, 42, 2, 1])))
        np.testing.assert_allclose(estimate, .0864 * np.array(daily[1:-1]))

    def test_weekly_flow_rounds_to_the_gauge_only_when_observable(self):
        import numpy as np

        lens = model("conversion")
        steps = np.array([10, 9, 30, 0, 0]) * .0864
        tick = lens._gauge(*steps)
        self.assertEqual(tick.item(), .0864)
        steps[2] += .003
        self.assertEqual(lens._gauge(*steps).item(), 0)
        values = np.array([[.91, .61, .38, .32, .08]])
        rounded = lens._round_week(values, tick, 10 * .0864)
        np.testing.assert_allclose(rounded, [[.9, .6, .4, .3, .1]])
        self.assertAlmostEqual(rounded.sum(), values.sum())
        self.assertRaises(ValueError, list, lens._neighbors(np.zeros((1, 6)), np.zeros((159, 6))))

    def test_copy_retention_tracks_returns_and_the_class_of_each_copy(self):
        retain = model("inheritance").copy_retention
        flip = [[0, 2], [3, 0]]
        self.assertEqual(retain([flip, [[0, 3], [2, 0]]]), [0, 5])
        first = [[2, 0, 0, 0], [0, 0, 2, 0], [0] * 4, [0] * 4]
        second = [[2, 0, 0, 0], [0] * 4, [0, 2, 0, 0], [0] * 4]
        self.assertEqual(retain([first, second]), [2, 4])
        self.assertEqual(retain([[[2, 0], [2, 0]], [[2, 2], [0, 0]]]), [2, 2])
        for bad in ([], [flip, flip], [[[1]]], [[[0, 0], [0, 0]]], [[[-1, 1], [1, 1]]], [[[1.5, 0], [0, 1]]]):
            self.assertRaises(ValueError, retain, bad)

    def test_rhythm_inputs_end_at_each_copy_and_omit_the_answers(self):
        import numpy as np

        inherit = model("inheritance")
        rows = evidence.table("rhythms")["rows"]
        keys = {row["listener"] for row in rows}
        self.assertEqual((len(rows), len(keys), len({key.split()[0] for key in keys})), (918, 918, 39))
        self.assertEqual(sum(len(row["steps"][0]) for row in rows), 3 * 16717)
        row = rows[0]
        guesses, features, _ = inherit._rhythm(dict(steps=row["steps"]))
        # A different final step may change the fifth copy only.
        last = sorted(link ^ 1 for link in row["steps"][-1])
        other, controls, _ = inherit._rhythm(dict(steps=row["steps"][:-1] + [last]))
        np.testing.assert_array_equal(guesses[:-1], other[:-1])
        np.testing.assert_array_equal(features[:-1], controls[:-1])
        self.assertNotEqual(guesses[-1, 0], other[-1, 0])
        self.assertEqual(standing("inheritance")["ranges"][0]["within"], 25.2)

    def test_stable_totals_find_intermediate_assignments_and_respect_capacity(self):
        from itertools import permutations
        from random import Random

        match = model("matching")
        rnd = Random(21)
        for _ in range(50):
            wishes, priorities = ([rnd.sample(range(5), 5) for _ in range(5)] for _ in range(2))
            stable = {p for p in permutations(range(5)) if not match._blocking(wishes, priorities, dict(enumerate(p)))}
            found = {tuple(p[i] for i in range(5)) for p in match._stable_sets(wishes, priorities)}
            self.assertEqual(stable, found)
        wishes = [[1, 0], [0, 1], [0, 1]]
        priorities = [[0, 2, 1], [1, 0, 2]]
        self.assertEqual(match.stable_totals(wishes, priorities, [2, 1]), {(3, 7, 3, 0), (5, 4, 1, 2)})
        self.assertRaises(ValueError, match.stable_totals, wishes, priorities, [1, 1])
        self.assertRaises(ValueError, match.stable_totals, wishes, [[0, 1, 1], [0, 1, 2]], [2, 1])

    def test_stability_only_rules_out_incompatible_markets(self):
        match = model("matching")
        markets = evidence.table("rank_totals")["rows"]
        papers = evidence.table("stability")["rows"]
        sessions = {r["session"] for r in markets}
        self.assertEqual((len(papers), len(sessions), len({(r["session"], r["market"]) for r in markets})), (15, 55, 440))
        possible = [tuple(r["totals"]) in match.stable_totals(r["wishes"], r["priorities"], r["places"]) for r in markets]
        self.assertTrue(all(ok or not r["stable"] for r, ok in zip(markets, possible)))
        self.assertEqual((sum(possible), sum(r["stable"] for r in markets)), (186, 185))
        errors = match._stability(papers, markets)
        self.assertEqual(set(errors), sessions | {r["paper"] for r in papers})
        for r in papers:
            if evidence.held_back(r["paper"]):
                share = sum(r["stable"]) / len(r["stable"])
                guess = 100 * match.stable_fraction(r["applicants"], r["programs"])
                self.assertAlmostEqual(errors[r["paper"]][0][0], abs(share - guess))
        self.assertRaises(ValueError, match.stable_fraction, 5, 0)
        self.assertFalse(standing("matching")["ranges"])

    def test_drifter_arrival_uses_the_first_crossing_and_both_flanks(self):
        import numpy as np

        flow = model("advection")
        # Cross after half an hour, return to the start, then cross again.
        self.assertEqual(flow._crossing(np.array([2j, -2j, 2j]), 2j), .5)
        steady = [[-30, 40]] * 12
        self.assertAlmostEqual(flow.drifter_crossing(41, steady, [-360, 480], steady), 6)
        left, right = np.array([[100, 0]] * 12), np.array([[10, 2]] * 12)
        shift = np.array([250, 300])
        time = flow.drifter_crossing(51, left, shift, right)
        self.assertNotAlmostEqual(time, 6)
        # Reflect in the equator. The direction of rotation also reverses.
        self.assertAlmostEqual(time, flow.drifter_crossing(-51, left, shift * [1, -1], right * [1, -1]))
        steps = flow._drift(51, [100] * 12, 250 + 300j, [10 + 2j] * 12)
        self.assertAlmostEqual(abs(steps.sum() - (250 + 300j)), 0)
        for bad in ([0, 0], [1], [1, float("nan")]):
            self.assertRaises(ValueError, flow.drifter_crossing, 51, left, bad, right)
        self.assertRaises(ValueError, flow.drifter_crossing, 90, left, shift, right)
        self.assertRaises(ValueError, flow.drifter_crossing, 51, left[1:], shift, right)

    def test_arrival_keeps_all_rivers_and_groups_drifters_by_region(self):
        flow = model("advection")
        tracks = evidence.table("drifters")["rows"]
        counts = {}
        for row in tracks:
            counts[row["cell"]] = counts.get(row["cell"], 0) + 4
        self.assertEqual((len({r["drifter"] for r in tracks}), len(counts)), (835, 245))
        with patch.object(flow, "versus", side_effect=lambda errors, **kw: errors):
            arrival, width = flow.evidence()
        self.assertEqual({k: len(v) for k, v in arrival.items() if k not in width}, counts)
        self.assertEqual((len(width), sum(map(len, width.values()))), (35, 85))
        for k, cases in width.items():
            self.assertEqual(len(arrival[k]), len(cases))
        self.assertEqual([r["output"] for r in standing("advection")["ranges"]], ["width"])

    def test_parallel_output_needs_simultaneous_inputs_and_separate_limits(self):
        lens = model("routing")
        # Solo curves are linear here. A surplus on one path cannot use the other's spare capacity.
        units = ([30, 25], [30, 15], [200, 150], [[[100, 15]], [[50, 5]]])
        first = lens.predict(45, 30, 5, 25, 0)["throughput"]
        second = lens.predict(15, 30, 20, 25, 0)["throughput"]
        self.assertEqual(lens.peak_output(*units, [[300, 50], [100, 200]]), max(first, second))
        self.assertEqual(lens.peak_output(*units, [[300, 200]]), 50)
        self.assertEqual(lens.peak_output(*units, [[0, 0]]), 30)
        for invalid in ([], [[1]], [[-1, 0]], [[0, float("nan")]]):
            self.assertRaises(ValueError, lens.peak_output, *units, invalid)
        for bands in ([], [[90, 2], [80, 1]], [[201, 15]], [[100, 31]]):
            self.assertRaises(ValueError, lens.peak_output, *units[:3], [bands, [[50, 5]]], [[4, 5]])

    def test_solo_curve_respects_observed_peak_and_energy_input(self):
        lens = model("routing")
        # Repeated inputs and dips in measured output leave a single nondecreasing response.
        curve = lens._curve([[50, 5], [50, 6], [75, 4], [100, 10]], 150, 25)
        self.assertEqual([curve(x) for x in (0, 50, 75, 100, 125, 150, 250)], [0, 6, 6, 10, 17.5, 25, 44])
        self.assertAlmostEqual(lens.peak_output([90, 90], [20, 20], [100, 100],
                                                [[[50, 18]], [[50, 18]]], [[50, 50]]), 100 / 3.412)

    def test_routing_compares_every_site_once_and_keeps_standalone_tests(self):
        lens = model("routing")
        plants, links = evidence.table("generators"), evidence.table("routes")
        self.assertEqual((len(plants["rows"]), len(links["rows"])), (5831, 42))
        with patch.object(lens, "versus", side_effect=lambda errors, **kw: (errors, kw["rivals"])):
            (errors, rivals), = lens.evidence()
        self.assertEqual(len(errors), 467)
        self.assertEqual(sum(map(len, errors.values())), 5873)
        for row in links["rows"]:
            scale = max(row["alone"] + row["together"])
            case = errors[row["system"]].pop(0)
            self.assertAlmostEqual(case[0], 100 * abs(sum(row["alone"]) / scale - 1))
            self.assertAlmostEqual(case[1], 100 * abs(max(row["alone"]) / scale - 1))
            self.assertEqual(case[3:], [case[0]] * (len(rivals) - 2))
        self.assertFalse(standing("routing")["ranges"])

    def test_recover_crest_lag_from_rolling_means(self):
        import numpy as np

        lens = model("delay")
        for peak in (168, 192, 209):
            pulse = np.maximum(0, 8 - abs(np.arange(360) - peak))
            daily = np.convolve(pulse, np.ones(24) / 24, "valid")
            for measured in (daily, 3 * daily + 50):
                self.assertEqual(lens.crest_lag(measured, 181, 31), peak - 181)
            # A daily cycle of zero mean is invisible in all 24-hour means.
            shifted = pulse + np.tile([1, -1], 180)
            np.testing.assert_allclose(np.convolve(shifted, np.ones(24), "valid"), daily * 24)
        for args in ((daily[:-1], 181, 31), (daily * float("nan"), 181, 31),
                     (daily, 181, 0), (daily, 30, 30), (daily, 329, 30), (daily, 181.5, 31)):
            self.assertRaises(ValueError, lens.crest_lag, *args)

    def test_missing_rolling_means_keep_the_original_lag_forecast(self):
        lens = model("delay")
        daily = {r["river"]: r["windows"] for r in evidence.table("delay_windows")["rows"]}
        with patch.object(lens, "versus", lambda errors, **kwargs: errors):
            errors = lens.evidence()[0]
        self.assertEqual(set(daily), set(errors))
        total = matched = 0
        for row in evidence.table("delay")["rows"]:
            key, hours = row["river"], row["hours"]
            late = hours[len(hours) // 2:]
            records = daily[key] or [None] * len(late)
            for h, record, misses in zip(late, records, errors[key], strict=True):
                total += 1
                self.assertEqual(misses[-3], abs(h))
                if record is None:
                    self.assertEqual(misses[0], misses[-4])
                else:
                    matched += 1
                    hour, means = record
                    radius = int(max(24, 1.6 * row["km"] / (3.6 * .6)))
                    self.assertEqual(misses[0], abs(h - lens.crest_lag(means, hour, radius)))
        self.assertEqual((matched, total), (868, 987))
        self.assertFalse(standing("delay")["ranges"])

    def test_seasonal_work_and_sensitivity(self):
        work = model("work")
        # A pump supplying the whole load at COP 3 uses a third as much work as heat.
        test = work.PumpTest([3] * 4, 3, 26, [16 - t for t in work.OUTSIDE], [1] * 4, [-10, 26, 3], [-10, 26, 3])
        for j in range(4):
            balance, slope, _ = work._balance(test, j, 3)
            self.assertAlmostEqual(balance, 0)
            self.assertGreater(slope, 0)
            below = work._balance(test, j, 3 - 1e-4)[0]
            above = work._balance(test, j, 3 + 1e-4)[0]
            self.assertAlmostEqual(slope, (below - above) / 2e-4)

    def test_missing_pump_reading_is_hidden_including_repeated_cold_test(self):
        work = model("work")
        rows = evidence.table("pumps")["rows"]
        self.assertEqual(sum(sum(n for n, *_ in row["tests"]) for row in rows), 6935)
        i = next(i for i, row in enumerate(rows) if evidence.held_back(row["maker"]) and len(row["tests"]) == 1
                 and row["tests"][0][2][5][0] == -7)
        _, cool, warm = rows[i]["tests"][0]
        cool, warm = work.PumpTest(*cool), work.PumpTest(*warm)
        gap = warm._replace(cop=[None, *warm.cop[1:]])
        expected = work.missing_cop(cool, gap)
        self.assertAlmostEqual(work._reconstruct(rows, 0)[i][0], expected)
        warm.cop[0] = warm.bivalent[2] = 9
        self.assertEqual(work.missing_cop(cool, gap), expected)
        self.assertAlmostEqual(work._reconstruct(rows, 0)[i][0], expected)
        for bad in (warm, gap._replace(cop=[None] * 4), gap._replace(design=0), gap._replace(seasonal=float("nan"))):
            with self.assertRaises(ValueError):
                work.missing_cop(cool, bad)

    def test_extremes_after_a_quiet_week(self):
        lens = model("extremes")
        for days in (8, 10, 30, 90, 365):
            estimate = lens.seasonal_exceedance([.98 ** 7] * 12, [.02] * 12, days)
            self.assertAlmostEqual(estimate, lens.predict(.02, days)["exceedance"])
        # A risky January can be reached from December too. For two remaining days 32 starts reach it.
        self.assertAlmostEqual(lens.seasonal_exceedance([1] * 12, [1] + [0] * 11, 9), 32 / 365)
        # The month is the one containing the day immediately after the initial week.
        self.assertAlmostEqual(lens.seasonal_exceedance([0] + [1] * 11, [1] + [0] * 11, 8), 31 / 365)
        for args in (([1] * 12, [0] * 12, 7), ([1] * 11, [0] * 11, 10), ([1] * 12, [float("nan")] * 12, 10)):
            with self.assertRaises(ValueError):
                lens.seasonal_exceedance(*args)

    def test_extremes_keep_the_original_blocks_and_the_ranges_for_the_earlier_rate(self):
        old = {r["station"]: r for r in evidence.table("rain")["rows"] if r["later_windows"]}
        added = evidence.table("rain_windows")["rows"]
        rows = {r["station"]: r for r in added if r["level"] == "p99"}
        self.assertEqual(len(added), 4 * len(rows))
        for key, row in old.items():
            self.assertEqual(row["first_days"], rows[key]["first_days"])
            self.assertEqual(row["later_windows"], [v[:3] for v in rows[key]["windows"]])
        study, = model("extremes").evidence()
        self.assertEqual(study["sources"], len(rows))
        self.assertEqual(len(study["tried"]), 27)
        within = study["held_back"]["within"]
        for item in standing("extremes")["ranges"]:
            column = next(k for k, condition in study["variants"].items() if condition == item["when"])
            self.assertNotEqual(column, "lens")
            self.assertEqual(item["within"], within[column])

    def test_layered_magnets_need_independent_spin_information(self):
        magnet = model("criticality")
        self.assertAlmostEqual(magnet.order_exponent("axis"), 1 / 8, places=6)
        self.assertAlmostEqual(magnet.order_exponent("weak axis"), .15125, places=6)
        self.assertEqual(magnet.order_exponent("plane"), .23)
        with self.assertRaises(ValueError):
            magnet.order_exponent("layered")
        self.assertEqual(standing("criticality")["ranges"], [])

    def test_magnetic_field_changes_the_estimate_but_keeps_both_cases_together(self):
        magnet = model("criticality")
        rows = evidence.table("criticality")["rows"]
        keys = [key for group in magnet._SPINS.values() for key in group]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(len({r["magnet"] for r in rows} - set(keys)), 31)
        self.assertLessEqual(set(keys), {r["magnet"] for r in rows})
        with patch.object(magnet, "versus", lambda errors, **kwargs: errors):
            errors, = magnet.evidence()
        names = {r["magnet"].partition(" (B ")[0] for r in rows}
        self.assertEqual((len(names), len(rows)), (52, 53))
        self.assertLessEqual(names, errors.keys())
        low, high = errors["Rb2 MnCl4"]
        self.assertAlmostEqual(low[0], .00125, places=6)
        self.assertAlmostEqual(high[0], .03)
        self.assertAlmostEqual(high[1], .135, places=6)
        unknown, = errors["ErCl3"]
        self.assertEqual(unknown[0], unknown[3])

    def test_widom_uses_the_measured_isotherm(self):
        magnet = model("criticality")
        self.assertEqual(magnet.widom_beta(1, 3), .5)
        self.assertEqual(magnet.widom_beta(1.75, 15), .125)
        for invalid in [(0, 3), (1, 1), (-1, 5), (1, float("inf")), (float("nan"), 2)]:
            self.assertRaises(ValueError, magnet.widom_beta, *invalid)
        rows = evidence.table("exponents")["rows"]
        # CrI3, Table I. The isotherm gives 5.32. The 5.37 in the Kouvel-Fisher row uses beta itself.
        first = next(r for r in rows if "1803.01326" in r["paper"])
        self.assertEqual((first["beta"], first["gamma"], first["delta"]), (.260, 1.136, 5.32))
        with patch.object(magnet, "versus", lambda errors, **kwargs: errors):
            errors, = magnet.evidence()
        self.assertAlmostEqual(errors["CrI3"][0][0], abs(1.136 / 4.32 - .26))
        self.assertEqual(len(errors["CrI3"]), 3)
        self.assertEqual(len(errors["Cr2 Si2 Te6"]), 2)
        self.assertEqual((len(errors), sum(map(len, errors.values()))), (135, 197))
        sources = {}
        for row in rows:
            self.assertEqual(sources.setdefault(row["paper"], row["family"]), row["family"])
        self.assertEqual((len(sources), len(set(sources.values())), len(rows)), (93, 84, 144))

    def test_widom_alternatives_exclude_the_family_and_held_back_measurements(self):
        magnet = model("criticality")
        families = {}
        for row in evidence.table("exponents")["rows"]:
            families.setdefault(row["family"], []).append((row["beta"], row["gamma"], row["delta"]))
        name = next(k for k in families if not evidence.held_back(k) and len(families[k]) > 1)
        refs = {k: v for k, v in families.items() if not evidence.held_back(k) and k != name}
        self.assertEqual(magnet._alternatives(families, name, 1, 3), magnet._alternatives(refs, name, 1, 3))

    def test_held_back_actions_and_trial_effects_do_not_set_forecasts(self):
        from contextlib import ExitStack

        def inputs(module, methods, tables):
            with ExitStack() as stack:
                stack.enter_context(patch.object(module, "table", tables.__getitem__))
                tracked = [stack.enter_context(patch.object(module, name, wraps=getattr(module, name))) for name in methods]
                module.evidence()
                return [m.call_args_list for m in tracked]

        tables = {k: evidence.table(k) for k in ("commutes", "commute_transit", "intentions", "action_panels",
                                                "causation", "canvassing")}

        def forecasts():
            return (inputs(model("behavior"), ["transfer_response", "_transit", "follow_through", "_consensus"], tables)
                    + inputs(model("causation"), ["selection_sensitivity"], tables))

        baseline = forecasts()
        for row in tables["commutes"]["rows"]:
            if evidence.held_back(row["state"]):
                row["drive_with"][1:] = [0] * (len(row["drive_with"]) - 1)
        for row in tables["intentions"]["rows"] + tables["action_panels"]["rows"]:
            if evidence.held_back(row["paper"]):
                row["and_did"] = row["and_did_too"] = 0
        for row in tables["causation"]["rows"] + tables["canvassing"]["rows"]:
            if evidence.held_back(row["trial"].split(",")[0]):
                row["effect"] += 1
        self.assertTrue(all(baseline))
        self.assertEqual(forecasts(), baseline)

    def test_expanded_comparisons_keep_the_units_and_prior_forecasts(self):
        commute, intentions = model("behavior").evidence()
        lifetimes, = model("renewal").evidence()
        trial, = model("causation").evidence()
        for result, counts, average in [(commute, (52, 25), [.778, .704]), (intentions, (56, 25), [14.2, 13.2]),
                                        (lifetimes, (80, 38), [4.41, 4.44]), (trial, (22, 9), [23.9, 32.2])]:
            self.assertEqual((result["sources"], result["held_back"]["sources"]), counts)
            self.assertEqual(result["held_back"]["average"], average)
            self.assertEqual(result["verdict"], "level")

    def test_learning_cross_products_reproduce_the_original_trials(self):
        import numpy as np

        learning = model("learning")
        for row in evidence.table("learning")["rows"]:
            early, late = (learning._matrix(row[k]) for k in ("training", "testing"))
            for computed, key in [(early[:, 0, 4], "early"), (late[:, 0, 4], "late"), (late[:, 4, 4], "moved")]:
                np.testing.assert_allclose(computed, row[key], rtol=.00051, atol=1e-12)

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

    def judge(self, errors, rivals=("a guess", "another guess")):
        return evidence.versus(errors, rivals=list(rivals), unit="sources", error="off", source="", locator="", scope="")

    def test_great_means_clear_and_tighter_than_every_guess(self):
        names = [f"source {i}" for i in range(40)]
        held = [n for n in names if evidence.held_back(n)]
        great = self.judge({n: [[1, 2, 3]] for n in names})
        self.assertEqual((great["verdict"], great["rival"]), ("great", "a guess"))
        self.assertEqual(great["held_back"]["within"], {"lens": 1, "a guess": 2, "another guess": 3})
        self.assertEqual(self.judge({n: [[1, .5, 3]] for n in names})["verdict"], "behind")
        # Half the sources favor each side, so luck explains the gap.
        self.assertEqual(self.judge({n: [[1, 2 * (held.index(n) % 2) if n in held else 2, 3]] for n in names})["verdict"], "level")
        # Closer on average, but three in ten misses are larger than any the steady guess makes.
        wild = self.judge({n: [[3 if i % 10 < 3 else 0, 2.5, 4]] for i, n in enumerate(sorted(names, key=lambda n: n not in held))})
        self.assertLess(wild["held_back"]["luck"], evidence.LUCK)
        self.assertLess(*wild["held_back"]["average"])
        self.assertEqual(wild["verdict"], "level")

    def test_the_strongest_guess_is_named_without_the_sources_held_back(self):
        names = [f"source {i}" for i in range(40)]
        judged = self.judge({n: [[1, 9, 2] if evidence.held_back(n) else [1, 2, 9]] for n in names})
        self.assertEqual(judged["rival"], "a guess")
        self.assertEqual(judged["tried"], {"lens": 1, "a guess": 2, "another guess": 9})

    def test_too_few_sources_settle_nothing(self):
        names = [f"source {i}" for i in range(200)]
        held, seen = ([n for n in names if evidence.held_back(n) is side] for side in (True, False))
        for some, verdict in ((held[:6] + seen[:4], "great"), (held[:6] + seen[:3], "untested"), (held[:5] + seen[:40], "untested")):
            judged = self.judge({n: [[1, 2, 3]] for n in some})
            self.assertEqual((judged["verdict"], judged["held_back"]["sources"]), (verdict, len(set(some) & set(held))))

    def test_related_observations_stay_together(self):
        def cases(name):
            module = model(name)
            with patch.object(module, "versus", lambda errors, **kwargs: errors):
                return module.evidence()

        _, actions = cases("behavior")
        self.assertEqual(set(actions), {r["paper"] for k in ("intentions", "action_panels") for r in evidence.table(k)["rows"]})
        self.assertEqual((len(actions), sum(map(len, actions.values()))), (56, 70))
        magnets, = cases("criticality")
        self.assertEqual(len(magnets["Rb2 MnCl4"]), 2)
        meals, networks = cases("interaction")
        counts = {}
        for r in evidence.table("intake")["rows"]:
            if any(r["eaten"][::2]):
                counts[r["paper"]] = counts.get(r["paper"], 0) + len(r["eaten"][1::2])
        self.assertEqual({k: len(v) for k, v in meals.items()}, counts)
        self.assertEqual(sum(map(len, networks.values())), len(evidence.table("cultures")["rows"]))
        self.assertEqual(len(networks["green_2019_high_lattice"]), 42)

    def test_household_adjustment_recovers_a_change_in_joining(self):
        lens = model("aggregation")
        start = [35, 29, 18, 12, 4, 2]
        for factor in (.7, 1, 1.4):
            sizes = (1, 2, 3, 4, 5, 6.5)
            changed = [p * factor ** m for m, p in zip(sizes, start)]
            average = sum(m * p for m, p in zip(sizes, changed)) / sum(changed)
            for weight, estimate in zip(changed, lens._adjust(start, average), strict=True):
                self.assertAlmostEqual(estimate, weight / sum(changed))
        for row in evidence.table("aggregation")["rows"]:
            self.assertTrue(all(y < row["year"] for y, *_ in row["earlier"]))

    def test_light_forecast_uses_only_the_preceding_layer_and_other_development_cruises(self):
        lens = model("radiation")
        # Reduce local absorption by a quarter for the first forecast and by an eighth for the second.
        for i in range(2):
            estimate = lens._layer(100, 50, i, .6, 0, 0)[0]
            self.assertAlmostEqual(estimate, 50 * .5 ** (.75 * (1 - .25 * .5 ** i)) * .6 ** .25)
        names = [str(i) for i in range(40)]
        training, held = ([n for n in names if evidence.held_back(n) is side][:2] for side in (False, True))

        def cases(last):
            data = dict(rows=[dict(cruise=n, light=[100, 50, c]) for n, c in zip(training + held, [20, 40, 30, last])],
                        source="", locator="")
            with patch.object(lens, "table", return_value=data), patch.object(lens, "versus", lambda errors, **kw: errors):
                return lens.evidence()[0]

        before, after = cases(10), cases(60)
        for name in training + held[:1]:
            self.assertEqual(before[name], after[name])
        self.assertAlmostEqual(before[held[0]][0][0], abs(lens._layer(100, 50, 0, .6, 0, 0)[0] - 30))

    def test_unloading_uses_the_previous_recovery_on_this_coupon_only(self):
        lens = model("elasticity")
        # A recovery of .002 under 300 MPa implies .003 under 450 MPa.
        first, second = (.01, 300, .008), (.02, 450, .017)

        def misses(cycles):
            return list(lens._unloadings(cycles, 200_000, .002))

        start, following = misses([first, second])
        self.assertAlmostEqual(following[0], 0)
        self.assertAlmostEqual(following[-1], 5)
        self.assertEqual(start, misses([first])[0])
        self.assertGreater(misses([second])[0][0], 0)
        self.assertAlmostEqual(misses([first, (.02, 450, .016)])[1][0], 5)

    def test_network_core_and_finite_bounds_keep_their_own_scope(self):
        from math import exp

        lens = model("percolation")
        self.assertEqual(lens._network(100, 0, 0, None)[0], .01)
        self.assertEqual(lens._network(100, .02, 0, None)[0], .02)
        for links in (.5, 1, 2, 10):
            size, _ = lens._network(100, links, .2, .4)
            self.assertAlmostEqual(size, 1 - .9 * exp(-.7 * links * size))
        study = lens.evidence()[0]
        self.assertEqual(standing("percolation")["ranges"][0]["within"],
                         study["held_back"]["within"]["links placed at random"])

    def test_tract_moments_match_predictions_made_one_at_a_time(self):
        import numpy as np

        lens = model("sorting")
        x = np.array([.2, .1, .6, .2, .9, .8, .4, .9, .7])
        y = np.array([-3., 1., -8., -3., -4., -7., -7., -2., -9.])
        exposed = x * (1 - x**5)
        for change in (y, -y):
            slope = min(0, np.polyfit(exposed[::2], change[::2], 1)[0])
            residual = change[::2] - slope * exposed[::2]
            losses = np.zeros(3)
            for i in range(1, len(x), 2):
                distance = abs(np.arange(0, len(x), 2) - i)
                guess = slope * exposed[i] + (residual.mean() + residual[distance < 4].mean()) / 2
                nearby = (change[::2].mean() + change[::2][distance < 4].mean()) / 2
                losses += (change[i] - np.array([guess, nearby, change[::2][distance < 8].mean()])) ** 2
            np.testing.assert_allclose(lens._losses(lens._moments(x, change)), losses)

    def test_one_round_cannot_forecast_itself(self):
        market = model("market")
        auctions = evidence.table("auctions")
        row = auctions["rows"][0]
        data = auctions | dict(rows=[row | dict(session="alone", prices=[1]), row | dict(session="pair", prices=[1, 2])])
        logs = dict(locator="test", rows=[dict(session="pair", orders=[], rule="first", paid=2, trades=1)])
        with patch.object(market, "table", side_effect=[logs, data, evidence.table("classes")]), \
                patch.object(market, "versus", lambda errors, **kwargs: errors):
            lab, _ = market.evidence()
        self.assertEqual(list(lab), ["pair"])
        self.assertEqual(lab["pair"][0][-2:], [50, 50])

    def test_auction_records_include_trades_reported_only_by_sellers(self):
        rows = evidence.table("auctions")["rows"]
        sessions = {r["session"]: r for r in rows}
        self.assertEqual(len(sessions), 104)
        self.assertEqual(sum(len(r["prices"]) for r in rows), 1231)
        self.assertEqual(sessions["Same-game5"]["prices"], [85, 88, 89, 88, 89, 90, 90, 88])
        self.assertEqual(sessions["BBLargeCE-game8"]["prices"][:3], [75, 85, 100])
        self.assertEqual(sessions["FullLargeCE-game8"]["values"], [103, 108, *range(123, 159, 5)])
        self.assertEqual(sessions["FullLargeCE-game9"]["values"], list(range(123, 169, 5)))
        self.assertEqual(sessions["FullLargeCE-game9"]["costs"], list(range(63, 109, 5)))

    def test_market_updates_after_each_completed_round(self):
        market = model("market")
        self.assertEqual(market.next_price([80, 100], 100, 120), 100)
        self.assertEqual(market.next_price([2], 100, 10), 0)
        for prices in ([], [-1], [float("nan")]):
            self.assertRaises(ValueError, market.next_price, prices, 100, 100)
        auctions = evidence.table("auctions")
        row = auctions["rows"][0]
        data = auctions | dict(rows=[row | dict(prices=[80, 100, 120, 90])])
        logs = dict(locator="test", rows=[dict(session=row["session"], orders=[], rule="first", paid=p, trades=1)
                                          for p in (120, 90)])
        with patch.object(market, "table", side_effect=[logs, data, evidence.table("classes")]), \
                patch.object(market, "versus", lambda errors, **kwargs: errors):
            lab, _ = market.evidence()
        first, second = lab[row["session"]]
        self.assertAlmostEqual(first[0], 100 * (1 - 95 / 120))
        self.assertAlmostEqual(second[0], 100 * (113.75 / 90 - 1))
        self.assertEqual(second[-2:], [100 * (100 / 90 - 1), 0])
        self.assertEqual(standing("market")["ranges"][0]["within"],
                         market.evidence()[0]["held_back"]["within"]["immediate clearing"])

    def test_orders_replace_expire_and_cross_in_submission_order(self):
        replay = model("market").replay_orders
        book = [(0, -1, 80), (1, -1, 95), (2, -2, 90), (3, 3, 100), (4, 4, None)]
        self.assertEqual(replay(book), [90, 95])
        self.assertEqual(replay(book, "bid"), [100, 95])
        self.assertEqual(replay(book, "random"), [95, 95])
        self.assertEqual(replay([(0, 1, 80), (9, -2, 50)]), [80])
        self.assertEqual(replay([(0, 1, 80), (10, -2, 50)]), [])
        self.assertEqual(replay([(1, 1, None), (1, -2, 80)]), [])
        self.assertEqual(replay([(0, 1, 80), (0, 2, 75), (1, -3, 60), (1, -3, 60)]), [80])
        for bad in [[(0, 0, 1)], [(1, 2, -1)], [(1, 1, float("nan"))], [(1, -1, 1), (0, 1, 1)]]:
            self.assertRaises(ValueError, replay, bad)
        self.assertRaises(ValueError, replay, book, "unknown")

    def test_replay_never_receives_recorded_payments_or_matches(self):
        market = model("market")
        records = evidence.table("auction_orders")
        auctions = evidence.table("auctions")
        self.assertEqual(records["raw_sha256"], auctions["raw_sha256"])
        prices = {}
        for row in auctions["rows"]:
            prices.setdefault(row["session"], []).extend(row["prices"])
        remaining = {s: iter(p[len(p) // 2:]) for s, p in prices.items()}
        exact = volume = 0
        for row in records["rows"]:
            actual = row["paid"] / row["trades"]
            self.assertTrue(isclose(actual, next(remaining[row["session"]]), rel_tol=5e-5))
            payments = market.replay_orders(row["orders"], row["rule"])
            exact += sum(payments) / len(payments) == actual
            volume += len(payments) == row["trades"]
        self.assertEqual((len(records["rows"]), exact, volume), (617, 588, 613))
        self.assertFalse(any(list(tail) for tail in remaining.values()))
        with patch.object(market, "replay_orders", wraps=market.replay_orders) as replay:
            market.evidence()
        self.assertEqual([call.args for call in replay.call_args_list],
                         [(r["orders"], r["rule"]) for r in records["rows"]])

    def test_fluid_control_reproduces_the_development_fit(self):
        import numpy as np

        lens = model("bifurcation")
        design, target = [], []
        for row in evidence.table("bifurcation")["rows"]:
            if evidence.held_back(row["fluid"]):
                continue
            ref = row["gap"][4]
            for below, gap in zip(row["below"], row["gap"], strict=True):
                x = log(below / .05)
                design.append([x, x * (ref - 1.4), x * x])
                target.append(log(gap / ref))
        a, b, c = np.linalg.lstsq(design, target, rcond=None)[0]
        for gap in (1.24, 1.4, 1.58):
            exponent = round(a, 3) + round(b, 2) * (gap - 1.4) + round(c, 3) * log(2)
            self.assertAlmostEqual(lens.fluid_control(.10, gap), 2 ** (2 * exponent))
        for gap in (1, 1.4, 2):
            self.assertEqual(lens.fluid_control(.05, gap), 1)
        for distance, gap in ((0, 1), (.2, 1), (.05, 0), (.05, float("inf"))):
            self.assertRaises(ValueError, lens.fluid_control, distance, gap)

    def test_a_held_back_fluid_cannot_inform_another_forecast(self):
        lens = model("bifurcation")
        data = evidence.table("bifurcation")
        rows = data["rows"]
        row = next(r for r in rows if evidence.held_back(r["fluid"]))

        def losses():
            with patch.object(lens, "table", return_value=data), patch.object(lens, "versus", lambda errors, **kw: errors):
                return lens.evidence()[0]

        before = losses()
        self.assertTrue(all(len(cases) == 9 for cases in before.values()))
        row["gap"][0] *= 2
        after = losses()
        self.assertNotEqual(before.pop(row["fluid"])[0], after.pop(row["fluid"])[0])
        self.assertEqual(before, after)

    def test_future_counts_cannot_change_a_forecast(self):
        forecasts = model("chaos")._forecasts
        counts = [2, 5, 3, 7, 4, 8, 2, 6]
        expected = list(forecasts(counts))
        for i, (guess, last, typical, raw) in enumerate(expected):
            altered = counts[:4 + i] + [10**6] * (4 - i)
            self.assertEqual(list(forecasts(altered))[:i + 1], expected[:i + 1])
            self.assertEqual(guess, sorted([last, typical, raw])[1])
        self.assertEqual(next(forecasts([0, 0, 0, 3])), (0, 0, 0, 0))

    def test_stretches_preserve_the_first_mode_and_group_by_molecule(self):
        oscillator = model("oscillation")
        rows = evidence.table("oscillation")["rows"]
        molecules = {r["molecule"] for r in rows}
        self.assertEqual(len(rows), 106)
        self.assertEqual(len(molecules), 42)
        self.assertCountEqual([r["molecule"] for r in rows if r["mode"] <= 1], molecules)
        study, = oscillator.evidence()
        self.assertEqual(study["sources"], len(molecules))
        self.assertEqual(study["held_back"]["sources"], sum(map(evidence.held_back, molecules)))
        self.assertEqual(standing("oscillation")["ranges"][0]["within"], study["held_back"]["within"]["one harmonic bond"])
        symmetric = oscillator._participation("CH4", "Sym str")
        other = oscillator._participation("CH4", "Deg str")
        self.assertEqual(symmetric, 0)
        self.assertLess(oscillator._isotope_ratio("C", symmetric), oscillator._isotope_ratio("C", other))
        self.assertAlmostEqual(oscillator._isotope_ratio("H", 1), oscillator._isotope_ratio("C", 0))

    def test_grouped_majorities_count_distinct_answers(self):
        panel = model("channel")._panel
        # Of the four possible trios, two have both wrong answers.
        self.assertEqual(panel([(2, 0, 30), (4, 2, 24)], 3), (.5, 1 / 6, .5))
        self.assertIsNone(panel([(4, 2, 19)], 3))
        self.assertEqual(panel([(5, 3, 10), (6, 0, 10)], 5), (.3, .15, .5))

    def test_shared_flips_only_affect_the_vote(self):
        channel = model("channel")
        self.assertAlmostEqual(channel.predict(.1, .2, 3)["vote_wrong"], .104)
        for n in (1, 3, 9, 999):
            shared = channel.predict(.1, .2, n, 1)
            self.assertEqual(shared, channel.predict(.1, .2, n) | {"vote_wrong": .2})
            for p in (0, .5, 1):
                self.assertEqual(channel.predict(.1, p, n, .5)["vote_wrong"], p)
        for invalid in (-.01, 1.01):
            self.assertRaises(ValueError, channel.predict, .1, .2, 3, invalid)

    def test_only_measured_panel_sizes_get_a_vote_range(self):
        within = model("channel").evidence()[0]["held_back"]["within"]
        for n in (1, 3, 5, 7, 9, 11):
            for rho, column in ((0, "independent errors"), (.3, "lens")):
                args = dict(input_one=.5, flip=.5, repeats=n)
                if rho:
                    args["correlation"] = rho
                spans = phenomena.report("channel", args)["prediction"]["give_or_take"]
                if 3 <= n <= 9:
                    self.assertAlmostEqual(spans["vote_wrong"]["high"], .5 + within[column] / 100)
                else:
                    self.assertEqual(spans, {})

    def test_pooling_uses_order_and_local_spreads(self):
        from statistics import stdev

        pooling = model("pooling")
        for normal in (True, False):
            scores = pooling._scores([2, 1, 2, 4], normal)
            self.assertEqual(scores[0], scores[2])
            self.assertAlmostEqual(stdev(scores), 1)
            self.assertEqual(pooling._scores([3] * 4, normal), [0] * 4)
        # With one common ranking the estimated spread is the mean of the spreads.
        early = [0, 1, 2, 3]
        rows = [early + [0, factor, 2 * factor, 3 * factor] for factor in (1, 2, 3)]
        pools = list(pooling._pools(rows))
        self.assertEqual([row[0] for row in pools], [2, 3, 2])
        self.assertAlmostEqual(pools[1][3], 2 * stdev(early))
        # Change the spacings of one region without changing its ranks or spread.
        other = [0, 1, 2, 10]
        rows[1] = early + [2 * v * stdev(early) / stdev(other) for v in other]
        changed = list(pooling._pools(rows))[1]
        self.assertNotAlmostEqual(changed[2], pools[1][2])
        self.assertAlmostEqual(changed[3], pools[1][3])

    def test_pooling_retains_every_barley_region_and_groups_by_country(self):
        data = evidence.table("harvests")["rows"]
        original = [row for row in data if row["crop"] == "C1300"]
        self.assertEqual(len(original), 198)
        self.assertEqual(len({r["country"] for r in original}), 19)
        study, = model("pooling").evidence()
        countries = {r["country"] for r in data}
        self.assertEqual(study["sources"], len(countries))
        self.assertEqual(study["held_back"]["sources"], sum(map(evidence.held_back, countries)))
        direct, = standing("pooling")["ranges"]
        self.assertEqual(direct["within"], study["held_back"]["within"]["correlation from earlier years"])

    def test_taxi_estimate_only_uses_earlier_times(self):
        import numpy as np

        congestion = model("congestion")
        row = evidence.table("airports")["rows"][0]
        groups = np.array(row["weeks"], float)
        estimates = []

        def observe(past, traffic, peak):
            result = original(past, traffic, peak)
            estimates.append(result[0])
            return result

        original = congestion._taxi_estimates
        with patch.object(congestion, "_taxi_estimates", observe):
            def replay():
                estimates.clear()
                record = row | {"weeks": groups}
                list(congestion._airport_errors(record, lambda first, later, keep: [[] for _ in later]))
                return estimates[:]

            baseline = replay()
            groups[9:, :, 2] *= 2
            changed = replay()
            for i in (0, 1):
                np.testing.assert_array_equal(baseline[i], changed[i])
            self.assertFalse(np.allclose(baseline[-1], changed[-1]))

    def test_taxi_weeks_keep_the_original_cases_and_split_by_airport(self):
        records = evidence.table("airports")["rows"]
        airports = {row["airport"] for row in records}
        self.assertEqual(sum(len(row["later"]) for row in records if row["year"] == 2008), 701)
        self.assertEqual({row["year"] for row in records}, {2006, 2007, 2008})
        _, flights = model("congestion").evidence()
        self.assertEqual(flights["sources"], len(airports))
        self.assertEqual(flights["held_back"]["sources"], sum(map(evidence.held_back, airports)))

    def test_equal_effects_reproduce_the_one_slope_peak_count(self):
        landscape = model("landscape")
        from math import pi, sqrt

        for n in range(4, 8):
            for slope in (0, .5, 1, 5):
                count = landscape.peaks_from_effects([slope / 2] * n, [0] * (n * (n - 1) // 2), pi / sqrt(6))
                self.assertAlmostEqual(count, landscape.predict(n, slope)["peaks"])
        self.assertAlmostEqual(landscape.peaks_from_effects([1e308] * 4, [0] * 6, 1e308),
                               landscape.peaks_from_effects([1] * 4, [0] * 6, 1))
        for bad in (([1, 1], [1], 0), ([0] * 8, [0] * 28, 1), ([0] * 3, [], 0),
                    ([0] * 3, [0] * 3, -1), ([float("nan")] * 3, [0] * 3, 1)):
            with self.assertRaises(ValueError):
                landscape.peaks_from_effects(*bad)

    def test_three_switches_use_both_unobserved_signs(self):
        landscape = model("landscape")
        # A three-way term changes sign under a single flip. Reversing it preserves all lower-order effects.
        singles, pairs = [1, 2, 1], [1, 1, 0]
        counts = []
        for sign in (-1, 1):
            values = [a + 2 * b + c + a * b + a * c + sign * 2 * a * b * c
                      for c in (1, -1) for b in (1, -1) for a in (1, -1)]
            counts.append(landscape._peaks(values, 3))
            self.assertEqual(landscape._counts(values, 3)[0], landscape.peaks_from_effects(singles, pairs, 2))
        self.assertNotEqual(*counts)
        self.assertEqual(landscape.peaks_from_effects(singles, pairs, 2), sum(counts) / 2)

    def test_subtables_keep_original_designs_and_paper_split(self):
        landscape = model("landscape")
        original = list(range(16))
        tables = list(landscape._faces(original, 4))
        self.assertEqual(tables[0], (original, 4))
        self.assertEqual(len({tuple(v) for v, n in tables if n == 3}), 8)
        with patch.object(landscape, "versus", lambda errors, **kwargs: errors):
            cases, = landscape.evidence()
        self.assertEqual(len(cases), 24)
        self.assertEqual(sum(map(evidence.held_back, cases)), 12)
        self.assertEqual(sum(map(len, cases.values())), 6062)

    def test_the_range_holds_nine_in_ten_and_counts_each_source_the_same(self):
        held = [n for n in (f"source {i}" for i in range(200)) if evidence.held_back(n)][:20]
        rest = [n for n in (f"source {i}" for i in range(200)) if not evidence.held_back(n)][:20]
        errors = {n: [[1 + i, 50, 60]] for i, n in enumerate(held)} | {n: [[1, 50, 60]] for n in rest}
        self.assertEqual(self.judge(errors)["held_back"]["within"]["lens"], 18)
        # A thousand more forecasts of the worst source are still one source.
        self.assertEqual(self.judge(errors | {held[-1]: [[20, 50, 60]] * 1000})["held_back"]["within"]["lens"], 18)

    def test_a_grade_is_no_better_than_its_worst_comparison(self):
        for verdicts, grade in ((("great", "great"), "great"), (("great", "level"), "level"), (("great", "behind"), "behind"),
                                (("great", "untested"), "great"), (("untested",), "untested"), ((), "untested")):
            self.assertEqual(evidence._grade([dict(verdict=v) for v in verdicts]), grade)


class RangeTests(TestCase):
    def test_only_the_calibrated_equation_gets_its_range(self):
        for name in ("allocation", "growth", "memory", "extremes", "fatigue", "bifurcation"):
            initial = model(name).SPEC["example"]
            for record in standing(name)["ranges"]:
                with self.subTest(name=name, when=record["when"]):
                    forecast = phenomena.report(name, initial | record["when"])["prediction"]
                    self.assertIn(record["output"], forecast["give_or_take"])
        biased = phenomena.report("bifurcation", dict(mu=1, state=0, bias=.1))
        self.assertEqual(biased["prediction"]["give_or_take"], {})
        fatigue = model("fatigue").SPEC["example"]
        for sequence, within in ((0, .594), (.4, .271)):
            forecast = phenomena.report("fatigue", fatigue | dict(sequence=sequence))["prediction"]
            span = forecast["give_or_take"]["remaining"]
            self.assertAlmostEqual(span["high"] - forecast["outputs"]["remaining"], within * fatigue["life_b"])
        self.assertEqual(phenomena.report("fatigue", fatigue | dict(sequence=.25))["prediction"]["give_or_take"], {})
        growth = model("growth").SPEC["example"]
        for change in (dict(shape=.3), dict(external_per_year=.02)):
            self.assertEqual(phenomena.report("growth", growth | change)["prediction"]["give_or_take"], {})
        self.assertRaises(ValueError, predict, "growth", growth | dict(shape=.05, external_per_year=.01))
        self.assertRaises(ValueError, predict, "phase", model("phase").SPEC["example"] | dict(latent_slope=-5))

    def test_a_forecast_lies_in_its_range_and_the_ends_miss_by_as_much_as_measured(self):
        for name in MODELS:
            example = phenomena.complete(name, model(name).SPEC["example"])
            records = standing(name)["ranges"]
            for record in records:
                inputs = example | record.get("when", {})
                outputs = predict(name, inputs)
                output = record["output"]
                ranges = [r for r in records if r["output"] == output and
                          all(inputs.get(k) == v for k, v in r.get("when", {}).items())]
                widest = []
                for known in ranges:
                    if known["times"] is None:
                        widest.append(lambda end, f=outputs[output], q=known["within"]: isclose(100 * abs(f - end), q * abs(end)))
                    else:
                        factors = [inputs[k] if isinstance(k, str) else k for k in known["times"]]
                        reach = known["within"] * factors[0] * (factors[1] if factors[1:] else 1) * (factors[2] if factors[2:] else 1)
                        top = 1 if known["times"] == [.01] else float("inf")
                        widest.append(lambda end, f=outputs[output], r=reach, t=top: end in (0, t) or isclose(abs(f - end), r))
                span = phenomena.give_or_take(name, inputs, output, outputs[output])
                with self.subTest(name=name, output=output, when=record.get("when")):
                    self.assertLessEqual(span["low"], outputs[output])
                    self.assertGreaterEqual(span["high"], outputs[output])
                    self.assertTrue(any(holds(span["low"]) and holds(span["high"]) for holds in widest), span)
                    self.assertIn(span["on"], {known["on"] for known in ranges})

    def test_of_two_ranges_the_wider_counts(self):
        near, far = (dict(output="price", within=w, times=None, on=f"{w} markets") for w in (10, 25))
        with patch.object(phenomena, "standing", lambda name: dict(ranges=[near, far])):
            self.assertEqual(phenomena.give_or_take("market", {}, "price", 10), dict(low=8, high=10 / .75, on="25 markets"))
            self.assertEqual(phenomena.give_or_take("market", {}, "price", -10), dict(low=-10 / .75, high=-8, on="25 markets"))
            self.assertIsNone(phenomena.give_or_take("market", {}, "quantity", 10))

    def test_the_report_gives_the_range_beside_the_forecast(self):
        prediction = phenomena.report("balance", dict(initial=10, inflow=1, outflow=0, duration=100, capacity=200))["prediction"]
        within = standing("balance")["ranges"][0]["within"]
        self.assertEqual(prediction["outputs"]["volume"], 110)
        self.assertEqual(prediction["give_or_take"], {"volume": dict(low=110 - within, high=110 + within, on="12 countries' oil stocks")})
        self.assertEqual(phenomena.report("heat")["prediction"]["give_or_take"], {})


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
