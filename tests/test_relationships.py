import contextlib
from fractions import Fraction
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from formalgen.equation_catalog import check_equation, lookup
from formalgen.solvergen import evaluate_plan, main
from formalgen.unit_catalog import check_dimensions
from scripts.import_relationships import cooperation, friendship


def run_cli(*args):
    with contextlib.redirect_stdout(StringIO()) as output:
        main(["relationships", *args])
    return json.loads(output.getvalue())


class RelationshipTests(unittest.TestCase):
    def assert_range(self, name, bounds, target):
        record = lookup("relationships/" + name)
        self.assertEqual(check_dimensions(record)["status"], "supported")
        checks = check_equation(record, bounds, target)["checks"]
        self.assertEqual(checks[0]["status"], "supported")
        self.assertEqual(list(map(Fraction, checks[0]["details"]["enclosure"])), list(map(Fraction, target)))
        if find_spec("z3"):
            self.assertEqual([c["status"] for c in checks], ["supported"] * 3)

    def test_examples_and_partner_specific_update(self):
        for name, file in (("trust-update", "trust"), ("actor-partner", "conversation")):
            path = Path(__file__).parents[1] / "examples/equations" / f"relationships-{file}.json"
            self.assert_range(name, **json.loads(path.read_text()))
        for row in run_cli("trust")["trust-learning"]["observations"]:
            self.assert_range("trust-update", {"prior": [0, 1], "reciprocated": [0, 1],
                                               "rate": [row["rate"]] * 2}, [0, 1])
        self.assert_range("trust-update", {"prior": ["0.5"] * 2, "reciprocated": [0, 0],
                                           "rate": ["0.2"] * 2}, ["0.4"] * 2)

    def test_measures(self):
        cases = [
            ("cooperation-rate", {"cooperations": 316, "choices": 3026}, "316/3026"),
            ("response-time", {"next_start": "1.25", "previous_end": "1.5"}, "-1/4"),
            ("within-couple-deviation", {"similarity": "0.7", "couple_mean": "0.45"}, "1/4"),
            ("relationship-satisfaction", {"RS1": 8, "RS3": 9, "RS4": 3}, 8),
            ("social-distance-change", {"later": 1, "earlier": 3}, -2),
            ("neural-contrast", {"sum_a": "0.5", "pairs_a": 2, "sum_b": "0.3", "pairs_b": 3}, "0.15"),
        ]
        for name, values, expected in cases:
            self.assert_range(name, {k: [v, v] for k, v in values.items()}, [expected] * 2)

    def test_aggregation_and_sources(self):
        choices = [{"session": "s1", "round": "1", "action_player": "C", "prev": "--"},
                   {"session": "s1", "round": "2", "action_player": "D", "prev": "CD"}]
        self.assertEqual(cooperation(choices)["rates"], {"all": "1/2", "CD": "0/1"})
        data = friendship([{"soc_dist1": "3", "soc_dist2": "1", "7Networks_LH_Limbic_OFC_1": "0.5"}])
        self.assertEqual(data["closer"]["pairs"], 1)
        self.assertEqual(data["closer"]["7Networks_LH_Limbic_OFC_1"], Fraction(1, 2))
        studies = run_cli()
        self.assertEqual(len(studies), 9)
        for study in studies.values():
            self.assertTrue(all(study[k] for k in ("source", "scope", "locator", "observations")))
            for name in study.get("equations", []):
                self.assertTrue(lookup("relationships/" + name)["source"]["revision"])
        self.assertEqual(set(run_cli("neuroscience")), {"friendship", "social-touch"})
        groups = studies["friendship"]["observations"]
        self.assertEqual({k: g["pairs"] for k, g in groups.items()}, {"apart": 96, "stable": 445, "closer": 279})
        rates = studies["reciprocity"]["observations"]
        for key, total in (("fixed", "5161/9200"), ("shuffled", "2738/9600")):
            self.assertEqual(rates[key]["rates"]["all"], total)
            self.assertEqual(len(rates[key]["sessions"]), 6)

    @unittest.skipUnless(find_spec("z3"), "z3-solver is not installed")
    def test_plan_and_counterexamples(self):
        plan = run_cli("--plan")
        self.assertEqual(len(plan["claims"]), 16)
        profiles = run_cli("--check")["profiles"]["empirical_validity"]
        expected = {"cooperation-CD", "cooperation-DD", "couples-distinctive", "closer-vs-stable"}
        self.assertEqual(len(profiles), 16)
        for profile in profiles:
            claim, evidence = profile["claim"], profile["evidence"][0]
            status = "counterexample" if claim["id"] in expected else "supported"
            self.assertEqual(evidence["status"], status, claim["id"])
            if status == "counterexample":
                values = claim["domain"]["differences"]
                weights = evidence["counterexample"]["assignments"]
                self.assertLess(sum(Fraction(values[k]) * Fraction(w) for k, w in weights.items()), 0)
        filtered = run_cli("reciprocity", "--plan")
        self.assertEqual(len(filtered["claims"]), 6)
        self.assertEqual(json.loads(json.dumps(evaluate_plan(filtered))), run_cli("reciprocity", "--check"))

    def test_published_response_surfaces(self):
        rows = run_cli("dynamics")["communal-behavior"]["observations"]
        for row in rows.values():
            params = {name: row[name] for name in ("b1", "b2", "b3", "b4", "b5")}
            # At opposite unit deviations the linear and quadratic contributions separate.
            params.update(intercept=row["male"], x=1, y=-1)
            curvature = Fraction(row["b3"]) - Fraction(row["b4"]) + Fraction(row["b5"])
            self.assertLessEqual(abs(curvature - Fraction(row["a4"])), Fraction("0.001"))
            score = Fraction(row["male"]) + Fraction(row["b1"]) - Fraction(row["b2"]) + curvature
            self.assert_range("communal-response", {k: [v, v] for k, v in params.items()}, [str(score)] * 2)

    def test_local_zip_scores_complete_rows_and_exports_aggregates_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("data/zrce18mo99_fd4.tsv",
                                 "id\tRS1\tRS3\tRS4\nprivate-id\t8\t9\t3\nb\t5\tNA\t2\nc\t0\t5\t10\n")
                archive.writestr("other.csv", "id,score\na,1.5\nb,2.5\n")
            args = ["--local", str(path)]
            summary = run_cli(*args)
            self.assertEqual((summary["observations"], summary["missing"], summary["mean"]), (2, 1, "29/6"))
            self.assertEqual(run_cli(*args, "--member", "other.csv", "--column", "score")["mean"], "2")
            plan = run_cli(*args, "--target", "4", "5", "--plan")
            self.assertNotIn("private", json.dumps(plan))
            self.assertEqual(evaluate_plan(plan)["profiles"]["empirical_validity"][0]["evidence"][0]["status"],
                             "supported")
            check = run_cli(*args, "--target", "5", "6", "--check")
            self.assertEqual(check["profiles"]["empirical_validity"][0]["evidence"][0]["status"], "counterexample")

    def test_rejects_bad_local_data(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(StringIO()):
            path = Path(tmp) / "data.tsv"
            for content in ("RS1\tRS3\tRS4\n0\t0\t11", "RS1\tRS3\tRS4\n1\tNA\t2",
                            "RS1\tRS3\tRS4\na\t1\t0", "RS1\tRS1\tRS4\n1\t2\t3"):
                path.write_text(content)
                with self.assertRaises(SystemExit):
                    run_cli("--local", str(path))
