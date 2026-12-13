"""Traditional rule calculations, cross-domain mappings and separation from evidence."""

from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from solvergen import agent, bazi, iching, texts
from solvergen.symbolic import Reading

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/solvergen"


def example(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def ask(**fields):
    return agent.run(dict(version="solvergen/v1", operation="symbolic", subject="Example", **fields))


class ChangesTests(TestCase):
    def test_all_ordered_transitions(self):
        seen = set()
        self.assertEqual(len(set(iching.QUESTIONS)), 64)
        for lines in product((6, 7, 8, 9), repeat=6):
            result = Reading(subject="Trial", iching={"lines": list(lines)}).analyze()["iching"]
            pair = result["original"]["number"], result["resulting"]["number"]
            self.assertEqual(result["moving"], [i for i, v in enumerate(lines, 1) if v in (6, 9)])
            self.assertEqual(result["values"], list(lines))
            seen.add(pair)
        self.assertEqual(seen, set(product(range(1, 65), repeat=2)))

    def test_primer_priority_including_the_three_change_midpoint(self):
        for moving, expected in [
            ([], [(1, "judgment")]),
            ([1], [(1, "line_1")]),
            ([5, 2], [(1, "line_5"), (1, "line_2")]),
            ([1, 5, 6], [(1, "judgment"), (2, "judgment")]),
            ([2, 3, 4], [(2, "judgment"), (1, "judgment")]),
            ([1, 2, 4, 6], [(2, "line_3"), (2, "line_5")]),
            ([1, 2, 4, 5, 6], [(2, "line_3")]),
            ([1, 2, 3, 4, 5, 6], [(1, "using")]),
        ]:
            with self.subTest(moving=moving):
                r = ask(iching={"hexagram": 1, "moving": moving})["result"]["iching"]
                n = r["resulting"]["number"]
                self.assertEqual([(p["hexagram"], p["section"]) for p in r["priority"]],
                                 [(n if a == 2 else a, b) for a, b in expected])
        self.assertEqual(ask(iching={"lines": [6]*6})["result"]["iching"]["priority"][0]["section"], "using")
        r = ask(iching={"lines": [9, 6]*3})["result"]["iching"]
        self.assertEqual((r["original"]["number"], r["resulting"]["number"]), (63, 64))
        self.assertEqual(r["priority"][0]["hexagram"], 64)
        self.assertEqual(r["changed_relations"], [])
        self.assertIn("continued", ask(iching={"hexagram": 41})["result"]["iching"]["priority"][0])

    def test_first_line_and_correspondence(self):
        change = ask(iching={"hexagram": 1, "moving": [1]})["result"]["iching"]
        self.assertEqual(change["resulting"]["number"], 44)
        self.assertEqual([x["positions"] for x in change["changed_relations"]], [[1, 2], [1, 4]])
        self.assertTrue(change["priority"][0]["source"].endswith("juan-01.md#L143"))

    def test_nonpersonal_transfer_uses_real_solver_output(self):
        result = agent.run(example("changes"))["result"]
        self.assertEqual(result["status"], "hypotheses_only")
        self.assertNotIn("evidence", result)
        change = result["iching"]
        self.assertEqual(change["moving"], [2, 4])
        self.assertEqual(change["priority"][0]["factor"], "exception reports")
        self.assertEqual(change["resulting"]["number"], 43)
        self.assertAlmostEqual(change["encoding"][1]["values"]["after"], 4)
        roles = result["bazi"]
        self.assertEqual(len(roles["factors"][0]["candidates"]), 2)
        self.assertEqual(roles["tests"][0]["factors"], ["exception reports", "queue pressure"])
        self.assertEqual(roles["tests"][0]["applies"], ["after"])
        self.assertIn(0, roles["selected_tests"])
        modified = example("changes")
        modified["iching"]["positions"][1]["at_least"] = 5
        other = agent.run(modified)["result"]
        self.assertEqual(other["iching"]["moving"], [4])
        self.assertFalse(any("queue pressure" in t["factors"] for t in other["bazi"]["tests"]))

    def test_all_stems_phase_orientation_and_hidden_stems(self):
        for stem in bazi.STEMS:
            roles = [bazi._stem(stem, t)["ten_god"] for t in bazi.STEMS]
            self.assertEqual(set(roles), set(bazi.TABLES["gods"]))
        self.assertEqual(bazi._stem("甲", "辛")["ten_god"], "direct_officer")
        self.assertEqual(bazi._stem("辛", "甲")["ten_god"], "direct_wealth")
        self.assertEqual(bazi._stem("甲", "壬")["role"], "support")
        self.assertEqual(len(bazi.TABLES["interactions"]), 44)
        chart = agent.run(example("pillars"))["result"]["bazi"]
        self.assertEqual(chart["day_master"], "戊")
        self.assertEqual(chart["pillars"]["day"]["visible"]["role"], "day_master")
        self.assertEqual([s["stem"] for s in chart["pillars"]["month"]["hidden"]], ["癸"])
        self.assertIn("self_punishment", [r["kind"] for r in chart["interactions"]])

    def test_period_is_independent_of_pillar_input_order(self):
        pillars = example("pillars")["bazi"]
        period = pillars.pop("period")
        expected = bazi.chart(pillars, period)
        self.assertTrue(expected["interactions"])
        self.assertEqual(expected["period_effect"]["absorbed"], [])
        for order in permutations(pillars.items()):
            self.assertEqual(bazi.chart(dict(order), period), expected)

    def test_period_completes_two_distinct_halves(self):
        data = dict(year="甲申", month="丙寅", day="甲子", hour="甲子", period="戊辰")
        delta = ask(bazi=data)["result"]["bazi"]["period_effect"]
        self.assertEqual([r["rule"] for r in delta["added"]], [18, 18])
        self.assertEqual([r["rule"] for r in delta["absorbed"]], [22, 22])
        self.assertNotEqual(delta["added"][0]["positions"], delta["added"][1]["positions"])

    def test_malformed_requests_do_not_get_readings(self):
        chart = example("pillars")["bazi"]
        for invalid in [{}, dict(iching={"hexagram": True}), dict(iching={"hexagram": 65}),
                        dict(iching={"hexagram": 1, "moving": [2, 2]}), dict(iching={"lines": [8]*5}),
                        dict(iching={"lines": [9]*5+[10]}), dict(iching={"hexagram": 3, "lines": [6]*6}),
                        dict(bazi=chart | {"period": "甲丑"}), dict(bazi=chart | {"month": "戊子"}),
                        dict(bazi=chart | {"hour": "?"}), dict(bazi=chart | {"hour": "丙午"}),
                        dict(bazi={"factors": [{"name": "x", "role": "peer", "when": "indicator"}]}),
                        dict(bazi={"factors": [{"name": "x", "role": "peer"}]*2})]:
            with self.subTest(invalid=invalid):
                self.assertEqual(ask(**invalid)["error"], "invalid_request")
        for field, value in [("output", "imaginary"), ("model", "unknown"), ("before", {"x": 0})]:
            test = example("changes")
            test["iching"]["positions"][1][field] = value
            self.assertEqual(agent.run(test)["error"], "invalid_request")

    def test_cache_integrity_and_offline_behavior(self):
        with TemporaryDirectory() as folder, patch("pathlib.Path.home", return_value=Path(folder)), \
                patch("solvergen.texts.urlopen") as network:
            self.assertTrue(ask(iching={"hexagram": 1})["ok"])
            self.assertEqual(ask(iching={"hexagram": 1}, excerpts=True)["error"], "execution_error")
            network.assert_not_called()
            file = Path(folder) / "Book" / "chapter.md"
            file.parent.mkdir()
            file.write_text("Title\nOne passage", encoding="utf-8")
            digest = sha256(file.read_bytes()).hexdigest()
            source = dict(repository="Book", revision="123", files={"chapter.md": digest})
            with patch.dict(texts.SOURCES, {"trial": source}, clear=True):
                self.assertEqual(texts.install(Path(folder))["installed"], 1)
                self.assertEqual(texts.install(Path(folder))["installed"], 0)
                self.assertTrue(texts.search("Passage")[0]["source"].endswith("#L2"))
                texts._path(digest).write_bytes(b"altered")
                with self.assertRaises(ValueError):
                    texts.search("altered")
                file.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    texts.install(Path(folder))
