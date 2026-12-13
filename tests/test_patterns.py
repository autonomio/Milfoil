import unittest

from solvergen.patterns import Patterns, match_series


class PatternTests(unittest.TestCase):
    def test_exact_ties_wildcards_and_overlaps(self):
        result = match_series([3, 99, 1, 3, 1, 1, 3], [1, None, 0, 1])
        self.assertEqual(result["count"], 2)
        self.assertEqual([(m["start"]["index"], m["end"]["index"]) for m in result["matches"]],
                         [(0, 3), (3, 6)])
        self.assertEqual(match_series([3, 99, 1, 3.0000000001], [1, None, 0, 1])["count"], 0)
        self.assertEqual(match_series([1, 1, 1, 1], [0, 0, 0], retain=0)["count"], 2)
        limited = match_series(range(1000), [0, 1, 2], retain=1)
        self.assertEqual(limited["count"], 998)
        self.assertEqual(len(limited["matches"]), 1)

    def test_different_lengths_and_displays_do_not_cross_rows(self):
        rules = {"up": {"display": "a", "ranks": [0, 1]},
                 "low": {"display": "b", "ranks": [1, 0, 1]}}
        search = Patterns(rules, ["a", "b"], {"x": 2, "y": 3, "z": 1}, regular=True, retain=2)
        controls, outputs = {}, {}
        for i, b in enumerate([2, 1, 2, 1, 2, 1]):
            controls.update(x=i // 3, y=i % 3, z=0)
            outputs.update(a=i, b=b)
            search.add(i, controls, outputs)
        result = search.report()
        self.assertEqual(result["up"]["axis"], "y")
        self.assertEqual(result["up"]["count"], 4)
        self.assertEqual(result["low"]["count"], 1)
        match = result["low"]["matches"][0]
        self.assertEqual(match["start"], {"index": 0, "controls": {"x": 0, "y": 0, "z": 0}})
        self.assertEqual(match["end"]["index"], 2)
        match["start"]["controls"].clear()
        self.assertEqual(search.report()["low"]["matches"][0]["start"]["controls"]["y"], 0)

    def test_invalid_queries_rejected_before_streaming(self):
        valid = {"display": "a", "ranks": [0, 1]}
        invalid = [None, {"": valid}, {"p": {}}, {"p": dict(valid, extra=42)},
                   {"p": dict(valid, display="b")}, {str(i): valid for i in range(33)}]
        for ranks in ([], [0], [None, None], [0, None], [0, False], [0, 1.0], [1, 2],
                      [-1, 0], [0, 2], [0, 1, []], [0] * 33, "01"):
            invalid.append({"p": dict(valid, ranks=ranks)})
        for query in invalid:
            with self.subTest(query=query), self.assertRaises(ValueError):
                Patterns(query, ["a"], {"x": 100}, regular=True, retain=1)
        with self.assertRaisesRegex(ValueError, "row"):
            Patterns({"p": dict(valid, ranks=[0, 1, 2])}, ["a"], {"x": 8, "y": 2},
                     regular=True, retain=1)
        with self.assertRaisesRegex(ValueError, "uncompressed"):
            Patterns({"p": valid}, ["a"], {"x": 10}, regular=False, retain=1)
        self.assertEqual(Patterns({}, ["a"], {}, regular=False, retain=0).report(), {})

    def test_invalid_samples_and_gaps_cannot_create_matches(self):
        for invalid in (None, float("nan"), float("inf"), False, "1"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                match_series([2, invalid, 3], [0, None, 1])
        query = {"rise": {"display": "a", "ranks": [0, 1]}}
        search = Patterns(query, ["a"], {"x": 3}, regular=True, retain=0)
        search.add(0, {"x": 0}, {"a": 0})
        with self.assertRaises(ValueError):
            search.add(2, {"x": 2}, {"a": 2})
        search.add(1, {"x": 1}, {"a": 1})
        self.assertEqual(search.report()["rise"]["matches"], [])
        self.assertEqual(search.report()["rise"]["count"], 1)
