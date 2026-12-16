"""Differential checks against the point evaluator, including canonical receipt types."""

from array import array
import ctypes
from math import inf, nextafter
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from formalgen import kernels, numerics, phenomena
from kernelplan import build, kernel
from kernelplan.packed import Series
from milfoil import compile_experiment, replay, run_experiment
from milfoil.manifest import canonical
from milfoil.surface import Surface
from test_kernels import SHUTTLE


@unittest.skipUnless(shutil.which("rustc"), "Rust compiler unavailable")
class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        output = Path(temp.name) / "kernels.so"
        build(kernels.KERNELS, temp.name, output)
        cls.series = Series(ctypes.CDLL(str(output)))

    def compare(self, doc):
        with patch.object(numerics, "series", None):
            reference = run_experiment(doc)
        with patch.object(numerics, "series", self.series):
            actual = run_experiment(doc)
            self.assertIn("batches", actual["plan"]["engine"]["kernels"])
            self.assertEqual(canonical(actual["result"]), canonical(reference["result"]))
            self.assertEqual(replay(actual), actual)
        return actual["result"]

    def test_graph_composition_and_batch_offsets(self):
        @kernel
        def combined(p, length, paths):
            return kernels.any_success(p**length, paths)

        self.assertEqual(combined, kernels.connected)
        cases = [(1, 300), (20, 200, 300, 1.5), (200, 20, 300, 1.5), (.25, 4), (.25, 3, 4)]
        for k, args in zip(kernels.KERNELS, cases, strict=True):
            for axis in range(k.arity):
                for n in (1, 2, 17):
                    output = array("d", [-1]) * (n + 2)
                    self.series.fill(output, 1, n, k, axis, args, 1, 3, 101)
                    expected = [-1]
                    for i in range(n):
                        values = list(args)
                        values[axis] = (1 + 3 * i) / 101
                        expected.append(k(*values))
                    self.assertEqual(output.tolist(), expected + [-1])

    def test_preserve_exact_ticks_and_invariant_results(self):
        data = array("d", [0.0]) * 19
        args = (1, 128)
        for start, step in ((2**53 - 54, 3), (2**53, -3), (-27, 3)):
            self.series.fill(data, 0, len(data), kernels.memoryless, 0, args, start, step, 2**50)
            self.assertEqual(list(data), [kernels.memoryless((start + i * step) / 2**50, 128)
                                          for i in range(len(data))])
        self.series.fill(data, 0, len(data), kernels.memoryless, 2, args, 0, 1, 1)
        self.assertEqual(list(data), [kernels.memoryless(*args)] * len(data))

    def test_constant_span_evaluates_once_without_scanning(self):
        doc = SHUTTLE | dict(fixed=SHUTTLE["fixed"] | dict(shape=1),
                             controls=dict(age=dict(start=0, step=1, count=1000000)),
                             sweep=dict(budget=1000010, retain=1))
        with patch.object(numerics, "series", self.series), patch.object(
                self.series, "fill", wraps=self.series.fill) as fill, patch.object(
                self.series, "ordered_levels", side_effect=AssertionError):
            receipt = run_experiment(doc)
        fill.assert_called_once()
        self.assertEqual(len(fill.call_args.args[0]), 1)
        self.assertEqual(receipt["plan"]["engine"]["kernels"]["batch_points"], 1)
        self.assertEqual(receipt["result"]["covered_points"], 1000000)
        self.assertEqual(receipt["result"]["crossing"]["status"], "unreached")

    def test_retained_witnesses_on_plateaus(self):
        values = array("d", [0.0] * 30 + [.5] * 100 + [nextafter(.5, 1)] * 3 + [1.0] * 40)
        for column in (values, values[::-1]):
            count = self.series.ordered_levels(column)
            self.assertEqual(count, 4)
            for retain in (0, 1, 8):
                def surface():
                    return Surface(["y"], {"y": {"min": .5, "max": 1}}, {"x": len(column)},
                                   regular=True, retain=retain)

                reference, actual = surface(), surface()
                for i, v in enumerate(column):
                    reference.add(i, {"x": i}, {"y": v}, 1)
                actual.ordered("y", column, count, lambda i: {"x": i}, column.__getitem__)
                self.assertEqual(canonical(actual.report()), canonical(reference.report()))

    def test_span_validation_and_reversals(self):
        data = array("d", [0, 0, 1, 1, 2])
        for offset, count, denominator in ((-1, 3, 1), (2, 4, 1), (0, 0, 1), (0, 5, 0), (0, 5, 2**54)):
            with self.assertRaises(ValueError):
                self.series.fill(data, offset, count, kernels.memoryless, 0, [0, 1], 0, 1, denominator)
        self.assertEqual(self.series.ordered_levels(data), 3)
        data.append(1)
        self.assertFalse(self.series.ordered_levels(data))
        for invalid in (inf, -inf, float("nan")):
            self.assertFalse(self.series.ordered_levels(array("d", [0.0, invalid])))

    def test_full_surfaces_and_projections(self):
        for shape in (.5, 1, 1.5, 10):
            for retain in (0, 1, 64):
                doc = SHUTTLE | dict(fixed=SHUTTLE["fixed"] | dict(shape=shape),
                                     targets=dict(event={"max" if shape < 1 else "min": .3}),
                                     sweep=dict(retain=retain))
                self.compare(doc)
        self.compare(SHUTTLE | dict(controls=dict(age=[float(i) for i in range(0, 601, 30)])))
        self.compare(SHUTTLE | dict(crossing=None, controls=dict(label=dict(start=390, step="1/10", count=320),
                                                                 unit=[.1]),
                                     projections=dict(age=dict(terms=dict(label=1, unit="1/2")))))
        for key, start, step in (("scale", 1, 2), ("horizon", 0, 1), ("shape", .1, .1)):
            fixed = dict(age=20, horizon=10, scale=100, shape=1.5)
            del fixed[key]
            self.compare(SHUTTLE | dict(fixed=fixed, controls={key: dict(start=start, step=step, count=61)},
                                         crossing=None))

    def test_probability_guards_and_decisions(self):
        for name, field, output, fixed in (("extremes", "tail", "exceedance", dict(draws=2)),
                                           ("percolation", "p", "connected", dict(length=2, paths=2))):
            doc = SHUTTLE | dict(model=name, fixed=fixed, displays=[output], crossing=None,
                                  controls={field: dict(start=0, step="1/32", count=33)})
            exact = phenomena.predict(name, fixed | {field: .5})[output]
            for bound in (nextafter(exact, 0), exact, nextafter(exact, inf)):
                result = self.compare(doc | dict(targets={output: dict(min=bound, max=.99)}))
                first = result["surfaces"]["baseline"]["regions"][0]["start"]["index"]
                self.assertEqual(first, 17 if bound > exact else 16)
                self.assertIs(type(result["rows"][-1]["predictions"]["baseline"][output]), int)
            for key in fixed:
                args = fixed | {field: .5}
                del args[key]
                self.compare(doc | dict(controls={key: dict(start=1, step=1, count=31)},
                                        fixed=args, targets={}))

    def test_later_inputs_and_outputs_use_the_model_itself(self):
        grid, links = dict(start=0, step="1/32", count=32), dict(start=0, step="1/4", count=32)
        for name, fixed, controls, *displays in (
                ("extremes", dict(draws=100, independent=.25), dict(tail=grid), "exceedance"),
                ("extremes", dict(draws=100, excess_scale=2), dict(tail=grid), "worst_excess"),
                ("extremes", dict(draws=100, excess_scale=2), dict(tail=grid), "exceedance", "worst_excess"),
                ("extremes", dict(tail=.01, draws=100), dict(independent=grid | dict(start="1/32")), "exceedance"),
                ("percolation", dict(length=2, paths=2, links=4), dict(p=grid), "largest"),
                ("percolation", dict(p=.5, length=2, paths=2), dict(links=links), "largest")):
            doc = SHUTTLE | dict(model=name, fixed=fixed, controls=controls, displays=displays, targets={}, crossing=None)
            with patch.object(numerics, "series", None):
                reference = run_experiment(doc)
            with patch.object(numerics, "series", self.series):
                actual = run_experiment(doc)
            self.assertEqual(canonical(actual["result"]), canonical(reference["result"]))
            self.assertNotIn("batches", actual["plan"]["engine"]["kernels"])
        # Spelled out at their neutral values they change nothing, so the batch stays.
        self.compare(SHUTTLE | dict(model="extremes", fixed=dict(draws=100, independent=1, excess_scale=0, tail_shape=0),
                                    controls=dict(tail=grid), displays=["exceedance"], targets={}, crossing=None))

    def test_real_batch_and_budget(self):
        doc = SHUTTLE | dict(controls=dict(age=dict(start=0, step=".01", count=60001)),
                             sweep=dict(budget=61000, retain=2), crossing=dict(places=4))
        with patch.object(numerics, "series", self.series), patch.object(
                phenomena, "predict", wraps=phenomena.predict) as scalar:
            with self.assertRaisesRegex(ValueError, "host limit"):
                run_experiment(doc, limit=60001)
            scalar.assert_not_called()
            receipt = run_experiment(doc)
            plan, result = receipt["plan"], receipt["result"]
            self.assertEqual(scalar.call_count, result["crossing"]["probes"])
            self.assertEqual(result["crossing"]["estimate"], 394.2337)
            self.assertEqual(result["model_calls"], 60001 + scalar.call_count)
            self.assertEqual(plan["engine"]["kernels"]["batches"], 2)
            self.assertEqual(plan["engine"]["kernels"]["batch_points"], 60001)

    def test_fallback_keeps_domain_checks(self):
        with patch.object(numerics, "series", self.series):
            invalid = SHUTTLE | dict(controls=dict(age=dict(start=-1, step=1, count=50)))
            with self.assertRaisesRegex(ValueError, "Point 0"):
                run_experiment(invalid)
            for change in (dict(sweep=dict(mode="sample", budget=10)),
                           dict(controls=dict(age=[0, 2, 5, 7])),
                           dict(cutoffs=dict(event=dict(start=0, step=.1, count=11)))):
                plan = compile_experiment(SHUTTLE | dict(crossing=None) | change)
                self.assertNotIn("batches", plan["engine"]["kernels"])
