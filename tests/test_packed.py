"""Differential checks against the point evaluator, including canonical receipt types."""

from array import array
import ctypes
from math import inf, nextafter
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from formalgen import kernels, numerics, phenomena
from kernelplan import build, kernel
from kernelplan.packed import Series
from milfoil import compile_experiment, replay, run_experiment
from milfoil.manifest import canonical
from test_kernels import SHUTTLE


@unittest.skipUnless(shutil.which("rustc"), "Rust compiler unavailable")
class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.directory = Path(temp.name)
        output = cls.directory / "kernels.so"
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

    def test_graph_composition_and_packed_tails(self):
        @kernel
        def combined(p, length, paths):
            return kernels.any_success(p**length, paths)

        self.assertEqual(combined, kernels.connected)
        cases = [(1, 300), (20, 200, 300, 1.5), (200, 20, 300, 1.5), (.25, 4), (.25, 3, 4)]
        for k, args in zip(kernels.KERNELS, cases, strict=True):
            for axis in range(k.arity):
                for n in (1, self.series.width, 3 * self.series.width + 1):
                    output = array("d", [-1]) * (n + 2)
                    self.series.fill(output, 1, n, k, axis, args, 1, 3, 101)
                    expected = [-1]
                    for i in range(n):
                        values = list(args)
                        values[axis] = (1 + 3 * i) / 101
                        expected.append(k(*values))
                    self.assertEqual(output.tolist(), expected + [-1])

    def test_feature_dispatch_from_baseline_build(self):
        # Exercise the baseline even when the host normally selects AVX.
        symbol = kernels.wide_window.symbol
        source = self.directory / "check.rs"
        source.write_text(f"""
include!("kernels.rs");
fn main() {{
    let mut out = [0.0; 8];
    let expected: [f64; 8] = std::array::from_fn(|i| {symbol}(i as f64, 10.0, 20.0, 1.5));
    #[cfg(any(target_arch="x86_64", target_arch="aarch64"))]
    unsafe {{
        base::{symbol}(&mut out, 0., 1., 1., 0, 0., 10., 20., 1.5);
        assert_eq!(out, expected);
    }}
    #[cfg(target_arch="x86_64")]
    if is_x86_feature_detected!("avx") {{
        assert_eq!(kernel_width(), 4);
        out.fill(-1.0);
        unsafe {{ avx::{symbol}(&mut out, 0., 1., 1., 0, 0., 10., 20., 1.5); }}
        assert_eq!(out, expected);
    }} else {{
        assert_eq!(kernel_width(), 2);
    }}
    println!("Native dispatch width {{}}", kernel_width());
}}
""")
        binary = self.directory / "check"
        flags = ["-C", "target-feature=-avx,-avx2"] if platform.machine() == "x86_64" else []
        subprocess.run(["rustc", *flags, "-O", source, "-o", binary], check=True)
        subprocess.run([binary], check=True)

    def test_span_validation_and_reversals(self):
        data = array("d", [0, 0, 1, 1, 2])
        for offset, count, denominator in ((-1, 3, 1), (2, 4, 1), (0, 0, 1), (0, 5, 0), (0, 5, 2**54)):
            with self.assertRaises(ValueError):
                self.series.fill(data, offset, count, kernels.memoryless, 0, [0, 1], 0, 1, denominator)
        self.assertEqual(list(self.series.runs(data)), [0, 2, 4])
        data.append(1)
        self.assertFalse(self.series.runs(data))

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
            if self.series.width > 1:
                self.assertGreaterEqual(plan["engine"]["kernels"]["vector_points"], 59995)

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
