"""Numerical oracles are independent of the operation graphs and threshold search."""

import ctypes
from decimal import Decimal, localcontext
import json
from math import isclose, nextafter, ulp
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest.mock import patch

from formalgen import kernels, numerics, phenomena
from kernelplan import build, kernel
from kernelplan.crossing import Crossing
from milfoil import compile_experiment, replay, run_experiment
from milfoil.agent import run
from milfoil.execution import check_record
from milfoil.findings import excerpt
from milfoil.manifest import digest


SHUTTLE = dict(version="milfoil/experiment/v1", question="When is the chance at least 30%?",
               model="renewal", fixed=dict(scale=300, horizon=60, shape=1.5),
               controls=dict(age=dict(start=0, step=30, count=21)), displays=["event"],
               targets=dict(event=dict(min=0.3)), crossing=dict(places=1))


def reference(age, horizon, scale, shape):
    with localcontext() as ctx:
        ctx.prec = 100
        a, h, s, k = map(Decimal, (age, horizon, scale, shape))
        return 1 - ((a / s)**k - ((a + h) / s)**k).exp()


class KernelTests(unittest.TestCase):
    def test_graph_shares_equal_subexpressions_and_preserves_order(self):
        @kernel
        def example(a, b):
            return (a / b) * (a / b) - b / a

        self.assertEqual(len(example.steps), 4)
        self.assertEqual(example(6, 3), 3.5)
        self.assertEqual(kernel(lambda x: -(-x)).steps, ())
        with self.assertRaises(TypeError):
            kernel(lambda x: x if x else -x)
        with self.assertRaises(TypeError):
            kernel(lambda x, y: x if x == y else y)

    def test_portable(self):
        self.check_equivalence(kernels.KERNELS)

    @unittest.skipUnless(shutil.which("rustc"), "Rust compiler unavailable")
    def test_compiled(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "kernels.so"
            build(kernels.KERNELS, temporary, output)
            library = ctypes.CDLL(str(output))
            self.check_equivalence([k.bind(library) for k in kernels.KERNELS])

    def check_equivalence(self, functions):
        memoryless, wide, short, any_success, connected = functions
        self.assertLessEqual(abs(connected(.5, 2, 2) - 7 / 16), ulp(7 / 16))
        rng = random.Random(72)
        points = [(120, 60, 300, 1.5), (0, 0, 1, 10), (1e6, 1e-20, 1, 1.5),
                  (1, 1, 2, 0.1), (1, nextafter(1, 0), 2, 10), (1e6, 1, 1, 1),
                  (1e6, 1e6, 1, 10), (1, 1, 1e6, 10), (394.15, 60, 300, 1.5),
                  (394.25, 60, 300, 1.5)]
        points.extend((10**rng.uniform(-3, 5), 10**rng.uniform(-4, 5), 10, rng.uniform(.1, 10))
                      for _ in range(128))
        for a, h, s, k in points:
            actual = memoryless(h, s) if k == 1 else (wide if h >= a else short)(a, h, s, k)
            expected = float(reference(a, h, s, k))
            self.assertTrue(isclose(actual, expected, rel_tol=1e-13, abs_tol=1e-90),
                            (a, h, s, k, actual, expected))
            self.assertEqual(actual >= 0.3, expected >= 0.3)
        with localcontext() as ctx:
            ctx.prec = 100
            for p in (0, 1e-25, .01, .5, nextafter(1, 0)):
                for count in (1, 32, 10**9):
                    expected = float(1 - (1 - Decimal(p))**count)
                    self.assertTrue(isclose(any_success(p, count), expected, rel_tol=1e-14))

    def test_domain_guards_and_reuse(self):
        for model, inputs in (("renewal", dict(age=-1, horizon=1, scale=1, shape=1)),
                              ("percolation", dict(p=1.1, length=2, paths=4)),
                              ("extremes", dict(tail=1, draws=1.2))):
            with self.assertRaises(ValueError):
                phenomena.predict(model, inputs)
        with patch.object(numerics, "any_success", wraps=numerics.any_success) as shared:
            a = phenomena.predict("percolation", dict(p=.5, length=2, paths=3))
            b = phenomena.predict("extremes", dict(tail=.25, draws=3))
            self.assertEqual(a["connected"], b["exceedance"])
            self.assertEqual(shared.call_count, 2)
            self.assertEqual(phenomena.predict("extremes", dict(tail=1, draws=2))["exceedance"], 1)
            self.assertEqual(shared.call_count, 2)


class CrossingTests(unittest.TestCase):
    def test_agent_receipt_and_replay(self):
        request = dict(version="milfoil/v1", operation="experiment", action="run", document=SHUTTLE)
        with patch.object(phenomena, "predict", wraps=phenomena.predict) as predict:
            response = run(request)
            self.assertTrue(response["ok"], response.get("message"))
            receipt = response["result"]
            plan, result = receipt["plan"], receipt["result"]
            if "batches" in plan["engine"]["kernels"]:
                self.assertEqual(predict.call_count, result["crossing"]["probes"])
            else:
                self.assertEqual(predict.call_count, result["model_calls"])
        self.assertEqual(plan["profile"]["model_calls_upper_bound"], 30)
        self.assertEqual(result["evaluations"], 21)
        self.assertEqual(result["model_calls"], 29)
        crossing = result["crossing"]
        self.assertEqual(crossing["estimate"], 394.2)
        self.assertEqual(crossing["grid_indices"], [13, 14])
        self.assertEqual([x for x, _ in crossing["bracket"]], [394.15, 394.25])
        self.assertLess(reference(394.15, 60, 300, 1.5), Decimal("0.3"))
        self.assertGreater(reference(394.25, 60, 300, 1.5), Decimal("0.3"))
        self.assertEqual(json.loads(excerpt(response))["crossing"], crossing)
        check = check_record(dict(request=request, response=response, receipt_id=digest([request, response])))
        self.assertEqual(check["crossing_probes"], 8)
        self.assertEqual(check["kernel_backend"], numerics.BACKEND["backend"])
        if numerics.series:
            self.assertEqual(check["batch_points"], 21)
            self.assertEqual(check["kernel_batches"], 2)
        self.assertEqual(replay(receipt), receipt)
        with patch.dict(numerics.BACKEND, backend="changed"):
            with self.assertRaisesRegex(ValueError, "runtime"):
                replay(receipt)

    def test_grid_only_and_budget(self):
        plain = run_experiment({k: v for k, v in SHUTTLE.items() if k != "crossing"})
        self.assertNotIn("crossing", plain["plan"]["manifest"])
        self.assertEqual(plain["result"]["model_calls"], 21)
        for limit in (dict(limit=29), dict()):
            source = SHUTTLE if limit else SHUTTLE | dict(sweep=dict(budget=29))
            with patch.object(phenomena, "predict") as prediction, self.assertRaises(ValueError):
                run_experiment(source, **limit)
            prediction.assert_not_called()
        result = run_experiment(SHUTTLE | dict(sweep=dict(budget=30, retain=0)), limit=30)["result"]
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["crossing"]["estimate"], 394.2)

    def test_valid_axes_and_boundaries(self):
        def crossing(**changes):
            return run_experiment(SHUTTLE | changes)["result"]["crossing"]

        for target, status in ((.01, "met_at_start"), (.99, "unreached")):
            result = crossing(targets=dict(event=dict(min=target)))
            self.assertEqual((result["status"], result["probes"]), (status, 0))
        result = crossing(fixed=dict(scale=300, horizon=60, shape=.5), targets=dict(event=dict(max=.2)))
        self.assertEqual(result["status"], "refined")
        left, right = result["bracket"]
        self.assertGreater(left[1], .2)
        self.assertLessEqual(right[1], .2)
        for model, key, output, fixed in (("extremes", "tail", "exceedance", dict(draws=2)),
                                         ("percolation", "p", "connected", dict(length=1, paths=2))):
            result = crossing(model=model, controls={key: [0, 1]}, displays=[output],
                              targets={output: dict(min=.75)}, fixed=fixed)
            self.assertEqual(result["estimate"], .5)

    def test_unsupported_searches_fail_at_compile_time(self):
        for changes in (dict(controls=dict(age=[0, 1, 3])), dict(controls=dict(age=[3, 0])),
                        dict(controls=dict(age=[0, .01])), dict(sweep=dict(mode="sample")),
                        dict(targets=dict(event=dict(max=.3))), dict(targets=dict(event=dict(min=1))),
                        dict(targets={}), dict(crossing=dict(places=16)),
                        dict(controls=dict(shape=[1, 2]), fixed=dict(scale=300, age=0, horizon=60))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compile_experiment(SHUTTLE | changes)

    def test_search_all_midpoints_ties_and_neighbors(self):
        for step in (1, 2, 7, 16, 300):
            for i in range(step):
                mid = (i + .5) / 10
                for target, answer in ((mid, i), (nextafter(mid, 100), i + 1), (nextafter(mid, 0), i)):
                    query = Crossing(0, step, 2, 10, target, increasing=True)
                    query.observe(0)
                    query.observe(step / 10)
                    result = query.refine(lambda x: x)
                    self.assertEqual(result["estimate"], answer / 10)
                    self.assertLessEqual(result["probes"], query.limit)
