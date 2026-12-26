"""On a hosted desk each claim runs in a process of its own. One that never settles is stopped at its computing or memory
limit and reported as not run, and the desk answers other claims meanwhile."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import time
import unittest
from unittest.mock import patch

import _runaway
from formalgen import fence, milfoil
from formalgen.solver_evidence import Claim


SECONDS = fence.SECONDS
HOSTED = tuple(name for name, card in milfoil.CARDS.items() if card.hosted)


def _as(name, work):
    """The card of the named engine, with its work in place of the engine's own."""
    return {**milfoil.CARDS, name: replace(milfoil.CARDS[name], run=work, model=work)}


def _claim(name):
    return Claim("runaway", "A claim that never settles", parameters={name: {}})


class FenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fence.start()

    def setUp(self):
        for target, value in (("formalgen.milfoil.FENCED", True), ("formalgen.fence.SECONDS", 1)):
            on = patch(target, value)
            on.start()
            self.addCleanup(on.stop)

    def stopped(self, name, work, words):
        """The named engine's claim, running work, is reported as not run while the desk answers another claim."""
        with patch.dict(milfoil.CARDS, _as(name, work)), ThreadPoolExecutor(1) as beside:
            started = time.monotonic()
            runaway = beside.submit(milfoil._evaluate_backend, name, _claim(name))
            time.sleep(0.2)
            other = "interval" if name != "interval" else "lean"  # Another engine, so its card is its own.
            with patch.dict(milfoil.CARDS, {other: replace(milfoil.CARDS[other], run=_runaway.quick)}):
                answered = milfoil._evaluate_backend(other, Claim(other, "Another claim", parameters={other: {}}))
            self.assertFalse(runaway.done(), "the other claim was answered while the runaway one was still running")
            self.assertEqual(answered.status, "supported")
            evidence = runaway.result(timeout=60)
        self.assertLess(time.monotonic() - started, 30)
        library = milfoil.CARDS[name].library
        self.assertEqual(evidence.status, "error")  # Not run, as every other stop at a limit is reported, never a verdict.
        self.assertEqual(evidence.details["says"], evidence.details["error"])
        self.assertNotIn("fault", evidence.details)
        self.assertRegex(evidence.details["says"], rf"^{library} {words}, so the claim was not run\. "
                                                   r"Narrow the ranges, or split the claim into smaller ones$")

    def test_a_refusal_or_a_failure_in_the_claims_process_reads_as_one_in_the_desks(self):
        for work, details in ((_runaway.refuse, {"error": "x needs a low below its high"}),
                              (_runaway.fail, {"error": "'x'", "fault": "KeyError"})):
            for fenced in (False, True):
                with self.subTest(work=work.__name__, fenced=fenced), patch("formalgen.milfoil.FENCED", fenced), \
                        patch.dict(milfoil.CARDS, _as("sympy", work)):
                    evidence = milfoil._evaluate_backend("sympy", _claim("sympy"))
                    self.assertEqual((evidence.status, evidence.details), ("error", details))

    def test_a_fenced_claim_gives_byte_for_byte_what_it_gives_in_the_desks_own_process(self):
        path = Path(__file__).parents[1] / "examples/milfoil/spring.json"
        document = json.loads(path.read_text())
        with patch("formalgen.fence.SECONDS", SECONDS):
            mine = json.dumps(milfoil.evaluate_plan(document, base=path.parent), allow_nan=False)
        with patch("formalgen.milfoil.FENCED", False):
            theirs = json.dumps(milfoil.evaluate_plan(document, base=path.parent), allow_nan=False)
        self.assertEqual(mine, theirs)

    def test_memory_is_watched_where_ps_cannot_run(self):
        # On macOS the fence read memory through ps, which a sandbox refuses to start, so a claim past MEMORY was never
        # stopped there. libproc is read instead.
        real = subprocess.run

        def started(args, **kwargs):
            if args[:1] == ["ps"]:
                raise PermissionError(1, "Operation not permitted", "ps")
            return real(args, **kwargs)
        with patch("formalgen.fence.MEMORY", 1 << 30), patch.object(subprocess, "run", started):
            self.stopped("sympy", _runaway.heavy, r"needed more than 1 GB of memory")

    def test_every_engine_a_hosted_desk_runs_is_fenced(self):
        self.assertEqual(set(HOSTED), {"sympy", "z3", "scipy", "pymc", "simpy", "information", "coolprop", "interval",
                                       "lean", "calculix"})
        # Each one below has a test that a runaway claim to it is stopped, at its computing and its memory limit.
        for name in HOSTED:
            self.assertTrue(hasattr(self, f"test_a_runaway_{name}_claim_is_stopped_and_reported_as_not_run"), name)


def _cases(name):
    def computing(self):
        self.stopped(name, _runaway.spin, r"was stopped after 1 seconds of computing")

    def memory(self):
        with patch("formalgen.fence.MEMORY", 1 << 30):
            self.stopped(name, _runaway.hog, r"needed more than 1 GB of memory")

    def both(self):
        computing(self)
        memory(self)

    both.__name__ = f"test_a_runaway_{name}_claim_is_stopped_and_reported_as_not_run"
    return both


for _name in HOSTED:
    setattr(FenceTests, f"test_a_runaway_{_name}_claim_is_stopped_and_reported_as_not_run", _cases(_name))


if __name__ == "__main__":
    unittest.main()
