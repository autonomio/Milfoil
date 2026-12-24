"""A claim's thread: drawn in node from rules a solver really returned, and kept by the desk as its what-if. A pull settles
into the canvas view, Keep keeps it on the turn, and the agent is told both."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from formalgen.small_model import Model
from milfoil import inquiry
from milfoil.inquiry import KEPT, Inquiry, context_for
from milfoil.manifest import canonical
from milfoil.portable import pack, unpack
from test_inquiry import DESIGN, PLOT, answer, checks, send

HERE = Path(__file__).parent
TILL = json.loads((HERE / "fixtures" / "thread_rules.json").read_text())["till"]["model"]


class Drawn(unittest.TestCase):
    def test_the_thread_never_tells_the_reader_something_untrue(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        # thread.mjs reads tests/fixtures/thread_rules.json unless it is given another file.
        for script in ("thread.mjs", "solver_forms.mjs"):
            with self.subTest(script):
                run = subprocess.run([node, str(HERE / script)], capture_output=True, text=True, timeout=180)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn("0 problems", run.stdout)

    def test_the_page_scrolls_over_the_chart_and_the_bar_wraps(self):
        sheet = (HERE.parent / "milfoil" / "web" / "thread.css").read_text()
        rules = {selector.strip(): body for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", sheet, flags=re.S))}
        # Only a pressed knob keeps a finger for itself: the frame lets the page scroll.
        self.assertNotIn("touch-action", rules[".thread-frame"])
        # Keep, Reset and Ask wrap onto a line of their own rather than slide out of sight.
        self.assertIn("flex-wrap:wrap", rules[".thread .rerun-bar"].replace(" ", ""))

    def test_the_readme_says_which_quantity_a_pull_of_the_result_moves_as_the_page_does(self):
        # Solvers that add their marks to the thread build against this text; tests/thread.mjs holds the page to it.
        readme = " ".join((HERE.parent / "milfoil" / "web" / "solvers" / "README.md").read_text().split())
        self.assertIn("Pulling the result moves the quantity next to it. Where that one cannot give the result inside its range, "
                      "the next one that can moves instead, the others held.", readme)
        self.assertNotIn("holds the far one", readme)


def asked():
    """The tank's run and one claim with a small model, as its second check."""
    reply = checks()
    reply["checks"].append(dict(purpose="Will people wait less than 3 minutes?", request_json=canonical(dict(
        version="milfoil/v1", operation="evaluate",
        claims=[dict(id="till", parameters=dict(model=TILL), stages=[dict(solvers=["sympy"])])]))))
    return reply


def claimed():
    """An answered turn whose second check asks one claim with a small model."""
    desk = Inquiry()
    send(desk, "turn", text="Will people wait less than 3 minutes?", design=DESIGN | dict(solvers=[*DESIGN["solvers"], "sympy"]))
    send(desk, "respond", reply=asked())
    return desk, send(desk, "respond", reply=answer(PLOT, discussion=False))


def pull(turn=0, check=1, claim="till", **fixed):
    return dict(turn=turn, check=check, claim=claim, fixed=fixed)


class Kept(unittest.TestCase):
    def test_a_pull_settles_into_the_canvas_view_and_reaches_the_next_question(self):
        desk, _ = claimed()
        self.addCleanup(desk.db.close)
        inspect = dict(check=1, claim="till", fixed=dict(seconds_to_serve=100.0, average_wait=4.2))
        state = send(desk, "view", layout=dict(inspect=inspect))
        self.assertEqual(state["layout"]["inspect"], inspect)
        send(desk, "turn", text="And at 100 seconds?")
        inspected = desk.book["turns"][-1]["inspected"]
        self.assertEqual(inspected["pulled"], inspect["fixed"])
        self.assertEqual(inspected["written_for"], {"seconds_to_serve": 92.5})
        self.assertEqual((inspected["claim"], inspected["check"]), ("till", 1))
        self.assertIn("Average wait", inspected["statement"])

    def test_a_pull_on_show_or_kept_builds_the_claim_s_model_once_not_on_every_action(self):
        desk, _ = claimed()
        self.addCleanup(desk.db.close)
        with patch.object(inquiry, "SmallModel", side_effect=Model) as built:
            for seconds in (95.0, 100.0, 105.0):
                send(desk, "view", layout=dict(inspect=dict(check=1, claim="till", fixed=dict(seconds_to_serve=seconds))))
            send(desk, "keep", kept=pull(seconds_to_serve=100.0))
            # The next question hears of the pull on show and the kept one.
            send(desk, "turn", text="And at 100 seconds?")
        # Once, or not at all where an earlier test already built this model.
        self.assertLessEqual(built.call_count, 1)
        self.assertEqual(desk.book["turns"][-1]["inspected"]["written_for"], {"seconds_to_serve": 92.5})

    def test_refuses_a_pull_the_claim_could_not_hold(self):
        desk, _ = claimed()
        self.addCleanup(desk.db.close)
        for bad in (dict(check=0, claim="till", fixed=dict(seconds_to_serve=90)),
                    dict(check=1, claim="other", fixed=dict(seconds_to_serve=90)),
                    dict(check=9, claim="till", fixed=dict(seconds_to_serve=90)),
                    dict(check=1, claim="till", fixed=dict(nope=1)),
                    dict(check=1, claim="till", fixed={}),
                    dict(check=1, claim="till", fixed=dict(seconds_to_serve="90")),
                    dict(check=1, claim="till", fixed=dict(seconds_to_serve=float("nan"))),
                    dict(check=1, claim="till", fixed=dict(seconds_to_serve=90), note="by hand")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                send(desk, "view", layout=dict(inspect=bad))

    def test_keeping_a_pull_keeps_it_beside_the_turn(self):
        desk, state = claimed()
        self.addCleanup(desk.db.close)
        turn = state["thread"]["turns"][0]
        inspect = dict(check=1, claim="till", fixed=dict(seconds_to_serve=100.0))
        state = send(desk, "keep", kept=pull(seconds_to_serve=100.0), layout=dict(inspect=inspect))
        self.assertEqual(state["thread"]["kept"], [pull(seconds_to_serve=100.0)])
        self.assertEqual(state["thread"]["turns"][0], turn)
        self.assertEqual(state["layout"]["inspect"], inspect)
        with self.assertRaises(ValueError):
            send(desk, "keep", kept=pull(seconds_to_serve=100.0))
        for bad in (pull(claim="other", seconds_to_serve=90), pull(check=0, seconds_to_serve=90),
                    pull(turn=3, seconds_to_serve=90), pull(nope=1), pull(), dict(pull(seconds_to_serve=90), element=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                send(desk, "keep", kept=bad)
        for n in range(KEPT - 1):
            send(desk, "keep", kept=pull(seconds_to_serve=80.0 + n))
        with self.assertRaises(ValueError):
            send(desk, "keep", kept=pull(seconds_to_serve=99.0))
        state = send(desk, "unkeep", kept=pull(seconds_to_serve=100.0))
        self.assertEqual(len(state["thread"]["kept"]), KEPT - 1)

    def test_the_agent_hears_of_a_kept_pull_and_a_file_keeps_it(self):
        desk, _ = claimed()
        self.addCleanup(desk.db.close)
        state = send(desk, "keep", kept=pull(seconds_to_serve=100.0, average_wait=4.2))
        thread, _, _ = unpack(json.loads(json.dumps(pack(state["thread"], state["layout"]))))
        self.assertEqual(thread["kept"], state["thread"]["kept"])
        send(desk, "view", layout=dict(inspect=dict(check=1, claim="till", fixed=dict(seconds_to_serve=100.0))))
        send(desk, "turn", text="What about a slower till?")
        check = desk.book["turns"][0]["checks"][1]
        statement = desk.book["turns"][-1]["inspected"]["statement"]
        self.assertEqual(context_for(desk.book)["kept"], [dict(
            turn=1, receipt_id=check["receipt_id"], claim="till", check=1, statement=statement,
            pulled=dict(seconds_to_serve=100.0, average_wait=4.2), written_for=dict(seconds_to_serve=92.5))])
        # Once answered, the turn and what the reader pulled before it travel in a file, checked again on opening.
        send(desk, "respond", reply=asked())
        state = send(desk, "respond", reply=answer(PLOT, discussion=False))
        thread, _, _ = unpack(json.loads(json.dumps(pack(state["thread"], state["layout"]))))
        self.assertEqual(thread["turns"][1]["inspected"]["pulled"], dict(seconds_to_serve=100.0))


if __name__ == "__main__":
    unittest.main()
