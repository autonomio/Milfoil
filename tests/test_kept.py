from copy import deepcopy
import json
import unittest

from milfoil.inquiry import KEPT, context_for
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.workbench import inquiry_view
from milfoil.world import continuation
from test_inquiry import PLOT, answer, checks, send, without_lenses
from test_rerun import answered


def entry(turn=0, **fixed):
    return dict(turn=turn, element=0, fixed=fixed)


def two_figures():
    """Two answered turns, each with the tank's figure."""
    desk, _ = answered()
    send(desk, "turn", text="And with a wider outlet?")
    send(desk, "respond", reply=checks())
    return desk, send(desk, "respond", reply=answer(PLOT, discussion=False))


class Shelf(unittest.TestCase):
    def test_keeping_a_rerun_leaves_the_turn_as_saved(self):
        desk, state = answered()
        turn = state["thread"]["turns"][0]
        state = send(desk, "keep", kept=entry(initial=10))
        self.assertEqual(state["thread"]["kept"], [entry(initial=10)])
        self.assertEqual(state["thread"]["turns"][0], turn)
        state = send(desk, "keep", kept=entry(initial=8, outflow=3))
        state = send(desk, "unkeep", kept=entry(initial=10))
        self.assertEqual(state["thread"]["kept"], [entry(initial=8, outflow=3)])
        # An empty shelf leaves the thread as it was before anything was kept.
        state = send(desk, "unkeep", kept=entry(initial=8, outflow=3))
        self.assertNotIn("kept", state["thread"])

    def test_keeping_a_rerun_can_keep_the_view_that_shows_it(self):
        desk, _ = answered()
        inspect = dict(element=0, index=2, case="baseline", fixed={"initial": 10})
        state = send(desk, "keep", kept=entry(initial=10), layout=dict(inspect=inspect))
        self.assertEqual(state["layout"]["inspect"], inspect)
        self.assertEqual(inquiry_view(state)["drawings"]["0"]["rerun"]["fixed"], {"initial": 10})

    def test_refuses_what_the_figure_could_not_rerun(self):
        desk, state = answered()
        held = state["thread"]["turns"][0]["checks"][0]["request"]["document"]["fixed"]
        for bad in (entry(nope=1), entry(initial=held["initial"]), entry(initial="10"), entry(initial=True),
                    entry(initial=float("nan")), entry(), entry(turn=1, initial=10), entry(turn=-1, initial=10),
                    dict(entry(initial=10), element=5), dict(entry(initial=10), note="by hand"), None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                send(desk, "keep", kept=bad)
        send(desk, "keep", kept=entry(initial=10))
        with self.assertRaises(ValueError):
            send(desk, "keep", kept=entry(initial=10))
        with self.assertRaises(ValueError):
            send(desk, "unkeep", kept=entry(initial=11))
        self.assertEqual(desk.state()["thread"]["kept"], [entry(initial=10)])

    def test_one_figure_keeps_at_most_eight(self):
        desk, _ = answered()
        for n in range(KEPT):
            send(desk, "keep", kept=entry(initial=13 + n))
        with self.assertRaises(ValueError):
            send(desk, "keep", kept=entry(initial=40))

    def test_keeping_does_not_wait_for_the_next_turn(self):
        desk, _ = answered()
        send(desk, "turn", text="And with a bigger tank?")
        state = send(desk, "keep", kept=entry(capacity=25))
        self.assertEqual(state["thread"]["phase"], "waiting")
        with without_lenses():
            done = send(desk, "respond", reply=answer(discussion=True))
        self.assertEqual(done["thread"]["phase"], "ready")
        self.assertEqual(done["thread"]["kept"], [entry(capacity=25)])


class Copies(unittest.TestCase):
    def test_a_fork_keeps_the_reruns_of_the_turns_it_carries(self):
        desk, _ = two_figures()
        send(desk, "keep", kept=entry(initial=10))
        send(desk, "keep", kept=entry(turn=1, outflow=3))
        fork = send(desk, "fork", layout=dict(focus=0))
        self.assertEqual(fork["thread"]["kept"], [entry(initial=10)])
        whole = send(desk, "open", thread=fork["thread"]["origin"]["thread"])
        self.assertEqual(len(whole["thread"]["kept"]), 2)

    def test_the_file_carries_the_shelf_and_refuses_a_forged_one(self):
        desk, _ = two_figures()
        send(desk, "keep", kept=entry(initial=10))
        state = send(desk, "keep", kept=entry(turn=1, outflow=3, capacity=25))
        body = json.loads(json.dumps(pack(state["thread"], state["layout"])))
        thread, _, _ = unpack(body)
        self.assertEqual(thread["kept"], state["thread"]["kept"])

        def forged(change):
            document = deepcopy(body)
            change(document["thread"])
            return document | dict(file_id=digest({k: v for k, v in document.items() if k != "file_id"}))

        unpack(forged(lambda t: t.pop("kept")))
        for change in (lambda t: t.update(kept=[]), lambda t: t.update(kept=None),
                       lambda t: t["kept"].append(entry(initial=10)),
                       lambda t: t["kept"].append(entry(turn=2, initial=10)),
                       lambda t: t["kept"][0]["fixed"].update(nope=1),
                       lambda t: t["kept"][0]["fixed"].update(initial=t["turns"][0]["checks"][0]["request"]["document"]["fixed"]["initial"]),
                       lambda t: t["kept"][0].update(element=3),
                       lambda t: t["kept"][0].update(note="by hand"),
                       lambda t: t["kept"].extend(entry(initial=30 + n) for n in range(KEPT))):
            with self.assertRaises(ValueError):
                unpack(forged(change))


class Agent(unittest.TestCase):
    def test_the_agent_hears_the_kept_givens_beside_their_receipt(self):
        desk, state = answered()
        send(desk, "keep", kept=entry(initial=10))
        held = state["thread"]["turns"][0]["checks"][0]
        send(desk, "turn", text="Compare the runs I kept.")
        kept = context_for(desk.book)["kept"]
        self.assertEqual(kept, [dict(turn=1, figure=PLOT["title"], purpose=held["purpose"], receipt_id=held["receipt_id"],
                                     fixed={"initial": 10},
                                     written_for={"initial": held["request"]["document"]["fixed"]["initial"]})])

    def test_without_a_kept_rerun_the_agent_hears_none(self):
        desk, _ = answered()
        send(desk, "turn", text="What next?")
        self.assertEqual(context_for(desk.book)["kept"], [])

    def test_a_corrected_run_takes_its_kept_reruns_out_of_the_brief(self):
        desk, _ = answered()
        send(desk, "keep", kept=entry(initial=10))
        claim, = continuation(desk.book)["research_state"]["claims"]
        send(desk, "turn", text="Correction, the outflow was 3 L/s.")
        corrected = checks()
        request = json.loads(corrected["checks"][0]["request_json"])
        request["document"]["fixed"]["outflow"] = 3
        corrected["checks"][0]["request_json"] = json.dumps(request)
        send(desk, "respond", reply=corrected)
        reply = answer(discussion=False)
        reply["answer"]["supersedes"] = [claim["id"]]
        send(desk, "respond", reply=reply)
        send(desk, "turn", text="Compare the runs I kept.")
        self.assertEqual(context_for(desk.book)["kept"], [])
        # The desk still has it. Only the research model no longer builds on the corrected run.
        self.assertEqual(desk.state()["thread"]["kept"], [entry(initial=10)])


if __name__ == "__main__":
    unittest.main()
