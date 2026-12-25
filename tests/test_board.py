from contextlib import closing
from http.client import HTTPConnection
import json
from threading import Thread
import unittest

from milfoil.portable import pack, unpack
from milfoil.workbench import API, board_turn, board_view, serve
from test_inquiry import DESIGN, PLOT, Inquiry, answer, checks, send, without_lenses
import test_futures
import test_rerun

MAP = dict(kind="map", title="What sets the level", nodes=[
    dict(name="Inflow", detail="Fills the tank.", related=[1]),
    dict(name="Volume", detail="What the tank holds.", related=[0, 2]),
    dict(name="Outflow", detail="Drains the tank.", related=[1])])
TEXT = dict(kind="text", title="A finding", text="Water returns to the tank.")


def library():
    """Two saved inquiries: a tank with a computed figure, then an open one answered with a map."""
    desk, tank = test_rerun.answered()
    send(desk, "new")
    send(desk, "turn", text="What sets the level?", design=DESIGN)
    with without_lenses():
        return desk, tank["thread"], send(desk, "respond", reply=answer(MAP, TEXT))["thread"]


class Board(unittest.TestCase):
    def test_lists_every_saved_inquiry_newest_first_with_what_each_turn_drew(self):
        desk, tank, levels = library()
        board = board_view(desk)
        self.assertEqual([i["id"] for i in board["inquiries"]], [levels["id"], tank["id"]])
        self.assertEqual((board["open"], board["phase"]), (levels["id"], "ready"))
        drawn = board["inquiries"][1]["turns"][0]
        self.assertEqual(drawn["answer"], {k: tank["turns"][0]["answer"][k] for k in ("title", "insight", "question", "choices")})
        self.assertEqual((drawn["input"], drawn["selected"], drawn["kept"]), ("Can the tank exceed 19 L?", "", 0))
        lead = drawn["lead"]
        self.assertEqual((lead["kind"], lead["cases"], lead["givens"]), ("plot", 1, True))
        receipt = tank["turns"][0]["checks"][0]["response"]["result"]
        rows = receipt["result"]["rows"]
        case = next(iter(receipt["result"]["surfaces"]))
        self.assertEqual(lead["series"][0][-1][1], float(f"{rows[-1]['predictions'][case]['volume']:.5g}"))
        self.assertEqual(board["inquiries"][0]["turns"][0]["lead"], dict(kind="map", nodes=[[1], [0, 2], [1]]))

    def test_thins_many_futures_to_a_fan_that_keeps_its_edges(self):
        desk, state = test_futures.answered()
        lead = board_view(desk)["inquiries"][0]["turns"][0]["lead"]
        receipt = state["thread"]["turns"][0]["checks"][0]["response"]["result"]
        rows, cases = receipt["result"]["rows"], list(receipt["result"]["surfaces"])
        ends = sorted(rows[-1]["predictions"][k]["amplitude_m"] for k in cases)
        self.assertEqual(lead["cases"], len(cases))
        self.assertLessEqual(len(lead["series"]), 8)
        self.assertLessEqual(max(map(len, lead["series"])), 41)
        # The lead case comes first, and the fan still reaches the lowest and highest futures.
        self.assertEqual(lead["series"][0][-1][1], float(f"{rows[-1]['predictions'][cases[0]]['amplitude_m']:.5g}"))
        last = {line[-1][1] for line in lead["series"]}
        self.assertIn(float(f"{ends[0]:.5g}"), last)
        self.assertIn(float(f"{ends[-1]:.5g}"), last)

    def test_keeps_a_summary_until_its_inquiry_is_saved_again(self):
        desk, tank, levels = library()
        first = board_view(desk)["inquiries"]
        again = board_view(desk)["inquiries"]
        self.assertIs(again[1], first[1])
        send(desk, "open", thread=tank["id"])
        send(desk, "keep", kept=dict(turn=0, element=0, fixed=dict(initial=10)))
        after = board_view(desk)["inquiries"]
        self.assertEqual([i["id"] for i in after], [tank["id"], levels["id"]])
        self.assertIsNot(after[0], first[1])
        self.assertEqual(after[0]["turns"][0]["kept"], 1)
        self.assertIs(after[1], first[0])

    def test_shows_a_turn_still_being_answered(self):
        desk, tank, _ = library()
        send(desk, "open", thread=tank["id"])
        send(desk, "turn", text="And with a wider outlet?")
        board = board_view(desk)
        self.assertEqual(board["phase"], "waiting")
        waiting = board["inquiries"][0]["turns"][-1]
        self.assertEqual((waiting["answer"], waiting["lead"], waiting["input"]), (None, None, "And with a wider outlet?"))

    def test_a_file_downloaded_on_the_board_opens_on_the_canvas(self):
        desk, _ = test_rerun.answered()
        state = send(desk, "view", layout=dict(page="board"))
        self.assertEqual(state["layout"]["page"], "board")
        _, view, _ = unpack(pack(state["thread"], state["layout"]))
        self.assertEqual(view["page"], "current")


class Panel(unittest.TestCase):
    def test_draws_the_lead_figure_of_any_saved_turn(self):
        desk, state = test_futures.answered()
        key = state["thread"]["id"]
        send(desk, "new")
        shown = board_turn(desk, f"thread={key}&turn=0")
        self.assertEqual((shown["index"], shown["element"]["kind"]), (0, "plot"))
        self.assertIs(shown["replayed"], bool(state["thread"]["turns"][0].get("replayed")))
        receipt = state["thread"]["turns"][0]["checks"][0]["response"]["result"]
        self.assertEqual(shown["receipt"], receipt)
        self.assertEqual((shown["drawing"]["case"], shown["drawing"]["index"]), (next(iter(receipt["result"]["surfaces"])), 0))
        stiff = board_turn(desk, f"thread={key}&turn=0&case={test_futures.STIFF.replace(' ', '+')}&index=3")["drawing"]
        self.assertEqual((stiff["case"], stiff["index"]), (test_futures.STIFF, 3))
        self.assertIn("error", board_turn(desk, f"thread={key}&turn=0&case=nope")["drawing"])

    def test_refuses_a_turn_that_is_not_saved(self):
        desk, state = test_rerun.answered()
        key = state["thread"]["id"]
        send(desk, "turn", text="And with a wider outlet?")
        for query in (f"thread=nope&turn=0", f"thread={key}&turn=-1", f"thread={key}&turn=x", f"thread={key}",
                      f"thread={key}&turn=1", f"thread={key}&turn=2"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                board_turn(desk, query)

    def test_a_written_answer_shows_the_argument_the_canvas_draws_for_it(self):
        self.enterContext(without_lenses())
        desk = Inquiry()
        send(desk, "turn", text="What is it?", design=DESIGN)
        state = send(desk, "respond", reply=answer(TEXT))
        key, drawn = state["thread"]["id"], state["thread"]["turns"][0]["answer"]["elements"]
        self.assertEqual(board_turn(desk, f"thread={key}&turn=0"), dict(element=drawn[1], index=1, replayed=False))
        self.assertEqual(board_view(desk)["inquiries"][0]["turns"][0]["lead"],
                         dict(kind="visual", form="sequence", basis="conceptual"))


class Forking(unittest.TestCase):
    def test_forks_any_saved_inquiry_and_asks_with_the_choice(self):
        desk, tank, levels = library()
        state = send(desk, "fork", thread=tank["id"], choice=1, layout=dict(page="board", focus=0))
        fork = state["thread"]
        self.assertNotIn(fork["id"], (tank["id"], levels["id"]))
        self.assertEqual(fork["origin"], dict(kind="fork", thread=tank["id"], turn=1, file_id=None))
        self.assertEqual(fork["turns"][0], tank["turns"][0])
        self.assertEqual((fork["turns"][1]["selected"], fork["turns"][1]["input"]), ("Duration", ""))
        self.assertEqual(fork["turns"][1]["previous"], tank["turns"][0]["id"])
        self.assertEqual(fork["phase"], "waiting")
        self.assertEqual((state["layout"]["page"], state["layout"]["focus"]), ("current", None))
        # The inquiry forked from is left as it was saved.
        self.assertEqual(desk.saved_book(tank["id"]), tank)
        send(desk, "respond", reply=checks())
        self.assertEqual(send(desk, "respond", reply=answer(PLOT, discussion=False))["thread"]["phase"], "ready")

    def test_forks_with_a_reply_of_your_own_or_with_nothing_yet(self):
        self.enterContext(without_lenses())
        desk, tank, _ = library()
        mine = send(desk, "fork", thread=tank["id"], text="What if it leaks?", layout=dict(focus=0))["thread"]
        self.assertEqual((mine["turns"][-1]["input"], mine["turns"][-1]["selected"]), ("What if it leaks?", ""))
        send(desk, "respond", reply=answer(TEXT))
        plain = send(desk, "fork", thread=tank["id"], layout=dict(focus=0))["thread"]
        self.assertEqual((len(plain["turns"]), plain["phase"]), (1, "ready"))

    def test_refuses_a_fork_it_cannot_make_without_saving_anything(self):
        desk, tank, levels = library()
        before = board_view(desk)["inquiries"]
        for data in (dict(thread=tank["id"], choice=2, layout=dict(focus=0)), dict(thread=tank["id"], choice=-1),
                     dict(thread="nope", choice=0), dict(thread=tank["id"], layout=dict(focus=1))):
            with self.subTest(data=data), self.assertRaises(ValueError):
                send(desk, "fork", **data)
        self.assertEqual(board_view(desk)["inquiries"], before)
        self.assertEqual(desk.state()["thread"]["id"], levels["id"])

    def test_waits_for_the_open_turn_before_forking(self):
        desk, tank, _ = library()
        send(desk, "turn", text="And what drains it?")
        with self.assertRaisesRegex(ValueError, "Wait for the current turn"):
            send(desk, "fork", thread=tank["id"], choice=0)


class Http(unittest.TestCase):
    def test_serves_the_board_and_the_figure_of_a_turn(self):
        server = self.enterContext(serve(0))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        send(server.inquiry, "turn", text="Can the tank exceed 19 L?", design=DESIGN)
        send(server.inquiry, "respond", reply=checks())
        key = send(server.inquiry, "respond", reply=answer(PLOT, discussion=False))["thread"]["id"]

        def get(path, status=200):
            with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
                conn.request("GET", path)
                response = conn.getresponse()
                body = response.read()
                self.assertEqual(response.status, status, body[:400])
                return json.loads(body)

        board = get(API + "/inquiry/board")
        self.assertEqual([i["id"] for i in board["inquiries"]], [key])
        self.assertEqual(get(API + f"/inquiry/board/turn?thread={key}&turn=0")["element"]["kind"], "plot")
        self.assertEqual(get(API + f"/inquiry/board/turn?thread={key}&turn=7", 400), {"error": "Unknown turn"})


if __name__ == "__main__":
    unittest.main()
