"""Automatic research can inspect public data before a separate solver batch."""

from contextlib import closing
from copy import deepcopy
import json
import socket
import unittest
from unittest.mock import MagicMock, patch

from milfoil.inquiry import Inquiry, codex_turn, parse_reply
from milfoil.portable import pack, replay, unpack
from milfoil.public_data import _public_socket, fetch
from test_inquiry import DESIGN, automatic, checks, codex_calls, fake_codex, send, wait_for_answer


URL = "https://data.example/levels.csv"
READ = dict(fetch=[URL], checks=[], answer=None)


def response(*chunks, redirect=None):
    reply = MagicMock()
    reply.__aenter__.return_value = reply
    reply.status = 302 if redirect else 200
    reply.headers = {"Location": redirect} if redirect else {}
    reply.content.iter_chunked.return_value.__aiter__.return_value = chunks
    return reply


class PublicDataTests(unittest.TestCase):
    def test_only_public_socket_destinations(self):
        for host in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "100.64.0.1", "224.0.0.1",
                     "::1", "fd00::1", "fe80::a", "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::"):
            with self.subTest(host=host), self.assertRaises(OSError):
                _public_socket((socket.AF_INET6 if ":" in host else socket.AF_INET,
                                socket.SOCK_STREAM, 0, "", (host, 443)))
        with _public_socket((socket.AF_INET, socket.SOCK_STREAM, 0, "", ("1.1.1.1", 443))) as sock:
            self.assertEqual(sock.family, socket.AF_INET)

    @patch("aiohttp.ClientSession.get")
    def test_public_urls_only_including_redirects(self, get):
        for unsafe in ("file:///data", "http://example.org", "https://example.org:8080",
                       "https://user:secret@example.org", URL + "?access_token=secret"):
            with self.subTest(unsafe=unsafe):
                get.reset_mock()
                get.return_value = response(redirect=unsafe)
                blocked, redirected = fetch([unsafe, URL])
                self.assertTrue(blocked["error"] and redirected["error"])
                self.assertNotIn("secret", str([blocked, redirected]))
                get.assert_called_once()
                self.assertFalse(get.call_args.kwargs["allow_redirects"])

    @patch("aiohttp.ClientSession.get")
    def test_partial_utf8_preview_and_binary_failure(self, get):
        get.side_effect = [response(redirect="/data"), response(b"x" * 32767, "ä".encode()),
                           response(b"\0binary"), TimeoutError()]
        preview, binary, timeout = fetch([URL, URL, URL])
        self.assertEqual(preview["url"], "https://data.example/data")
        self.assertEqual(preview["text"], "x" * 32767)
        self.assertTrue(preview["truncated"])
        self.assertTrue(binary["error"] and timeout["error"])
        self.assertFalse(binary["text"] or timeout["text"])

    @patch("milfoil.inquiry.fetch")
    def test_no_fetch_from_attached_or_mixed_replies_or_over_budget(self, read):
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="Find the data", design=DESIGN)
        with self.assertRaises(ValueError):
            send(desk, "respond", reply=READ)
        for raw in (READ | checks(), READ | dict(fetch=[URL] * 5)):
            with self.assertRaises(ValueError):
                desk._respond(parse_reply(raw, {}))
        read.assert_not_called()

    @patch("aiohttp.ClientSession.get")
    def test_read_retry_calculate_and_replay_offline(self, get):
        get.return_value = response(b"initial\n", b"11\n")
        batch = checks()
        check, = batch["checks"]
        request = json.loads(check["request_json"])
        request["document"]["fixed"]["initial"] = 11  # The value the agent reads from the source.
        # The chosen solver's bound is written again for that value, never excused.
        request["document"]["claims"][0]["parameters"]["interval"]["expression"][1] = 11
        check["request_json"] = json.dumps(request)
        concluded = automatic(discussion=False)
        concluded["answer"]["findings"] = [dict(check=0, reading=None, statement=(
            "From the 11 L the source reports, the tank ends at 15 to 19 L for inflows of 3 to 4 L/s, and Interval "
            "confirms it stays at or below 19 L over that range."))]
        home = fake_codex(self, dict(reply=READ), dict(exit=1), dict(reply=batch), dict(reply=concluded))
        desk = Inquiry(responder=codex_turn)
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="Check reservoir capacity", design=DESIGN)
        self.assertEqual(wait_for_answer(desk)["phase"], "interrupted")
        send(desk, "retry")
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        calls = codex_calls(home)
        for call in calls:
            self.assertIn('web_search="live"', call["args"])
            self.assertIn("shell_tool", call["args"])
            self.assertIn("mcp_servers={}", call["args"])
            self.assertIn("fetch", call["schema"]["required"])
        prompts = [json.loads(call["prompt"].splitlines()[-1]) for call in calls]
        self.assertEqual([(bool(p["sources"]), bool(p["checks"])) for p in prompts],
                         [(False, False), (True, False), (True, False), (True, True)])
        self.assertEqual(prompts[2]["sources"][0]["text"].splitlines()[1], "11")
        thread = unpack(pack(book, desk.layout))[0]
        turn, = thread["turns"]
        self.assertEqual(turn["sources"], prompts[-1]["sources"])
        self.assertEqual(turn["sources"][0]["url"], URL)
        self.assertEqual(turn["checks"][0]["request"]["document"]["fixed"]["initial"], 11)
        self.assertTrue(replay(thread)[0]["matched"])
        altered = deepcopy(thread)
        altered["turns"][0]["sources"][0]["text"] = "initial\n14\n"
        with self.assertRaises(ValueError):
            unpack(altered)
        get.assert_called_once()
