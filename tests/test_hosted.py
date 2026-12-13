"""Portal boundary tests exercise HTTP, storage and model selection together."""

from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from milfoil.hosted import HOST, PortalServer
from milfoil.inquiry import Reply
from milfoil.workbench import API, INQUIRY
from test_inquiry import answer, wait_for_answer

SETTINGS = API + "/settings"


class HostedTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.providers = self.enterContext(patch("milfoil.hosted.Providers")).return_value
        self.providers.login.return_value = None
        self.providers.accounts.return_value = {"codex": {"connected": True}, "claude": {"connected": True}}
        self.providers.turn.return_value = Reply.model_validate(answer())
        self.start()

    def start(self):
        self.server = PortalServer(("127.0.0.1", 0), self.home)
        Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, endpoint=SETTINGS, body=None, user="123", status=200, **extra):
        client = HTTPConnection(*self.server.server_address, timeout=10)
        self.addCleanup(client.close)
        client.putrequest("GET" if body is None else "POST", endpoint, skip_host=True)
        for key, value in ({"Host": HOST, "X-Portal-User-ID": user, "Origin": "https://" + HOST} | extra).items():
            if value is not None:
                for v in value if isinstance(value, tuple) else (value,):
                    client.putheader(key, v)
        data = json.dumps(body).encode() if body is not None else None
        if data:
            client.putheader("Content-Type", "application/json")
            client.putheader("Content-Length", str(len(data)))
        client.endheaders(data)
        response = client.getresponse()
        self.assertEqual(response.status, status)
        self.assertEqual(response.getheader("Cache-Control"), "no-store")
        return json.load(response)

    def test_only_the_trusted_identity_selects_storage(self):
        for identity in (None, "0", "012", "1.5", "1/2", "one", ("11", "22"), "8" * 21):
            self.call(user=identity, status=403)
        self.call(Host="other.autonom.io", status=403)
        self.call(Origin="https://other.autonom.io", status=403)
        self.call(body={}, status=403, **{"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(list(self.home.iterdir()), [])
        self.assertTrue(self.call(INQUIRY + "/catalog")["hosted"])

    def test_accounts_preferences_and_threads_are_private_and_durable(self):
        a, b = self.call(), self.call(user="789")
        self.assertNotEqual(a["user"], b["user"])
        change = dict(action="save", revision=a["revision"], changes=dict(
            provider="claude", model="sonnet", language="French", instructions="Use SI", theme="light"))
        saved = self.call(body=change)
        self.call(body=change, status=409)
        self.call(body=change, user="789", status=409)
        self.assertEqual(self.call(user="789"), b)
        desk = self.call(INQUIRY)
        self.assertEqual(desk["agent"], "sonnet")
        self.call(INQUIRY, dict(action="turn", revision=desk["revision"], text="A private question"))
        book = wait_for_answer(self.server.users["123"].inquiry)
        self.assertEqual(book["phase"], "ready")
        self.assertEqual(book["turns"][0]["answer"]["elements"][0]["kind"], "visual")
        provider, model, context = self.providers.turn.call_args.args
        self.assertEqual((provider, model), ("claude", "sonnet"))
        self.assertEqual(context["researcher_preferences"], {"language": "French", "instructions": "Use SI"})
        self.assertNotIn("Use SI", json.dumps(self.call(INQUIRY + "/file")))
        other = self.call(INQUIRY, user="789")
        self.assertEqual(other["library"], [])
        self.call(INQUIRY, dict(action="open", thread=book["id"], revision=other["revision"]), user="789", status=400)
        self.server.shutdown()
        self.server.server_close()
        self.start()
        self.assertEqual(self.call()["instructions"], saved["instructions"])
        self.assertEqual(self.call(INQUIRY)["layout"]["theme"], "light")
        self.assertEqual(self.call(INQUIRY)["thread"], book)
        self.assertFalse(self.call(INQUIRY, user="789")["library"])

    def test_credentials_never_become_an_inquiry_or_setting(self):
        secret = "dummy-private-value"
        for changes in (dict(model="--flag"), dict(model="../home"), dict(instructions="."*4001),
                        dict(api_key=secret), dict(language=2), dict(provider="foo")):
            result = self.call(body=dict(action="save", revision=self.call()["revision"], changes=changes), status=400)
            self.assertNotIn(secret, json.dumps(result))
        result = self.call(body=dict(action="key", provider="codex", revision=self.call()["revision"], value=secret))
        self.providers.key.assert_called_once_with("codex", secret)
        self.assertNotIn(secret, json.dumps([result, self.call(INQUIRY), self.call(user="789")]))
        self.providers.key.side_effect = ValueError(secret)
        error = self.call(body=dict(action="key", provider="codex", revision=result["revision"], value=secret), status=400)
        self.assertNotIn(secret, json.dumps(error))
