"""Portal boundary tests exercise HTTP, storage and model selection together."""

from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from milfoil.hosted import HOST, PortalServer
from milfoil.inquiry import Reply
from milfoil.workbench import API, INQUIRY, SHARES
from test_inquiry import DESIGN, answer, automatic, checks, prepare, wait_for_answer, without_lenses
from milfoil.portable import replay, unpack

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
        self.assertEqual([p for p in self.home.iterdir() if p.is_dir()], [])
        self.assertTrue(self.call(INQUIRY + "/catalog")["hosted"])

    def test_accounts_preferences_and_threads_are_private_and_durable(self):
        self.enterContext(without_lenses())
        a, b = self.call(), self.call(user="789")
        self.assertNotEqual(a["user"], b["user"])
        change = dict(action="save", revision=a["revision"], changes=dict(
            provider="claude", model="claude-fable-5-2", language="French", instructions="Use SI", theme="light"))
        saved = self.call(body=change)
        self.call(body=change, status=409)
        self.call(body=change, user="789", status=409)
        self.assertEqual(self.call(user="789"), b)
        desk = self.call(INQUIRY)
        self.assertEqual(desk["agent"], "Fable 5.2 · Max")
        self.call(INQUIRY, dict(action="turn", revision=desk["revision"], text="A private question"))
        book = wait_for_answer(self.server.users["123"].inquiry)
        self.assertEqual(book["phase"], "ready")
        self.assertEqual(book["turns"][0]["answer"]["elements"][0]["kind"], "visual")
        provider, model, context = self.providers.turn.call_args.args
        self.assertEqual((provider, model), ("claude", "claude-fable-5-2"))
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

    def test_hosted_research_compiles_and_replays_before_reporting(self):
        self.providers.turn.side_effect = [Reply.model_validate(r) for r in
                                           (prepare(DESIGN), checks(), automatic(discussion=False))]
        revision = self.call(INQUIRY)["revision"]
        self.call(INQUIRY, dict(action="turn", revision=revision, text="Can the tank exceed 19 L?"))
        book = wait_for_answer(self.server.users["123"].inquiry)
        self.assertEqual(book["phase"], "ready", book["error"])
        turn = book["turns"][0]
        self.assertTrue(turn["replayed"])
        self.assertEqual(turn["answer"]["elements"][0]["kind"], "plot")
        self.assertIn("counterexample", self.providers.turn.call_args.args[2]["checks"][0]["result_excerpt"])
        saved, _, _ = unpack(self.call(INQUIRY + "/file"))
        self.assertTrue(replay(saved)[0]["matched"])
        events = self.call(INQUIRY + "/events")["events"]
        self.assertEqual(events[0]["route"], "hosted")
        self.assertEqual(events[-1]["receipt_ids"], [turn["checks"][0]["receipt_id"]])
        self.assertNotIn(turn["input"], json.dumps(events))
        self.assertEqual(self.call(INQUIRY + "/events", user="789")["events"], [])

    def test_model_defaults_and_supported_efforts(self):
        self.enterContext(without_lenses())
        state = self.call()
        self.assertEqual(state["models"], {"codex": ["gpt-6.3-astra", "gpt-6.2-sol"],
                                           "claude": ["claude-opus-5-5", "claude-fable-5-2"]})
        self.assertEqual((state["model"], state["effort"]), ("gpt-6.3-astra", "ultra"))
        for changes in (dict(model=""), dict(model="gpt-6-luna"), dict(model="claude-opus-5-5"),
                        dict(provider="claude", model="sonnet"), dict(provider="claude", model="haiku"),
                        dict(model="other"), dict(effort="unknown"), dict(provider="claude",effort="ultra")):
            self.call(body=dict(action="save", revision=state["revision"], changes=changes), status=400)
        self.assertEqual(self.call(), state)
        for changes, expected in ((dict(model="gpt-6.2-sol"), "gpt-6.2-sol"),
                                  (dict(provider="claude"), "claude-opus-5-5"),
                                  (dict(model="claude-fable-5-2"), "claude-fable-5-2"),
                                  (dict(provider="codex"), "gpt-6.3-astra")):
            state = self.call(body=dict(action="save", revision=state["revision"], changes=changes))
            self.assertEqual(state["model"], expected)
            self.assertEqual(state["effort"], "ultra" if expected == "gpt-6.3-astra" else "max")
            self.assertEqual(self.call(INQUIRY)["agent"], state["model_options"][expected]["label"])
        state = self.call(body=dict(action="save", revision=state["revision"], changes=dict(effort="low")))
        self.assertEqual(self.call(INQUIRY)["agent"], "GPT-6.3 Astra · Low")
        self.server.shutdown()
        self.server.server_close()
        self.start()
        self.assertEqual(self.call()["effort"], "low")
        self.assertEqual(self.call(user="789")["effort"], "ultra")
        self.call(INQUIRY, dict(action="turn", revision=self.call(INQUIRY)["revision"], text="Test"))
        wait_for_answer(self.server.users["123"].inquiry)
        self.assertEqual(self.providers.turn.call_args.kwargs["effort"], "low")

    def test_old_settings_keep_the_provider_and_other_preferences(self):
        for i, (provider, old, selected) in enumerate((
                ("codex", "", "gpt-6.3-astra"), ("codex", "gpt-5.6-luna", "gpt-6.3-astra"),
                ("codex", "gpt-6.2-sol", "gpt-6.2-sol"), ("claude", "", "claude-opus-5-5"),
                ("claude", "opus", "claude-opus-5-5"), ("claude", "sonnet", "claude-opus-5-5"),
                ("claude", "haiku", "claude-opus-5-5"), ("claude", "fable", "claude-fable-5-2"),
                ("claude", "claude-fable-5-1", "claude-fable-5-2")), start=100):
            folder = self.home / str(i)
            folder.mkdir()
            settings = folder / "settings.json"
            original = json.dumps(dict(provider=provider, model=old, language="French", theme="light"))
            settings.write_text(original)
            result = self.call(user=str(i))
            self.assertEqual((result["provider"], result["model"]), (provider, selected))
            self.assertEqual((result["language"], result["theme"]), ("French", "light"))
            self.assertEqual(settings.read_text(), original)

    def test_an_effort_the_model_no_longer_offers_falls_back_to_its_default(self):
        for i, (model, effort, selected) in enumerate((("claude-opus-5-5", "ultra", "claude-opus-5-5"),
                                                       ("sonnet", "ultra", "claude-opus-5-5")), start=200):
            folder = self.home / str(i)
            folder.mkdir()
            settings = folder / "settings.json"
            original = json.dumps(dict(provider="claude", model=model, effort=effort, theme="light"))
            settings.write_text(original)
            result = self.call(user=str(i))
            self.assertEqual((result["model"], result["effort"], result["theme"]), (selected, "max", "light"))
            self.assertEqual(settings.read_text(), original)

    def test_cancel_discards_a_late_answer_and_keeps_private_events_across_restart(self):
        self.enterContext(without_lenses())
        started = Event()
        def delayed(*args, activity, **kwargs):
            activity.report("reasoning")
            started.set()
            activity.stopping.wait(5)
            return Reply.model_validate(answer())

        self.providers.turn.side_effect = delayed
        url = INQUIRY + "/events"
        state = self.call(INQUIRY, dict(action="turn", revision=self.call(INQUIRY)["revision"],
                                        text="Private test question"))
        desk = self.server.users["123"].inquiry
        self.assertTrue(started.wait(3))
        live = self.call(INQUIRY + "/progress")
        self.assertEqual(live["progress"]["status"], "reasoning")
        self.assertEqual(live["revision"], state["revision"])
        self.call(INQUIRY, dict(action="cancel", revision="old"), status=409)
        self.call(INQUIRY, dict(action="cancel", revision=live["revision"]))
        stopped = wait_for_answer(desk)
        self.assertEqual(stopped["phase"], "interrupted")
        self.assertIsNone(stopped["turns"][-1]["answer"])
        self.assertIsNone(self.call(INQUIRY + "/progress")["progress"])
        self.providers.turn.side_effect = None
        self.call(INQUIRY, dict(action="retry", revision=self.call(INQUIRY)["revision"]))
        self.assertEqual(wait_for_answer(desk)["phase"], "ready")
        entries = self.call(url)["events"]
        self.assertEqual([e["status"] for e in entries],
                         ["turn","reasoning","cancelling","cancelled","retry","validating","ready"])
        self.assertEqual(entries[0]["attempt"], live["progress"]["attempt"])
        self.assertNotEqual(entries[0]["attempt"], entries[-1]["attempt"])
        self.assertEqual(entries[0]["effort"], "ultra")
        self.assertEqual(self.call(url,user="789")["events"], [])
        self.assertNotIn("Private test question", json.dumps(entries))
        self.assertNotIn(entries[0]["attempt"], json.dumps(self.call(INQUIRY + "/file")))
        self.server.shutdown()
        self.server.server_close()
        self.start()
        self.assertEqual(self.call(url)["events"], entries)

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

    def directory(self):
        path = self.home / "members.json"
        path.write_text(json.dumps({"123": "alice", "789": "bob", "456": "eve"}))
        return path

    def turn(self, text, user="123"):
        self.enterContext(without_lenses())
        state = self.call(INQUIRY, user=user)
        self.call(INQUIRY, dict(action="turn", revision=state["revision"], text=text), user=user)
        self.assertEqual(wait_for_answer(self.server.users[user].inquiry)["phase"], "ready")
        return self.call(INQUIRY, user=user)

    def test_share_is_explicit_recipient_only_and_forks_are_independent(self):
        from milfoil.portable import unpack
        self.directory()
        self.assertTrue(self.call(INQUIRY + "/catalog")["sharing"])
        self.assertEqual(self.call(SHARES)["members"], [{"id": "789", "login": "bob"}, {"id": "456", "login": "eve"}])
        self.call(body=dict(action="save", revision=self.call()["revision"], changes={"instructions": "private text"}))
        with_files = answer()
        with_files["answer"]["files"] = [dict(path="demo.py", content="print(42)")]
        self.providers.turn.return_value = Reply.model_validate(with_files)
        self.turn("A question")
        second = self.turn("Second turn")
        self.assertFalse(self.call(SHARES, user="789")["received"])
        body = dict(action="share", revision=second["revision"], recipient="789", thread=second["thread"]["id"])
        result = self.call(SHARES, body)
        self.assertEqual(result, self.call(SHARES, body))
        self.assertEqual(self.call(INQUIRY), second)
        item, = result["sent"]
        self.assertEqual(item["turns"], 2)
        key = item["id"]
        self.assertEqual(self.call(SHARES, user="789")["received"], [item])
        self.assertEqual(self.call(SHARES, user="456")["received"], [])
        endpoint = SHARES + "/" + key
        for other in ("456", "123", "999"):
            self.call(endpoint, user=other, status=404)
        self.call(SHARES, dict(action="revoke", id=key), user="789", status=404)
        source = self.turn("This stays private")
        self.server.shutdown()
        self.server.server_close()
        self.start()
        self.providers.turn.reset_mock()
        preview = self.call(endpoint, user="789")
        self.assertEqual(preview["thread"], second["thread"])
        self.assertNotIn("private text", json.dumps(preview))
        self.assertNotIn("This stays private", json.dumps(preview))
        target = self.call(INQUIRY, user="789")
        self.assertFalse(target["library"])
        fork = dict(action="fork", revision=target["revision"], id=key, turn=1)
        self.call(SHARES, fork | {"revision": self.call(INQUIRY, user="456")["revision"]}, user="456", status=404)
        for turn in (0, 3, 1.5, True):
            self.call(SHARES, fork | {"turn": turn}, user="789", status=400)
        child = self.call(SHARES, fork, user="789")
        self.call(SHARES, fork, user="789", status=409)
        self.assertEqual(child["thread"]["turns"], second["thread"]["turns"][:1])
        self.assertEqual(child["thread"]["origin"]["shared_by"], "alice")
        self.assertEqual(child["thread"]["origin"]["turn"], 1)
        self.assertNotEqual(child["thread"]["id"], second["thread"]["id"])
        self.assertEqual(child["thread"]["turns"][0]["answer"]["files"][0]["path"], "demo.py")
        self.assertEqual(unpack(self.call(INQUIRY + "/file", user="789"))[0], child["thread"])
        self.providers.turn.assert_not_called()
        self.call(SHARES, dict(action="revoke",id=key))
        self.call(endpoint, user="789", status=404)
        self.assertEqual(self.call(SHARES, user="789")["received"], [])
        self.call(SHARES, fork | {"revision": child["revision"]}, user="789", status=404)
        private = self.turn("My own continuation", user="789")
        self.assertEqual(len(private["thread"]["turns"]), 2)
        self.assertEqual(self.call(INQUIRY)["thread"], source["thread"])
        self.assertNotIn("My own continuation", json.dumps(self.call(INQUIRY)))
        self.assertEqual(len(self.call(INQUIRY,user="789")["library"]),1)

    def test_deleting_an_inquiry_withdraws_its_snapshots_but_never_the_forks_made_from_them(self):
        self.directory()

        def share(state, recipient):
            return self.call(SHARES, dict(action="share", revision=state["revision"], recipient=recipient,
                                          thread=state["thread"]["id"]))

        first = self.turn("A question")
        for recipient in ("789", "456"):
            share(first, recipient)
        snapshot, = self.call(SHARES, user="789")["received"]
        target = self.call(INQUIRY, user="789")
        child = self.call(SHARES, dict(action="fork", revision=target["revision"], id=snapshot["id"], turn=1), user="789")
        self.call(INQUIRY, dict(action="new", revision=self.call(INQUIRY)["revision"]))
        second = self.turn("Another question")
        share(second, "789")
        delete = dict(action="delete", thread=first["thread"]["id"])
        self.call(INQUIRY, delete | {"revision": self.call(INQUIRY, user="789")["revision"]}, user="789", status=400)
        self.assertEqual(len(self.call(SHARES)["sent"]), 3)
        self.call(INQUIRY, delete | {"revision": self.call(INQUIRY)["revision"]})
        kept = [second["thread"]["id"]]
        self.assertEqual([item["thread"] for item in self.call(SHARES)["sent"]], kept)
        self.assertEqual([item["thread"] for item in self.call(SHARES, user="789")["received"]], kept)
        self.assertEqual(self.call(SHARES, user="456")["received"], [])
        self.call(SHARES + "/" + snapshot["id"], user="789", status=404)
        self.assertEqual(self.call(INQUIRY, user="789")["thread"], child["thread"])

    def test_damaged_snapshot_is_unavailable_for_preview_and_fork(self):
        self.directory()
        source = self.turn("Shared question")
        item, = self.call(SHARES, dict(action="share", revision=source["revision"],
                                       recipient="789", thread=source["thread"]["id"]))["sent"]
        recipient = self.call(INQUIRY, user="789")
        fork = dict(action="fork", revision=recipient["revision"], id=item["id"], turn=1)
        missing = self.call(SHARES + "/missing", user="789", status=404)
        db = self.server.shares.db
        for document in ("{", "{}"):
            with self.subTest(document=document):
                with db:
                    db.execute("UPDATE shares SET document=? WHERE id=?", (document, item["id"]))
                self.assertEqual(self.call(SHARES + "/" + item["id"], user="789", status=404), missing)
                self.assertEqual(self.call(SHARES, fork, user="789", status=404), missing)
                self.assertEqual(self.call(INQUIRY, user="789"), recipient)

    def test_sharing_requires_the_configured_member_and_exact_active_thread(self):
        self.assertFalse(self.call(INQUIRY + "/catalog")["sharing"])
        self.call(SHARES, status=404)
        path = self.directory()
        empty = self.call(INQUIRY)
        def share(state):
            return dict(action="share", revision=state["revision"], recipient="789",thread=state["thread"]["id"])
        self.call(SHARES, share(empty),status=400)
        state = self.turn("Private session")
        self.call(SHARES, share(empty),status=409)
        self.call(SHARES, share(state) | {"thread":"unknown"},status=409)
        for uid in ("123","999","bob",789,None):
            self.call(SHARES, share(state) | {"recipient":uid},status=404)
        self.call(SHARES, share(state) | {"sender":"456"},status=400)
        self.assertFalse(self.call(SHARES)["sent"])
        finished = self.call(INQUIRY,dict(action="finish",revision=state["revision"]))
        item, = self.call(SHARES,share(finished))["sent"]
        path.write_text('{"123":"alice","999":"bob"}')
        self.call(SHARES + "/" + item["id"],user="789",status=404)
        self.call(SHARES + "/" + item["id"],user="999",status=404)
        self.assertFalse(self.call(SHARES,user="999")["received"])
        self.directory()
        fork = dict(action="fork",revision=self.call(INQUIRY,user="789")["revision"],id=item["id"],turn=1)
        child = self.call(SHARES,fork,user="789")
        self.assertEqual(child["thread"]["phase"],"ready")
        self.assertEqual(self.call(INQUIRY)["thread"]["phase"],"finished")

    def test_github_binding_is_private_per_member_and_survives_restart(self):
        from test_repository import NAME, REPO
        from test_thread_sync import wait_for

        endpoint = SETTINGS + "/repository"
        token = "github_pat_mock_secret"
        state = self.call(endpoint)
        self.assertEqual(state["scopes"], {"workbench": None})
        check = dict(revision=state["revision"], scope="workbench", action="check", name=NAME, token=token)
        with patch("milfoil.repository.client") as client, patch("milfoil.repository._api") as local, \
                patch("milfoil.repository.publish", return_value="abc") as push:
            api = client.return_value
            api.side_effect = [dict(id=789), dict(id=123), REPO, REPO]
            self.call(endpoint, check | {"scope": "chats"}, status=400)
            self.call(endpoint, check, status=400)
            preview = self.call(endpoint, check)
            connect = dict(revision=state["revision"], scope="workbench", action="connect",
                           confirmation=preview["confirmation"], token=token)
            self.call(endpoint, connect, user="789", status=400)
            settings = self.call(endpoint, connect)
            wait_for(self.server.workspace("123").inquiry, "synced")
            push.assert_called_once()
            self.assertEqual(settings["scopes"]["workbench"]["name"], NAME)
            self.assertIsNone(self.call(endpoint, user="789")["scopes"]["workbench"])
            self.assertNotIn(token, json.dumps([preview, settings, self.call(), self.call(INQUIRY)]))
            file = self.home / "123/github.json"
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.server.shutdown()
            self.server.server_close()
            self.start()
            restored = self.call(endpoint)
            wait_for(self.server.workspace("123").inquiry, "synced")
            self.assertEqual(push.call_count, 2)
            client.assert_called_with(token)
            self.call(endpoint, dict(revision=restored["revision"], action="disconnect", scope="workbench", name=NAME))
            self.assertFalse(file.exists())
            local.assert_not_called()
