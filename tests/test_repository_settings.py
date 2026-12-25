"""A repository can only be bound from a confirmed, private settings flow."""

from contextlib import closing, redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from milfoil import chat, repository
from milfoil.inquiry import Reply
from milfoil.sync import chat_database, pin_path
from milfoil.workbench import REPOSITORIES, serve
from test_inquiry import answer, without_lenses
from test_repository import NAME, REPO
from test_thread_sync import wait_for


class RepositorySettingsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("pathlib.Path.home", return_value=self.home))
        self.path = self.home / "desk.sqlite"
        self.api = self.enterContext(patch("milfoil.repository._api"))
        self.api.return_value = REPO
        self.push = self.enterContext(patch("milfoil.repository.publish", return_value="abc"))
        self.server = self.enterContext(serve(0, database=self.path))
        thread = Thread(target=self.server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.revision = self.call()["revision"]

    def call(self, action=None, scope="chats", status=200, **values):
        with closing(HTTPConnection(*self.server.server_address, timeout=5)) as conn:
            body = json.dumps(dict(revision=self.revision, action=action, scope=scope, **values)) if action else None
            conn.request("POST" if body else "GET", REPOSITORIES, body, {"Content-Type": "application/json"})
            result = conn.getresponse()
            data = json.loads(result.read())
            self.assertEqual(result.status, status, data)
            if "revision" in data:
                self.revision = data["revision"]
            return data

    def turn(self, thread):
        with patch("sys.stdin", StringIO("Question")), redirect_stdout(StringIO()) as out, \
                patch("milfoil.chat.codex_turn", return_value=Reply.model_validate(answer())):
            chat.main(["--thread", thread])
            return json.loads(out.getvalue())

    def test_chat_opt_in_backfill_new_turn_and_disconnect(self):
        self.turn("one")
        self.turn("two")
        self.push.assert_not_called()
        preview = self.call("check", name=NAME)
        self.assertFalse(preview["create"])
        self.assertFalse(pin_path(chat_database()).exists())
        self.push.assert_not_called()
        self.call("connect", confirmation=preview["confirmation"])
        wait_for(self.server.repositories.chats, "synced")
        self.assertFalse(pin_path(self.path).exists())
        self.assertEqual(len(self.push.call_args.args[2]), 2)
        self.push.reset_mock()
        self.turn("one")
        self.push.assert_called_once()
        folder, = self.push.call_args.args[2].values()
        state = json.loads(folder["research-state.json"])
        book = json.loads(folder["inquiry.milfoil"])["thread"]
        self.assertEqual(len(book["turns"]), 2)
        self.assertEqual(state["research_state"]["provenance"]["revision"], book["turns"][-1]["id"])
        self.assertIn("research-state.json", json.loads(folder["manifest.json"])["files"])
        self.push.side_effect = RuntimeError("offline")
        with redirect_stderr(StringIO()) as err:
            self.assertIn("insight", self.turn("three"))
        self.assertIn("Saved locally", err.getvalue())
        self.call("disconnect", name=NAME)
        self.assertFalse(pin_path(chat_database()).exists())
        self.push.reset_mock()
        self.turn("three")
        self.push.assert_not_called()

    def test_only_confirmed_missing_repository_is_created_privately(self):
        missing = repository.NotFound()
        self.api.side_effect = [missing, missing, dict(login="user"), dict(id=17, private=True), REPO]
        preview = self.call("check", "workbench", name=NAME)
        self.assertTrue(preview["create"])
        self.api.assert_called_once_with("repos/" + NAME)
        self.push.assert_not_called()
        self.call("create", "workbench", confirmation=preview["confirmation"])
        wait_for(self.server.inquiry, "synced")
        self.api.assert_any_call("orgs/research/repos", "POST", name="desk", private=True, auto_init=True)
        self.assertEqual(self.server.inquiry.repository()["name"], NAME)
        self.assertFalse(pin_path(chat_database()).exists())
        self.call("disconnect", "workbench", name=NAME)
        self.assertIsNone(self.server.inquiry.repository())

    def test_no_creation_on_permission_failure_stale_decision_or_race(self):
        self.api.side_effect = [RuntimeError("Offline"), REPO | {"private": False},
                                REPO | {"permissions": {"push": False}}, repository.NotFound(), REPO,
                                REPO, REPO | {"id": 18}]
        for _ in range(3):
            self.call("check", name=NAME, status=400)
        preview = self.call("check", name=NAME)
        self.call("create", confirmation=preview["confirmation"], status=400)
        preview = self.call("check", name=NAME)
        self.call("connect", confirmation=preview["confirmation"], status=400)
        self.assertTrue(all(call.args == ("repos/" + NAME,) for call in self.api.call_args_list))
        self.assertFalse(pin_path(chat_database()).exists())
        self.push.assert_not_called()

    def test_confirmation_is_single_use_and_bound_to_scope_and_action(self):
        for action, scope in [("create", "chats"), ("connect", "workbench")]:
            preview = self.call("check", name=NAME)
            self.call(action, scope, confirmation=preview["confirmation"], status=400)
            self.call("connect", confirmation=preview["confirmation"], status=400)
        self.push.assert_not_called()
