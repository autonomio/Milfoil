"""Integration boundaries for a local desk, generated files and its private mirror."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from test_inquiry import DISCUSSION, without_lenses
from milfoil.artifacts import build_folder
from milfoil.inquiry import Inquiry, context_for
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.sync import connect
from milfoil.workbench import INQUIRY, _read_saved, inquiry_view, serve, verify_main


def send(desk, action, **data):
    return desk.update(dict(action=action, revision=desk.revision, **data))


def answer(desk, code=None, elements=None, *, legacy=False):
    files = [dict(path="src/main.py", content=code)] if code else []
    reply = dict(title="Finding", insight="Summary", elements=elements or [], files=files,
                 question="What next?", choices=["Test", "Revise"], reasons=["It tests the finding.", "It revises the model."],
                 proposal=desk.book["design"],
                 context="Test data")
    if legacy:
        del reply["files"]
    return send(desk, "respond", reply=dict(checks=[], no_run=DISCUSSION, answer=reply))


def wait_for(desk, status):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        if desk.repository()["status"] == status:
            return desk.repository()
        sleep(.01)
    raise AssertionError(desk.repository())


class ThreadTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("pathlib.Path.home", return_value=self.home))
        self.path = self.home / "desk.sqlite"
        self.desk = Inquiry(self.path)
        self.enterContext(closing(self.desk.db))
        send(self.desk, "turn", text="What can we learn?")
        answer(self.desk, "x = 0\r\n")

    def test_nested_forks_keep_only_ancestral_files_and_link_to_the_first_step(self):
        desk = self.desk
        send(desk, "turn", text="Try another value")
        main = answer(desk, "x = 2\n")["thread"]
        send(desk, "view", layout={"page": "path"})
        branch = send(desk, "fork", layout={"focus": 0})
        self.assertEqual(branch["library"][0]["first_step"], "")
        self.assertEqual(branch["thread"]["turns"], main["turns"][:1])
        send(desk, "turn", choice=1, text="Use three")
        self.assertEqual(context_for(desk.book)["research_state"]["files"], [
            dict(turn=1, path="src/main.py", content="x = 0\r\n")])
        child = answer(desk, "x = 3\n")["thread"]
        grandchild = send(desk, "fork", layout={"focus": 1})["thread"]
        self.assertEqual(grandchild["origin"]["thread"], child["id"])
        send(desk, "turn", text="Investigate further")
        self.assertEqual(context_for(desk.book)["research_state"]["files"][0]["content"], "x = 3\n")
        answer(desk)
        state = send(desk, "open", thread=child["id"], layout={"page": "path", "focus": 1})
        self.assertEqual(state["layout"]["page"], "path")
        self.assertEqual(state["layout"]["focus"], 1)
        self.assertEqual(state["thread"], child)
        entries = {item["id"]: item for item in state["library"]}
        self.assertEqual(entries[child["id"]]["first_step"], "Revise · Use three")
        self.assertEqual(entries[grandchild["id"]]["first_step"], "Investigate further")
        self.assertEqual(send(desk, "open", thread=main["id"])["thread"], main)
        with self.assertRaises(ValueError):
            send(desk, "open", thread=child["id"], layout={"focus": 7})
        self.assertEqual(desk.book, main)

    def test_folder_round_trip_and_code_integrity(self):
        desk = self.desk
        send(desk, "turn", text="Code in an older response")
        passage = dict(kind="text", title="Code", text="def example():\n    return 42")
        answer(desk, elements=[passage], legacy=True)
        data = pack(desk.book, desk.layout)
        self.assertEqual(inquiry_view(desk.state())["artifacts"]["1"][0]["content"], passage["text"])
        for path, content in build_folder(data).items():
            file = self.home / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
        self.assertEqual(_read_saved(self.home), data)
        with redirect_stdout(StringIO()):
            self.assertEqual(verify_main([str(self.home)]), 0)
        (self.home / "turns/0001/files/src/main.py").write_text("x = 4")
        with self.assertRaisesRegex(ValueError, "integrity"):
            _read_saved(self.home)
        data["thread"]["turns"][0]["answer"]["files"][0]["content"] = "x = 5"
        with self.assertRaisesRegex(ValueError, "integrity"):
            unpack(data["thread"])

    def test_empty_files_skip_inference_and_old_folder_bytes_remain_verifiable(self):
        desk = self.desk
        send(desk, "turn", text="Show an example only")
        passage = dict(kind="text", title="Example", text="def example():\n    return 42")
        answer(desk, elements=[passage])
        data = pack(desk.book, desk.layout)
        path = "turns/0002/files/generated.py"
        self.assertNotIn(path, build_folder(data))
        self.assertEqual(inquiry_view(desk.state())["artifacts"], {})
        send(desk, "turn", text="Continue")
        self.assertEqual([item["path"] for item in context_for(desk.book)["research_state"]["files"]], ["src/main.py"])
        data["milfoil_version"] = "0.1.0.dev7"
        data["file_id"] = digest({k: v for k, v in data.items() if k != "file_id"})
        old = build_folder(data, legacy=True)
        self.assertNotIn("research-state.json", old)
        self.assertEqual(old[path], passage["text"].encode())
        for name, content in old.items():
            file = self.home / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
        self.assertEqual(_read_saved(self.home), data)

    def test_simultaneous_first_connections_read_the_same_complete_pin(self):
        barrier = Barrier(2, timeout=5)

        def resolve(name):
            barrier.wait()
            return 123

        other = Inquiry(self.path)
        self.enterContext(closing(other.db))
        with patch("milfoil.repository.resolve", side_effect=resolve), patch("milfoil.sync.Mirror.start"):
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [pool.submit(connect, desk, self.path, "example/private") for desk in (self.desk, other)]
                for task in tasks:
                    task.result()
            for desk in (self.desk, other):
                self.assertEqual((desk.mirror.name, desk.mirror.repo_id), ("example/private", 123))
            self.assertEqual(len(list((self.home / ".local/share/milfoil/repositories").iterdir())), 1)

    def test_private_binding_recovers_offline_saves_on_restart(self):
        desk = self.desk
        with patch("milfoil.repository.resolve", return_value=123) as resolve, \
                patch("milfoil.repository.publish", side_effect=RuntimeError("Offline")):
            connect(desk, self.path, "example/private")
            self.addCleanup(desk.mirror.close)
            self.assertEqual(wait_for(desk, "error")["error"], "Offline")
            send(desk, "turn", text="While offline")
            answer(desk, "x = 4")
            wait_for(desk, "error")
            desk.mirror.close()
            resolve.assert_called_once_with("example/private")
        other = Inquiry(self.path)
        self.enterContext(closing(other.db))
        with patch("milfoil.repository.publish", return_value="abc") as push:
            connect(other, self.path)
            self.addCleanup(other.mirror.close)
            self.assertEqual(wait_for(other, "synced")["commit"], "abc")
            name, number, folders = push.call_args.args
            self.assertEqual((name, number), ("example/private", 123))
            folder = folders[desk.book["id"]]
            self.assertEqual(folder["turns/0002/files/src/main.py"], b"x = 4")
            self.assertEqual(json.loads(folder["inquiry.milfoil"])["thread"], desk.book)
            with self.assertRaises(ValueError):
                connect(other, self.path, "example/replacement")

    def test_a_deleted_inquiry_leaves_the_repository_even_after_an_offline_restart(self):
        desk, first = self.desk, self.desk.book["id"]

        def pending(desk):
            return [key for key, in desk.db.execute("SELECT id FROM deleted")]

        with patch("milfoil.repository.resolve", return_value=123), \
                patch("milfoil.repository.publish", return_value="abc") as push:
            connect(desk, self.path, "example/private")
            self.addCleanup(desk.mirror.close)
            send(desk, "new")
            send(desk, "turn", text="A second question")
            answer(desk, "y = 1")
            second = desk.book["id"]
            wait_for(desk, "synced")
            send(desk, "delete", thread=first)
            wait_for(desk, "synced")
            self.assertEqual(push.call_args.args[2], {first: None})
            self.assertEqual(pending(desk), [])
            with patch("milfoil.repository.publish", side_effect=RuntimeError("Offline")):
                send(desk, "delete", thread=second)
                wait_for(desk, "error")
            desk.mirror.close()
        self.assertEqual(pending(desk), [second])
        other = Inquiry(self.path)
        self.enterContext(closing(other.db))
        with patch("milfoil.repository.publish", return_value="def") as push:
            connect(other, self.path)
            self.addCleanup(other.mirror.close)
            self.assertEqual(wait_for(other, "synced")["commit"], "def")
            self.assertEqual(push.call_args.args[2], {second: None})
        self.assertEqual(pending(other), [])

    def test_sync_in_flight_preserves_new_turns_and_never_holds_the_desk_lock(self):
        started, release = Event(), Event()
        versions = []

        def push(name, number, folders, **kwargs):
            versions.append(folders)
            started.set()
            release.wait(5)
            return "abc"

        with patch("milfoil.repository.resolve", return_value=123), patch("milfoil.repository.publish", push):
            desk = self.desk
            connect(desk, self.path, "example/private")
            self.addCleanup(desk.mirror.close)
            self.addCleanup(release.set)
            self.assertTrue(started.wait(5))
            send(desk, "turn", text="New input")
            answer(desk, "x = 1")
            fork = send(desk, "fork", layout={"focus": 0})["thread"]
            self.assertEqual(len(versions), 1)
            release.set()
            wait_for(desk, "synced")
            self.assertEqual(len(versions), 2)
            self.assertEqual(len(versions[1]), 2)
            self.assertNotIn("turns/0002/files/src/main.py", versions[1][fork["id"]])
            self.assertEqual(versions[1][fork["origin"]["thread"]]["turns/0002/files/src/main.py"], b"x = 1")

    def test_sync_retry_cannot_select_a_destination(self):
        server = self.enterContext(serve(0, database=self.path))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def request(route, payload=None):
            with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
                body = json.dumps(payload) if payload else None
                conn.request("POST" if body else "GET", INQUIRY + route, body, {"Content-Type": "application/json"})
                result = conn.getresponse()
                return result.status, json.loads(result.read())

        self.assertEqual(request("/repository"), (200, None))
        desk = server.inquiry
        req = dict(revision=desk.revision)
        self.assertEqual(request("/sync", req)[0], 400)
        with patch("milfoil.repository.resolve", return_value=123), patch("milfoil.repository.publish", return_value="abc"):
            connect(desk, self.path, "example/private")
            wait_for(desk, "synced")
            self.assertEqual(request("/repository")[1]["name"], "example/private")
            self.assertEqual(request("/sync", req | {"name": "example/other"})[0], 409)
            self.assertEqual(request("/sync", {"revision": "stale"})[0], 409)
            self.assertEqual(request("/sync", req)[0], 200)
            wait_for(desk, "synced")
            self.assertEqual(desk.revision, req["revision"])
