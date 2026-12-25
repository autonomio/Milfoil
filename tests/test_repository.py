"""Exercise the private GitHub transport exclusively against synthetic API responses."""

from base64 import b64decode, b64encode
from contextlib import closing
import json
import subprocess
import unittest
from unittest.mock import patch

from milfoil import repository
from test_inquiry import DISCUSSION, without_lenses
from milfoil.artifacts import build_folder
from milfoil.inquiry import Inquiry
from milfoil.portable import pack


NAME = "research/desk"
REPO = dict(full_name=NAME, private=True, visibility="private", id=17,
            permissions=dict(push=True), default_branch="main")
TIP, BASE, TREE, COMMIT = (c * 40 for c in "abcd")


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        desk.update(dict(revision=desk.revision, action="turn", text="A private question"))
        self.key = desk.book["id"]
        self.prefix = f"threads/{self.key}/"
        self.waiting = build_folder(pack(desk.book, desk.layout))
        answer = dict(title="Example", insight="Inspect the file", question="Next?", choices=["Go"], reasons=["It runs the program."],
                      proposal=desk.book["design"], context="Context",
                      elements=[dict(kind="text", title="Program", text="~~~python\nprint('ä')\n~~~")])
        desk.update(dict(revision=desk.revision, action="respond", reply=dict(checks=[], no_run=DISCUSSION, answer=answer)))
        self.saved = build_folder(pack(desk.book, desk.layout))
        desk.update(dict(revision=desk.revision, action="turn", text="Continue"))
        self.longer = build_folder(pack(desk.book, desk.layout))
        self.repos = [REPO, REPO, REPO, REPO]
        self.remote, self.writes = {}, []
        self.tree_sha = TREE
        self.enterContext(patch.object(repository.subprocess, "run", side_effect=self.request))

    def request(self, args, *, input, stdout, stderr, timeout, check):
        self.assertEqual(args[:5], ["gh", "api", "--hostname", "github.com", "--method"])
        self.assertEqual(stderr, subprocess.DEVNULL)
        method, path = args[5:7]
        if method != "GET":
            self.assertEqual(args[7:], ["--input", "-"])
            body = json.loads(input)
            self.writes.append((method, path, body))
        if path == "repos/" + NAME:
            response = self.repos.pop(0)
        else:
            self.assertTrue(path.startswith("repositories/17/"))
            route = path.removeprefix("repositories/17/")
            if route == "branches/main":
                response = dict(commit=dict(sha=TIP, commit=dict(tree=dict(sha=BASE))))
            elif route == f"git/trees/{BASE}":
                response = dict(tree=[dict(path="threads", type="tree")], truncated=False)
            elif route == f"git/trees/{TIP}:threads/{self.key}?recursive=1":
                if not self.remote:
                    raise subprocess.CalledProcessError(1, args, output=b'{"status":"404"}')
                rows = [dict(path=key, type="blob", mode="100644", sha=repository._blob_id(data))
                        for key, data in self.remote.items()]
                response = dict(tree=rows, truncated=False)
            elif route.startswith("git/blobs/"):
                response = dict(encoding="base64", content=b64encode(self.remote["inquiry.milfoil"]).decode())
            elif route == "git/blobs":
                response = dict(sha=repository._blob_id(b64decode(body["content"])))
            elif route == "git/trees":
                response = dict(sha=self.tree_sha)
            elif route == "git/commits":
                response = dict(sha=COMMIT)
            elif route == "git/refs/heads/main":
                response = dict(object=dict(sha=COMMIT))
            else:
                self.fail(route)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(response).encode())

    def publish(self, files=None):
        return repository.publish(NAME, 17, {self.key: files or self.saved})

    def test_atomically_extends_pending_turn_and_preserves_unrelated_files(self):
        self.remote = self.waiting | {"notes.txt": b"Mine"}
        self.assertEqual(self.publish(), COMMIT)
        tree, commit, ref = self.writes
        self.assertEqual(tree[2]["base_tree"], BASE)
        changed = {item["path"]: item["content"].encode() for item in tree[2]["tree"]}
        self.assertEqual(changed, {self.prefix + path: data for path, data in self.saved.items()
                                   if data != self.remote.get(path)})
        self.assertIn(b"print('\xc3\xa4')\n", changed.values())
        self.assertEqual(commit[2]["parents"], [TIP])
        self.assertEqual(commit[2]["tree"], TREE)
        self.assertEqual(ref, ("PATCH", "repositories/17/git/refs/heads/main", dict(sha=COMMIT, force=False)))

    def test_deleted_inquiry_leaves_the_tip_with_every_file_in_its_folder(self):
        self.remote = self.saved | {"notes.txt": b"Mine"}
        self.assertEqual(repository.publish(NAME, 17, {self.key: None}), COMMIT)
        tree, commit, ref = self.writes
        self.assertEqual(tree[2]["base_tree"], BASE)
        self.assertEqual(sorted(tree[2]["tree"], key=lambda item: item["path"]),
                         [dict(path=self.prefix + path, type="blob", mode="100644", sha=None)
                          for path in sorted(self.remote)])
        self.assertEqual((commit[2]["message"], commit[2]["parents"]), ("Remove Milfoil inquiries", [TIP]))
        self.assertEqual(ref[2], dict(sha=COMMIT, force=False))
        # A folder that never reached GitHub needs no commit.
        self.writes, self.remote = [], {}
        self.assertEqual(repository.publish(NAME, 17, {self.key: None}), TIP)
        self.assertFalse(self.writes)

    def test_pending_sources_are_append_only(self):
        self.repos = [REPO] * 9
        document = json.loads(self.waiting["inquiry.milfoil"])
        book = document["thread"]
        turn, = book["turns"]
        source = dict(url="https://data.example/levels", retrieved_at="2026-01-01T00:00:00Z",
                      text="12", truncated=False, error="")
        turn["sources"] = [source]
        first = build_folder(pack(book, document["view"]))
        self.remote = self.waiting
        self.assertEqual(self.publish(first), COMMIT)
        self.remote = first
        turn["sources"].append(source | dict(text="13"))
        self.assertEqual(self.publish(build_folder(pack(book, document["view"]))), COMMIT)
        turn["sources"].reverse()
        with self.assertRaises(RuntimeError):
            self.publish(build_folder(pack(book, document["view"])))

    def test_no_op_never_creates_a_commit(self):
        self.remote = self.saved
        self.assertEqual(self.publish(), TIP)
        self.assertFalse(self.writes)
        self.remote = {}
        self.tree_sha = BASE
        self.assertEqual(self.publish(), TIP)
        self.assertEqual(len(self.writes), 1)

    def test_rejects_replaced_or_public_repository_before_write_and_before_ref_update(self):
        for changed in [dict(id=18), dict(visibility="internal"), dict(private=False), dict(permissions={}),
                        dict(full_name="another/desk"), dict(archived=True)]:
            for ordinal in range(3):
                with self.subTest(change=changed, ordinal=ordinal):
                    self.repos = [REPO] * ordinal + [REPO | changed]
                    self.writes = []
                    with self.assertRaises(RuntimeError):
                        self.publish()
                    self.assertEqual(len(self.writes), 2 if ordinal == 2 else 0)

    def test_older_divergent_or_corrupt_history_never_overwrites_github(self):
        for remote, local in [(self.longer, self.saved), (self.saved, self.waiting),
                              (self.saved | {"inquiry.milfoil": b"broken"}, self.saved),
                              (self.waiting | {"README.md": b"Preserve me"}, self.longer)]:
            self.remote = remote
            with self.assertRaises(RuntimeError):
                self.publish(local)
            self.assertFalse(self.writes)

    def test_large_files_use_verified_blobs(self):
        payload = b"X" * (7 * 1024**2)
        self.assertEqual(self.publish(self.saved | {"turns/0001/files/large.txt": payload}), COMMIT)
        (method, url, body), tree, _, _ = self.writes
        self.assertEqual((method, url), ("POST", "repositories/17/git/blobs"))
        self.assertEqual(b64decode(body["content"]), payload)
        entry = tree[2]["tree"][-1]
        self.assertEqual(entry["sha"], repository._blob_id(payload))
        self.assertNotIn("content", entry)

    def test_bad_blob_or_cli_failure_stops_without_a_ref_change(self):
        with patch.object(repository, "_api", return_value={"sha": "0" * 40}) as api:
            with self.assertRaisesRegex(RuntimeError, "intact"):
                repository._tree("repositories/17", BASE, [dict(content=b"x" * (7 * 1024**2))], lambda: None)
            api.assert_called_once()
        with patch.object(repository.subprocess, "run", side_effect=OSError("sensitive output")):
            with self.assertRaises(RuntimeError) as caught:
                self.publish()
            self.assertNotIn("sensitive", str(caught.exception))
        self.assertFalse(self.writes)

    def test_invalid_destinations_and_paths_never_write(self):
        for name in ("https://github.com/x/y", "x/y/..", "x/foo?bar", "org/name#ref"):
            with self.assertRaises(RuntimeError):
                repository.resolve(name)
        self.assertEqual(repository.resolve(NAME), 17)
        with self.assertRaises(RuntimeError):
            self.publish(self.saved | {"../../.github/workflows/test.yml": b"blocked"})
        self.assertFalse(self.writes)

    def test_upgrades_old_archives_and_preserves_remote_world_edits(self):
        self.remote = build_folder(json.loads(self.saved["inquiry.milfoil"]), legacy=True)
        self.assertEqual(self.publish(), COMMIT)
        self.assertIn(self.prefix + "research-state.json", {f["path"] for f in self.writes[0][2]["tree"]})
        self.remote = self.saved | {"research-state.json": b"private changes"}
        with self.assertRaisesRegex(RuntimeError, "edited"):
            self.publish()

    def test_create_personal_private_repository_and_verify_id(self):
        from unittest.mock import Mock

        api = Mock(side_effect=[repository.NotFound(), dict(login="Research"), dict(private=True, id=17), REPO])
        self.assertEqual(repository.create(NAME, api), 17)
        api.assert_any_call("user/repos", "POST", name="desk", private=True, auto_init=True)
        api.side_effect = [repository.NotFound(), dict(login="Research"), dict(private=True, id=77), REPO]
        with self.assertRaisesRegex(ValueError, "verify"):
            repository.create(NAME, api)

    def test_hosted_transport_never_follows_redirects_or_reports_secrets(self):
        token = "github_pat_secret"
        request = repository.client(token)
        with patch("milfoil.repository.HTTPSConnection") as https:
            response = https.return_value.getresponse.return_value
            response.status = 302
            response.read.return_value = json.dumps(dict(error=token)).encode()
            with self.assertRaises(RuntimeError) as error:
                request("user")
            self.assertNotIn(token, str(error.exception))
            https.assert_called_once_with("api.github.com", timeout=45)
            response.status = 404
            with self.assertRaises(repository.NotFound):
                request("repos/user/hidden")
            response.status = 201
            response.read.return_value = b'{"ok":true}'
            self.assertEqual(request("user/repos", "POST", private=True), {"ok": True})

    def test_only_a_github_404_can_offer_creation(self):
        with patch("milfoil.repository.subprocess.run") as run:
            for status in ("401", "403", "404", "500"):
                run.side_effect = subprocess.CalledProcessError(1, ["gh"], output=json.dumps({"status": status}).encode())
                with self.assertRaises(repository.NotFound if status == "404" else RuntimeError) as error:
                    repository._api("repos/" + NAME)
                self.assertEqual(isinstance(error.exception, repository.NotFound), status == "404")
