"""Synthetic tests for preserving generated files alongside recorded turns."""

from hashlib import sha256
import json
import unittest

from milfoil.artifacts import Artifact, build_folder, files_for, validate_files
from milfoil.inquiry import Layout
from milfoil.manifest import canonical, digest
from milfoil.portable import pack


def passage(text):
    return dict(kind="text", title="Example", text=text)


def snapshot(*versions, parent=None):
    design = dict(lenses=[], solvers=[], rubric="")
    thread = dict(id=("b" if parent else "a") * 24, title="Example", phase="ready", error="",
                  design=design, turns=[])
    if parent:
        thread["origin"] = dict(kind="fork", thread=parent["thread"]["id"], turn=1, file_id=None)
    previous = None
    for i, content in enumerate(versions):
        answer = dict(title="Example", insight="Inspect this file.", question="Next?", choices=[],
                      proposal=design, elements=[], context="", files=[dict(path="src/main.py", content=content)])
        turn = dict(input="Example", selected="", design=design, at=float(i), previous=previous, checks=[], answer=answer)
        previous = turn["id"] = digest(turn)
        thread["turns"].append(turn)
    return pack(thread, Layout().model_dump())


class ArtifactTests(unittest.TestCase):
    def test_only_portable_relative_text_files(self):
        for path in ("", ".", "../c", "/data", "a/../b", "a/./b", "a/.git/config", ".env",
                     r"src\code", "c:/test", "b//c", "dir/", "a\nb", "a\0b", "a\x7fb", "a.",
                     "NUL.json", "src/COM1", "α", "a" * 241):
            with self.subTest(path=path), self.assertRaises(ValueError):
                Artifact(path=path, content="")
        for content in ("\0", "é" * (512 * 1024 + 1), "\ud800"):
            with self.assertRaises(ValueError):
                Artifact(path="main.py", content=content)
        files = [Artifact(path=f"pkg/file_{i}.py", content="x" * 1024**2) for i in range(5)]
        validate_files(files[:4])
        with self.assertRaises(ValueError):
            validate_files(files)

    def test_collisions_rejected_in_either_order(self):
        for a, b in [("a", "a"), ("A", "a"), ("data", "data/a"), ("data", "DATA/a"),
                     ("src/a", "Src/b"), ("src/a", "src/a/b")]:
            for paths in ((a, b), (b, a)):
                with self.subTest(paths=paths), self.assertRaises(ValueError):
                    files_for(dict(files=[dict(path=p, content="") for p in paths]))

    def test_only_closed_fences_and_exact_whitespace(self):
        answer = dict(insight="Start\n```python\r\n  f()\r\n\r\n```\r\n",
                      elements=[passage("~~~~js\n```\n~~~~\n"), passage("```../../bad\nx\n```")],
                      question="```sh\nincomplete")
        self.assertEqual(files_for(answer), [
            dict(path="block-01.py", content="  f()\r\n\r\n"),
            dict(path="block-02.js", content="```\n"),
            dict(path="block-03.txt", content="x\n"),
        ])
        answer["files"] = [dict(path="model.py", content="x")]
        self.assertEqual(files_for(answer), answer["files"])
        self.assertEqual(files_for(None), [])

    def test_consecutive_python_passages_are_grouped_without_execution(self):
        parts = ["raise AssertionError()\nclass Study:\n    pass",
                 *(f"def step_{i}():\n    return {i}" for i in range(4))]
        last = "async def complete():\n    return True"
        answer = dict(elements=[*map(passage, parts), passage("Some prose\ndef invalid()"), passage(last)])
        self.assertEqual(files_for(answer), [
            dict(path="generated.py", content="\n\n".join(parts)),
            dict(path="generated-02.py", content=last),
        ])
        self.assertEqual(files_for(dict(elements=[passage("print('only an example')")])), [])

    def test_deterministic_snapshot_with_inherited_files_and_new_versions(self):
        original = snapshot("# café\r\n", "a = 1")
        fork = snapshot("# café\r\n", "a = 2", parent=original)
        before = canonical(fork).encode()
        folder = build_folder(fork)
        self.assertEqual(folder, build_folder(json.loads(before)))
        self.assertEqual(folder["inquiry.milfoil"], before)
        first = "turns/0001/files/src/main.py"
        second = "turns/0002/files/src/main.py"
        self.assertEqual(folder[first], "# café\r\n".encode())
        self.assertEqual(folder[first], build_folder(original)[first])
        self.assertEqual(folder[second], b"a = 2")
        self.assertEqual(build_folder(original)[second], b"a = 1")
        self.assertIn(f"]({first})".encode(), folder["README.md"])
        manifest = json.loads(folder["manifest.json"])
        self.assertEqual(manifest["milfoil_version"], fork["milfoil_version"])
        self.assertEqual(manifest["origin"], fork["thread"]["origin"])
        self.assertEqual(manifest["files"], {p: "sha256:" + sha256(data).hexdigest()
                                             for p, data in folder.items() if p != "manifest.json"})
