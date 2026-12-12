import contextlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from formalgen import composition
from formalgen.codex_client import CodexCLI
from formalgen.papers import paper_paths
from formalgen.solvergen import main
from formalgen.supervisor import start


class PaperBackendTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        self.paper = self.corpus / "source.txt"
        self.paper.write_text("A spring stretches under load.\n", encoding="utf-8")

    def test_discovers_nested_papers_and_keeps_explicit_order(self):
        other = self.corpus / "nested" / "paper.PDF"
        other.parent.mkdir()
        other.touch()
        (self.corpus / ".ignore.txt").touch()
        (self.corpus / "notes.md").touch()
        self.assertEqual(paper_paths([self.paper, self.corpus]), [self.paper, other])
        self.assertEqual(paper_paths(self.corpus), [other, self.paper])
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "No PDF or text papers"):
            paper_paths(empty)

    def test_entry_point_selects_backend_and_model(self):
        command = ["compose", str(self.corpus), "--goal", "test", "--output", str(self.root / "study")]
        cases = [
            ([], "cli", "gpt-6.1-sol"),
            (["--model", "chosen-cli-model"], "cli", "chosen-cli-model"),
            (["--backend", "api"], "api", "gpt-6.1-sol"),
            (["--backend", "api", "--model", "chosen-api-model"], "api", "chosen-api-model"),
        ]
        for flags, backend, model in cases:
            with (
                self.subTest(flags=flags),
                patch("formalgen.compose_cli.make_client") as make,
                patch("formalgen.compose_cli.run") as run,
                contextlib.redirect_stdout(StringIO()),
            ):
                run.return_value = {"accepted": True}
                self.assertEqual(main(command + flags), 0)
                make.assert_called_once_with(backend, **({"timeout_s": 1800} if backend == "cli" else {}))
                self.assertEqual(run.call_args.args[1], [self.paper])
                self.assertEqual(run.call_args.kwargs["llm_model"], model)

    def test_api_sends_text_and_passes_through_user_model(self):
        client = Mock()
        source = composition.read_pdf(client, self.paper, "paper")
        client.files.create.assert_not_called()
        responses = client.with_options.return_value.responses
        responses.create.return_value.model_dump.return_value = {
            "status": "completed", "output": [{"type": "message",
            "content": [{"type": "output_text", "text": '{"ok": true}'}]}],
        }
        self.assertEqual(composition.ask(client, {"primary": source}, "reference", {},
                                        "Collect evidence.", self.root, "chosen-api-model"), {"ok": True})
        submitted = responses.create.call_args.kwargs
        self.assertEqual(submitted["model"], "chosen-api-model")
        self.assertNotIn("reasoning", submitted)
        self.assertIn(source["excerpt"], submitted["input"][0]["content"][0]["text"])

    def test_original_pdf_is_uploaded_only_by_api(self):
        pdf = self.corpus / "paper.pdf"
        pdf.write_bytes(b"fixture bytes")
        client = Mock()
        client.files.create.return_value.id = "file-paper"
        with patch("formalgen.composition.pdf_text", return_value="PDF PAGE 1\nFixture"):
            self.assertEqual(composition.read_pdf(client, pdf, "p")["file_id"], "file-paper")
            self.assertIsNone(composition.read_pdf(CodexCLI(), pdf, "p")["file_id"])
        client.files.create.assert_called_once()

    def test_cli_passes_selected_model_and_checks_source_on_resume(self):
        client = CodexCLI(executable="fixture-codex")
        source = composition.read_pdf(client, self.paper, "paper")

        def fake_process(command, **_):
            output = Path(command[command.index("--output-last-message") + 1])
            manifest = json.loads((output.parent / "request.json").read_text())
            text = output.parent / manifest["sources"]["primary"]["text_file"]
            self.assertEqual(text.read_text(), source["excerpt"])
            self.assertEqual(command[command.index("--model") + 1], "chosen-model")
            output.write_text('{"found": true}')
            return Mock(returncode=0, pid=1)

        with patch("formalgen.codex_client.subprocess.Popen", side_effect=fake_process) as process:
            for _ in range(2):
                result = composition.ask(client, {"primary": source}, "reference", {},
                                         "Find evidence.", self.root, "chosen-model")
                self.assertEqual(result, {"found": True})
            process.assert_called_once()
            self.paper.write_text("Changed paper.")
            with self.assertRaisesRegex(ValueError, "Source file hash changed"):
                composition.ask(client, {"primary": source}, "reference", {},
                                "Find evidence.", self.root, "chosen-model")

    def test_supervisor_restart_preserves_backend_options(self):
        client = CodexCLI(executable="fixture-codex", timeout_s=25)
        with patch("formalgen.supervisor.subprocess.run") as process:
            process.return_value = Mock(returncode=0, stdout="", stderr="")
            start([str(self.paper)], "test", str(self.root), "chosen-model", client)
        options = json.loads(process.call_args.args[0][-1])
        self.assertEqual(options[-2:], ["chosen-model", {
            "backend": "cli", "executable": "fixture-codex", "timeout_s": 25,
        }])
        self.assertNotEqual(
            composition.case_path(self.corpus, "test", self.root),
            composition.case_path(self.corpus, "test", self.root, backend="cli"),
        )


if __name__ == "__main__":
    unittest.main()
