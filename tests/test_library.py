"""A lens reads only its own papers, and an answer names only what the library returned."""

import hashlib
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from milfoil import library
from milfoil.inquiry import INSTRUCTIONS, _within_budget
from milfoil.public_data import fetch
from milfoil.research_models import ASTRA, model_args

TEXT = "The epidemic threshold vanishes when the second moment of the degree distribution diverges."


def build(path, lens="percolation"):
    db = sqlite3.connect(path / f"{lens}.sqlite")
    db.executescript("""
        CREATE TABLE papers(id INTEGER PRIMARY KEY, title, year, doi, role, reviews, source, file, sha256);
        CREATE TABLE passages(id INTEGER PRIMARY KEY, paper, section, page, text);
        CREATE TABLE gaps(id INTEGER PRIMARY KEY, title, year);
        CREATE VIRTUAL TABLE search USING fts5(text, title, content='', tokenize='porter unicode61');
        CREATE VIRTUAL TABLE gapsearch USING fts5(title, content='', tokenize='porter unicode61');""")
    db.execute("INSERT INTO papers VALUES(1, 'Epidemics on networks', 2001, '10.1103/x.1', 'origin or theory', 3, 'pdf', 'f', ?)",
               (hashlib.sha256(b"f").hexdigest(),))
    for n, text in enumerate((TEXT, "Immunising hubs restores a finite threshold of 0.25 when the exponent is > 3 and the slope is -2.", "A third threshold passage."), 1):
        db.execute("INSERT INTO passages VALUES(?, 1, '', ?, ?)", (n, n, text))
        db.execute("INSERT INTO search(rowid, text, title) VALUES(?, ?, 'Epidemics on networks')", (n, text))
    db.execute("INSERT INTO gaps VALUES(9, 'A closed paper on the epidemic threshold', 1999)")
    db.execute("INSERT INTO gapsearch(rowid, title) VALUES(9, 'A closed paper on the epidemic threshold')")
    db.commit()
    db.close()


def answer(text):
    return SimpleNamespace(model_dump=lambda: dict(insight=text, files=["10.9999/in.a.file"]))


class LibraryTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        build(Path(folder))
        self.enterContext(patch.dict("os.environ", MILFOIL_LIBRARY=folder))

    def ask(self, question="library:percolation?when does the epidemic threshold vanish"):
        source, = fetch([question])
        return source

    def test_a_read_returns_marked_passages_and_names_the_gaps(self):
        source = self.ask()
        self.assertEqual(source["error"], "")
        self.assertIn("[percolation:1] Epidemics on networks (2001). doi:10.1103/x.1. origin or theory", source["text"])
        self.assertIn(TEXT, source["text"])
        self.assertIn("Never cite them", source["text"])
        self.assertIn("A closed paper on the epidemic threshold (1999)", source["text"])
        self.assertEqual(source["text"].count("\n\n[percolation:"), 1)  # At most two passages from one paper.

    def test_only_installed_lenses_and_plain_questions(self):
        for address in ("library:voting?threshold", "library:../percolation?threshold", "library:percolation", "library:percolation?the of"):
            with self.subTest(address=address):
                self.assertTrue(self.ask(address)["error"])

    @patch("aiohttp.ClientSession.get")
    def test_papers_are_not_read_from_the_web(self, get):
        for url in ("https://doi.org/10.1103/x.1", "https://export.arxiv.org/abs/1", "https://www.nature.com/a"):
            source, = fetch([url])
            self.assertTrue(source["error"])
        get.assert_not_called()

    def test_an_answer_names_only_what_was_read(self):
        sources = [self.ask()]
        for text in ("It vanishes [percolation:1].", "Epidemics on networks, doi:10.1103/x.1.",
                     "“the second moment of the degree distribution diverges” [percolation:1]",
                     '"threshold vanishes ... distribution diverges" [percolation:1]'):
            with self.subTest(text=text):
                library.check(answer(text), sources)
        unread, = {"1", "2", "3"} - {key for _, key in library._MARK.findall(sources[0]["text"])}
        for text in (f"It vanishes [percolation:{unread}].", "See doi:10.1000/made.up.",
                     "“the first moment of the degree distribution diverges” [percolation:1]",
                     '"distribution diverges ... threshold vanishes" [percolation:1]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                library.check(answer(text), sources)
        with self.assertRaises(ValueError):
            library.check(answer("It vanishes [percolation:1]."), [])

    def test_a_quote_keeps_its_signs_and_numbers(self):
        said = "a finite threshold of 0.25 when the exponent is > 3 and the slope is -2"
        sources = [self.ask("library:percolation?does immunising hubs restore a finite threshold")]
        library.check(answer(f'"{said}" [percolation:2]'), sources)
        for old, new in (("0.25", "025"), ("> 3", "< 3"), ("-2", "2"), ("finite", "[not] finite"), ("a finite", "nite"),
                         ("slope is -2", "slop")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                library.check(answer(f'"{said.replace(old, new)}" [percolation:2]'), sources)

    def test_every_sign_counts_and_a_quote_may_start_at_one(self):
        passage = "the residual y - -0.4 is small in all of the runs"
        self.assertTrue(library.said(passage, "the residual y - -0.4 is small"))
        self.assertTrue(library.said(passage, "-0.4 is small in all"))
        for quote in ("the residual y -0.4 is small", "the residual y 0.4 is small", "0.4 is small in all"):
            with self.subTest(quote=quote):
                self.assertFalse(library.said(passage, quote))

    def test_the_model_gets_the_library_instead_of_web_search(self):
        text = library.instructions(INSTRUCTIONS)
        self.assertNotIn("live web search", text)
        self.assertIn("library:<lens>?", text)
        self.assertIn("Never send\nprivate details", text)
        self.assertIn('web_search="disabled"', model_args("codex", ASTRA))
        self.assertTrue(_within_budget(["library:percolation?a"] * 8 + ["https://a.example"] * 4))
        self.assertFalse(_within_budget(["library:percolation?a"] * 9))

    def test_nothing_changes_without_a_library(self):
        with patch.dict("os.environ"):
            del __import__("os").environ["MILFOIL_LIBRARY"]
            self.assertEqual(library.instructions(INSTRUCTIONS), INSTRUCTIONS)
            self.assertIn('web_search="live"', model_args("codex", ASTRA))
            self.assertFalse(_within_budget(["library:percolation?a"]))


if __name__ == "__main__":
    unittest.main()
