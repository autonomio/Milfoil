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
from milfoil.workbench import serve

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

    def test_a_folder_without_library_files_is_an_error_and_never_web_search(self):
        with TemporaryDirectory() as empty:
            for place in (empty, empty + "/missing"):
                with self.subTest(place=place), patch.dict("os.environ", MILFOIL_LIBRARY=place):
                    for use in (library.lenses, lambda: model_args("codex", ASTRA), lambda: library.instructions(INSTRUCTIONS),
                                lambda: library.check(answer("Nothing."), []), lambda: serve(0)):
                        with self.assertRaisesRegex(ValueError, "without library files"):
                            use()

    def test_every_mark_in_a_bracket_counts(self):
        sources = [self.ask()]
        read = [f"percolation:{key}" for _, key in library._MARK.findall(sources[0]["text"])]
        library.check(answer(f"It vanishes [{read[0]}, {read[1]}], as [Percolation: {read[0][12:]}] says [3] [Fig:2]."), sources)
        for text in (f"[{read[0]}, percolation:99999]", "[Percolation:99999]", "[percolation: 99999]", "[see percolation:99999]",
                     "[voting:12]", "[percolation:99999.]", f"[{read[0]}, 99999]", "[percolation:99998-99999]", f"[{read[0]}–99999]",
                     f"[{read[0]} and 99999]", f"[{read[0]}; 99999]", f"[{read[0]}, {read[1][12:]}, and 99999]", f"[{read[0]} to 99999]",
                     f"[{read[0]} 99999]", f"[{read[0]}--{int(read[0][12:]) + 90}]"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "was not read"):
                library.check(answer("It vanishes " + text), sources)
        self.assertEqual(read, ["percolation:1", "percolation:3"])
        for text in ("[percolation:1-3]", "[percolation:1--3]", "[percolation:1 to 3]"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "percolation:2. was not read"):
                library.check(answer("It vanishes " + text), sources)

    def test_every_quote_beside_a_mark_is_checked(self):
        sources = [self.ask(), self.ask("library:percolation?does immunising hubs restore a finite threshold")]
        for text in ('"no effect" [percolation:1]', '"p = 0.01" [percolation:1]', '("vanishes slowly") [percolation:1]',
                     '"the threshold never vanishes" (2001) [percolation:1]', "‘no effect’ [percolation:1]",
                     '"The threshold never vanishes." Epidemics on networks (2001) [percolation:1]',
                     'They found "no effect" in every network they tried [percolation:1].',
                     '"no effect". [percolation:1]', 'As [percolation:1] puts it, "the threshold never vanishes".',
                     '[percolation:1] says "no effect" while [percolation:2] says "a finite threshold"', '"The threshold\nnever vanishes" [percolation:1]',
                     "‘the network’s threshold never vanishes’ [percolation:1]", "‘the networks’ threshold never vanishes’ [percolation:1]",
                     "'the threshold never vanishes' [percolation:1]", "”no effect” [percolation:1]", "„no effect“ [percolation:1]",
                     'They found "no effect" in approx. 40 networks [percolation:1].', 'They found "no effect" (Eqs. 3 and 4) [percolation:1].',
                     'They found "no effect" in the work of approx. Ten groups [percolation:1].', '- [percolation:1]: "no effect"',
                     'The threshold vanishes [percolation:1]. [percolation:2] says "no effect".',
                     '(The threshold vanishes [percolation:1].) [percolation:2] says "no effect".',
                     '**It vanishes [percolation:1].** [percolation:2] says "no effect".',
                     '"threshold vanishes" [percolation:1], unlike [percolation:2], "a finite threshold" [percolation:2] and "a finite threshold" [percolation:1]',
                     '- It vanishes [percolation:1]\n- [percolation:2] says "no effect"',
                     'It vanishes. [percolation:1] says "no effect".', '"no effect" [percolation:1]\nIt vanishes.', '"No effect."\n[percolation:1]',
                     'They found "no effect" in what they\nread [percolation:1].', '"no *effect*" [percolation:1]',
                     '"a finite threshold" [percolation:1] and "threshold vanishes" [percolation:2]', '"epidemic threshold" [percolation:1] and "no effect" [percolation:2]',
                     '"Nothing happens. Nothing at all." [percolation:1]',
                     '- [percolation:1]: "a finite threshold";\n- [percolation:2]: "threshold vanishes"',
                     '- It vanishes [percolation:1];\n- [percolation:2] says "threshold vanishes"',
                     '1) It vanishes [percolation:1],\n2) [percolation:2] says "threshold vanishes"'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "Copy them exactly"):
                library.check(answer(text), sources)
        for text in ('"Epidemics on networks" [percolation:1]', '“Epidemics on networks” (2001) says "threshold vanishes" [percolation:1]',
                     '"threshold vanishes" [percolation:1] while "a finite threshold" returns [percolation:2]',
                     '"threshold vanishes", "a finite threshold" [percolation:1] [percolation:2]',
                     'Some call this "herd immunity". The threshold vanishes [percolation:1].',
                     'Some call this "herd immunity." The threshold vanishes [percolation:1].',
                     '"threshold vanishes" [percolation:1]. Some call this "herd immunity".',
                     'It "vanishes." [percolation:1] Some call this "herd immunity".', 'It vanishes [percolation:1].\n- "Herd immunity" is a name.',
                     '"threshold vanishes" [percolation:1], whereas [percolation:2] says "a finite threshold" and [percolation:1] agrees',
                     'Hubs restore "a finite threshold" [percolation:1],\n[percolation:2].',
                     'Hubs restore "a finite threshold" [percolation:1],  \r\n[percolation:2].',
                     '- It vanishes [percolation:1];\n- "Herd immunity" is a name.',
                     '[percolation:1] says "threshold vanishes" – [percolation:2] says "a finite threshold" and [percolation:1] agrees',
                     '[percolation:1] says "threshold vanishes," [percolation:2] says "a finite threshold" and [percolation:1] agrees',
                     '[percolation:1] says "threshold vanishes", [percolation:2] says "a finite threshold" and [percolation:1] agrees',
                     '[percolation:1] says "threshold vanishes" while [percolation:2] says "a finite threshold"',
                     '"the epidemic threshold *vanishes*" [percolation:1]', '"the **epidemic threshold** vanishes" [percolation:1]',
                     '"a finite threshold of *0.25*" [percolation:2]', "The networks' size and its authors' words, 'threshold vanishes' [percolation:1]",
                     'A 5" pipe and "threshold vanishes" [percolation:1]', '"The epidemic\nthreshold vanishes" [percolation:1]',
                     'You asked about "super spreaders": the threshold vanishes [percolation:1]'):
            with self.subTest(text=text):
                library.check(answer(text), sources, "What do super spreaders do?")

    def test_a_number_is_quoted_whole(self):
        passage = "a ratio of 1/2 on 10^5 nodes in 2-3 steps, 3 × 10⁴ runs, 1 000 000 links, 5% loss and 2½ days"
        for quote in ("a ratio of 1/2 on 10^5 nodes", "10⁵ nodes in 2–3 steps", "3 × 10^4 runs", "1 000 000 links, 5% loss", "2½ days"):
            with self.subTest(quote=quote):
                self.assertTrue(library.said(passage, quote))
        for quote in ("a ratio of 12", "a ratio of 1", "105 nodes", "5 nodes", "23 steps", "3 steps", "104 runs", "4 runs", "steps, 3",
                      "000 links", "1 000", "1000000 links", "links, 5", "5 loss", "21/2 days", "2 days"):
            with self.subTest(quote=quote):
                self.assertFalse(library.said(passage, quote))

    def test_a_doi_is_known_in_any_markup_and_a_made_up_one_in_none(self):
        data = dict(url="https://data.example/api?persistentId=doi:10.7910/DVN/ABC&version=1", text="{}", error="")
        named = dict(url="https://data.example/2", text='{"link": "https://data.example/x?id=doi:10.7910/DVN/DEF&version=1"}', error="")
        sources = [self.ask(), data, named]
        for form in ("[{0}](https://doi.org/{0})", "`{0}`", "{0}: a study", "(doi:{0})", "**{0}**", "_{0}_", "{0}—a study",
                     "https://doi.org/{0}?utm=1", "{0};10.7910/dvn/def", "https://doi.org/10.1103%2Fx.1", "[data](" + data["url"] + ")",
                     "[paper](https://doi.org/{0})[percolation:1]", "{0}[percolation:1]"):
            with self.subTest(form=form):
                library.check(answer(form.format("10.1103/x.1")), sources)
        for form in ("[{0}](https://doi.org/{0})", "[10.1103/x.1](https://doi.org/{0})", "`{0}`", "_{0}_", "10.1103/x.1;{0}", "https://doi.org/10.1103%2Fx.12", "10.7910/dvn/abc", data["url"].replace("ABC", "ABD"), data["url"] + "2 {0}"):
            with self.subTest(form=form), self.assertRaisesRegex(ValueError, "was not read"):
                library.check(answer(form.format("10.1103/x.12")), sources)
        library.check(answer("Your paper, 10.1016/0378-4371(92)90283-V, is not in the library."), sources, "Read 10.1016/0378-4371(92)90283-v!")

    def test_a_closed_address_says_why_and_public_data_stays_open(self):
        source, = fetch(["https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1/"])
        self.assertEqual((source["url"], source["error"]), ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1/", library.NO_PAPERS))
        for host, path, closed in (("www.ncbi.nlm.nih.gov", "/geo/query/acc.cgi?acc=GSE1", False), ("api.ncbi.nlm.nih.gov", "/datasets/v2/genome", False),
                                   ("eutils.ncbi.nlm.nih.gov", "/entrez/eutils/efetch.fcgi?db=gds&id=1", False),
                                   ("eutils.ncbi.nlm.nih.gov", "/entrez/eutils/efetch.fcgi?db=pubmed&id=1", True),
                                   ("eutils.ncbi.nlm.nih.gov", "/entrez/eutils/elink.fcgi?dbfrom=gene&db=%70ubmed&id=1", True),
                                   ("eutils.ncbi.nlm.nih.gov", "/entrez/eutils/efetch.fcgi?db=gds&db=pmc&id=1", True),
                                   ("www.ncbi.nlm.nih.gov", "/pmc?term=x", True), ("www.ncbi.nlm.nih.gov", "/geo/../pmc/articles/PMC1/", True),
                                   ("www.ncbi.nlm.nih.gov", "/research/bionlp/RESTful/pmcoa.cgi/BioC_json/1/unicode", True),
                                   ("ftp.ncbi.nlm.nih.gov", "/pub/pmc/x", True), ("ftp.ncbi.nlm.nih.gov", "/pub/", True),
                                   ("ftp.ncbi.nlm.nih.gov", "/genomes/x", False), ("ftp.ncbi.nlm.nih.gov", "/pub/clinvar/x", False),
                                   ("ftp.ncbi.nlm.nih.gov", "/pub/../pub/pmc/x", True), ("pubchem.ncbi.nlm.nih.gov", "/rest/pug/compound/cid/1/JSON", False),
                                   ("pubmed.ncbi.nlm.nih.gov", "/1/", True), ("export.arxiv.org", "/abs/1", True), ("notarxiv.org", "/", False)):
            with self.subTest(host=host, path=path):
                self.assertEqual(library.paper_url(host, path), closed)

    def test_a_cut_read_drops_whole_passages_and_says_so(self):
        whole = self.ask()
        self.assertFalse(whole["truncated"])
        with patch.object(library, "MAX_BYTES", len(whole["text"].encode()) - 1):
            cut = self.ask()
        self.assertTrue(cut["truncated"])
        self.assertEqual(len(library._MARK.findall(cut["text"])), 1)
        self.assertIn("A closed paper on the epidemic threshold (1999)", cut["text"])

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
        self.assertIn("Respect requests to stay offline", text)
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
