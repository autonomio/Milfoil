"""Each lens reads only its own papers: one read-only file per lens, every passage traced to its stored copy.

MILFOIL_LIBRARY names the folder. Without it nothing changes. With it there is no web search, papers come
from the library alone, and an answer may only name papers and passages that were put in front of it.
A folder without library files is an error, never a quiet return to web search."""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import unquote, unquote_plus

from formalgen.phenomena import FAMILIES

PREFIX = "library:"
MAX_READS = 8
PASSAGES, PER_PAPER, GAPS = 8, 2, 5
MAX_BYTES = 32 * 1024
_ADDRESS = re.compile(r"library:([a-z0-9_-]+)\?(.+)", re.S)
_MARK = re.compile(r"\[([a-z0-9_-]+):(\d+)\]")
# In an answer, any bracket may hold marks: one, or several in a row.
_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_NAMED = re.compile(r"(?<![\w-])([a-z][a-z0-9_-]*)\s*:\s*(\d+)(?![\w-]|[.:]\d)", re.I)
_QUOTE = re.compile(r"\"([^\"\n]+)\"|“([^“”]+)”|«([^«»]+)»|(?<!\w)‘([^‘’]+)’(?!\w)")
# A sentence ends here, unless the dot belongs to an abbreviation or an initial.
_STOPS = re.compile(r"(?<!\bal)(?<!\bvs)(?<!\bcf)(?<!\bpp)(?<!\bFig)(?<!\bEq)(?<!\bNo)(?<!e\.g)(?<!i\.e)(?<!\b[A-Z])[.!?][\"”’»)\]]*\s+|\n+")
# A DOI runs to a space or to the markup around it: a Markdown link, code, a table, a second DOI.
_DOI = re.compile(r"(?<![\d.])10\.\d{4,9}/(?:(?!\]\(|[,;](?:10\.\d|https?:|doi:))[^\s\"“”<>`|{}\\—])+", re.I)
_STOP = frozenset("""a an and are as at be by can do does for from has have how in into is it its of on or that the
their there these this to was were what when where which who why will with would between under than then not no""".split())
# Where papers live. A lens reads them through the library, so the data reader does not open them.
PAPER_HOSTS = ("doi.org", "arxiv.org", "biorxiv.org", "medrxiv.org", "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov",
               "europepmc.org", "semanticscholar.org", "openalex.org", "crossref.org", "core.ac.uk", "scholar.google.com",
               "sciencedirect.com", "springer.com", "nature.com", "wiley.com", "jstor.org", "pnas.org",
               "science.org", "cell.com", "oup.com", "tandfonline.com", "sagepub.com", "plos.org", "frontiersin.org",
               "mdpi.com", "aps.org", "iop.org", "ssrn.com", "researchgate.net", "projecteuclid.org")
# NCBI holds papers and public data side by side: only its paper pages and paper databases are closed.
_NCBI_PAPERS = re.compile(r"/(?:pmc|pubmed|books)(?:/|$)|/entrez/.*[?&]db=(?:pubmed|pmc|books)\b", re.I)
NO_PAPERS = "Papers are read through the lens library: library:<lens>?<question>"


def folder():
    root = os.environ.get("MILFOIL_LIBRARY")
    return Path(root) if root else None


def lenses():
    """The lenses that have a library, or none when no library is set."""
    root = folder()
    if root is None:
        return []
    if not (names := sorted(p.stem for p in root.glob("*.sqlite")) if root.is_dir() else []):
        raise ValueError("MILFOIL_LIBRARY names a folder without library files. Point it at a folder of <lens>.sqlite "
                         "files, or remove the setting to search the web again")
    return names


def paper_url(host, path=""):
    """Whether an address leads to papers. path includes the query."""
    return (any(host == name or host.endswith("." + name) for name in PAPER_HOSTS)
            or (host == "ncbi.nlm.nih.gov" or host.endswith(".ncbi.nlm.nih.gov")) and bool(_NCBI_PAPERS.search(path)))


def _open(lens):
    if lens not in lenses():
        raise ValueError(f"No library for {lens}. Lenses with one: {', '.join(lenses()) or 'none'}")
    db = sqlite3.connect(f"{(folder() / f'{lens}.sqlite').resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def _words(question):
    words = [w for w in re.findall(r"[^\W_]+", question.lower()) if w not in _STOP and len(w) > 1]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words[:40]))


def search(lens, question):
    """The best passages for a question, at most two from one paper, and known papers the library cannot show."""
    words, found, per = _words(question), [], Counter()
    if not words:
        raise ValueError("Ask the library a question in words")
    with _open(lens) as db:
        for row in db.execute(
                "SELECT p.id, p.section, p.page, p.text, a.id AS paper, a.title, a.year, a.doi, a.role, a.reviews, "
                "a.source, a.file, a.sha256 FROM search JOIN passages p ON p.id = search.rowid "
                "JOIN papers a ON a.id = p.paper WHERE search MATCH ? ORDER BY bm25(search, 1.0, 0.4) LIMIT 400", (words,)):
            if per[row["paper"]] < PER_PAPER:
                per[row["paper"]] += 1
                found.append(dict(row))
                if len(found) == PASSAGES:
                    break
        gaps = [dict(row) for row in db.execute(
            "SELECT g.title, g.year FROM gapsearch JOIN gaps g ON g.id = gapsearch.rowid WHERE gapsearch MATCH ? "
            "ORDER BY bm25(gapsearch) LIMIT ?", (words, GAPS))]
    return found, gaps


def _entry(lens, row):
    place = f"page {row['page']}" if row["page"] else row["section"] or "no page given"
    votes = f", cited by {row['reviews']} of the lens's reviews" if row["reviews"] else ""
    return (f"[{lens}:{row['id']}] {row['title']} ({row['year'] or 'no year'}). "
            f"{'doi:' + row['doi'] if row['doi'] else 'No DOI'}. {row['role']}{votes}. {place}. "
            f"Copy: {row['source']}, sha256 {row['sha256'][:16]}\n{row['text']}")


def read(address):
    """One library read in the same record a public read returns."""
    stamp, url = datetime.now(timezone.utc).isoformat(), address[:2048]
    try:
        match = _ADDRESS.fullmatch(address)
        if not match or len(address) > 2048:
            raise ValueError("Expected library:<lens>?<question>")
        lens, question = match[1], unquote_plus(match[2]).strip()
        found, gaps = search(lens, question)
        parts = [_entry(lens, row) for row in found] or ["No passage in this lens's library has these words. Try others."]
        tail = ["Known papers the library holds no copy of. Never cite them. They only mean that work exists: "
                + "; ".join(f"{g['title'][:300]} ({g['year'] or 'no year'})" for g in gaps)] if gaps else []
        # Whole passages only: the last ones go first, and the record says so.
        kept = len(parts)
        while kept > 1 and len("\n\n".join(parts[:kept] + tail).encode()) > MAX_BYTES:
            kept -= 1
        text = "\n\n".join(parts[:kept] + tail).encode()
        return dict(url=url, retrieved_at=stamp, text=text[:MAX_BYTES].decode("utf-8", "ignore"),
                    truncated=kept < len(parts) or len(text) > MAX_BYTES, error="")
    except (ValueError, sqlite3.Error, OSError) as error:
        return dict(url=url, retrieved_at=stamp, text="", truncated=False,
                    error=str(error) if isinstance(error, ValueError) else "The library could not be read.")


_SIGNS = "<>=≤≥≠≈±~%‰+*×·/^"
_TOKEN = re.compile(rf"(?:(?<![^\W_])-[\s-]*(?=\d))?[^\W_]+(?:(?<=\d)[.,](?=\d)[^\W_]+)*|[{re.escape(_SIGNS)}]")
_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_THOUSANDS = re.compile(r"\d{3}(?!\d)")


def _plain(text):
    """One spelling for what looks the same: dashes, raised digits as ^5, fractions as 1/2."""
    text = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", lambda m: "^" + m[0].translate(_RAISED), text)
    text = re.sub(r"(?<=\d)(?=[¼-¾⅐-⅞])", " ", text)
    return re.sub("[−–‐‑‒]", "-", unicodedata.normalize("NFKC", text).replace("⁄", "/").lower())


def _opens(before, piece):
    """Whether a quote may start here: not in half of a hyphenated word, no "linear" out of "non-linear", and not
    inside a number, no 2 out of 1/2 or 000 out of 1 000."""
    if re.search(r"[^\W_]-\s*$", before):
        return False
    return not (piece.lstrip("-")[0].isdigit() and (re.search(r"[\d)]\s*[/^×·*]\s*$", before)
                or re.search(r"(?<!\d)\d{1,3}\s$", before) and _THOUSANDS.fullmatch(piece)))


def _closes(piece, after):
    """Whether a quote may end here: no "error" out of "error-free", no 1 out of 1/2, 10^5, 5% or 1 000."""
    if re.match(r"-\s*[^\W_]", after):
        return False
    return not (piece[-1].isdigit() and (re.match(r"\s*[/^%‰]|\s*[×·*]\s*\d", after)
                or re.fullmatch(r"-?\d{1,3}", piece) and after[:1].isspace() and _THOUSANDS.match(after[1:])))


def _pieces(text):
    """Words, numbers with their sign and decimals, and signs of comparison and arithmetic, run together, and where a
    quote may start or end. Whatever stands between two numbers stays, so 2-3 is not 23."""
    text = _plain(text)
    run, starts, ends, last = "", set(), set(), 0
    for token in _TOKEN.finditer(text):
        piece = re.sub(r"\s", "", token[0])
        if run and run[-1].isdigit() and piece.lstrip("-")[:1].isdigit():
            run += re.sub(r"\s", "", text[last:token.start()]) or " "
        last = token.end()
        if _opens(text[max(0, token.start() - 8):token.start()], piece):
            starts.add(len(run))
        # "- -1" is not "-1": every sign counts, but a quote may start at any of them.
        starts.update(len(run) + i for i in range(1, len(piece) - len(piece.lstrip("-"))))
        run += piece
        if _closes(piece, text[token.end():token.end() + 8]):
            ends.add(len(run))
    return run, starts, ends


def said(passage, quote):
    """Whether whole words of the passage make up the quote, in order. Three dots may join parts."""
    (body, starts, ends), at = passage if isinstance(passage, tuple) else _pieces(passage), 0
    parts = [part for part in (_pieces(p)[0] for p in re.split(r"\.\.\.|…", quote)) if part]
    for part in parts:
        at = body.find(part, at)
        while at >= 0 and not (at in starts and at + len(part) in ends):
            at = body.find(part, at + 1)
        if at < 0:
            return False
        at += len(part)
    return bool(parts)


def _texts(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def _dois(text):
    """The DOIs a text names, in lower case and without the punctuation around them."""
    found = []
    for doi in _DOI.findall(re.sub(r"%[0-9a-f]{2}", lambda m: unquote(m[0]), text, flags=re.I)):
        doi = re.split(r"[?#]", doi)[0]
        while doi[-1] in ".,;:!?*_'’)]" and not (doi[-1] == ")" and doi.count("(") >= doi.count(")")):
            doi = doi[:-1]
        found.append(doi.lower())
    return found


def _marks(text, known):
    """Each group of marks in a text, side by side or in one bracket: where it starts and ends, and what it names."""
    groups = []
    for bracket in _BRACKET.finditer(text):
        marks = [(name.lower(), key) for name, key in _NAMED.findall(bracket[1]) if name.lower() in known]
        if marks and groups and not re.search(r"\w", text[groups[-1][1]:bracket.start()]):
            groups[-1] = groups[-1][0], bracket.end(), groups[-1][2] + marks
        elif marks:
            groups.append((bracket.start(), bracket.end(), marks))
    return groups


def _quotes(text, start, stop, titles):
    """The quotes between two marks that stand in the second one's sentence, or in the one before it when only the
    paper's title and year come between. A quote may hold several sentences."""
    quotes = [m for m in _QUOTE.finditer(text) if start <= m.start() and m.end() <= stop]
    begins = [start] + [m.end() for m in _STOPS.finditer(text, start, stop)
                        if not any(q.start() < m.start() < q.end() - 1 for q in quotes)]
    while len(begins) > 1:
        rest = text[begins[-1]:stop]
        for title in titles:
            rest = rest.replace(title, "")
        if re.search(r"[^\W\d_]", rest):
            break
        begins.pop()
    return [next(filter(None, m.groups())) for m in quotes if m.end() > begins[-1]]


def check(answer, sources, asked=""):
    """An answer names only passages and papers read in this thread, and quotes them word for word.

    asked is what the researcher wrote: its DOIs and words may be repeated."""
    delivered, titles, dois, known = {}, [], set(_dois(asked)), {*FAMILIES, *lenses()}
    for source in sources:
        if source["error"]:
            continue
        if not source["url"].startswith(PREFIX):
            dois.update(_dois(source["url"] + " " + source["text"]))  # A dataset has a DOI too.
            continue
        for block in source["text"].split("\n\n["):
            block = block if block.startswith("[") else "[" + block
            if mark := _MARK.match(block):
                head, _, body = block.partition("\n")
                delivered[mark[1], mark[2]] = _pieces(body.split("\n\nKnown papers the library")[0])
                dois.update(_dois(head))
                if title := re.match(r"\[[^\]]+\] (.+?) \((?:\d{4}|no year)\)\.", head):
                    titles.append(title[1])
    fair = [_pieces(text) for text in (asked, *dict.fromkeys(titles))]
    for text in _texts({k: v for k, v in answer.model_dump().items() if k != "files"}):
        done = 0
        for start, end, marks in _marks(text, known):
            for name, key in marks:
                if (name, key) not in delivered:
                    raise ValueError(f"[{name}:{key}] was not read in this thread. Cite passages the library returned")
            for quote in _quotes(text, done, start, titles):
                if _pieces(quote)[0] and not any(said(place, quote) for place in [*(delivered[m] for m in marks), *fair]):
                    raise ValueError(f"The words “{quote[:200]}” are not in {text[start:end]}. Copy them exactly, "
                                     "or leave out the quotation marks")
            done = end
        for doi in _dois(text):
            if doi not in dois:
                raise ValueError(f"{doi} was not read in this thread. Name only papers the library returned")


GUIDE = """There is no web search. What is known about a lens comes from its library: a fixed set of papers chosen
beforehand, one set per lens. To read it return fetch with library:<lens>?<question in plain words>, such as
library:percolation?how does the threshold depend on uneven degrees. library in the context lists the lenses that
have one. Up to eight library reads per turn, in one batch where you can. sources returns the passages, each starting
with a mark like [percolation:12827], its paper, DOI and page. Put that mark after every statement that rests on a
passage, and give the paper's title and year the first time. Use quotation marks in a sentence
with a mark only for words that stand in that passage, for a title, or for the researcher's own words. Never name a
paper, author, DOI or finding from memory. When the library returns nothing useful, try other words once, then say that
the lens's library does not cover it. Papers it lists as known without a copy show that work exists. Never say that
nothing is known when it lists some, and never cite them. fetch may still read public datasets and APIs over HTTPS,
never papers. Respect requests to stay offline: the library is on this machine, public fetches are not. """


def instructions(text):
    """Swap the web search guidance for the library's when a library is installed."""
    if not lenses():
        return text
    start = text.index("Use live web search")
    stop = text.index("Never send\nprivate details", start) if "Never send\nprivate details" in text[start:] else text.index("Never send", start)
    return text[:start] + GUIDE + text[stop:]
