"""Each lens reads only its own papers: one read-only file per lens, every passage traced to its stored copy.

MILFOIL_LIBRARY names the folder. Without it nothing changes. With it there is no web search, papers come
from the library alone, and an answer may only name papers and passages that were put in front of it."""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import unquote_plus

PREFIX = "library:"
MAX_READS = 8
PASSAGES, PER_PAPER, GAPS = 8, 2, 5
_ADDRESS = re.compile(r"library:([a-z0-9_-]+)\?(.+)", re.S)
_MARK = re.compile(r"\[([a-z0-9_-]+):(\d+)\]")
_QUOTED = re.compile(r"[\"“]([^\"“”]{12,}?)[\"”][\s,.;:]*\[([a-z0-9_-]+):(\d+)\]")
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"“”<>]+", re.I)
_STOP = frozenset("""a an and are as at be by can do does for from has have how in into is it its of on or that the
their there these this to was were what when where which who why will with would between under than then not no""".split())
# Where papers live. A lens reads them through the library, so the data reader does not open them.
PAPER_HOSTS = ("doi.org", "arxiv.org", "biorxiv.org", "medrxiv.org", "ncbi.nlm.nih.gov", "europepmc.org",
               "semanticscholar.org", "openalex.org", "crossref.org", "core.ac.uk", "scholar.google.com",
               "sciencedirect.com", "springer.com", "nature.com", "wiley.com", "jstor.org", "pnas.org",
               "science.org", "cell.com", "oup.com", "tandfonline.com", "sagepub.com", "plos.org", "frontiersin.org",
               "mdpi.com", "aps.org", "iop.org", "ssrn.com", "researchgate.net", "projecteuclid.org")


def folder():
    root = os.environ.get("MILFOIL_LIBRARY")
    return Path(root) if root else None


def lenses():
    """The lenses that have a library, or none when no library is installed."""
    root = folder()
    return sorted(p.stem for p in root.glob("*.sqlite")) if root and root.is_dir() else []


def paper_host(host):
    return any(host == name or host.endswith("." + name) for name in PAPER_HOSTS)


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
        if gaps:
            parts.append("Known papers the library holds no copy of. Never cite them. They only mean that work exists: "
                         + "; ".join(f"{g['title']} ({g['year'] or 'no year'})" for g in gaps))
        text = "\n\n".join(parts).encode()[:32 * 1024].decode("utf-8", "ignore")
        return dict(url=url, retrieved_at=stamp, text=text, truncated=False, error="")
    except (ValueError, sqlite3.Error, OSError) as error:
        return dict(url=url, retrieved_at=stamp, text="", truncated=False,
                    error=str(error) if isinstance(error, ValueError) else "The library could not be read.")


_TOKEN = re.compile(r"(?:(?<![^\W_])-[\s-]*(?=\d))?[^\W_]+(?:(?<=\d)[.,](?=\d)[^\W_]+)*|[<>=≤≥≠≈±]")


def _pieces(text):
    """Words, numbers with their sign and decimals, and comparison signs, run together, and where one may start or end."""
    text = re.sub("[−–‐‑‒]", "-", unicodedata.normalize("NFKC", text).lower())
    run, starts, ends = "", set(), set()
    for token in _TOKEN.finditer(text):
        # Half of a hyphenated word is not a word of its own: no "linear" out of "non-linear", no "error" out of "error-free".
        if not re.search(r"[^\W_]-\s*$", text[max(0, token.start() - 8):token.start()]):
            starts.add(len(run))
        piece = re.sub(r"\s", "", token[0])
        # "- -1" is not "-1": every sign counts, but a quote may start at any of them.
        starts.update(len(run) + i for i in range(1, len(piece) - len(piece.lstrip("-"))))
        run += piece
        if not re.match(r"-\s*[^\W_]", text[token.end():token.end() + 8]):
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


def check(answer, sources):
    """An answer names only passages and papers read in this thread, and quotes them word for word."""
    delivered, dois = {}, set()
    for source in sources:
        if not source["url"].startswith(PREFIX) or source["error"]:
            continue
        for block in source["text"].split("\n\n["):
            block = block if block.startswith("[") else "[" + block
            if mark := _MARK.match(block):
                head, _, body = block.partition("\n")
                delivered[mark[1], mark[2]] = _pieces(body.split("\n\nKnown papers the library")[0])
                dois.update(d.rstrip(".,;)").lower() for d in _DOI.findall(head))
    for text in _texts({k: v for k, v in answer.model_dump().items() if k != "files"}):
        for mark in _MARK.finditer(text):
            if (mark[1], mark[2]) not in delivered and mark[1] in lenses():
                raise ValueError(f"{mark[0]} was not read in this thread. Cite passages the library returned")
        for doi in _DOI.findall(text):
            if doi.rstrip(".,;)]").lower() not in dois:
                raise ValueError(f"{doi} was not read in this thread. Name only papers the library returned")
        for quote in _QUOTED.finditer(text):
            if not said(delivered.get((quote[2], quote[3]), ""), quote[1]):
                raise ValueError(f"The words quoted from [{quote[2]}:{quote[3]}] are not in that passage. Copy them exactly")


GUIDE = """There is no web search. What is known about a lens comes from its library: a fixed set of papers chosen
beforehand, one set per lens. To read it return fetch with library:<lens>?<question in plain words>, such as
library:percolation?how does the threshold depend on uneven degrees. library in the context lists the lenses that
have one. Up to eight library reads per turn, in one batch where you can. sources returns the passages, each starting
with a mark like [percolation:12827], its paper, DOI and page. Put that mark after every statement that rests on a
passage, and give the paper's title and year the first time. Quote only words that stand in the passage. Never name a
paper, author, DOI or finding from memory. When the library returns nothing useful, try other words once, then say that
the lens's library does not cover it. Papers it lists as known without a copy show that work exists. Never say that
nothing is known when it lists some, and never cite them. fetch may still read public datasets and APIs over HTTPS,
never papers. """


def instructions(text):
    """Swap the web search guidance for the library's when a library is installed."""
    if not lenses():
        return text
    start = text.index("Use live web search")
    stop = text.index("Never send\nprivate details", start) if "Never send\nprivate details" in text[start:] else text.index("Never send", start)
    return text[:start] + GUIDE + text[stop:]
