"""Pinned sources for symbolic readings. Only the explicit install command downloads text."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


DATA = json.loads(files("solvergen").joinpath("data/symbolic.json").read_text(encoding="utf-8"))
SOURCES = DATA["sources"]


def volume(juan):
    return f"translation/juan-{juan:02}.md"


def link(work, path, line):
    source = SOURCES[work]
    return (f"https://github.com/mikkokotila/{source['repository']}/blob/"
            f"{source['revision']}/{path}#L{line}")


def _path(digest):
    return Path.home() / ".local" / "share" / "solvergen" / "texts" / digest


def _verify(data, digest, path):
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Different edition or damaged file: {path}")
    return data.decode("utf-8")


def install(root=None):
    """Populate a content-addressed cache from verified files, never from an agent request."""
    count = 0
    for source in SOURCES.values():
        for path, digest in source["files"].items():
            target = _path(digest)
            if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
                continue
            if root is not None:
                data = (root / source["repository"] / path).read_bytes()
            else:
                url = (f"https://raw.githubusercontent.com/mikkokotila/{source['repository']}/"
                       f"{source['revision']}/{path}")
                with urlopen(url, timeout=30) as response:
                    data = response.read(2_000_000)
            _verify(data, digest, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                handle.write(data)
            Path(handle.name).replace(target)
            count += 1
    return {"installed": count, "verified": sum(len(s["files"]) for s in SOURCES.values())}


def _lines(work, path):
    digest = SOURCES[work]["files"][path]
    try:
        data = _path(digest).read_bytes()
    except FileNotFoundError as error:
        raise RuntimeError("Run solvergen texts install for local excerpts and searches") from error
    return _verify(data, digest, path).splitlines()


def excerpt(work, path, line, limit=450):
    """Return a bounded passage with a stable location, preserving editorial attribution."""
    raw = _lines(work, path)[line - 1]
    text = re.sub(r"\[\^[^\]]+\]", "", raw.lstrip("# ").replace("**", ""))
    return {"text": text[:limit], "truncated": len(text) > limit, "source": link(work, path, line)}


def search(query, work=None, limit=5):
    """Find literal phrases across the installed edition in publication order."""
    term = query.strip().lower()
    if not term or not 1 <= limit <= 20:
        raise ValueError("Supply a phrase and a limit between 1 and 20")
    matches = []
    for name in ([work] if work else SOURCES):
        for path in SOURCES[name]["files"]:
            for index, text in enumerate(_lines(name, path), 1):
                at = text.lower().find(term)
                if at >= 0 and not text.startswith("<!--"):
                    start = max(0, at - 120)
                    matches.append(dict(work=name, source=link(name, path, index), text=text[start:start+480]))
                    if len(matches) == limit:
                        return matches
    return matches


def main(argv):
    parser = argparse.ArgumentParser(prog="solvergen texts", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("install", help="Download and verify the edition, or import local files")
    fetch.add_argument("--from-dir", type=Path, help="Parent of the three named checkouts")
    find = commands.add_parser("find", help="Search local text for an exact phrase")
    find.add_argument("query")
    find.add_argument("--work", choices=SOURCES)
    find.add_argument("--limit", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        result = install(args.from_dir) if args.command == "install" else search(args.query, args.work, args.limit)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))
