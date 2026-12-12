"""Resolve local paper files and recursively scan corpus directories."""

from pathlib import Path


PAPER_SUFFIXES = {".pdf", ".txt"}


def paper_paths(papers):
    inputs = (papers,) if isinstance(papers, (str, Path)) else papers
    files = {}
    for path in map(Path, inputs):
        if path.is_dir():
            matches = sorted(
                item for item in path.rglob("*")
                if item.suffix.lower() in PAPER_SUFFIXES and item.is_file() and not item.is_symlink()
                and all(not part.startswith(".") for part in item.relative_to(path).parts)
            )
            if not matches:
                raise ValueError(f"No PDF or text papers found in {path}")
        elif path.is_file() and path.suffix.lower() in PAPER_SUFFIXES:
            matches = (path,)
        else:
            raise ValueError(f"Expected a local PDF, UTF-8 text file, or paper directory: {path}")
        files.update((item.resolve(), None) for item in matches)
    if not files:
        raise ValueError("Provide at least one local paper or corpus directory")
    return list(files)
