"""Stream local survey scores without storing participant rows or identifiers."""

from contextlib import contextmanager
import csv
from fractions import Fraction
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from .solver_bounds import _rational


@contextmanager
def _table(path, member):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            name = member or "zrce18mo99_fd4.tsv"
            matches = [f for f in archive.infolist() if not f.is_dir() and Path(f.filename).name == name]
            if len(matches) != 1:
                raise ValueError("Expected one matching table in the archive")
            with archive.open(matches[0]) as stream:
                yield stream, name
    else:
        if member:
            raise ValueError("--member requires a ZIP archive")
        with path.open("rb") as stream:
            yield stream, path.name


def summarize(path, column=None, member=None):
    """Compute an observation-weighted mean over complete fields in a CSV or TSV."""
    fields = [column] if column else ["RS1", "RS3", "RS4"]
    count = skipped = 0
    total = Fraction()
    with _table(path, member) as (stream, name), TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
        delimiter = "," if name.lower().endswith(".csv") else "\t"
        rows = csv.reader(text, delimiter=delimiter, strict=True)
        header = next(rows, [])
        if any(header.count(key) != 1 for key in fields):
            raise ValueError("Missing or duplicate score column")
        indices = [header.index(key) for key in fields]
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Unexpected field count on line {rows.line_num}")
            values = [row[i].strip() for i in indices]
            if any(value in ("", "NA") for value in values):
                skipped += 1
                continue
            scores = list(map(_rational, values))
            if column:
                total += scores[0]
            else:
                if any(not 0 <= score <= 10 for score in scores):
                    raise ValueError(f"Expected 0 to 10 ratings on line {rows.line_num}")
                need, mood, annoyance = scores
                total += (need + mood + 10 - annoyance) / 3
            count += 1
    if not count:
        raise ValueError("No complete observations")
    return {"measure": column or "relationships/relationship-satisfaction",
            "observations": count, "missing": skipped, "mean": str(total / count)}


def mean_plan(summary, target):
    """Only the requested aggregate enters a plan or evidence journal."""
    mean = summary["mean"]
    return {"claims": [{
        "id": "local-mean", "question": "empirical_validity",
        "statement": "The mean over complete local observations lies in the requested interval.",
        "domain": summary,
        "assumptions": ["Each included row has equal weight. No model fitting or population inference."],
        "parameters": {"interval": {"box": {"mean": [mean, mean]}, "expression": "mean", "target": target}},
        "stages": [{"solvers": ["interval"]}],
    }]}
