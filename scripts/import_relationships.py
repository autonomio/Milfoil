"""Rebuild the two aggregate references from local, unmodified study CSVs."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path


DIGESTS = {
    "fix.csv": "c2adc0d68dbc15c4f5ec5f0eb9a05a988cc049a9c086b82f796521a642b6eae9",
    "rand.csv": "bc2999d6ad44c60f2b93361eb46b75614b1f600967ae061c76ae51184a80848a",
    "source_data.csv": "97b051780a97e817248e02bdee3ca70c07130f7fd6ee0e68eae234e5c24cdaeb",
}


def rows(directory, name):
    path = directory / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected source digest for {name}")
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def cooperation(records):
    sessions = defaultdict(Counter)
    contexts = defaultdict(Counter)
    for row in records:
        choice = row["action_player"]
        sessions[row["session"]][choice] += 1
        contexts["all"][choice] += 1
        if int(row["round"]) > 1:
            contexts[row["prev"]][choice] += 1

    def rates(groups):
        return {key: f"{counts['C']}/{counts.total()}" for key, counts in sorted(groups.items())}

    return {"sessions": rates(sessions), "rates": rates(contexts)}


def friendship(records):
    groups = defaultdict(Counter)
    for row in records:
        change = int(row["soc_dist2"]) - int(row["soc_dist1"])
        group = groups["closer" if change < 0 else "apart" if change > 0 else "stable"]
        group["pairs"] += 1
        for region, value in row.items():
            if "_Limbic_OFC_" in region:
                group[region] += Decimal(value)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing fix.csv, rand.csv and source_data.csv")
    directory = parser.parse_args().directory
    data = {
        "reciprocity": {"fixed": cooperation(rows(directory, "fix.csv")),
                        "shuffled": cooperation(rows(directory, "rand.csv"))},
        "friendship": friendship(rows(directory, "source_data.csv")),
    }
    print(json.dumps(data, default=str, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
