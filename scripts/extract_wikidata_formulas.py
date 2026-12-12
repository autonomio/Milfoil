#!/usr/bin/env python3
"""Extract P2534 candidates from local Wikidata Special:EntityData JSON files."""

import argparse
import json
from pathlib import Path


def candidates(snapshot):
    for identifier, entity in snapshot["entities"].items():
        for statement in entity.get("claims", {}).get("P2534", []):
            data = statement["mainsnak"].get("datavalue", {})
            if statement["rank"] == "deprecated" or not isinstance(data.get("value"), str):
                continue
            revision = entity["lastrevid"]
            yield {
                "entity": identifier, "revision": revision, "statement": statement["id"],
                "rank": statement["rank"], "formula": data["value"],
                "url": f"https://www.wikidata.org/w/index.php?title={identifier}&oldid={revision}#P2534",
                "qualifiers": statement.get("qualifiers", {}), "references": statement.get("references", []),
            }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for path in args.snapshots:
        for record in candidates(json.loads(path.read_text(encoding="utf-8"))):
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
