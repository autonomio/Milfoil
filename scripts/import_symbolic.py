"""Rebuild the small reference tables from the three pinned, trusted source checkouts."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

REVISIONS = {
    "iching": ("Yuzuan-Zhouyi-Zhezhong", "accfdea3f8756d03d249ab752eb34fa70fd4f174"),
    "sanming": ("Sanming-Tongshui", "7135c3f6271990830266de2d0c9b80acabdaaeec"),
    "eight": ("Eight-Characters", "36648ebacc8f9e976860e13178825e38f7ebb50b"),
}
DATA = Path(__file__).resolve().parents[1] / "solvergen" / "data"


def volumes(root):
    sources = {}
    for work, (repository, revision) in REVISIONS.items():
        folder = root / repository
        if work == "eight":
            paths = [folder / "canon" / "Taxonomy.md"]
        else:
            paths = sorted((folder / "translation").glob("juan-*.md"))
            paths.append(folder / "translation" / ("front-matter.md" if work == "iching" else "preface.md"))
        files = {path.relative_to(folder).as_posix(): sha256(path.read_bytes()).hexdigest() for path in paths}
        if len(files) != {"iching": 24, "sanming": 13, "eight": 1}[work]:
            raise ValueError(f"Incomplete collection for {work}")
        sources[work] = dict(repository=repository, revision=revision, files=files)
    return sources


def figures(folder):
    result = {}
    for juan in range(1, 9):
        for line, text in enumerate((folder / f"juan-{juan:02}.md").read_text(encoding="utf-8").splitlines(), 1):
            if title := re.fullmatch(r"## (\d+)\. (.+)", text):
                number = int(title[1])
                entry = dict(title=title[2], juan=juan, lines="", locations=[])
                result[number] = entry
            elif text.startswith("### "):
                # Decrease has a two-part Judgment. Preserve both in one reference.
                if text.startswith("### What should be used?"):
                    entry["continuation"] = line
                    continue
                entry["locations"].append(line)
                if value := re.match(r"### (?:First |Top )?(Six|Nine)\b", text):
                    entry["lines"] += "1" if value[1] == "Nine" else "0"
    if list(result) != list(range(1, 65)) or len({v["lines"] for v in result.values()}) != 64:
        raise ValueError("Expected 64 distinct King Wen figures")
    for number, item in result.items():
        if len(item["locations"]) != 7 + (number <= 2) or len(item["lines"]) != 6:
            raise ValueError(f"Incomplete line data for {number}")
    for juan in (11, 12):
        for line, text in enumerate((folder / f"juan-{juan:02}.md").read_text(encoding="utf-8").splitlines(), 1):
            if title := re.fullmatch(r"## (\d+)\. (.+)", text):
                number = int(title[1])
            elif text.startswith("### Great Image:"):
                result[number]["image"] = [juan, line]
    if not all("image" in item for item in result.values()):
        raise ValueError("Missing Great Image")
    # Independent reference, Juan 20, note j20-chart-order. Read from both endpoints.
    text = (folder / "juan-20.md").read_text(encoding="utf-8")
    cells = re.findall(r"\*\*(\d+)\.\*\* !\[[^\]]+hexagram (\d+)\]", text)
    masks = [c for size in range(7) for c in combinations(range(6), size)]
    seen = set()
    for offset in range(0, len(cells), 64):
        chart = cells[offset:offset+64]
        if [int(i) for i, _ in chart] != list(range(1, 65)):
            raise ValueError("Incomplete transformation chart")
        for order in (chart, chart[::-1]):
            origin = int(order[0][1])
            seen.add(origin)
            start = result[origin]["lines"]
            for mask, (_, target) in zip(masks, order, strict=True):
                changed = "".join(str(int(bit) ^ (i in mask)) for i, bit in enumerate(start))
                if changed != result[int(target)]["lines"]:
                    raise ValueError(f"Chart disagrees for {origin} to {target}")
    if len(cells) != 2048 or seen != set(result):
        raise ValueError("Missing transformation charts")
    return result


def eight_tables(folder):
    # This maintainer command imports the trusted upstream engine. Runtime never imports a checkout.
    sys.path.insert(0, str(folder))
    from eight_characters.data import STEMS
    from eight_characters.interactions import INTERACTION_RULES
    from eight_characters.mappings import hidden_stems_lookup, ten_gods_lookup
    from eight_characters.ten_gods import TEN_GOD_NAMES

    roles = ten_gods_lookup()
    stems = "甲乙丙丁戊己庚辛壬癸"
    if len(roles) != 100 or len(INTERACTION_RULES) != 44:
        raise ValueError("Incomplete Eight-Characters tables")
    for i, center in enumerate(stems):
        for j, other in enumerate(stems):
            index = 2 * ((j // 2 - i // 2) % 5) + (i + j) % 2
            if roles[center, other] != TEN_GOD_NAMES[index]:
                raise ValueError("Relationship table disagrees with phase cycle")
    (DATA / "Eight-Characters-MIT.txt").write_bytes((folder / "LICENSE.md").read_bytes())
    return dict(stems={s: [STEMS[s]["element"], STEMS[s]["polarity"]] for s in stems},
                hidden=hidden_stems_lookup(), gods=TEN_GOD_NAMES,
                interactions=[asdict(rule) for rule in INTERACTION_RULES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    folder = parser.parse_args().root.resolve()
    data = dict(sources=volumes(folder), figures=figures(folder / REVISIONS["iching"][0] / "translation"),
                eight=eight_tables(folder / REVISIONS["eight"][0]))
    (DATA / "symbolic.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
