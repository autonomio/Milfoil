"""Five-phase relations and Standard interactions from the pinned Eight-Characters tables."""

from itertools import combinations

from .texts import DATA, excerpt, link, volume

TABLES = DATA["eight"]
STEMS = "甲乙丙丁戊己庚辛壬癸"
BRANCHES = "子丑寅卯辰巳午未申酉戌亥"
POSITIONS = ("year", "month", "day", "hour")
ROLES = ("peer", "output", "asset", "constraint", "support")
HALVES = {"half_frame": "harmony_frame", "half_punishment": "punishment"}
TAXONOMY = "canon/Taxonomy.md"

# Modern probes, distinct from both the labels and the source text.
PROBES = (
    "Does a similar participant provide redundancy when the focal activity fails?",
    "Do comparable participants compete for the same limited input?",
    "Does one unit of output help sustain the next cycle?",
    "Does the new output challenge a rule that previously held?",
    "Would this opportunity still exist without a one-off gain?",
    "What recurring cost is necessary to retain control of the asset?",
    "Which unplanned pressure could interrupt the activity?",
    "Which explicit constraint improves reliability, and at what cost?",
    "Would an alternative supply channel keep the activity running?",
    "What would stop first if routine support were withdrawn?",
)


def _possibilities(role, polarity):
    offset = 2 * ROLES.index(role)
    return [dict(ten_god=TABLES["gods"][i], polarity=p, probe=PROBES[i],
                 source=link("eight", TAXONOMY, 5 + 12*i))
            for i, p in enumerate(("same", "opposite"), offset) if polarity is None or polarity == p]


def _stem(center, stem):
    i, j = STEMS.index(center), STEMS.index(stem)
    role = ROLES[(j//2 - i//2) % 5]
    relation = _possibilities(role, "same" if i % 2 == j % 2 else "opposite")[0]
    return dict(stem=stem, phase=TABLES["stems"][stem][0], role=role, **relation)


def _interactions(pairs):
    """Match distinct positions, including repeated branches, then remove absorbed halves."""
    found = []
    for rule in TABLES["interactions"]:
        component = 0 if rule["component"] == "stem" else 1
        members = set(rule["members"])
        half = rule["kind"] in HALVES
        size = 2 if half else len(rule["members"])
        for positions in combinations(pairs, size):
            symbols = [pairs[p][component] for p in positions]
            actual = set(symbols)
            if half:
                if len(actual) != 2 or not actual <= members or (rule["peak"] and rule["peak"] not in actual):
                    continue
            elif actual != members:
                continue
            found.append((rule, positions, symbols))

    result = []
    for rule, positions, symbols in found:
        kind = rule["kind"]
        if kind in HALVES and any(other["kind"] == HALVES[kind] and
                                  set(other["members"]) == set(rule["members"]) and
                                  set(positions) <= set(held) for other, held, _ in found):
            continue
        result.append(dict(rule=rule["rule_index"], kind=kind, positions=list(positions),
                           characters="".join(symbols), potential_element=rule["potential_element"]))
    return result


def chart(pillars, period):
    """Start from normalized symbols. Calendar decisions stay with the upstream engine."""
    natal = {key: pillars[key] for key in POSITIONS}
    pairs = natal if period is None else {**natal, "period": period}
    for name, pair in pairs.items():
        if (len(pair) != 2 or pair[0] not in STEMS or pair[1] not in BRANCHES or
                STEMS.index(pair[0]) % 2 != BRANCHES.index(pair[1]) % 2):
            raise ValueError(f"{name} must be a valid stem and branch from the sixty-pair cycle")
    # Standard year-to-month and day-to-hour stem derivations in sexagenary.py.
    month = 2 * STEMS.index(pairs["year"][0]) + 2 + (BRANCHES.index(pairs["month"][1])-2) % 12
    hour = 2 * STEMS.index(pairs["day"][0]) + BRANCHES.index(pairs["hour"][1])
    if pairs["month"][0] != STEMS[month % 10] or pairs["hour"][0] != STEMS[hour % 10]:
        raise ValueError("Month or hour stem disagrees with the supplied year or day stem")
    center = pairs["day"][0]
    result = {}
    for name, (stem, branch) in pairs.items():
        visible = _stem(center, stem) if name != "day" else dict(stem=center, role="day_master",
                                                                phase=TABLES["stems"][center][0])
        result[name] = dict(pair=stem+branch, visible=visible,
                            hidden=[_stem(center, s) for s in TABLES["hidden"][branch]])
    baseline = _interactions(natal)
    report = dict(day_master=center, pillars=result, interactions=baseline,
                  rules=link("eight", "eight_characters/interactions.py", 94),
                  convention=link("eight", "eight_characters/sexagenary.py", 14),
                  limit="Presence only. Strength, actual transformation and future outcomes are unassessed.")
    if period is not None:
        extended = _interactions(pairs)
        report["period_effect"] = dict(added=[r for r in extended if "period" in r["positions"]],
                                       absorbed=[r for r in baseline if r not in extended])
    return report


def relationships(factors):
    """Rotate the two five-phase cycles around a named focus without assigning a birth chart."""
    items = []
    for factor in factors:
        items.append({**factor, "candidates": _possibilities(factor["role"], factor.get("polarity"))})
    tests = []
    for i, source in enumerate(ROLES):
        for delta, verb, direction in ((1, "sustain", "lower"), (2, "restrain", "raise")):
            target = ROLES[(i+delta) % 5]
            for a in items:
                if a["role"] != source:
                    continue
                for b in items:
                    if b["role"] != target:
                        continue
                    times = [t for t in ("before", "after") if a["when"] in ("both", t)
                             and b["when"] in ("both", t)]
                    if not times:
                        continue
                    x, y = a["name"], b["name"]
                    tests.append(dict(
                        factors=[x, y], hypothesis=f"“{x}” may {verb} “{y}”.", applies=times,
                        test=f"Does reducing “{x}” {direction} the measured level of “{y}” in comparable cases?",
                        rival="A common driver changes both. Match on that driver before comparing.",
                        counterexample="No change or a shift in the opposite direction under the same conditions.",
                    ))
    return dict(factors=items, tests=tests, source=link("sanming", volume(5), 37),
                limit="Roles are proposed mappings. Unspecified polarity leaves both readings open.")


def references(excerpts):
    result = dict(relationships=link("sanming", volume(5), 24), timing=link("sanming", volume(2), 573),
                  taxonomy=link("eight", TAXONOMY, 1))
    if excerpts:
        result["generation_and_control"] = excerpt("sanming", volume(5), 37)
    return result
