"""Read from the bottom upward. Figures, line locations and chart order come from Zhezhong."""

from itertools import combinations

from .texts import DATA, excerpt, link, volume

FIGURES = {int(k): v for k, v in DATA["figures"].items()}
BY_LINES = {f["lines"]: n for n, f in FIGURES.items()}
TRIGRAMS = {"111": "Qian 乾", "000": "Kun 坤", "100": "Zhen 震", "010": "Kan 坎",
            "001": "Gen 艮", "011": "Xun 巽", "101": "Li 離", "110": "Dui 兌"}
RULE_LINES = (511, 523, 547, 571, 607, 619, 631)

# Original questions for testing an analogy. These are not translated statements.
QUESTIONS = (
    "Which early capability needs room to develop before you rely on it?",
    "Whose lead would make the existing support more useful?",
    "Which coordination problem needs an owner before you expand?",
    "What can a beginner try once before asking for another explanation?",
    "Which visible condition would end the wait?",
    "At what point does extending a dispute cost more than settling it?",
    "Who has both the experience and the authority to coordinate a response?",
    "What commitment would hold the participants together after the first success?",
    "Which small restraint is accumulating potential without releasing it?",
    "Which part of the next step exposes you to a disproportionate reaction?",
    "Which exchange between levels keeps things working, and how would you detect its loss?",
    "Where has communication stopped despite both sides remaining active?",
    "Would cooperation survive outside the original group?",
    "Which resource is abundant but poorly governed?",
    "What quiet improvement could be carried through to completion?",
    "Would enthusiasm persist once coordination costs become visible?",
    "Which lead is worth following, and when would you change course?",
    "What caused the accumulated damage and what will prevent its return after repair?",
    "When would today's favorable trend begin to reverse?",
    "Which behavior changes merely because someone is watching?",
    "Which specific obstruction needs an explicit ruling?",
    "How much improvement survives removal of the presentation?",
    "What has already lost its foundation, and what can still be preserved?",
    "What small recurring signal marks a genuine return?",
    "Which apparent gain disappears without intervention?",
    "How can stored capability be made available outside its original setting?",
    "Which inputs sustain the system, and who supplies them?",
    "Which support is carrying more load than it can sustain?",
    "Can the response be repeated through a second disruption?",
    "What must remain available for the apparent clarity to persist?",
    "Is one side responding to the other, or are both responding to an outside event?",
    "What can change while the underlying commitment remains stable?",
    "What can be preserved by withdrawing early?",
    "What limits the use of newly acquired strength?",
    "Does increased recognition reflect measurable progress?",
    "Which capability needs protection while conditions are unfavorable?",
    "Which responsibilities inside the group are ambiguous?",
    "Where could opposing views still agree on a small action?",
    "Which blocked route would benefit from outside assistance?",
    "Once the obstruction is gone, which intervention should also end?",
    "Which reduction preserves the purpose at lower cost?",
    "Where would an additional resource create the largest observable benefit?",
    "What should be disclosed before a decisive intervention?",
    "What small new influence might become difficult to reverse?",
    "What shared purpose would justify bringing these participants together?",
    "What would count as the next sustainable step upward?",
    "What evidence could be trusted when assurances have lost credibility?",
    "Is the shared resource scarce, or does access fail at the last step?",
    "What evidence would make a change of rules credible to those affected?",
    "Which process turns the available inputs into something others can actually use?",
    "Which essential function continues through a sudden disturbance?",
    "Which continuing action adds risk after its purpose has been met?",
    "Which intermediate stage must stabilize before the next advance?",
    "Who bears obligations without corresponding authority?",
    "How would you recognize that peak output has already passed?",
    "What can a temporary participant safely commit to?",
    "Which small repeated influence produces a lasting change?",
    "Will agreement persist when participants can dissent privately?",
    "What common reference could reconnect dispersed groups?",
    "Where does a useful limit become costly enough to defeat its purpose?",
    "What costly action would distinguish sincerity from a convenient signal?",
    "Can a smaller intervention succeed where a large commitment would fail?",
    "Which early sign of disorder would you monitor after apparent completion?",
    "What remains untested in the final step of the crossing?",
)


def _figure(number, excerpts):
    f = FIGURES[number]
    bits = f["lines"]
    juan, line = f["image"]
    image = excerpt("iching", volume(juan), line) if excerpts else link("iching", volume(juan), line)
    return dict(number=number, title=f["title"], bottom_up=bits, lower=TRIGRAMS[bits[:3]], great_image=image,
                upper=TRIGRAMS[bits[3:]], question=QUESTIONS[number-1],
                source=link("iching", volume(f["juan"]), f["locations"][0]))


def select(original, resulting, moving):
    """Zhu Xi's method in Juan 20, first choice first. 0 = Judgment and 7 = Using."""
    count = len(moving)
    if count == 0:
        return [(original, 0)]
    if count <= 2:
        return [(original, i) for i in sorted(moving, reverse=True)]
    if count == 3:
        # The first ten lexicographic triples all contain position 1.
        both = [(original, 0), (resulting, 0)]
        return both if 1 in moving else both[::-1]
    if count <= 5:
        return [(resulting, i) for i in range(1, 7) if i not in moving]
    return [(original, 7)] if original in (1, 2) else [(resulting, 0)]


def _reading(number, index, excerpts):
    figure = FIGURES[number]
    path = volume(figure["juan"])
    location = figure["locations"][index]
    label = {0: "judgment", 7: "using"}.get(index, f"line_{index}")
    result = dict(hexagram=number, section=label, source=link("iching", path, location))
    if excerpts:
        result["statement"] = excerpt("iching", path, location)
        # In this pinned edition the first commentator begins six lines after the statement.
        result["first_comment"] = excerpt("iching", path, location+6)
    if index == 0 and "continuation" in figure:
        line = figure["continuation"]
        result["continued"] = excerpt("iching", path, line) if excerpts else link("iching", path, line)
    return result


def interpret(start, end, names, excerpts):
    """Compare two binary figures. Caller fixes line meanings and orientation."""
    original, resulting = BY_LINES[start], BY_LINES[end]
    moving = [i+1 for i, (a, b) in enumerate(zip(start, end, strict=True)) if a != b]
    changes = []
    for i, j in combinations(range(6), 2):
        if j-i in (1, 3) and (start[i] != start[j]) != (end[i] != end[j]):
            changes.append(dict(kind="adjacency" if j-i == 1 else "correspondence",
                                positions=[i+1, j+1], factors=[names[i], names[j]],
                                complementary_after=end[i] != end[j]))
    return dict(
        original=_figure(original, excerpts), resulting=_figure(resulting, excerpts),
        moving=moving, factors=names,
        values=[{("0", "1"): 6, ("1", "1"): 7, ("0", "0"): 8, ("1", "0"): 9}[pair]
                for pair in zip(start, end, strict=True)],
        priority=[_reading(n, i, excerpts) for n, i in select(original, resulting, moving)],
        method="Zhu Xi, Primer, Juan 20. Priority order is highest first.",
        rule=link("iching", volume(20), RULE_LINES[len(moving)]),
        competing_reading=link("iching", volume(20), 4271),
        changed_relations=changes, relations_source=link("iching", volume(0), 757),
    )
