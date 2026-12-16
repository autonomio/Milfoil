"""Matching and partner choice."""

from itertools import product
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "theorem",
    "title": "Matching and partner choice",
    "native": "Two applicants and two single-place programs rank each other. One side makes offers down its lists. The other holds "
              "the best offer so far and lets go of it for a better one.",
    "relation": "Offers go to the favorite that has not yet refused. The pairs at the end are stable. No applicant and program "
                "would both rather have each other, and the offering side does as well as in any stable set of pairs.",
    "inputs": {
        "first": "favorite program of applicant 0",
        "second": "favorite program of applicant 1",
        "program0": "preferred applicant at program 0",
        "program1": "preferred applicant at program 1",
        "programs_propose": "1 if programs make the offers, 0 if applicants do",
        "applicants_settle": "1 if applicants accept their second choice, 0 if they would rather stay alone",
        "programs_settle": "1 if programs accept their second choice, 0 if they would rather stay empty",
        "final": "1 if the first acceptable offer is taken for good, 0 if it is only held",
    },
    "outputs": {
        "assignment0": "program for applicant 0, -1 for none",
        "assignment1": "program for applicant 1, -1 for none",
        "proposals": "total number of offers",
        "blocking": "applicants and programs that would both rather have each other",
    },
    "domain": "Every input is 0 or 1. One place per program. Offers come one at a time, with applicant or program 0 first.",
    "example": {"first": 0, "second": 0, "program0": 1, "program1": 0, "programs_propose": 0, "applicants_settle": 1,
                "programs_settle": 1, "final": 0},
    "transfers": [{
        "target": "Pairing jobs to machines",
        "mapping": "Jobs rank two machines, and each machine ranks the jobs by its own priority.",
        "limit": "Preference stability need not minimize completion time or maximize total output.",
    }],
    "sources": [
        "https://www.nobelprize.org/uploads/2018/06/shapley-lecture.pdf#page=1",
    ],
}


@finite_inputs(SPEC)
def predict(first, second, program0, program1, programs_propose=0, applicants_settle=1, programs_settle=1, final=0):
    if any(v not in (0, 1) for v in (first, second, program0, program1, programs_propose, applicants_settle, programs_settle, final)):
        raise ValueError(SPEC["domain"])
    applicants = [[int(v), 1 - int(v)][:1 + int(applicants_settle)] for v in (first, second)]
    programs = [[int(v), 1 - int(v)][:1 + int(programs_settle)] for v in (program0, program1)]
    if programs_propose:
        found, offers = _pairs(programs, applicants, final)
        pairs = {i: j for j, i in found.items()}
    else:
        pairs, offers = _pairs(applicants, programs, final)
    return dict(assignment0=pairs.get(0, -1), assignment1=pairs.get(1, -1), proposals=offers,
                blocking=len(_blocking(applicants, programs, pairs)))


def _pairs(proposers, receivers, final=False):
    """Match any two lists of rankings, best first. Whoever is missing from a ranking is refused."""
    rank = [{i: place for place, i in enumerate(liked)} for liked in receivers]
    held, asked, offers, waiting = {}, [0] * len(proposers), 0, list(range(len(proposers)))[::-1]
    while waiting:
        i = waiting.pop()
        if asked[i] == len(proposers[i]):
            continue
        j = proposers[i][asked[i]]
        asked[i] += 1
        offers += 1
        if i in rank[j] and (j not in held or not final and rank[j][i] < rank[j][held[j]]):
            if j in held:
                waiting.append(held[j])
            held[j] = i
        else:
            waiting.append(i)
    return {i: j for j, i in held.items()}, offers


def _blocking(first, second, pairs):
    """Pairs outside the matching in which each would rather have the other."""
    taken = {j: i for i, j in pairs.items()}

    def prefers(ranking, new, old):
        return new in ranking and (old is None or ranking.index(new) < ranking.index(old))
    return [(i, j) for i, liked in enumerate(first) for j in liked
            if pairs.get(i) != j and prefers(liked, j, pairs.get(i)) and prefers(second[j], i, taken.get(j))]


def sample(r):
    return {key: r.randint(0, 1) for key in SPEC["inputs"]}


def own_test():
    return [
        shows("Offers taken for good can leave two who both want to switch", predict(0, 0, 1, 0, final=1)["blocking"], ">", 0),
        shows("Change the program's ranking and nobody does", predict(0, 0, 0, 0, final=1)["blocking"], "=", 0),
        shows("Offers that are only held never leave such a pair", predict(0, 0, 1, 0)["blocking"], "=", 0),
        shows("An applicant who refuses the second choice stays alone", predict(0, 0, 1, 0, applicants_settle=0)["assignment0"], "=", -1),
    ]


def invariants():
    def one_place(x):
        y = predict(**x)
        taken = [a for a in (y["assignment0"], y["assignment1"]) if a >= 0]
        return len(taken), len(set(taken))

    def stable(x):
        y = predict(**x | dict(final=0))
        wants, likes = (x["first"], x["second"]), (x["program0"], x["program1"])
        got = (y["assignment0"], y["assignment1"])
        count = 0
        for i in (0, 1):
            for j in (0, 1):
                holder = got.index(j) if j in got else -1
                applicant = wants[i] == j and got[i] != j or x["applicants_settle"] and got[i] == -1
                program = likes[j] == i and holder != i or x["programs_settle"] and holder == -1
                count += bool(applicant and program)
        return count, 0

    def relabeled(x):
        other = x | dict(first=1 - x["first"], second=1 - x["second"], program0=x["program1"], program1=x["program0"], final=0)
        here, there = predict(**x | dict(final=0)), predict(**other)

        def swapped(a):
            return a if a < 0 else 1 - a
        return here["assignment0"] + 3 * here["assignment1"], swapped(there["assignment0"]) + 3 * swapped(there["assignment1"])

    def alone(x):
        a, b = (predict(**x | dict(programs_propose=side, final=0)) for side in (0, 1))
        return (a["assignment0"] < 0) + 2 * (a["assignment1"] < 0), (b["assignment0"] < 0) + 2 * (b["assignment1"] < 0)

    return [holds("One place per applicant and program", sample, one_place),
            holds("Held offers never leave two who would rather have each other", sample, stable),
            holds("Renaming the programs renames the pairs", sample, relabeled),
            holds("Whichever side makes the offers, the same ones stay alone", sample, alone)]


def evidence():
    """Laboratory markets where everybody's wishes are known. Who ends up with whom, and how often nobody would switch."""
    errors, data = {}, table("pairs")
    for row in data["rows"]:
        first, second, pairs = row["first"], row["second"], {tuple(pair) for pair in row["pairs"]}
        lists = [[sorted(range(len(worth)), key=lambda j: -worth[j]) for worth in side] for side in (first, second)]
        stable = set(_pairs(*lists)[0].items())
        joint, free = set(), (set(range(len(first))), set(range(len(second))))
        for i, j in sorted(((i, j) for i in free[0] for j in free[1]), key=lambda p: -first[p[0]][p[1]] - second[p[1]][p[0]]):
            if i in free[0] and j in free[1]:
                joint.add((i, j))
                free[0].remove(i)
                free[1].remove(j)
        errors.setdefault(row["session"], []).append([100 * (1 - len(guess & pairs) / len(stable)) for guess in (stable, joint)])
    seats, schools = {}, table("schools")
    for row in schools["rows"]:
        priorities, places, got = row["priorities"], row["places"], row["got"]
        ranked = {(i, j) for j, liked in enumerate(priorities) for i in liked[:places[j]]}
        right = [sum(got[i][j] for i, j in guess) for guess in (_seated(row["wishes"], priorities, places), ranked)]
        seats.setdefault(f"{row['paper']} {row['session']}", []).append([*right, sum(map(sum, got))])
    # Whatever the wishes, held offers leave nobody who would switch.
    always, promised = {}, 100 * mean(not predict(*wishes)["blocking"] for wishes in product((0, 1), repeat=4))
    papers = table("stability")
    shares = {row["paper"]: mean(row["stable"]) for row in papers["rows"]}
    for paper, share in shares.items():
        usual = mean(other for name, other in shares.items() if not held_back(name) and name != paper)
        always[paper] = [abs(promised - share), abs(usual - share)]
    return [versus({session: [mean(e) for e in zip(*markets)] for session, markets in errors.items()},
                   rival="pairing first whoever earns most together", unit="laboratory sessions", error="% of pairs forecast wrongly",
                   source=data["source"], locator=data["locator"],
                   scope="One study. People made offers freely on both sides. Markets with several stable sets of pairs are left out, "
                         "because the rule does not say which comes about. At 21 speed-dating evenings, where nobody has to settle for "
                         "one partner, pairing the highest joint liking did as well."),
            versus({session: [100 * (1 - right / filled) for right in guesses]
                    for session, (*guesses, filled) in ((s, map(sum, zip(*markets))) for s, markets in seats.items())},
                   rival="each school taking the students it ranks highest", unit="laboratory sessions",
                   error="% of places forecast wrongly", source=schools["source"], locator=schools["locator"],
                   scope="Three papers by two teams. Students hand in any list they like and a computer holds the offers, so this tests "
                         "whether people state their true wishes. Wishes and priorities are set by the experimenters. Where first "
                         "choices were settled for good, many hid their wishes and half of the forecast places were wrong on the half "
                         "of the sessions used for choosing."),
            versus(always, rival="one usual share for every experiment", unit="papers", error="points off the share of stable markets",
                   source=papers["source"], locator=papers["locator"],
                   scope="Held offers, six groups of authors. The rule promises that every market ends stable. It keeps that promise "
                         "for the lists people hand in, and many do not state their true wishes. On the half of the papers used for "
                         "choosing, 64 % of the markets ended stable.")]


def _seated(wishes, priorities, places):
    """Pairs of applicants and programs with several places. Each applicant asks for a program's places one after another."""
    place = [(j, k) for j, many in enumerate(places) for k in range(many)]
    lists = [[place.index((j, k)) for j in liked for k in range(places[j])] for liked in wishes]
    return {(i, place[s][0]) for i, s in _pairs(lists, [priorities[j] for j, _ in place])[0].items()}


def checks():
    return [
        compare("Distinct choices", predict(1, 0, 0, 1)["assignment0"], 1,
                method="both applicants obtain their top choice"),
        compare("Shared favorite", predict(0, 0, 1, 0)["assignment0"], 1,
                method="program zero would form a blocking pair with applicant one otherwise"),
        compare("Job reassignment", predict(1, 1, 0, 0)["proposals"], 3,
                method="two original requests and one reassignment"),
        compare("Offers from the other side", predict(0, 1, 1, 0, programs_propose=1)["assignment0"], 1,
                method="crossed wishes give every program its favorite when programs make the offers"),
        compare("Forty random markets of four and four", _searched(), 0,
                method="search of all 24 sets of pairs for the stable one the offering side likes best"),
    ]


def _searched():
    """Count random markets in which the offers miss the offering side's best stable set of pairs."""
    from itertools import permutations
    from random import Random

    r, missed = Random(0), 0
    for _ in range(40):
        first, second = ([r.sample(range(4), 4) for _ in range(4)] for _ in range(2))
        stable = [p for p in (dict(enumerate(order)) for order in permutations(range(4))) if not _blocking(first, second, p)]
        best = {i: min((pairs[i] for pairs in stable), key=first[i].index) for i in range(4)}
        missed += _pairs(first, second)[0] != best
    return missed
