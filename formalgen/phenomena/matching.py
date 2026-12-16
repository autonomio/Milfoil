"""Matching and partner choice."""

from math import exp, log
from statistics import mean, median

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
    papers, totals = table("stability"), table("rank_totals")
    return [versus({session: [[mean(e) for e in zip(*markets)]] for session, markets in errors.items()},
                   rivals=["pairing first whoever earns most together"], unit="laboratory sessions", error="% of pairs wrong",
                   source=data["source"], locator=data["locator"],
                   scope="One study. People made offers freely on both sides. Markets with several stable sets of pairs are left out, "
                         "because the rule does not say which comes about. At 21 speed-dating evenings, where nobody has to settle for "
                         "one partner, pairing the highest joint liking did as well."),
            versus({session: [[100 * (1 - right / filled) for right in guesses]]
                    for session, (*guesses, filled) in ((s, map(sum, zip(*markets))) for s, markets in seats.items())},
                   rivals=["each school taking the students it ranks highest"], unit="laboratory sessions",
                   error="% of places wrong", source=schools["source"], locator=schools["locator"],
                   scope="Three papers by two teams. Students hand in any list they like and a computer holds the offers, so this tests "
                         "whether people state their true wishes. Wishes and priorities are set by the experimenters. Where first "
                         "choices were settled for good, many hid their wishes and half of the forecast places were wrong on the half "
                         "of the sessions used for choosing."),
            versus(_stability(papers["rows"], totals["rows"]), unit="papers or laboratory sessions",
                   rivals=["always stable", "the usual share elsewhere", "nearest applicant count and rank bounds",
                           "nearest market sizes and rank bounds", "similar competition and rank bounds",
                           "nearest expected competition and rank bounds", "risk per applicant and rank bounds",
                           "risk per program and rank bounds", "risk per applicant pair including self and rank bounds",
                           "nearest applicant count and either side's preferred outcome",
                           "nearest applicant count and past markets with the same totals"],
                   error="points off the share of stable markets", source=papers["source"],
                   locator=papers["locator"] + ". " + totals["source"] + ". " + totals["locator"],
                   scope="The gain needs both settings. With only market sizes, estimate the risk of a blocking pair. With both "
                         "sides' rank totals and first-choice counts after assignment, count every market compatible with stability. "
                         "This is an upper bound. An unstable assignment can give the same totals. Neither setting alone settled "
                         "the comparison. Held offers guarantee stability for submitted lists, which may differ from true wishes.")]


def _seats(wishes, priorities, places):
    """Make one receiver per place. Everyone asks for a program's places in the same order."""
    school = [j for j, many in enumerate(places) for _ in range(many)]
    lists = [[s for j in liked for s, program in enumerate(school) if j == program] for liked in wishes]
    return school, lists, [priorities[j] for j in school]


def _seated(wishes, priorities, places):
    school, lists, receivers = _seats(wishes, priorities, places)
    return {(i, school[s]) for i, s in _pairs(lists, receivers)[0].items()}


def _stable_sets(first, second):
    """From the proposer optimum, eliminate each exposed rotation in turn."""
    rank = [{i: place for place, i in enumerate(liked)} for liked in second]
    pending, seen = [_pairs(first, second)[0]], set()
    while pending:
        pairs = pending.pop()
        key = tuple(pairs[i] for i in range(len(first)))
        if key in seen:
            continue
        seen.add(key)
        yield pairs
        owner = {j: i for i, j in pairs.items()}
        # Point to the holder of the next place willing to trade up to this applicant.
        wants = {}
        for i, liked in enumerate(first):
            for j in liked[liked.index(pairs[i]) + 1:]:
                if rank[j][i] < rank[j][owner[j]]:
                    wants[i] = owner[j]
                    break
        while wants:
            i, path = next(iter(wants)), []
            while i in wants and i not in path:
                path.append(i)
                i = wants[i]
            if i in path:
                pending.append(pairs | {v: pairs[wants[v]] for v in path[path.index(i):]})
            for v in path:
                del wants[v]


def stable_totals(wishes, priorities, places):
    """Possible (applicant ranks, program ranks, applicant firsts, program firsts) in small balanced markets.

    Lists contain zero-based IDs, best first. Ranks start at one. A program has one first choice even with several
    places. Absence rules out stability. Presence alone cannot establish it. Enumeration can take exponential time.
    """
    n, m = len(wishes), len(places)
    if (not n or len(priorities) != m or any(type(c) is not int or c < 1 for c in places) or sum(places) != n
            or any(sorted(row) != list(range(m)) for row in wishes)
            or any(sorted(row) != list(range(n)) for row in priorities)):
        raise ValueError("Supply complete rankings and one place per applicant in total.")
    school, first, second = _seats(wishes, priorities, places)
    totals = set()
    for pairs in _stable_sets(first, second):
        applicants = [wishes[i].index(school[s]) + 1 for i, s in pairs.items()]
        programs = [second[s].index(i) + 1 for i, s in pairs.items()]
        totals.add((sum(applicants), sum(programs), applicants.count(1), programs.count(1)))
    return totals


def _survival(n, m, others, exposure):
    rate = median(-log(p / 100) / exposure(a, b) for a, b, p in others)
    return exp(-rate * exposure(n, m))


def _competition(n, m):
    # Expected ordered pairs choosing the same program under independent uniform first choices.
    return n * (n - 1) / m


def stable_fraction(applicants, programs):
    """Rough advance estimate for held offers, assuming constant risk per competing pair. Inconclusive alone."""
    if any(type(x) is not int or x < 1 for x in (applicants, programs)):
        raise ValueError("Supply positive counts of applicants and programs.")
    others = [(r["applicants"], r["programs"], mean(r["stable"])) for r in table("stability")["rows"]
              if not held_back(r["paper"])]
    return _survival(applicants, programs, others, _competition)


def _stability(papers, markets):
    errors = {}
    sizes = {r["paper"]: (r["applicants"], r["programs"], mean(r["stable"])) for r in papers}
    for paper, (n, m, share) in sizes.items():
        others = [v for k, v in sizes.items() if k != paper and not held_back(k)]

        def nearest(distance):
            gaps = [distance(a, b) for a, b, _ in others]
            return mean(p for gap, (_, _, p) in zip(gaps, others) if gap == min(gaps))

        def survival(exposure):
            return 100 * _survival(n, m, others, exposure)

        closest = nearest(lambda a, b: abs(a - n))
        guesses = [survival(_competition), 100, mean(p for _, _, p in others), closest,
                   nearest(lambda a, b: (a - n)**2 + (b - m)**2), nearest(lambda a, b: abs(a*a/b - n*n/m)),
                   nearest(lambda a, b: abs(_competition(a, b) - _competition(n, m))),
                   survival(lambda a, b: a), survival(lambda a, b: b), survival(lambda a, b: a*a/b), closest, closest]
        errors[paper] = [[abs(share - guess) for guess in guesses]]

    sessions = {}
    for row in markets:
        sessions.setdefault(row["session"], []).append(row)
    for session, rows in sessions.items():
        others = [r for s, group in sessions.items() if s != session and not held_back(s)
                  and s.split()[0] == session.split()[0] for r in group]
        typical = mean(r["stable"] for r in others)
        guesses = []
        for row in rows:
            possible = stable_totals(row["wishes"], row["priorities"], row["places"])
            observed = tuple(row["totals"])
            # The two extreme assignments favor opposite sides. Compare each size rule above
            # with a shortcut using only these endpoints. A combined rank sum need not be monotone.
            left, right = min(possible), max(possible)
            bounds = all(min(a, b) <= t <= max(a, b) for a, b, t in zip(left, right, observed))
            bounds &= min(sum(left[:2]), sum(right[:2])) <= sum(observed[:2]) <= max(sum(left[:2]), sum(right[:2]))
            same = [r["stable"] for r in others if r["totals"] == row["totals"] and len(r["wishes"]) == len(row["wishes"])]
            guesses.append([observed in possible, 1, typical, *([bounds] * 7), observed in (left, right),
                            mean(same) if same else typical])
        share = mean(r["stable"] for r in rows)
        errors[session] = [[100 * abs(share - mean(column)) for column in zip(*guesses)]]
    return errors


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
