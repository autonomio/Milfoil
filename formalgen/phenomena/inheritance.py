"""Replication, inheritance and variation."""

from math import exp, sqrt

from . import compare, finite_inputs, switching
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Replication, inheritance and variation",
    "native": "Two types reproduce equally. Copying can change type in either direction at each generation. In a small "
              "population chance alone also moves the shares.",
    "relation": "x′ = x(1−u) + (1−x)v where u loses A and v creates A. Report the expected fraction "
                "after n generations. With N copies per generation each count is a fair draw, and the second moment follows "
                "E[x′²] = E[q²] + E[q(1−q)]/N with q = x(1−u) + (1−x)v.",
    "inputs": {
        "initial": "initial fraction A",
        "loss": "probability A copies as B",
        "gain": "probability B copies as A",
        "generations": "integer copy steps",
        "copies": "copies made per generation, 0 for so many that chance averages out",
    },
    "outputs": {"fraction": "expected fraction A", "changed": "expected fraction changing in the next generation",
                "spread": "standard deviation of the fraction between populations with the same start"},
    "domain": "All fractions and probabilities in [0,1]. Integer generations from 0 to 10000 and integer copies from 0 to "
              "1000000000000. No differential success.",
    "example": {"initial": 1, "loss": 0.1, "gain": 0.2, "generations": 3, "copies": 0},
    "transfers": [{
        "target": "Transmission of a binary convention",
        "mapping": "Replace the inherited type by a convention copied once per round with asymmetric errors.",
        "limit": "One parent per copy and fixed probabilities independent of commonness. No "
                 "coordination or selection.",
    }, {
        "target": "Proteins of related species",
        "mapping": "A site is unchanged or not. Loss is the chance of a change per million years, gain the chance to change back, "
                   "one nineteenth of it.",
        "limit": "Every site and every lineage changes at one steady rate. Sites that must not change bend the curve.",
    }],
    "sources": [
        "https://oyc.yale.edu/ecology-and-evolutionary-biology/eeb-122",
        "https://si.biostat.washington.edu/sites/default/files/modules/Evett_Weir_InterpretingDNAEvidence.pdf#page=111",
    ],
}


@finite_inputs(SPEC)
def predict(initial, loss, gain, generations, copies=0):
    if (not 0 <= initial <= 1 or not 0 <= loss <= 1 or not 0 <= gain <= 1
            or int(generations) != generations or not 0 <= generations <= 10000
            or int(copies) != copies or not 0 <= copies <= 10 ** 12):
        raise ValueError(SPEC["domain"])
    # The mean type fraction follows exactly the same two-state transition as family 29.
    x = switching.predict(initial, gain, loss, generations)["active"]
    average, variance, keeps = initial, 0, 1 - loss - gain
    for _ in range(int(generations) if copies else 0):
        average = gain + keeps * average
        before = keeps ** 2 * variance
        variance = before + (average * (1 - average) - before) / copies
    return dict(fraction=x, changed=x * loss + (1 - x) * gain, spread=sqrt(max(variance, 0)))


def sample(r):
    return dict(initial=r.random(), loss=r.choice([0, r.random()]), gain=r.random(), generations=r.randint(0, 30),
                copies=r.choice([0, r.randint(1, 200)]))


def own_test():
    faithful, faulty = predict(1, 0, 0, 500), predict(1, .01, .02, 500)
    small, large = (predict(.5, 0, 0, 100, copies=n)["spread"] for n in (20, 20_000))
    return [
        shows("Perfect copying keeps a type for ever", faithful["fraction"], "=", 1),
        shows("With copying errors a new type appears and settles where errors balance", abs(faulty["fraction"] - 2 / 3), "<", 1e-6),
        shows("Without errors or any advantage, small populations still drift apart", small, ">", .4),
        shows("Large ones hardly do", large, "<", .05),
    ]


def invariants():
    def shares(x):
        other = predict(1 - x["initial"], x["gain"], x["loss"], x["generations"], x["copies"])
        return predict(**x)["fraction"] + other["fraction"], 1

    def renamed(x):
        other = predict(1 - x["initial"], x["gain"], x["loss"], x["generations"], x["copies"])
        return predict(**x)["spread"], other["spread"]

    def shrinking(x):
        x = x | dict(loss=0, gain=0, copies=max(x["copies"], 1))
        out = predict(**x)
        start = x["initial"] * (1 - x["initial"])
        return (out["fraction"] * (1 - out["fraction"]) - out["spread"] ** 2,
                start * (1 - 1 / x["copies"]) ** x["generations"])

    return [holds("Shares sum to one", sample, shares),
            holds("Renaming the types leaves the spread unchanged", sample, renamed),
            holds("Without errors one copy in N of the variety is lost each generation", sample, shrinking)]


def evidence():
    """Human proteins and their relatives. The rate from mouse and opossum forecasts chicken, frog and zebrafish."""
    apart = dict(mouse=87, opossum=160, chicken=319, frog=352, zebrafish=429)  # Million years, TimeTree.
    errors, data = {}, table("proteins")

    def same(change, years):
        # Twenty amino acids, so a changed site has one chance in nineteen to change back.
        loss = 19 / 20 * (1 - exp(-change))
        return predict(1, loss, loss / 19, years)["fraction"]

    rates = [10 ** (-6 + 5 * i / 299) for i in range(300)]
    curves = {years: [same(rate, years) for rate in rates] for years in apart.values()}
    kept = {s: {row["gene"]: row[s] / row["opossum"] for row in data["rows"] if row[s] and row["opossum"]}
            for s in ("chicken", "frog", "zebrafish")}
    for row in data["rows"]:
        near = [(apart[s], row[s] / 100) for s in ("mouse", "opossum") if row[s]]
        far = [(s, row[s] / 100) for s in kept if row[s]]
        if len(near) < 2 or not far:
            continue
        best = min(range(300), key=lambda i: sum((curves[years][i] - seen) ** 2 for years, seen in near))
        slope = sum((1 - seen) * years for years, seen in near) / sum(years ** 2 for years, _ in near)
        _, last = near[1]
        errors[row["gene"]] = [[100 * abs(guess - seen) for guess in (
            curves[apart[s]][best], max(0, 1 - slope * apart[s]), last, last * usual(kept[s], row["gene"]))] for s, seen in far]
    return [versus(errors, rivals=["a loss that runs on in a straight line", "the share in opossum", "the usual further loss elsewhere"],
                   unit="human genes", error="points off the share unchanged", source=data["source"], locator=data["locator"],
                   gives="fraction", times=(.01,),
                   scope="One rate per protein. Both overstate the loss in most proteins, because some sites can never change. "
                         "Genes picked for being well known, and chance between populations is not tested.")]


def checks():
    return [
        compare("Mutation balance", predict(0.75, 0.1, 0.3, 25)["fraction"], 0.75,
                method="equal expected flows in both directions"),
        compare("Error-free copying", predict(0.3, 0, 0, 50)["changed"], 0,
                method="no transitions possible"),
        compare("Alternating convention", predict(0.25, 1, 1, 3)["fraction"], 0.75,
                method="odd number of exact complements"),
        compare("Spread after one fair draw", predict(.5, 0, 0, 1, 4)["spread"], .25,
                method="binomial standard deviation √(¼/4)"),
    ]
