"""Replication, inheritance and variation."""

from math import exp, sqrt

from . import compare, finite_inputs, switching
from .evidence import held_back, holds, shows, table, usual, versus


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


def _retained(counts):
    """Expected share with the original trait. Carry the originally odd group through each destination."""
    import numpy as np

    odd = np.arange(counts.shape[1]) % 2
    started_odd = counts[0].sum(axis=1) * odd
    retained = []
    for step in counts:
        started_odd = (started_odd / np.maximum(1, step.sum(axis=1))) @ step
        started_even = step.sum(axis=0) - started_odd
        retained.append((started_odd @ odd + started_even @ (1 - odd)) / step.sum())
    return np.array(retained)


def _whole(counts, fraction):
    """Round to a count consistent with the end margins and parity of all changes."""
    import numpy as np

    n = counts[0].sum()
    start = counts[0, 1::2].sum()
    end = counts[:, :, 1::2].sum(axis=(1, 2))
    flips = np.cumsum((counts[:, 1::2, ::2] + counts[:, ::2, 1::2]).sum(axis=(1, 2)))
    # Each pair of reversals cancels out. Resolve half ties consistently despite floating-point noise.
    cancelled = np.rint(np.round((flips - n * (1 - fraction)) / 2, 10))
    high = np.minimum(flips, np.minimum(end + start, 2 * n - end - start))
    return (n - np.clip(flips - 2 * cancelled, abs(end - start), high)).astype(int)


def copy_retention(transitions):
    """Estimate counts with the starting trait after each copy, given consecutive transition counts.

    Use one square table per step, old state down the rows and new across the columns. Even and odd
    states are the two traits within each class. Copies in the same current state mix freely.
    """
    import numpy as np

    counts = np.asarray(transitions, dtype=float)
    if (counts.ndim != 3 or not counts.size or counts.shape[1] != counts.shape[2] or counts.shape[1] % 2
            or not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts))
            or not counts[0].sum() or not np.array_equal(counts[:-1].sum(axis=1), counts[1:].sum(axis=2))):
        raise ValueError("Supply balanced transitions between pairs of states, with nonnegative whole counts.")
    return _whole(counts, _retained(counts)).tolist()


def _rhythm(row):
    """Compare the full transition counts with counts pooled over signs, gap sizes or steps."""
    import numpy as np

    n = len(row["steps"][0])
    counts = np.stack([np.bincount(step, minlength=102**2).reshape(102, 102) for step in row["steps"]])
    full = np.array(copy_retention(counts)[1:]) / n
    links = counts.reshape(5, 51, 2, 51, 2)
    binary = links.sum(axis=(1, 3))
    signs = _retained(binary)[1:]
    flips = binary[:, 0, 1] + binary[:, 1, 0]
    changed = np.cumsum(flips)[1:]
    length = np.arange(2, 6)
    average = changed / (length * n)
    # A model allowing changes in either direction at one constant rate.
    fixed = [predict(1, float(p), float(p), int(g))["fraction"] for g, p in zip(length, average)]

    def pooled(steps):
        # Reuse the same transition probabilities at every step up to the target copy.
        odd = np.arange(steps.shape[1]) % 2
        initial = steps[0].sum(axis=1)
        out = []
        for g in length:
            total = steps[:g].sum(axis=0)
            seen = total.sum(axis=1)
            kernel = total / np.maximum(1, seen[:, None])
            # A class first reached in the last copy has no observed successors. Use the pooled frequencies.
            kernel[seen == 0] = total.sum(axis=0) / total.sum()
            prob = odd
            for _ in range(g):
                prob = kernel @ prob
            out.append(initial @ np.where(odd, prob, 1 - prob) / n)
        return out

    # Pool the two signs within each gap class, retaining a minus sign on every reversal.
    both = links.sum(axis=(2, 4))
    reversed_pairs = links[:, :, 0, :, 1] + links[:, :, 1, :, 0]
    balance = both[0].sum(axis=1)
    never = counts[0].sum(axis=1)
    same = np.arange(102)[:, None] % 2 == np.arange(102) % 2
    symmetric, irreversible = [], []
    for step, all_pairs, changes in zip(counts, both, reversed_pairs):
        balance = (balance / np.maximum(1, all_pairs.sum(axis=1))) @ (all_pairs - 2 * changes)
        symmetric.append(.5 + .5 * balance.sum() / n)
        never = (never / np.maximum(1, step.sum(axis=1))) @ (step * same)
        irreversible.append(never.sum() / n)
    common = pooled(counts)
    close = np.cumsum(reversed_pairs[:, 0].sum(axis=1))[1:] / (length * n)
    features = np.column_stack((np.ones(4), np.full(4, flips[0] / n), flips[1:] / n, average, close,
                                signs, symmetric[1:], common, irreversible[1:], pooled(binary)))
    estimates = np.column_stack((full, 1 - changed / n, np.full(4, 1 - flips[0] / n), 1 - average, fixed,
                                 signs, symmetric[1:], common, irreversible[1:]))
    return estimates, features, binary


def _rhythm_errors(rows):
    """Keep all copies by one listener together, including when fitting the competing regression."""
    import numpy as np

    guesses, features, binary = map(np.array, zip(*map(_rhythm, rows)))
    total = np.array([len(row["steps"][0]) for row in rows])
    truth = np.array([row["kept"] for row in rows]) / total[:, None]
    train = np.array([not held_back(row["listener"]) for row in rows])
    errors = {}
    for i, row in enumerate(rows):
        others = train & (np.arange(len(rows)) != i)
        linear = np.array([features[i, j] @ np.linalg.lstsq(features[others, j], truth[others, j], rcond=None)[0]
                           for j in range(4)])
        rounded = _whole(binary[i], np.r_[guesses[i, 0, 2], linear])[1:] / total[i]
        predictions = np.column_stack((guesses[i], linear, rounded))
        errors[row["listener"]] = (100 * abs(np.clip(predictions, 0, 1) - truth[i, :, None])).tolist()
    return errors


def evidence():
    """Share unchanged from an earlier copy. The rhythm comparison needs later observations."""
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
    # Without intermediate counts, the new comparisons use the original one-rate estimate.
    for cases in errors.values():
        for misses in cases:
            misses.extend([misses[0]] * 7)
    rhythms = table("rhythms")
    errors.update(_rhythm_errors(rhythms["rows"]))
    fixed = "one fixed rate of change"
    return [versus(errors, rivals=["a straight-line loss", "the first observed copy or opossum", "the usual loss", fixed,
                                   "order alone", "equal reversal rates in both directions", "pooling steps", "no returns",
                                   "a regression on simpler guesses", "rounding the regression to match reversal counts"],
                   unit="genes or listeners", error="points off the share unchanged", source=rhythms["source"],
                   locator=rhythms["locator"] + ". " + data["source"] + ". " + data["locator"],
                   gives="fraction", times=(.01,), variants={fixed: {}},
                   scope="The gain needs copied rhythms. Track which interval was longer through counts of adjacent copies "
                         "grouped by the size of the gap. These counts include the target copy. The original comparison on "
                         "well-known genes alone remains level. The range is for the constant-rate equation across both settings. "
                         "Variation between populations is untested.")]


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
