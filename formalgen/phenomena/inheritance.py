"""Replication, inheritance and variation."""

from . import compare, finite_inputs, switching


SPEC = {
    "title": "Replication, inheritance and variation",
    "native": "Two types reproduce equally. Copying can change type in either direction at each generation.",
    "relation": "x′ = x(1−u) + (1−x)v where u loses A and v creates A. Report the expected fraction "
                "after n generations.",
    "inputs": {
        "initial": "initial fraction A",
        "loss": "probability A copies as B",
        "gain": "probability B copies as A",
        "generations": "integer copy steps",
    },
    "outputs": {"fraction": "expected fraction A", "changed": "expected fraction changing in the next generation"},
    "domain": "All fractions and probabilities in [0,1]. Integer generations from 0 to 10000. No "
              "differential success or population sampling.",
    "example": {"initial": 1, "loss": 0.1, "gain": 0.2, "generations": 3},
    "transfers": [{
        "target": "Transmission of a binary convention",
        "mapping": "Replace the inherited type by a convention copied once per round with asymmetric errors.",
        "limit": "One parent per copy and fixed probabilities independent of commonness. No "
                 "coordination or selection.",
    }],
    "sources": [
        "https://oyc.yale.edu/ecology-and-evolutionary-biology/eeb-122",
        "https://si.biostat.washington.edu/sites/default/files/modules/Evett_Weir_InterpretingDNAEvidence.pdf#page=111",
    ],
}


@finite_inputs(SPEC)
def predict(initial, loss, gain, generations):
    if (not 0 <= initial <= 1 or not 0 <= loss <= 1 or not 0 <= gain <= 1
            or int(generations) != generations or not 0 <= generations <= 10000):
        raise ValueError(SPEC["domain"])
    # The mean type fraction follows exactly the same two-state transition as family 29.
    x = switching.predict(initial, gain, loss, generations)["active"]
    return dict(fraction=x, changed=x * loss + (1 - x) * gain)


def checks():
    return [
        compare("Mutation balance", predict(0.75, 0.1, 0.3, 25)["fraction"], 0.75,
                method="equal expected flows in both directions"),
        compare("Error-free copying", predict(0.3, 0, 0, 50)["changed"], 0,
                method="no transitions possible"),
        compare("Alternating convention", predict(0.25, 1, 1, 3)["fraction"], 0.75,
                method="odd number of exact complements"),
    ]
