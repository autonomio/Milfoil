"""Computation and state transitions."""

from . import compare, finite_inputs


SPEC = {
    "title": "Computation and state transitions",
    "native": "A finite automaton reads a fixed-width binary word, updating a remainder state one bit "
              "at a time.",
    "relation": "State s becomes (2s + bit) mod m. The word is accepted when the final state is zero.",
    "inputs": {
        "word": "nonnegative integer encoded by the new bits",
        "width": "number of bits including leading zeros",
        "modulus": "state count",
        "initial": "remainder of preceding prefix",
    },
    "outputs": {"state": "final remainder", "accepted": "1 for remainder zero and 0 otherwise"},
    "domain": "Integers only. Width 0 to 52, word less than 2^width, modulus 2 to 65536, initial "
              "state from 0 to modulus minus one.",
    "example": {"word": 5, "width": 3, "modulus": 3, "initial": 1},
    "transfers": [{
        "target": "Streaming remainder check",
        "mapping": "Use the last remainder as the prefix for the next chunk of an ordered stream.",
        "limit": "Preserve chunk width and most-significant-bit order. This checks divisibility only.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/18-404j-theory-of-computation-fall-2020/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(word, width, modulus, initial):
    if any(int(v) != v for v in (word, width, modulus, initial)):
        raise ValueError(SPEC["domain"])
    if not (0 <= width <= 52 and 0 <= word < 2**int(width) and 2 <= modulus <= 65536 and 0 <= initial < modulus):
        raise ValueError(SPEC["domain"])
    state = int(initial)
    for shift in reversed(range(int(width))):
        bit = (int(word) >> shift) & 1
        state = (2 * state + bit) % int(modulus)
    return dict(state=state, accepted=int(state == 0))


def checks():
    return [
        compare("Divisible word", predict(9, 4, 3, 0)["accepted"], 1,
                method="nine equals three squared"),
        compare("Empty input", predict(0, 0, 5, 4)["state"], 4,
                method="no transition"),
        compare("Stream with prefix", predict(5, 3, 3, 1)["state"], 1,
                method="binary 1101 represents thirteen, one above a multiple of three"),
        compare("Leading zero matters", predict(1, 2, 5, 1)["state"], 0,
                method="prefix one followed by 01 encodes five"),
    ]
