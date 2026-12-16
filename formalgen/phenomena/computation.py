"""Computation and state transitions."""

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "theorem",
    "title": "Computation and state transitions",
    "native": "A finite automaton reads a fixed-width word, updating a remainder state one symbol "
              "at a time.",
    "relation": "State s becomes (a s + symbol) mod m, with a = 2 for binary words. The word is accepted when the final state is "
                "zero. Words that end in the same state can never be told apart again.",
    "inputs": {
        "word": "nonnegative integer encoded by the new symbols",
        "width": "number of symbols including leading zeros",
        "modulus": "state count",
        "initial": "remainder of preceding prefix",
        "symbols": "size of the alphabet, two for bits",
        "multiplier": "a, how often the old state is counted before a symbol is added",
    },
    "outputs": {"state": "final remainder", "accepted": "1 for remainder zero and 0 otherwise",
                "endings": "different final states that words of this width can reach"},
    "domain": "Integers only. Width 0 to 52, symbols 2 to 1000 with symbols^width at most 2^52, word less than symbols^width, "
              "modulus 2 to 65536, multiplier 0 to 65536, initial state from 0 to modulus minus one.",
    "example": {"word": 5, "width": 3, "modulus": 3, "initial": 1, "symbols": 2, "multiplier": 2},
    "transfers": [{
        "target": "Streaming remainder check",
        "mapping": "Use the last remainder as the prefix for the next chunk of an ordered stream.",
        "limit": "Preserve chunk width and most-significant-bit order. This checks divisibility only.",
    }, {
        "target": "Bank account numbers",
        "mapping": "Ten symbols, multiplier ten and 97 states. The two check digits steer the last state to one.",
        "limit": "Finds typing errors, not whether an account exists.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/18-404j-theory-of-computation-fall-2020/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(word, width, modulus, initial, symbols=2, multiplier=2):
    if any(int(v) != v for v in (word, width, modulus, initial, symbols, multiplier)):
        raise ValueError(SPEC["domain"])
    word, width, modulus, symbols, multiplier = map(int, (word, width, modulus, symbols, multiplier))
    if not (0 <= width <= 52 and 2 <= symbols <= 1000 and symbols ** width <= 2 ** 52 and 0 <= word < symbols ** width
            and 2 <= modulus <= 65536 and 0 <= initial < modulus and 0 <= multiplier <= 65536):
        raise ValueError(SPEC["domain"])
    state = int(initial)
    for place in reversed(range(width)):
        state = (multiplier * state + word // symbols ** place % symbols) % modulus
    endings = {int(initial)}
    for _ in range(width):
        following = {(multiplier * s + symbol) % modulus for s in endings for symbol in range(min(symbols, modulus))}
        if following == endings or len(following) == modulus:
            endings = following
            break
        endings = following
    return dict(state=state, accepted=int(state == 0), endings=len(endings))


def sample(r):
    symbols = r.choice([2, 2, 3, 10])
    width, modulus = r.randint(0, 12), r.randint(2, 100)
    return dict(word=r.randrange(symbols ** width), width=width, modulus=modulus, initial=r.randrange(modulus), symbols=symbols,
                multiplier=r.choice([symbols, r.randint(0, 100)]))


def own_test():
    def read(text, **machine):
        return predict(int(text, 2), len(text), **dict(modulus=3, initial=0) | machine)

    counter = dict(multiplier=1)
    return [
        shows("Two histories end in the same symbol, and the same next symbol is accepted after one", read("011")["accepted"], "=", 1),
        shows("but not after the other", read("111")["accepted"], "=", 0),
        shows("A machine that only counts ones gives both orders the same state",
              read("0111", **counter)["state"], "=", read("1110", **counter)["state"]),
        shows("The remainder machine tells them apart", abs(read("0111")["state"] - read("1110")["state"]), ">", 0),
        shows("However long the word, three states know three endings", predict(0, 40, 3, 0)["endings"], "=", 3),
    ]


def invariants():
    def forgetful(x):
        # Two beginnings that differ by the modulus, then the same word.
        front, size = {2: 8, 3: 5, 10: 3}[x["symbols"]], x["symbols"] ** x["width"]
        machine = x | dict(multiplier=x["symbols"], initial=0, width=x["width"] + front)
        one, other = (predict(**machine | dict(word=start * size + x["word"]))["state"]
                      for start in (x["word"] % 50, x["word"] % 50 + x["modulus"]))
        return one, other

    def split(x):
        cut = x["width"] // 2
        head, tail = divmod(x["word"], x["symbols"] ** cut)
        middle = predict(**x | dict(word=head, width=x["width"] - cut))["state"]
        return predict(**x)["state"], predict(**x | dict(word=tail, width=cut, initial=middle))["state"]

    def unordered(x):
        x = x | dict(multiplier=1)
        digits = [x["word"] // x["symbols"] ** i % x["symbols"] for i in range(x["width"])]
        turned = sum(d * x["symbols"] ** i for i, d in enumerate(reversed(digits)))
        return predict(**x)["state"], predict(**x | dict(word=turned))["state"]

    return [holds("Equal remainder implies equal future transitions", sample, forgetful),
            holds("Reading a word in two pieces gives the same state as in one", sample, split),
            holds("With multiplier one the order of the symbols does not matter", sample, unordered)]


def evidence():
    """Example bank account numbers. The machine has to find the two check digits from the rest."""
    errors, data = {}, table("accounts")
    for row in data["rows"]:
        number = row["number"]
        # Country and check digits go last, letters count from ten, and the check digits start as 00.
        digits = "".join(str(int(c, 36)) for c in number[4:] + number[:2] + "00")
        state = 0
        for start in range(0, len(digits), 15):
            part = digits[start:start + 15]
            state = predict(int(part), len(part), 97, state, symbols=10, multiplier=10)["state"]
        errors[row["country"]] = [100 * (98 - state != int(number[2:4])), 100 * 96 / 97]
    return [versus(errors, rival="any check digits being equally likely", unit="countries' bank account numbers",
                   error="% wrong check digits", source=data["source"], locator=data["locator"],
                   scope="These numbers are built with this very machine, so it shows the rule at work and not a discovery.")]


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
        compare("Decimal remainder", predict(123456789, 9, 97, 0, 10, 10)["state"], 123456789 % 97,
                method="remainder of the whole number"),
        compare("Endings of a short word", predict(0, 2, 5, 0)["endings"], 4, method="two bits spell four numbers below five"),
    ]
