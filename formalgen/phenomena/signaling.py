"""Signaling and strategic disclosure."""

from math import log2

from . import compare, finite_inputs
from .evidence import holds, shows


SPEC = {
    "basis": "model",
    "title": "Signaling and strategic disclosure",
    "native": "Two privately known types can send the same message for different costs. The reader pays a premium in proportion "
              "to the belief that the sender is the high type.",
    "relation": "With full belief a type gains B − cost, so the message separates the types if high_cost < B < low_cost. Above "
                "low_cost some low types copy, until belief has fallen to low_cost/B. If the message costs the high type no less, "
                "it tells nothing.",
    "inputs": {
        "premium": "benefit of being believed high type",
        "high_cost": "signal cost to high type",
        "low_cost": "signal cost to low type",
        "share": "share of high types among the senders, known to the reader",
    },
    "outputs": {
        "high_gain": "net payoff of sending for high type",
        "low_gain": "net payoff of sending for low type",
        "separates": "1 for strict sender incentives else 0",
        "high_sends": "share of high types that send",
        "low_sends": "share of low types that send",
        "belief": "chance that a sender is the high type, the share itself if nobody sends",
        "revealed": "bits the message tells about the type",
    },
    "domain": "Nonnegative premium and costs in the same units. Share in [0,1]. The reader expects the low type behind silence. "
              "Of several steady outcomes the most telling one is taken. Ties fail the strict test.",
    "example": {"premium": 3, "high_cost": 1, "low_cost": 5, "share": 0.5},
    "transfers": [{
        "target": "Product warranty",
        "mapping": "Premium is the added sale value. Expected warranty expense differs by product quality.",
        "limit": "Two qualities and one warranty. Nothing about the buyers' welfare.",
    }, {
        "target": "A degree nobody needs for the work",
        "mapping": "Premium is the pay gap between believed able and believed not. Studying costs the able less effort.",
        "limit": "If study also teaches, pay rises for another reason than the signal.",
    }],
    "sources": [
        "https://economics.ucsd.edu/~jsobel/Paris_Lectures/20070527_Signal_encyc_Sobel.pdf#page=9",
    ],
}
UNTESTED = "Only 7 papers by 5 teams report what it needs, too few to judge."


@finite_inputs(SPEC)
def predict(premium, high_cost, low_cost, share=.5):
    if min(premium, high_cost, low_cost) < 0 or not 0 <= share <= 1:
        raise ValueError(SPEC["domain"])
    high = low = 0
    if high_cost < low_cost and premium > high_cost:
        high, low = 1, 0
        if premium > low_cost:
            # Copies thin belief out until the low type gains nothing by one more.
            crowd = share * (premium - low_cost)
            low = 1 if crowd >= low_cost * (1 - share) else crowd / (low_cost * (1 - share))
    elif premium * share > high_cost:
        high = low = 1
    senders = share * high + (1 - share) * low
    belief = share * high / senders if senders else share
    quiet = share * (1 - high) / (1 - senders) if senders < 1 else share
    told = _entropy(share) - senders * _entropy(belief) - (1 - senders) * _entropy(quiet)
    return dict(high_gain=premium - high_cost, low_gain=premium - low_cost, separates=int(high_cost < premium < low_cost),
                high_sends=high, low_sends=low, belief=belief, revealed=max(0.0, told))


def _entropy(p):
    return -p * log2(p) - (1 - p) * log2(1 - p) if 0 < p < 1 else 0.0


def sample(r):
    return dict(premium=r.uniform(0, 10), high_cost=r.uniform(0, 6), low_cost=r.choice([r.uniform(0, 6), r.uniform(3, 12)]),
                share=r.uniform(.02, .98))


def own_test():
    return [
        shows("If sending costs the low type more than it brings, the message tells the types apart", predict(3, 1, 5)["revealed"],
              "=", 1),
        shows("If it costs both the same, it tells nothing", predict(3, 1, 1)["revealed"], "=", 0),
        shows("In between some low types copy", predict(3, 1, 2)["low_sends"], ">", 0),
        shows("and the message tells less", predict(3, 1, 2)["revealed"], "<", 1),
    ]


def invariants():
    def scaled(x):
        here, there = (predict(**y) for y in (x, x | {k: 3.7 * x[k] for k in ("premium", "high_cost", "low_cost")}))

        def signs(y):
            return (y["high_gain"] > 0) + 2 * (y["low_gain"] > 0) + 4 * y["separates"] + 8 * y["high_sends"] + y["low_sends"]
        return signs(here), signs(there)

    def averaged(x):
        y, p = predict(**x), x["share"]
        senders = p * y["high_sends"] + (1 - p) * y["low_sends"]
        return senders * y["belief"] + p * (1 - y["high_sends"]), p

    def settled(x):
        # What each type would gain by doing the other thing. Silence is read as coming from the low type.
        y, p = predict(**x), x["share"]
        belief = y["belief"] if y["high_sends"] + y["low_sends"] else 1 if x["high_cost"] < x["low_cost"] else p
        regret = 0
        for cost, sends in ((x["high_cost"], y["high_sends"]), (x["low_cost"], y["low_sends"])):
            gain = x["premium"] * belief - cost
            if y["high_sends"]:
                regret += max(0, gain) * (1 - sends) + max(0, -gain) * sends
            elif cost == x["high_cost"]:
                regret += max(0, gain)
        return regret, 0

    return [holds("Common scaling preserves incentive signs", sample, scaled),
            holds("Beliefs average back to the share of high types", sample, averaged),
            holds("Neither type gains by doing the other thing", sample, settled)]


def checks():
    return [
        compare("Both want to send", predict(7, 1, 5)["separates"], 0,
                method="premium exceeds even the higher cost"),
        compare("Indifferent high type", predict(2, 2, 6)["separates"], 0,
                method="zero surplus is not a strict incentive"),
        compare("Credible warranty", predict(3, 1, 5)["separates"], 1,
                method="two units gained for high quality and two lost for low quality"),
        compare("What the signal brings the high type", predict(3, 1, 5)["high_gain"], 2, method="premium of three at a cost of one"),
        compare("What it would cost the low type", predict(3, 1, 5)["low_gain"], -2, method="premium of three at a cost of five"),
        compare("Half of the low types copy", predict(3, 1, 2)["low_sends"], 0.5,
                method="belief must fall to 2/3, so one copy for every two honest senders"),
        compare("Everybody sends", predict(5, 1, 2, 0.6)["belief"], 0.6,
                method="at a belief of 0.6 the premium of 3 still exceeds the low type's cost"),
    ]
