"""Signaling and strategic disclosure."""

from . import compare, finite_inputs


SPEC = {
    "title": "Signaling and strategic disclosure",
    "native": "Two privately known types can send the same message for different costs. Only the high "
              "type is intended to send it.",
    "relation": "At a fixed premium B, strict separation requires high_cost < B < low_cost.",
    "inputs": {
        "premium": "benefit of being believed high type",
        "high_cost": "signal cost to high type",
        "low_cost": "signal cost to low type",
    },
    "outputs": {
        "high_gain": "net payoff of sending for high type",
        "low_gain": "net payoff of sending for low type",
        "separates": "1 for strict sender incentives else 0",
    },
    "domain": "Nonnegative premium and costs in the same units. Receiver response fixed. Ties fail "
              "the strict test.",
    "example": {"premium": 3, "high_cost": 1, "low_cost": 5},
    "transfers": [{
        "target": "Product warranty",
        "mapping": "Premium is the added sale value. Expected warranty expense differs by product quality.",
        "limit": "Checks only the sender inequalities for a specified response. No equilibrium "
                 "beliefs or buyer welfare implied.",
    }],
    "sources": [
        "https://economics.ucsd.edu/~jsobel/Paris_Lectures/20070527_Signal_encyc_Sobel.pdf#page=9",
    ],
}


@finite_inputs(SPEC)
def predict(premium, high_cost, low_cost):
    if min(premium, high_cost, low_cost) < 0:
        raise ValueError(SPEC["domain"])
    return dict(high_gain=premium - high_cost, low_gain=premium - low_cost,
                separates=int(high_cost < premium < low_cost))


def checks():
    return [
        compare("Both want to send", predict(7, 1, 5)["separates"], 0,
                method="premium exceeds even the higher cost"),
        compare("Indifferent high type", predict(2, 2, 6)["separates"], 0,
                method="zero surplus is not a strict incentive"),
        compare("Credible warranty", predict(3, 1, 5)["separates"], 1,
                method="two units gained for high quality and two lost for low quality"),
    ]
