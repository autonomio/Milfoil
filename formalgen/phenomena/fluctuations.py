"""First passage of a biased random walk between two absorbing levels."""

from decimal import Context, Decimal, localcontext

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Randomness and fluctuations",
    "native": "Independent unit steps move up with probability p and down otherwise. Stop at zero or N.",
    "relation": "For 0 < i < N, h(i) = p h(i+1) + (1-p) h(i-1). Mean steps obey the same recursion plus one.",
    "inputs": {"start": "initial lattice site i", "upper": "upper absorbing site N",
               "p_up": "probability p per step (dimensionless)"},
    "outputs": {"upper_probability": "probability of reaching N before zero (dimensionless)",
                "mean_steps": "expected steps to either boundary"},
    "domain": "Integer sites with 0 <= start <= upper and 1 <= upper <= 1000000. Constant 0 <= p_up <= 1.",
    "example": {"start": 2, "upper": 8, "p_up": 0.4},
    "transfers": [
        {"target": "M/M/1 queue",
         "mapping": "Site i counts jobs including service. For arrival and service rates a and b per second, "
                    "p = a/(a+b). Divide mean steps by a+b for mean seconds until empty or full at N.",
         "limit": "Model only. Independent Poisson arrivals and exponential service at one server. "
                  "Stop at the first boundary, before any blocking or restart."},
        {"target": "Tennis game at deuce",
         "mapping": "The score difference walks from 2 toward 0 or 4, one point at a time. p is the server's chance per point.",
         "limit": "Points count as independent with one fixed chance."},
    ],
    "sources": ["https://www.math.cmu.edu/~gautam/c/2025-326/notes/markov1.html",
                "https://ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/"
                "348645a46690a9cc27f20ab24b3413cc_MIT6_262S11_lec19.pdf"],
}


@finite_inputs(SPEC)
def predict(start, upper, p_up):
    if not (1 <= upper <= 1_000_000 and 0 <= start <= upper and 0 <= p_up <= 1
            and int(start) == start and int(upper) == upper):
        raise ValueError(SPEC["domain"])
    i, n = int(start), int(upper)
    if i == 0 or i == n:
        return {"upper_probability": i / n, "mean_steps": 0}
    if p_up == 0.5:
        return {"upper_probability": i / n, "mean_steps": i * (n - i)}
    # Keep the power base at most one. Near a fair walk both differences
    # in the closed form lose precision, so retain extra digits until the end.
    with localcontext(Context(prec=60)):
        p = Decimal(p_up)
        q = 1 - p
        ratio = min(p, q) / max(p, q)
        hit = (1 - ratio**i) / (1 - ratio**n)
        if p < q:
            hit *= ratio**(n - i)
        steps = (n * hit - i) / (p - q)
        return {"upper_probability": float(hit), "mean_steps": float(steps)}


def sample(r):
    upper = r.randint(1, 40)
    return dict(start=r.randint(0, upper), upper=upper, p_up=r.choice([.5, r.random()]))


def own_test():
    fair = predict(2, 8, .5)["upper_probability"]
    return [
        shows("At equal odds the chance of the upper end is the starting share", fair, "=", 2 / 8),
        shows("A small disadvantage per step costs far more than its size", predict(2, 8, .45)["upper_probability"], "<", .6 * fair),
        shows("From the middle a fair walk of twice the length takes four times as long", predict(8, 16, .5)["mean_steps"], "=",
              4 * predict(4, 8, .5)["mean_steps"]),
    ]


def invariants():
    def fair(x):
        return x["upper"] * predict(**x | dict(p_up=.5))["upper_probability"], x["start"]

    def mirrored(x):
        there = predict(x["upper"] - x["start"], x["upper"], 1 - x["p_up"])
        here = predict(**x)
        return here["upper_probability"] + here["mean_steps"], 1 - there["upper_probability"] + there["mean_steps"]

    def drifted(x):
        here = predict(**x)
        return x["upper"] * here["upper_probability"] - x["start"], (2 * x["p_up"] - 1) * here["mean_steps"]

    return [holds("At fair odds mean stopped position equals start", sample, fair),
            holds("Reading the line from the other end swaps the two outcomes", sample, mirrored),
            holds("Mean distance covered is mean duration times drift per step", sample, drifted)]


def evidence():
    """Tennis games that stand even after six points. The server's chance per point comes from the start of every game."""
    won, length, data = {}, {}, table("tennis")
    shares = {row["player"]: row["even_games_won"] / row["even_games"] for row in data["rows"]}
    points = {row["player"]: row["points_after"] / row["even_games"] for row in data["rows"]}
    for row in data["rows"]:
        player, p = row["player"], row["first_four_won"] / row["first_four_points"]
        game = predict(2, 4, p)
        won[player] = [[100 * abs(guess - shares[player]) for guess in (game["upper_probability"], p, usual(shares, player))]]
        length[player] = [[abs(guess - points[player]) for guess in (game["mean_steps"], 2, usual(points, player))]]
    common = dict(unit="tennis players", source=data["source"], locator=data["locator"])
    return [versus(won, rivals=["the chance of a single point", "the usual share of other players"],
                   error="points off the share of games won", gives="upper_probability", times=(.01,), **common,
                   scope="Share of even games the server wins, with one chance per point taken from the first four points of all "
                         "games."),
            versus(length, rivals=["the next two points settling it", "the usual length with other players"],
                   error="points off the mean length", gives="mean_steps", times=(1,), **common,
                   scope="Mean number of points played after three all, from the same chance per point.")]


def checks():
    # From site 1, each attempt ends down, ends up-up, or restarts via up-down.
    walk = predict(1, 3, 1 / 3)
    # For 1 or 2 jobs and capacity 3, the stopped queue has negative
    # generator [[5, -3], [-2, 5]]. Solve with right sides (0, 3) and (1, 1).
    arrivals, service = 3, 2
    rate = arrivals + service
    queue = predict(2, 3, arrivals / rate)
    return [
        compare("Upper hit from site 1", walk["upper_probability"], (1 / 9) / (1 - 2 / 9),
                method="enumerate attempts and sum geometric returns"),
        compare("Mean steps from site 1", walk["mean_steps"], (1 + 1 / 3) / (1 - 2 / 9),
                method="mean attempt length times expected attempts"),
        compare("Queue fills before it empties", queue["upper_probability"], 15 / 19,
                method="two-state queue generator solve"),
        compare("Queue mean time to either boundary in seconds", queue["mean_steps"] / rate, 7 / 19,
                method="two-state queue generator solve"),
    ]
