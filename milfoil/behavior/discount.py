"""Allocation, changing preferences, decision noise and full-cycle rewards."""

from itertools import product
import numpy as np
from pydantic import Field
from .common import (
    Bit,
    Count,
    Label,
    Nonnegative,
    Positive,
    Record,
    groups,
    features,
    require,
    score,
)


class Schedule(Record):
    person: Label
    responses: Positive
    alternative_responses: Positive
    rate: Positive
    alternative_rate: Positive
    instruction: Label
    switch_delay: Nonnegative
    stated_rule: str = ""
    holdout: bool = False


class Matching(Record):
    rows: list[Schedule] = Field(min_length=1)

    def run(self):
        from scipy.special import expit

        def fit(rs):
            x = np.log([r.rate / r.alternative_rate for r in rs])
            y = np.log([r.responses / r.alternative_responses for r in rs])
            train = np.array([not r.holdout for r in rs])
            require(len(set(x[train])) >= 2, "Need at least two training rate ratios per participant")
            b = np.linalg.lstsq(features(x[train]), y[train], rcond=None)[0]
            actual = expit(y[~train])
            held = x[~train]
            return dict(
                bias=b[0],
                sensitivity=b[1],
                matching=score(actual, expit(b[0] + b[1] * held)),
                indifferent=score(actual, np.full(len(held), 0.5)),
                richer=score(actual, (1 + np.sign(held)) / 2),
                by_instruction=[
                    dict(instruction=k, delay=t, n=len(block), rules=sorted({r.stated_rule for r in block}))
                    for (k, t), block in groups(rs, lambda r: (r.instruction, r.switch_delay)).items()
                ],
            )

        return {k: fit(rs) for k, rs in groups(self.rows, lambda r: r.person).items()}


class Offer(Record):
    person: Label
    earlier: Positive
    later: Positive
    delay_earlier: Nonnegative
    delay_later: Positive
    later_choices: Count
    trials: int = Field(default=1, ge=1)
    holdout: bool = False


class Hunger(Offer):
    condition: Bit
    reward_type: Bit
    hunger: float


class Cycle(Offer):
    task: Label
    block: Count
    post_earlier: Nonnegative
    post_later: Nonnegative


def fit(rows, kind, penalty, synthetic=None):
    """Gaussian participant deviations on log k and log inverse temperature."""
    from scipy.special import expit

    require(
        all(r.delay_earlier < r.delay_later and r.later_choices <= r.trials for r in rows),
        "Check delays and choices",
    )
    train = np.array([not r.holdout for r in rows])
    require(any(train), "Supply training observations")
    people = sorted({r.person for r in rows if not r.holdout})
    a, b, c, d, y, n = np.array(
        [[r.earlier, r.later, r.delay_earlier, r.delay_later, r.later_choices, r.trials] for r in rows]
    ).T
    if synthetic is not None:
        y = synthetic
    Z = np.array([[r.person == p for p in people] for r in rows], float)
    ones = np.ones((len(rows), 1))
    covariates = ones
    if kind in ("preference", "noise"):
        covariates = features(
            [r.condition for r in rows],
            [r.reward_type for r in rows],
            [r.condition * r.reward_type for r in rows],
            [r.hunger for r in rows],
        )
    K = np.column_stack((covariates if kind == "preference" else ones, Z))
    B = np.column_stack((covariates if kind == "noise" else ones, Z))
    if kind == "cycle":
        K = K[:, :0]
    split = K.shape[1]
    width = split + B.shape[1]
    z = len(people)

    def pred(v):
        beta = np.exp((B @ v[split:]).clip(-18, 18))
        k = np.exp((K @ v[:split]).clip(-18, 18))
        if kind == "cycle":
            require(all(r.post_earlier + r.delay_earlier > 0 for r in rows), "Cycle length must be positive")
            change = b / (d + np.array([r.post_later for r in rows])) - a / (
                c + np.array([r.post_earlier for r in rows])
            )
            derivative = np.zeros_like(a)
        elif kind == "exponential":
            change = b * np.exp(-k * d) - a * np.exp(-k * c)
            derivative = k * (a * c * np.exp(-k * c) - b * d * np.exp(-k * d))
        else:
            change = b / (1 + k * d) - a / (1 + k * c)
            derivative = k * (a * c / (1 + k * c) ** 2 - b * d / (1 + k * d) ** 2)
        return beta * change, beta * derivative

    reg = np.full(width, 1.0e-5)
    if split:
        reg[split - z : split] = penalty
    reg[-z:] = penalty

    def objective(v):
        logits, derivative = pred(v)
        residual = (n * expit(logits) - y) * train
        gradient = np.r_[K.T @ (residual * derivative), B.T @ (residual * logits)]
        return np.sum((n * np.logaddexp(0, logits) - y * logits)[train]) + 0.5 * reg @ (v * v), gradient + reg * v

    from scipy.optimize import minimize

    start = np.zeros(width)
    if split:
        start[0] = -np.log(np.median(d[train]))
    res = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=[(-8, 8)] * width)
    require(res.success, "Check amount and delay scales")
    theta = res.x
    p = expit(pred(theta)[0])
    return dict(
        people=people,
        log_rate=theta[:split],
        log_inverse_temperature=theta[split:],
        prior_precision=penalty,
        training=score((y / n)[train], p[train]),
        heldout=score((y / n)[~train], p[~train]),
        p=p,
        at_bound=np.flatnonzero(np.isclose(abs(theta), 8.0)),
    )


class State(Record):
    rows: list[Hunger]
    precision: Positive = 1.0

    def run(self):
        return dict(
            terms=["intercept", "condition", "reward_type", "interaction", "hunger"],
            **{k: fit(self.rows, k, self.precision) for k in ("constant", "preference", "noise")},
        )


class Discount(Record):
    rows: list[Offer]
    precision: Positive = 1.0
    generating_rate: Positive
    generating_beta: Positive
    seed: Count = 42

    def run(self):
        from scipy.special import expit

        rng = np.random.default_rng(self.seed)
        k = self.generating_rate
        p = [
            expit(
                self.generating_beta * (r.later / (1 + k * r.delay_later) - r.earlier / (1 + k * r.delay_earlier))
            )
            for r in self.rows
        ]
        simulated = rng.binomial([r.trials for r in self.rows], p)
        recovery = fit(self.rows, "hyperbolic", self.precision, simulated)
        return dict(
            hyperbolic=fit(self.rows, "hyperbolic", self.precision),
            exponential=fit(self.rows, "exponential", self.precision),
            recovery=dict(
                rate=np.exp(recovery["log_rate"][0]),
                beta=np.exp(recovery["log_inverse_temperature"][0]),
                truth=[k, self.generating_beta],
            ),
        )


class Cycles(Record):
    rows: list[Cycle]
    precision: Positive = 1.0

    def run(self):
        fits = {k: fit(self.rows, k, self.precision) for k in ("hyperbolic", "cycle")}
        paired = []
        for key, ids in groups(
            range(len(self.rows)),
            lambda i: (
                self.rows[i].person,
                self.rows[i].earlier,
                self.rows[i].later,
                self.rows[i].delay_earlier,
                self.rows[i].delay_later,
            ),
        ).items():
            if len({(self.rows[i].post_earlier, self.rows[i].post_later) for i in ids}) > 1:
                paired.append(
                    dict(
                        offer=key,
                        blocks=[self.rows[i].block for i in ids],
                        actual=[self.rows[i].later_choices / self.rows[i].trials for i in ids],
                        **{k: r["p"][ids] for k, r in fits.items()},
                    )
                )
        return dict(**fits, fixed_offer=paired)


def offers(k):
    rng = np.random.default_rng(42)
    rows = []
    for i, t in product(range(3), range(24)):
        r = dict(
            person=str(i),
            earlier=2 + t % 4,
            later=6,
            delay_earlier=0,
            delay_later=1 + t % 6,
            later_choices=int(rng.binomial(10, 0.5)),
            trials=10,
            holdout=t >= 18,
        )
        if k == 10:
            r.update(condition=t // 2 % 2, reward_type=t % 2, hunger=rng.random())
        if k == 12:
            r.update(task="foraging", block=t // 6, post_earlier=3 + t // 12, post_later=1.0)
        rows.append(r)
    return dict(rows=rows)


METHODS = {
    "Q09": (
        Matching,
        lambda: dict(
            rows=[
                dict(
                    person="a",
                    responses=i,
                    alternative_responses=2,
                    rate=i,
                    alternative_rate=2,
                    instruction="free",
                    switch_delay=1,
                    holdout=i > 3,
                )
                for i in range(1, 6)
            ]
        ),
    ),
    "Q10": (State, lambda: offers(10)),
    "Q11": (Discount, lambda: dict(**offers(11), generating_rate=0.2, generating_beta=1.5)),
    "Q12": (Cycles, lambda: offers(12)),
}
