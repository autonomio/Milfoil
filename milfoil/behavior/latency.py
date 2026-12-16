"""Decision-time distributions and stop-signal races. Width denotes full boundary separation."""

from itertools import product
from typing import Literal
import numpy as np
from pydantic import Field
from .common import (
    Bit,
    Count,
    Label,
    Nonnegative,
    Positive,
    Prob,
    Record,
    groups,
    rate,
    require,
    optimize,
    score,
)
from .choice import Timing, Stop, _log_first_passage
from .regression import glm


class RT(Record):
    person: Label
    condition: Bit
    block: Count
    frequency: float = 0.0
    stimulus: Bit
    response: Bit | None
    seconds: Positive
    holdout: bool = False


def survival(t, width, drift):
    """Integral of the two first-passage densities after t. Symmetric start and unit diffusion."""
    from scipy.special import logsumexp

    if t <= 0:
        return 1.0
    k = np.arange(1, 202, 2)
    decay = 0.5 * ((np.pi * k / width) ** 2 + drift**2)
    lp = np.log(np.pi * k / (width**2 * decay)) - decay * t
    val, sign = logsumexp(lp, b=(-1.0) ** (k // 2), return_sign=True)
    if sign <= 0:
        return 0.0
    return np.exp(min(0.0, val + np.logaddexp(0.5 * width * drift, -0.5 * width * drift)))


class Diffusion(Record):
    """Null responses are right censored at the supplied deadline. Responses and stimuli use the same binary coding."""

    rows: list[RT] = Field(min_length=1)
    sigma: Positive = 1.0

    def compare(self, frequency):
        from scipy.special import expit
        from scipy.optimize import brentq

        def fit(rows, model):
            train = np.array([not r.holdout for r in rows])
            observed = np.array([r.response is not None for r in rows])
            require(
                any(train & observed) and {r.condition for r in rows if not r.holdout} == {0, 1},
                "Need observed training responses and both instructions",
            )
            t = np.array([r.seconds for r in rows])
            c = np.array([r.condition for r in rows])
            y = np.array([int(r.stimulus == r.response) for r in rows])
            x = np.array([r.frequency for r in rows])
            center = x[train].mean()
            scale = x[train].std()
            require(not frequency or scale > 0, "Need varied stimulus frequency")
            x = (x - center) / (scale or 1.0)
            limit = 0.999 * t[train & observed].min()

            def params(v):
                drift = v[0] + (v[4] * x if frequency else 0) + (v[3] * c if model == "drift" else np.zeros(len(t)))
                width = v[1] + (v[3] - v[1]) * c if model == "boundary" else np.full(len(t), v[1])
                t0 = v[2] + (v[3] - v[2]) * c if model == "nondecision" else np.full(len(t), v[2])
                return drift, width, t0

            def ll(v, mask):
                drift, width, t0 = params(v)
                dt = t - t0
                lp = np.zeros(len(t))
                ok = mask & observed & (dt > 0)
                for w in set(width[ok]):
                    ix = ok & (width == w)
                    lp[ix] = (
                        _log_first_passage(dt[ix], w)
                        + 0.5 * (2 * y[ix] - 1) * w * drift[ix]
                        - 0.5 * drift[ix] ** 2 * dt[ix]
                    )
                for i in np.flatnonzero(mask & ~observed):
                    lp[i] = np.log(max(survival(dt[i], width[i], drift[i]), 1.0e-300))
                return lp.sum()

            bounds = [(-10, 10), (0.1, 6), (0, limit)]
            start = [0.5, 1.2, 0.3 * limit]
            index = {"drift": 0, "boundary": 1, "nondecision": 2}[model]
            start.append(start[index])
            bounds.append(bounds[index])
            if frequency:
                start.append(0.0)
                bounds.append((-8, 8))
            v, info = optimize(lambda v: -ll(v, train), [start], bounds)
            drift, width, t0 = params(v)
            outside = sum(~train & observed & (t <= t0))
            diagnostics = []
            for key, ids in groups(np.where(~train & observed)[0], lambda i: (int(c[i]), int(y[i]))).items():

                def cdf(tick):
                    weights = expit((2 * key[1] - 1) * drift[ids] * width[ids])
                    return 1 - np.average(
                        [survival(tick - t0[i], width[i], drift[i]) for i in ids], weights=weights
                    )

                q = [0.1, 0.5, 0.9]
                diagnostics.append(
                    dict(
                        condition=key[0],
                        correct=key[1],
                        observed=np.quantile(t[ids], q),
                        predicted=[brentq(lambda value: cdf(value) - prob, 0, limit + 100) for prob in q],
                    )
                )
            test = ~train & observed
            return dict(
                parameters=v,
                frequency_center=center,
                frequency_scale=scale,
                fit=info,
                physical_drift=drift * self.sigma,
                boundary=width * self.sigma / 2,
                nondecision=t0,
                heldout_choice=score(y[test], expit(drift[test] * width[test])),
                heldout_log_likelihood=ll(v, ~train) if any(~train) and not outside else None,
                outside_support=outside,
                quantiles=diagnostics,
            )

        result = {}
        for p, rows in groups(self.rows, lambda r: r.person).items():
            require(
                not {r.block for r in rows if r.holdout} & {r.block for r in rows if not r.holdout},
                "Hold out whole blocks",
            )
            result[p] = {
                name: fit(rows, name)
                for name in (("boundary", "drift") if frequency else ("drift", "boundary", "nondecision"))
            }
        return result

    def run(self):
        return self.compare(False)


class Instruction(Diffusion):
    def run(self):
        return self.compare(True)


class SortingTrial(Record):
    person: Label
    difficult: Bit
    practice: Count
    seconds: Positive
    error: Bit
    holdout: bool = False


class Sorting(Record):
    """Joint density factors as lognormal time times error conditional on time."""

    rows: list[SortingTrial] = Field(min_length=1)

    def run(self):
        rows = [dict(r.model_dump(), log_time=np.log(r.seconds)) for r in self.rows]

        def fit(interaction):
            terms = "practice difficult @person" + (" practice*difficult" if interaction else "")
            timing = glm(rows, "log_time", terms)
            accuracy = glm(rows, "error", terms + " log_time", "binary", ridge=0.1)
            return dict(time=timing, error=accuracy)

        return dict(uniform=fit(False), selective=fit(True))


class Tracking(Record):
    person: Label
    condition: Label
    go: list[Positive | None]
    stops: list[Stop]


class Integration(Record):
    groups: list[Tracking] = Field(min_length=1)

    def run(self):
        return dict(
            conditions=[
                dict(
                    person=r.person,
                    condition=r.condition,
                    **Timing(go=r.go, stops=r.stops).run()["independent_race"],
                    by_delay=[
                        dict(delay=d, **rate([int(s.response_time is not None) for s in rs]))
                        for d, rs in groups(r.stops, lambda s: s.delay).items()
                    ],
                )
                for r in self.groups
            ]
        )


class Signal(Record):
    vol: Literal[0, 1]
    RT_exp: Positive | None
    correct: Bit
    soa: Nonnegative


def race(rows, allow_failure):
    """Single-participant ex-Gaussian race, midpoint integration and penalized likelihood in ms."""
    from scipy.special import log_ndtr, logsumexp

    go = np.array([r.RT_exp for r in rows if r.vol == 0])
    sr = np.array([r.RT_exp for r in rows if r.vol and not r.correct])
    stop = np.array([r.RT_exp - r.soa for r in rows if r.vol and not r.correct])
    inhibited = np.array([r.soa for r in rows if r.vol and r.correct])
    require(len(go) > 1 and len(sr) and len(inhibited), "Need go, failed and successful stop observations")

    def pdf(t, m, s, tau):
        return (m - t) / tau + 0.5 * (s / tau) ** 2 + log_ndtr((t - m) / s - s / tau) - np.log(tau)

    def sf(t, m, s, tau):
        return np.logaddexp(log_ndtr((m - t) / s), np.log(tau) + pdf(t, m, s, tau))

    def inhibit(delays, v):
        m, s, tau = v[3:6]
        step = (m + tau + 5 * np.hypot(s, tau)) / 100
        grid = (np.arange(100) + 0.5) * step
        return np.log(step) + logsumexp(sf(delays[:, None] + grid, *v[:3]) + pdf(grid, m, s, tau), axis=1)

    priors = np.array([400, 50, 100, 200, 30, 80])
    spreads = np.array([150, 40, 80, 150, 25, 60])
    delays, counts = np.unique(inhibited, return_counts=True)

    def loss(v):
        f = v[-1] if allow_failure else 0.0
        log_likelihood = pdf(go, *v[:3]).sum() + pdf(sr, *v[:3]).sum()
        stop_lp = sf(stop, *v[3:6])
        log_likelihood += (np.logaddexp(np.log(f), np.log1p(-f) + stop_lp) if f else stop_lp).sum()
        log_likelihood += counts @ (inhibit(delays, v) + np.log1p(-f))
        return (
            0.5 * np.sum(((v[:6] - priors) / spreads) ** 2)
            - log_likelihood
            - (0.5 * np.log(f) + 7 * np.log1p(-f) if f else 0.0)
        )

    start = list(priors) + ([0.1] if allow_failure else [])
    # SSRTcalc ssrt_single.stan, separate location, spread and tail bounds in ms.
    limits = [(50, 2000), (1, 800), (1, 1000), (1, 1000), (1, 500), (1, 800)]
    if allow_failure:
        limits.append((1.0e-12, 1.0 - 1.0e-12))
    v, fit = optimize(
        lambda z: loss(np.exp(z)), [np.log(start)], np.log(limits), options={"ftol": 1.0e-12, "maxls": 50}
    )
    theta = np.exp(v)
    failure = theta[-1] if allow_failure else 0.0
    groups_by = groups([r for r in rows if r.vol], lambda r: r.soa)
    prediction = 1 - (1 - failure) * np.exp(inhibit(np.array(list(groups_by)), theta))
    return dict(
        parameters=theta,
        mode=fit,
        mean_ssrt=theta[3] + theta[5],
        failure=failure,
        rates=[
            dict(delay=d, predicted=p, observed=np.mean([1 - r.correct for r in rs]))
            for (d, rs), p in zip(groups_by.items(), prediction)
        ],
    )


class Race(Record):
    """Use vol=0 for go and vol=1 for stop. A successfully inhibited trial has no response time."""

    rows: list[Signal] = Field(min_length=1)
    simulated_failure: Prob = 0.15
    seed: Count = 42

    def run(self):
        require(
            all((r.RT_exp is None) == bool(r.vol and r.correct) for r in self.rows), "Inconsistent response status"
        )
        simulated = race_sample(self.seed, self.simulated_failure)
        fit = race([Signal(**r) for r in simulated], True)
        return dict(
            base=race(self.rows, False),
            trigger=race(self.rows, True),
            recovery=dict(true=self.simulated_failure, fitted=fit["failure"], rates=fit["rates"]),
        )


def race_sample(seed, f):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(160):
        go = max(1.0, rng.normal(400, 50) + rng.exponential(70))
        delay = (0.0, 120.0, 200.0, 300.0)[i % 4]
        signal = int(i >= 80)
        success = bool(signal and rng.random() >= f and go >= delay + rng.normal(200, 20) + rng.exponential(60))
        rows.append(
            dict(
                vol=signal,
                RT_exp=None if success else go,
                correct=int(not signal or success),
                soa=delay if signal else 0.0,
            )
        )
    return rows


def decisions():
    rng = np.random.default_rng(42)
    return dict(
        rows=[
            dict(
                person="a",
                condition=i % 2,
                block=i // 10,
                frequency=i % 3,
                stimulus=1,
                response=int(rng.random() < 0.7) if i % 31 else None,
                seconds=0.28 + rng.random() * 0.7,
                holdout=i >= 60,
            )
            for i in range(80)
        ]
    )


METHODS = {
    "Q13": (Instruction, decisions),
    "Q14": (Diffusion, decisions),
    "Q15": (
        Integration,
        lambda: dict(
            groups=[
                dict(
                    person="a",
                    condition="standard",
                    go=[0.42, 0.5, 0.55, None],
                    stops=[dict(delay=0.2, response_time=0.38), dict(delay=0.3, response_time=None)],
                )
            ]
        ),
    ),
    "Q16": (Race, lambda: dict(rows=race_sample(2, 0.1))),
    "A04": (
        Sorting,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    practice=t,
                    difficult=t % 2,
                    seconds=1 + i * 0.1 + t * 0.01,
                    error=int((i + t) % 4 == 0),
                    holdout=t >= 12,
                )
                for i, t in product(range(5), range(16))
            ]
        ),
    ),
}
