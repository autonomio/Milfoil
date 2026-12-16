"""R05–R08. Decisions are scored before updating from their consequences."""

import math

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
    features,
    groups,
    logit,
    optimize,
    rate,
    require,
    score,
)


def _log_first_passage(t, width):
    """Unbiased start, unit diffusion, zero drift. Navarro & Fuss (2009), Eqs. 2–3.
    Factor out the leading term before summation so tail observations retain log density.
    """
    s = t / width**2
    out = np.empty_like(s)
    small = s < 0.15
    x = s[small]
    images = sum((0.5 + 2 * k) * np.exp(-((0.5 + 2 * k) ** 2 - 0.25) / (2 * x)) for k in range(-3, 4))
    out[small] = np.log(images) - 0.125 / x - 0.5 * np.log(2 * np.pi * x**3)
    x = s[~small] * np.pi**2 / 2
    series = sum(k * (-1) ** (k // 2) * np.exp(-(k * k - 1) * x) for k in range(1, 12, 2))
    out[~small] = np.log(np.pi * series) - x
    return out - 2 * math.log(width)


def _diffusion(rows, fixed):
    from scipy.special import expit

    train = [r for r in rows if not r.holdout]
    test = [r for r in rows if r.holdout]
    require(len(train) >= 4 and len({r.upper for r in train}) == 2, "Need both choices and at least four trials")
    rt = np.array([r.seconds for r in train])
    signs = np.array([2 * r.upper - 1 for r in train])
    require(rt.min() < rt.max(), "Need varied response times")
    upper = rt.min() * (1 - 1e-7)
    require(fixed is None or fixed < rt.min(), "Nondecision time must precede every fitted response")

    def fit(x):
        a, t0 = x
        t = rt - t0
        # Conditional MLE of drift given width and nondecision time.
        v = 0.5 * a * signs.sum() / t.sum()
        ll = _log_first_passage(t, a) + 0.5 * signs * a * v - 0.5 * v * v * t
        return float(-ll.mean()), v

    scale = math.sqrt(rt.mean())
    starts = [[2 * scale, fixed if fixed is not None else f * upper] for f in (0.0, 0.7)]
    (a, t0), info = optimize(
        lambda x: fit(x)[0],
        starts,
        [(scale * 0.001, 12 * scale), (0.0, upper) if fixed is None else (fixed, fixed)],
    )
    _, v = fit((a, t0))
    p = expit(a * v)
    diagnostics = {}
    for key, sample in (("train", train), ("holdout", test)):
        if not sample:
            continue
        t = np.array([r.seconds for r in sample]) - t0
        sign = np.array([2 * r.upper - 1 for r in sample])
        times = {}
        for j in (0, 1):
            values = [r.seconds for r in sample if r.upper == j]
            times[str(j)] = np.quantile(values, [0.1, 0.5, 0.9]) if values else None
        diagnostics[key] = dict(
            choice=score([r.upper for r in sample], np.full(len(sample), p)),
            quantiles_by_choice=times,
            outside_support=int(sum(t <= 0)),
            mean_log_density=np.mean(_log_first_passage(t, a) + 0.5 * sign * a * v - 0.5 * v * v * t)
            if min(t) > 0
            else None,
        )
    return dict(
        width=a,
        drift=v,
        nondecision=t0,
        probability_upper=p,
        fit=info,
        diagnostics=diagnostics,
        mean_seconds=t0 + (a / (2 * v) * np.tanh(a * v / 2) if v else a * a / 4),
    )


class Decision(Record):
    seconds: Positive
    upper: Bit
    condition: Label = "all"
    holdout: bool = False


class Stop(Record):
    delay: Nonnegative
    response_time: Positive | None
    triggered: Bit | None = None


class Timing(Record):
    """Reaction times and delays in seconds from stimulus onset. Use separate choice and race tasks."""

    choices: list[Decision] = Field(default_factory=list)
    nondecision: Nonnegative | None = None
    go: list[Positive | None] = Field(default_factory=list)
    stops: list[Stop] = Field(default_factory=list)

    def run(self):
        require(
            (self.choices or self.stops) and bool(self.go) == bool(self.stops),
            "Supply choices or both go and stop trials",
        )
        out = {k: _diffusion(v, self.nondecision) for k, v in groups(self.choices, lambda r: r.condition).items()}
        race = None
        if self.go:
            # Integration method with go omissions assigned the longest observed go RT.
            go = sorted(x for x in self.go if x is not None)
            require(go, "Need observed go times")
            failed = [r.response_time for r in self.stops if r.response_time is not None]
            prob = len(failed) / len(self.stops)
            ssd = np.mean([r.delay for r in self.stops])
            padded = go + [go[-1]] * (len(self.go) - len(go))
            rank = max(1, math.ceil(prob * len(padded)))
            ssrt = padded[rank - 1] - ssd
            flags = []
            if not 0.25 <= prob <= 0.75:
                flags.append("extreme response probability")
            if failed and np.mean(failed) >= np.mean(go):
                flags.append("failed stops are not faster than go responses")
            if any(r.triggered == 0 for r in self.stops):
                flags.append("observed trigger failures")
            if ssrt <= 0:
                flags.append("nonpositive estimate")
            race = dict(
                omissions=len(padded) - len(go),
                response_probability=prob,
                mean_delay=ssd,
                triggering=rate([r.triggered for r in self.stops]),
                flags=flags,
                ssrt_seconds=None if flags else ssrt,
            )
        return dict(diffusion=out, independent_race=race)


class Offer(Record):
    reward: float
    delay: Nonnegative
    alternative: float
    alternative_delay: Nonnegative
    chosen: Bit
    holdout: bool = False


class Allocation(Record):
    rate: Positive
    alternative_rate: Positive
    choices: Count
    other_choices: Count
    holdout: bool = False


class Valuation(Record):
    """Binary offers and count allocation are separate tasks. Delays and common overhead in seconds."""

    offers: list[Offer] = Field(default_factory=list)
    overhead: Positive = 1
    allocations: list[Allocation] = Field(default_factory=list)

    def run(self):
        from scipy.special import expit

        require(self.offers or self.allocations, "Supply offers or allocation counts")
        choice = {}
        if self.offers:
            R, D, B, E, y = np.array(
                [[r.reward, r.delay, r.alternative, r.alternative_delay, r.chosen] for r in self.offers]
            ).T
            train = np.array([not r.holdout for r in self.offers])
            require(
                len(set(y[train])) == 2 and max(D[train].max(), E[train].max()) > 0,
                "Both choices and nonzero delays required",
            )
            for name in ("hyperbolic", "exponential", "reward_per_time"):

                def logits(x):
                    def value(r, d):
                        if name == "hyperbolic":
                            return r / (1 + x[1] * d)
                        if name == "exponential":
                            return r * np.exp(-x[1] * d)
                        return r / (self.overhead + d)

                    return x[0] * (value(R, D) - value(B, E))

                def loss(x):
                    return np.logaddexp(0, (1 - 2 * y[train]) * logits(x)[train]).mean()

                dim = 1 if name == "reward_per_time" else 2
                x, fit = optimize(loss, [[1, k][:dim] for k in (0.0, 0.01, 1.0)], [(0.0, 1e3)] * dim)
                # Without locally independent directions, distinct parameter pairs
                # can explain the same choices and disagree on new delays.
                derivatives = [(logits(x + delta) - logits(x))[train] for delta in np.eye(dim) * 1e-6]
                if np.linalg.matrix_rank(np.column_stack(derivatives), tol=1e-12) < dim:
                    choice[name] = dict(identified=False, inverse_temperature=None, k=None)
                    continue
                pred = expit(logits(x))
                choice[name] = dict(
                    identified=True,
                    inverse_temperature=x[0],
                    k=x[1] if dim == 2 else None,
                    fit=fit,
                    train=score(y[train], pred[train]),
                    holdout=score(y[~train], pred[~train]),
                )
        matching = None
        if self.allocations:
            X = features([math.log(r.rate) - math.log(r.alternative_rate) for r in self.allocations])
            n = np.array([r.choices + r.other_choices for r in self.allocations], float)
            y = np.array([r.choices for r in self.allocations], float)
            train = np.array([not r.holdout for r in self.allocations])
            require(train.any() and min(n) > 0, "Use nonempty allocation blocks with training counts")
            b, _ = logit(X[train], y[train], n[train])
            p = expit(X @ b)
            matching = dict(
                log_bias=b[0],
                sensitivity=b[1],
                shares=p,
                holdout_log_loss=(np.logaddexp(0, X @ b) * n - y * (X @ b))[~train].sum() / n[~train].sum()
                if (~train).any()
                else None,
            )
        return dict(choice=choice, matching=matching)


class Trial(Record):
    person: Label
    cue: Label
    action: Count
    reward: float
    plan: list[float] | None = None
    holdout: bool = False


class Learning(Record):
    """Signed rewards. Alternatives indexed from zero. Plan scores must precede choice.
    Holdout is prequential. Each new choice is scored before its observed update.
    """

    alternatives: int = Field(ge=2, le=12)
    trials: list[Trial] = Field(min_length=1, max_length=10000)
    alpha: Prob
    eta: Prob
    value_weight: Nonnegative = 1.0
    habit_weight: Nonnegative = 1.0
    plan_weight: Nonnegative = 0.0
    prior: float = 0
    trace: Prob = 0
    fit: bool = False
    reward_schedule: list[list[float]] | None = None
    seed: Count = 0

    def run(self):
        from scipy.special import log_softmax

        n, k = len(self.trials), self.alternatives
        keys = [(r.person, r.cue) for r in self.trials]
        planned = self.trials[0].plan is not None
        require(
            all(
                r.action < k and (r.plan is not None) == planned and (not planned or len(r.plan) == k)
                for r in self.trials
            ),
            "Check alternative indices and plan scores",
        )
        require(planned or not self.plan_weight, "Planning needs pre-choice scores")
        plan = np.array([r.plan for r in self.trials]) if planned else np.zeros((n, k))
        train = np.array([not r.holdout for r in self.trials])
        by_person = groups(self.trials, lambda r: r.person)
        require(
            all([r.holdout for r in rows] == sorted(r.holdout for r in rows) for rows in by_person.values()),
            "Hold out a suffix of each person's history",
        )
        observed = np.array([r.action for r in self.trials])
        received = np.array([r.reward for r in self.trials])
        params = np.array([self.alpha, self.eta, self.value_weight, self.habit_weight, self.plan_weight])

        def paths(theta, actions, rewards, simulate=None):
            a, e, w, h, b = theta
            values = np.empty((n, k))
            traces = np.empty((n, k))
            states = {}
            for i, key in enumerate(keys):
                if key not in states:
                    states[key] = (np.full(k, self.prior, float), np.full(k, self.trace, float))
                q, z = states[key]
                values[i], traces[i] = q, z
                if simulate is not None:
                    p = np.exp(log_softmax(w * q + h * z + b * plan[i]))
                    actions[i] = simulate.choice(k, p=p)
                    rewards[i] = self.reward_schedule[i][actions[i]]
                j = actions[i]
                q[j] += a * (rewards[i] - q[j])
                z *= 1 - e
                z[j] += e
            return log_softmax(w * values + h * traces + b * plan, axis=1), values, traces, states

        def evaluate(theta, actions, rewards, mask):
            lp = paths(theta, actions, rewards)[0]
            return -lp[np.arange(n), actions][mask].mean()

        # The same five coordinates describe every rival. Habit-only has a
        # fixed trace rate. Free rates are estimated only in models that use them.
        rivals = {"repetition": [3], "reward": [0, 2], "hybrid": [0, 1, 2, 3]}
        if planned:
            rivals["planning"] = [0, 1, 2, 3, 4]

        def fit_models(actions, rewards):
            require(train.any(), "Provide training trials")
            result = {}
            for name, free in rivals.items():

                def expand(x):
                    theta = np.array([self.alpha, self.eta, 0.0, 0.0, 0.0])
                    theta[free] = x
                    return theta

                starts = [np.array([v, v, 1.0, 1.0, 1.0])[free] for v in (0.2, 0.75)]
                x, info = optimize(
                    lambda z: evaluate(expand(z), actions, rewards, train),
                    starts,
                    [(0.0, 1.0 if i < 2 else 50.0) for i in free],
                )
                theta = expand(x)
                result[name] = dict(
                    parameters=theta,
                    free=free,
                    fit=info,
                    holdout_loss=evaluate(theta, actions, rewards, ~train) if (~train).any() else None,
                )
            return result

        recovery = {}
        if self.reward_schedule is not None:
            require(
                n <= 500 and len(self.reward_schedule) == n and all(len(v) == k for v in self.reward_schedule),
                "Recovery needs potential rewards for each option at up to 500 trials",
            )
            rng = np.random.default_rng(self.seed)
            for name, free in rivals.items():
                theta = np.array([self.alpha, self.eta, 0.0, 0.0, 0.0])
                theta[free] = params[free]
                actions, rewards = observed.copy(), received.copy()
                paths(theta, actions, rewards, rng)
                recovery[name] = fit_models(actions, rewards)
        lp, values, traces, states = paths(params, observed, received)
        return dict(
            terms=["alpha", "eta", "value_weight", "habit_weight", "plan_weight"],
            before=dict(value=values, habit=traces, probability=np.exp(lp)),
            final=[dict(person=i, cue=c, value=v, habit=h) for (i, c), (v, h) in states.items()],
            models=fit_models(observed, received) if self.fit else {},
            recovery=recovery,
        )


class Recall(Record):
    elapsed: Nonnegative
    earlier: list[Positive] = Field(default_factory=list)
    recalled: Count
    total: int = Field(ge=1)
    acted: Count | None = None
    holdout: bool = False


class Acquisition(Record):
    person: Label
    repetitions: Count
    automaticity: float
    elapsed: Nonnegative
    holdout: bool = False


def _curve(rows):
    # Profile the Gaussian random-intercept likelihood. Within each person
    # (I + r 11')^-1 = I - r/(1 + r n) 11'. No dense covariance matrix.
    ids = np.array([r.person for r in rows])
    y = np.array([r.automaticity for r in rows])
    train = np.array([not r.holdout for r in rows])
    require(train.sum() >= 4 and np.ptp(y[train]) > 0, "Need varied automaticity on at least four training rows")
    _, ix = np.unique(ids[train], return_inverse=True)
    counts = np.bincount(ix)
    mixed = len(counts) > 1 and counts.max() > 1
    out = {}
    for axis in ("flat", "repetitions", "elapsed"):
        x = np.zeros(len(rows)) if axis == "flat" else np.array([getattr(r, axis) for r in rows], float)
        scale = np.ptp(x[train])
        if axis != "flat" and len(set(x[train])) < 3:
            out[axis] = None
            continue

        def profile(theta):
            k = theta[0] / scale if axis != "flat" else 0
            rho = theta[-1] if mixed else 0
            F = features(1 - np.exp(-k * x)) if axis != "flat" else np.ones((len(rows), 1))
            X = F[train]
            a = rho / (1 + rho * counts)

            def whiten(v):
                return v - (a * np.bincount(ix, weights=v))[ix]

            WX = np.column_stack([whiten(col) for col in X.T])
            beta = np.linalg.lstsq(WX.T @ X, WX.T @ y[train], rcond=None)[0]
            err = y[train] - X @ beta
            var = max(1e-14, err @ whiten(err) / len(err))
            return len(err) * math.log(var) + np.log1p(rho * counts).sum(), F @ beta, beta, k, rho * var

        bounds = [(0.0001, 50.0)] if axis != "flat" else []
        if mixed:
            bounds.append((0.0, 1e4))
        params, info = (
            optimize(lambda p: profile(p)[0], [[s] * len(bounds) for s in (0.1, 2.0)], bounds)
            if bounds
            else ([], {})
        )
        _, pred, b, k, var = profile(params)
        out[axis] = dict(
            initial=b[0],
            plateau=sum(b),
            k=k,
            person_variance=var,
            fit=info,
            fraction_to_plateau=1 - np.exp(-k * x[train].max()),
            train=score(y[train], pred[train]),
            holdout=score(y[~train], pred[~train]),
        )
    return out


class Retrieval(Record):
    """Recall counts after a delay and automaticity ratings are independent measurements."""

    recall: list[Recall] = Field(default_factory=list)
    ratings: list[Acquisition] = Field(default_factory=list)
    half_life: Positive | None = None

    def run(self):
        require(self.recall or self.ratings, "Supply recall counts or automaticity ratings")
        recall = None
        if self.recall:
            t, k, n = np.array([[r.elapsed, r.recalled, r.total] for r in self.recall], float).T
            require(
                all(r.recalled <= r.total and (r.acted is None or r.acted <= r.recalled) for r in self.recall),
                "Acted after recall cannot exceed recalls or trials",
            )
            require(all(k[t == 0] == n[t == 0]), "At zero delay this model requires perfect recall")
            train = np.array([not r.holdout for r in self.recall])
            prior = [(i, d) for i, r in enumerate(self.recall) for d in r.earlier]
            require(all(d >= t[i] for i, d in prior), "Earlier rehearsals must precede the latest one")

            def fit(accumulate):
                def probabilities(h):
                    p = np.exp2(-t / h)
                    if accumulate:
                        # Independent retrieval paths. At least one trace must be accessible.
                        for i, d in prior:
                            p[i] += (1 - p[i]) * math.exp2(-d / h)
                    return p

                h, info = self.half_life, None
                if h is None:
                    rows = (t > 0) & train
                    require(0 < k[rows].sum() < n[rows].sum(), "Need recalls and failures at positive delays")

                    def loss(x):
                        p = probabilities(math.exp(x[0]))[rows]
                        return -(
                            k[rows] * np.log(np.maximum(1e-300, p))
                            + (n[rows] - k[rows]) * np.log(np.maximum(1e-300, 1 - p))
                        ).sum()

                    b = math.log(np.median(t[rows]))
                    x, info = optimize(loss, [[b]], [(b - 20, b + 20)])
                    h = math.exp(x[0])
                p = probabilities(h)
                return dict(half_life=h, probabilities=p, fit=info, holdout=score(k[~train] / n[~train], p[~train]))

            recall = fit(False)
            recall["enacted_given_recall"] = [
                r.acted / r.recalled if r.acted is not None and r.recalled else None for r in self.recall
            ]
            if prior:
                recall["accumulated"] = fit(True)
        return dict(recall=recall, automaticity=_curve(self.ratings) if self.ratings else None)
