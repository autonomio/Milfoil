"""Habit formation, decay, rehearsal and retrieval."""

import numpy as np
from pydantic import Field
from .common import (
    Bit,
    Count,
    Label,
    Nonnegative,
    Record,
    groups,
    require,
    optimize,
    score,
    features,
)
from .choice import Acquisition, _curve
from .regression import glm


class Daily(Acquisition):
    automaticity: float | None
    opportunity: Bit


class Formation(Record):
    ratings: list[Daily] = Field(min_length=1)

    def run(self):
        def fit(rs):
            seen = [r for r in rs if r.automaticity is not None]
            try:
                curves = _curve(seen)
            except ValueError as exc:
                curves = dict(
                    reason=str(exc),
                    constant=np.mean([r.automaticity for r in seen if not r.holdout])
                    if any(not r.holdout for r in seen)
                    else None,
                )
            return dict(
                observed=len(seen),
                missed=len(rs) - len(seen),
                eligible=sum(r.opportunity for r in rs),
                models=curves,
            )

        by = groups(self.ratings, lambda r: r.person)
        for rs in by.values():
            require(
                all(
                    a.elapsed < b.elapsed and a.repetitions <= b.repetitions and a.holdout <= b.holdout
                    for a, b in zip(rs, rs[1:])
                ),
                "Order days, counts and holdouts",
            )
        return dict(pooled=fit(self.ratings), individual={k: fit(v) for k, v in by.items()})


class Extinction(Acquisition):
    """Repetitions count nonresponses to a still-present cue."""

    cue_removed: Bit
    opportunities: Count


class Decay(Record):
    ratings: list[Extinction] = Field(min_length=1)

    def run(self):
        def fit(rs, key):
            x = np.array([getattr(r, key) for r in rs], float)
            y = np.array([r.automaticity for r in rs])
            train = np.array([not r.holdout for r in rs])
            require(any(train), "Need training ratings")
            ids = sorted({r.person for r in rs if not r.holdout})
            z = np.array([[r.person == i for i in ids] for r in rs], float)
            z[z.sum(1) == 0] = 1 / len(ids)
            scale = max(1.0, x[train].max())

            def model(name, start, bounds):
                from scipy.special import expit

                def estimate(theta):
                    f = x / scale
                    if name == "asymptotic":
                        f = np.exp(-theta[0] * f)
                    if name == "logistic":
                        f = expit(-theta[0] * (f - theta[1]))
                    X = z if name == "constant" else np.column_stack((z, f))
                    b = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
                    return X @ b, b

                theta = (
                    optimize(lambda v: np.sum((estimate(v)[0][train] - y[train]) ** 2), [start], bounds)[0]
                    if start
                    else []
                )
                p, b = estimate(theta)
                return dict(
                    parameters=theta,
                    coefficients=b,
                    training=score(y[train], p[train]),
                    heldout=score(y[~train], p[~train]),
                )

            return dict(
                time_scale=scale,
                people=ids,
                constant=model("constant", [], []),
                linear=model("linear", [], []),
                asymptotic=model("asymptotic", [1], [(0.001, 50)]),
                logistic=model("logistic", [2, 0.5], [(0.001, 50), (-1, 2)]),
            )

        require(
            all(r.repetitions <= r.opportunities and not (r.cue_removed and r.repetitions) for r in self.ratings),
            "Check exposure counts after cue removal",
        )
        return dict(
            conditions=[
                dict(removed=k, elapsed=fit(rs, "elapsed"), nonresponses=None if k else fit(rs, "repetitions"))
                for k, rs in groups(self.ratings, lambda r: r.cue_removed).items()
            ]
        )


class Reminder(Record):
    person: Label
    reminders: list[float] = Field(min_length=1)
    probe: float
    recalled: Bit
    executed: Bit
    holdout: bool = False


class Activation(Record):
    rows: list[Reminder] = Field(min_length=1)

    def run(self):
        from scipy.special import expit, logsumexp

        require(
            all(max(r.reminders) < r.probe and r.executed <= r.recalled for r in self.rows),
            "Require earlier reminders and recall before execution",
        )
        train = np.array([not r.holdout for r in self.rows])
        y = np.array([r.recalled for r in self.rows])
        require(any(train), "Need training reminders")
        lags = [np.log(r.probe - np.array(r.reminders)) for r in self.rows]

        def fit(last):
            def activation(d):
                return np.array([-min(x) if last else logsumexp(-d * x) for x in lags])

            def logits(v):
                return v[0] + v[1] * activation(v[-1])

            def loss(v):
                z = logits(v)[train]
                return (np.logaddexp(0, z) - y[train] * z).sum()

            v, info = optimize(
                loss, [[0, 1] if last else [0, 1, 0.5]], [(-20, 20), (0, 20)] + ([] if last else [(0.01, 5)])
            )
            p = expit(logits(v))
            return dict(
                parameters=v,
                fit=info,
                heldout=score(y[~train], p[~train]),
                by_count=[
                    dict(count=k, score=score(y[ids], p[ids]))
                    for k, ids in groups(np.where(~train)[0], lambda i: len(lags[i])).items()
                ],
            )

        return dict(
            all=fit(False),
            last=fit(True),
            execution=glm(
                [
                    dict(r.model_dump(), count=len(r.reminders), lag=r.probe - max(r.reminders))
                    for r in self.rows
                    if r.recalled
                ],
                "executed",
                "count lag @person",
                "binary",
                ridge=0.1,
            ),
        )


class Trace(Record):
    person: Label
    rehearsed: Bit
    feedback: float
    spontaneous: Bit
    transfer: bool = False


class Inclination(Record):
    """Probe before the sampled window update. Transfer trials have no prompts."""

    rows: list[Trace] = Field(min_length=1)

    def run(self):
        from scipy.special import expit

        train = np.array([not r.transfer for r in self.rows])
        y = np.array([r.spontaneous for r in self.rows])
        require(any(train) and any(~train), "Need training and unprompted transfer")
        require(
            all(
                a.transfer <= b.transfer
                for rs in groups(self.rows, lambda r: r.person).values()
                for a, b in zip(rs, rs[1:])
            ),
            "Hold out transfer at the end",
        )

        def fit(key):
            def path(v):
                states = {}
                h = []
                for r in self.rows:
                    before = states.get(r.person, 0.0)
                    h.append(before)
                    states[r.person] = before + v[0] * (getattr(r, key) - before)
                return np.array(h)

            def loss(v):
                z = (v[1] + v[2] * path(v))[train]
                return (np.logaddexp(0, z) - y[train] * z).sum()

            v, info = optimize(loss, [[0.2, 0, 1], [0.8, 0, 1]], [(0, 1), (-20, 20), (-20, 20)])
            trace = path(v)
            return dict(
                eta=v[0],
                intercept=v[1],
                weight=v[2],
                before=trace,
                fit=info,
                transfer=score(y[~train], expit(v[1] + v[2] * trace[~train])),
            )

        return dict(repetition=fit("rehearsed"), reward=fit("feedback"))


class Lexeme(Record):
    user_id: Label
    lexeme_id: Label
    delta: Nonnegative
    history_seen: Count
    history_correct: Count
    session_seen: int = Field(gt=0)
    session_correct: Count
    holdout: bool = False


class HalfLife(Record):
    """Seconds to days for compatibility with the reference implementation. Right/wrong plus intercept."""

    rows: list[Lexeme] = Field(min_length=1)

    def run(self):
        require(
            all(r.history_correct <= r.history_seen and r.session_correct <= r.session_seen for r in self.rows),
            "Correct responses cannot exceed trials",
        )
        train = np.array([not r.holdout for r in self.rows])
        require(any(train), "Need training sessions")
        users = {r.user_id for r in self.rows if not r.holdout}
        unseen = np.array([r.user_id not in users for r in self.rows])
        t = np.array([r.delta / 86400 for r in self.rows])
        X = features(
            [np.sqrt(1 + r.history_correct) for r in self.rows],
            [np.sqrt(1 + r.history_seen - r.history_correct) for r in self.rows],
        )
        y = np.array([r.session_correct for r in self.rows])
        n = np.array([r.session_seen for r in self.rows])

        def model(name):
            def predict(v):
                h = np.exp2(np.clip(X[:, : len(v)] @ v, -20, 20)).clip(1 / 96, 274)
                p = np.exp2(-t / h) if name != "power" else 1 / (1 + t / h)
                return h, p.clip(0.0001, 0.9999)

            def loss(v):
                p = predict(v)[1][train]
                return -np.sum(y[train] * np.log(p) + (n - y)[train] * np.log1p(-p)) + 0.01 * np.sum(v**2)

            width = 1 if name == "constant" else 3
            v, info = optimize(loss, [[0] * width], [(-20, 20)] * width)
            h, p = predict(v)
            return dict(
                weights=v,
                fit=info,
                half_life_days=h,
                probabilities=p,
                future=score((y / n)[~train & ~unseen], p[~train & ~unseen]),
                unseen=score((y / n)[unseen], p[unseen]),
            )

        return {k: model(k) for k in ("constant", "practice", "power")}


class Encounter(Record):
    person: Label
    opportunity: Bit
    day: Count
    context: list[float]
    reward: float
    action: Bit | None
    holdout: bool = False


class Predictability(Record):
    rows: list[Encounter] = Field(min_length=1)

    def run(self):
        def analyze(rs):
            require(all(a.day <= b.day and a.holdout <= b.holdout for a, b in zip(rs, rs[1:])), "Order by time")
            trials = []
            last = 0
            n = 0
            for r in rs:
                if not r.opportunity or r.action is None:
                    continue
                trials.append(
                    dict(
                        person=r.person,
                        action=r.action,
                        day=r.day,
                        reward=r.reward,
                        last=last,
                        history=n,
                        holdout=r.holdout,
                        **{f"x{i}": v for i, v in enumerate(r.context)},
                    )
                )
                n += r.action
                last = r.action
            require(trials and len({len(r.context) for r in rs}) == 1, "Check context columns and opportunities")
            context = " ".join(f"x{i}" for i in range(len(rs[0].context)))

            def fit(terms):
                return glm(trials, "action", terms, "binary", ridge=0.2)

            def trace(k):
                for r in trials:
                    r["trace"] = -np.expm1(-k * r["history"])
                return fit("trace")

            candidates = [(k, trace(k)) for k in (0.01, 0.05, 0.1, 0.25, 0.5, 1)]
            k, best = min(candidates, key=lambda v: v[1]["training"]["mse"])
            return dict(
                eligible=sum(r.opportunity for r in rs),
                observed=len(trials),
                calendar=fit("day"),
                last=fit("last"),
                context=fit("day last " + context),
                incentive=fit("day last reward " + context),
                rate=k,
                asymptotic=best,
            )

        return {k: analyze(rs) for k, rs in groups(self.rows, lambda r: r.person).items()}


def acquisition(formation):
    rows = []
    for i in range(4):
        for t in range(12):
            r = dict(
                person=str(i),
                elapsed=t,
                repetitions=t - t // 4,
                automaticity=4 - 3 * np.exp(-0.3 * t) + 0.03 * (t % 3),
                holdout=t >= 9,
            )
            if formation:
                r.update(opportunity=int(t % 4 > 0))
            else:
                r.update(
                    cue_removed=i % 2,
                    opportunities=t,
                    repetitions=t * (1 - i % 2),
                    automaticity=5 - r["automaticity"],
                )
            rows.append(r)
    return dict(ratings=rows)


METHODS = {
    "C02": (Formation, lambda: acquisition(True)),
    "C03": (Decay, lambda: acquisition(False)),
    "C04": (
        Activation,
        lambda: dict(
            rows=[
                dict(
                    person=str(i % 4),
                    reminders=[0, 5] if i % 2 else [5],
                    probe=6 + i % 7,
                    recalled=i % 3 % 2,
                    executed=int(i % 3 == 1 and i % 2),
                    holdout=i >= 21,
                )
                for i in range(30)
            ]
        ),
    ),
    "B08": (
        Inclination,
        lambda: dict(
            rows=[
                dict(
                    person=str(i % 4),
                    rehearsed=i % 3 % 2,
                    feedback=i % 2,
                    spontaneous=int(i % 5 > 2),
                    transfer=i >= 28,
                )
                for i in range(40)
            ]
        ),
    ),
    "D08": (
        HalfLife,
        lambda: dict(
            rows=[
                dict(
                    user_id=str(i // 8),
                    lexeme_id=str(i % 2),
                    delta=(i % 5 + 1) * 3600,
                    history_seen=i % 8,
                    history_correct=i % 8 // 2,
                    session_seen=5,
                    session_correct=4 - i % 4,
                    holdout=i >= 21,
                )
                for i in range(32)
            ]
        ),
    ),
    "D06": (
        Predictability,
        lambda: dict(
            rows=[
                dict(
                    person="a",
                    day=t,
                    context=[t % 7],
                    reward=t % 3,
                    action=(t % 5) % 2,
                    opportunity=1,
                    holdout=t >= 20,
                )
                for t in range(30)
            ]
        ),
    ),
}
