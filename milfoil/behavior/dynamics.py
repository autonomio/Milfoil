"""Observed states, closed-loop simulations and forward validation."""

import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, groups, features, require, score
from .practice import Control, Dynamics


class State(Record):
    action: float
    confidence: float
    target: float
    disturbance: float
    holdout: bool = False


class Feedback(Record):
    rows: list[State] = Field(min_length=8)

    def run(self):
        from scipy.optimize import minimize

        require(all(a.holdout <= b.holdout for a, b in zip(self.rows, self.rows[1:])), "Reserve later observations")
        z = np.array([[r.action, r.confidence] for r in self.rows])
        u = np.array([[r.target, r.disturbance] for r in self.rows[:-1]])
        train = np.array([not r.holdout for r in self.rows[1:]])
        y = z[1:]
        require(sum(train) >= 5, "Need at least five training transitions")

        def fit(mode):
            x = features(np.arange(len(y))) if mode == "trend" else np.column_stack((z[:-1], u, np.ones(len(y))))
            if mode == "trend":
                b = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
                radius = None
            else:

                def matrix(v):
                    return v.reshape(5, 2)

                def spectral(v):
                    return max(abs(np.linalg.eigvals(matrix(v)[:2])))

                def loss(v):
                    return np.sum((y[train] - x[train] @ matrix(v)) ** 2) + 1.0e-6 * (v @ v)

                constraints = [dict(type="ineq", fun=lambda v: 0.995 - spectral(v))]
                if mode != "joint":
                    ix = 1 if mode == "confidence_to_action" else 2
                    constraints.append(dict(type="eq", fun=lambda v: v[ix]))
                result = minimize(
                    loss,
                    np.zeros(10),
                    constraints=constraints,
                    method="SLSQP",
                    options=dict(maxiter=500, ftol=1.0e-9),
                )
                require(result.success and spectral(result.x) < 1, "Could not fit stable feedback")
                b = matrix(result.x)
                radius = spectral(result.x)
            resid = y[train] - x[train] @ b
            return dict(
                coefficients=b,
                radius=radius,
                innovation_covariance=resid.T @ resid / len(resid),
                **{k: score(y[~train, j], (x[~train] @ b)[:, j]) for j, k in enumerate(("action", "confidence"))},
            )

        return {k: fit(k) for k in ("trend", "action_to_confidence", "confidence_to_action", "joint")}


class Day(Record):
    person: Label
    activity: float
    target: float
    support: float
    weather: float
    busy: float
    holdout: bool = False


class LagSelection(Record):
    """Consecutive days starting on the same weekday. Covariates are known before the day."""

    days: list[Day]
    max_order: int = Field(default=3, ge=1, le=14)
    ridge: Positive = 0.1

    def run(self):
        by = groups(self.days, lambda r: r.person)
        lower = max(self.max_order, 7)
        data = []
        for p, rs in by.items():
            n = sum(not r.holdout for r in rs)
            require(
                n >= lower + 6 and len(rs) > n and all(a.holdout <= b.holdout for a, b in zip(rs, rs[1:])),
                "Need ordered daily training history and future observations",
            )
            for i in range(lower, len(rs)):
                r = rs[i]
                row = [1, r.target, r.weather, r.busy, np.sin(i * 2 * np.pi / 7), np.cos(i * 2 * np.pi / 7)]
                for j in range(1, self.max_order + 1):
                    row.extend([rs[i - j].activity, rs[i - j].support])
                data.append(
                    (p, row, r.activity, rs[i - 1].activity, rs[i - 7].activity, i / n if not r.holdout else 1.0)
                )

        def fit(block):
            x = np.array([r[1] for r in block])
            y, previous, weekly, time = np.array([r[2:] for r in block]).T

            def predict(k, cut, end):
                X = x[:, : 6 + 2 * k]
                train = time < cut
                test = (time >= cut) & (time < end)
                A = X[train]
                beta = np.linalg.solve(A.T @ A + self.ridge * np.diag([0] + [1] * (X.shape[1] - 1)), A.T @ y[train])
                return score(y[test], X[test] @ beta), beta

            validation = []
            for k in range(1, self.max_order + 1):
                folds = [predict(k, a, b)[0] for a, b in ((0.6, 0.8), (0.8, 1))]
                valid = [f for f in folds if f]
                require(valid, "Insufficient training folds")
                validation.append(np.average([f["mse"] for f in valid], weights=[f["n"] for f in valid]))
            best = int(np.argmin(validation)) + 1
            r, b = predict(best, 1, 2)
            return dict(
                validation=validation,
                order=best,
                coefficients=b,
                heldout=r,
                yesterday=score(y[time == 1], previous[time == 1]),
                weekly=score(y[time == 1], weekly[time == 1]),
            )

        return dict(pooled=fit(data), personal={p: fit(rs) for p, rs in groups(data, lambda r: r[0]).items()})


class Refit(Record):
    """Closed-loop offline simulation. Update dynamics after each observed simulated response."""

    planner: Control
    actual: Dynamics
    disturbances: list[float] = Field(min_length=1, max_length=100)
    fatigue: Nonnegative = 0.0
    withdraw_at: Count | None = None

    def run(self):
        cfg = self.planner
        require(
            cfg.dynamics is not None and not cfg.responses and cfg.cost_weight is not None,
            "Supply initial dynamics and cost weight",
        )
        require(cfg.ridge > 0, "Use positive prior precision for recursive updates")

        def simulate(actual, support=True):
            state = cfg.initial
            last = cfg.previous_support
            spent = 0.0
            log = []
            dynamics = cfg.dynamics
            prior = np.array(list(dynamics.model_dump().values()))
            data = []
            y = []
            for i, noise in enumerate(self.disturbances):
                t = cfg.start + i
                allowed = cfg.consent and (self.withdraw_at is None or i < self.withdraw_at)
                allowed = allowed and support
                goals = [cfg.goals[min(i + j, len(cfg.goals) - 1)] for j in range(len(cfg.goals))]
                plan = cfg.model_copy(
                    update=dict(
                        initial=state,
                        dynamics=dynamics,
                        goals=goals,
                        start=t,
                        consent=allowed,
                        max_burden=max(0.0, cfg.max_burden - spent),
                        previous_support=last,
                    )
                ).run()
                chosen = plan.get("schedule")
                level = chosen["support"][0] if chosen else 0.0
                spent += cfg.costs[cfg.levels.index(level)]
                x = np.array([1.0, state, level, last, t, t * level])
                observed = x @ np.array(list(actual.model_dump().values())) + noise - self.fatigue * spent
                data.append(x)
                y.append(observed)
                X = np.array(data)
                b = np.linalg.solve(X.T @ X + cfg.ridge * np.eye(6), X.T @ np.array(y) + cfg.ridge * prior)
                dynamics = Dynamics(**dict(zip(Dynamics.model_fields, b)))
                log.append(
                    dict(
                        step=i,
                        state=state,
                        consent=allowed,
                        action=level,
                        status=plan["status"],
                        next_state=observed,
                        burden=spent,
                        updated=dynamics.model_dump(),
                        error=observed - goals[0],
                    )
                )
                state, last = observed, level
            return dict(path=log, tracking_mse=np.mean([r["error"] ** 2 for r in log]))

        return dict(
            actual=simulate(self.actual),
            delayed=simulate(
                self.actual.model_copy(update=dict(delayed=self.actual.delayed + self.actual.effect, effect=0.0))
            ),
            nonresponse=simulate(self.actual.model_copy(update=dict(effect=0.0, delayed=0.0, effect_trend=0.0))),
            no_intervention=simulate(self.actual, False),
        )


class Session(Record):
    person: Label
    number: Count
    days: Nonnegative
    duration: Positive
    frequency: Count
    gap: Nonnegative
    mood: float
    equanimity: float
    returned: Bit | None
    assigned: Bit | None = None
    holdout: bool = False


class Trajectory(Record):
    """Joint Gaussian outcomes and binomial return with a shared user intercept and penalized cubic splines."""

    rows: list[Session]
    penalty: Positive = 1.0

    def run(self):
        from scipy.optimize import minimize
        from scipy.special import expit
        from .regression import glm

        train = np.array([not r.holdout for r in self.rows])
        require(any(train), "Need training sessions")
        people = sorted({r.person for r in self.rows if not r.holdout})
        index = {person: i for i, person in enumerate(people)}
        idx = np.array([index.get(r.person, -1) for r in self.rows])
        for rs in groups(self.rows, lambda r: r.person).values():
            require(
                all(
                    a.days <= b.days and a.number < b.number and a.holdout <= b.holdout for a, b in zip(rs, rs[1:])
                ),
                "Order sessions and hold out future weeks",
            )
        x = np.array([[r.number, r.days, r.duration, r.frequency, r.gap] for r in self.rows])
        x = (x - x[train].mean(0)) / np.maximum(x[train].std(0), 0.001)
        y = np.array([[r.mood, r.equanimity, r.returned or 0] for r in self.rows])
        y[:, :2] = (y[:, :2] - y[train, :2].mean(0)) / np.maximum(y[train, :2].std(0), 0.001)
        seen = np.array([r.returned is not None for r in self.rows])

        def fit(smooth):
            X = features(x)
            if smooth:
                for v in x.T[:2]:
                    X = np.column_stack(
                        (X, v * v, v**3, *[np.maximum(0, v - k) ** 3 for k in np.quantile(v[train], [0.33, 0.67])])
                    )
            d = X.shape[1] * 3

            def pred(v):
                return X @ v[:d].reshape(-1, 3) + np.r_[v[d:], 0][idx, None]

            def objective(v):
                mu = pred(v)
                z = mu[:, 2]
                error = mu - y
                loss = 0.5 * np.sum(error[train, :2] ** 2) + np.sum(
                    (np.logaddexp(0, z) - y[:, 2] * z)[seen & train]
                )
                error[:, 2] = (expit(z) - y[:, 2]) * seen
                error[~train] = 0
                g = np.r_[
                    (X.T @ error).ravel(),
                    np.bincount(idx[train], weights=error[train].sum(1), minlength=len(people)),
                ]
                return loss + 0.5 * self.penalty * (v[3:] @ v[3:]), g + self.penalty * np.r_[0.0, 0.0, 0.0, v[3:]]

            result = minimize(
                objective, np.zeros(d + len(people)), jac=True, method="L-BFGS-B", options=dict(maxiter=1000)
            )
            require(result.success, "Check trajectory model")
            p = pred(result.x)
            return dict(
                coefficients=result.x[:d].reshape(-1, 3),
                mood=score(y[~train, 0], p[~train, 0]),
                equanimity=score(y[~train, 1], p[~train, 1]),
                return_hazard=score(y[seen & ~train, 2], expit(p[seen & ~train, 2])),
            )

        trial = [r.model_dump() for r in self.rows if r.assigned is not None]
        return dict(
            linear=fit(False), smooth=fit(True), assigned=glm(trial, "returned", "assigned") if trial else None
        )


METHODS = {
    "C07": (
        Feedback,
        lambda: dict(
            rows=[
                dict(action=np.sin(i), confidence=np.cos(i / 2), target=i % 2, disturbance=i % 3, holdout=i >= 20)
                for i in range(25)
            ]
        ),
    ),
    "C08": (
        LagSelection,
        lambda: dict(
            days=[
                dict(
                    person=str(j),
                    activity=i % 7 + j,
                    target=5,
                    support=i % 2,
                    weather=i % 3,
                    busy=i % 4,
                    holdout=i >= 28,
                )
                for j in range(2)
                for i in range(35)
            ]
        ),
    ),
    "C09": (
        Refit,
        lambda: dict(
            planner=dict(
                initial=0,
                levels=[0, 1],
                costs=[0, 1],
                max_burden=3,
                limits=[-5, 10],
                goals=[2, 2, 2],
                cost_weight=0.1,
                consent=True,
                ridge=1,
                dynamics=dict(intercept=0, persistence=0.9, effect=1),
            ),
            actual=dict(intercept=0, persistence=0.8, effect=0.8),
            withdraw_at=3,
            disturbances=[0, 0.1, 0, 0, 0.2],
        ),
    ),
    "P11": (
        Trajectory,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    number=t,
                    days=t + t // 2,
                    duration=15,
                    frequency=4,
                    gap=1 + t % 2,
                    mood=np.sin(t),
                    equanimity=np.cos(t) + i,
                    returned=int(t < 14),
                    assigned=i % 2,
                    holdout=t >= 11,
                )
                for i in range(5)
                for t in range(15)
            ]
        ),
    ),
}
