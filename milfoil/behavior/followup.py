"""Intervention effects, shared controls, delayed endpoints and exposure time."""

from itertools import product, combinations
from typing import Literal
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Prob, Record, groups, rate, ratio, require, score
from .contrasts import contrast
from .regression import glm


def agreement(x, y):
    from scipy.stats import spearmanr

    return spearmanr(x, y).statistic if len(set(x)) > 1 and len(set(y)) > 1 else None


class Intention(Record):
    arm: Label
    setting: Label
    before: float
    after: float | None
    complete: Bit | None


class Intentions(Record):
    rows: list[Intention]
    control: Label
    heldout: Label

    def run(self):
        def summary(rs):
            paired = [r.after - r.before for r in rs if r.after is not None]
            require(
                paired and any(r.complete is not None for r in rs), "Need observed intentions and actions per group"
            )
            return dict(change=np.mean(paired), paired=len(paired), completion=rate([r.complete for r in rs]))

        def results(hold):
            block = groups([r for r in self.rows if (r.setting == self.heldout) == hold], lambda r: r.arm)
            require(self.control in block, "Missing comparison")
            base = summary(block[self.control])
            result = {}
            for arm, rs in block.items():
                values = summary(rs)
                result[arm] = dict(
                    **values,
                    intention_effect=values["change"] - base["change"],
                    action_effect=values["completion"]["risk"] - base["completion"]["risk"],
                )
            return result

        train, test = results(False), results(True)
        keys = sorted((set(train) & set(test)) - {self.control})
        return dict(
            training=train,
            heldout=test,
            common=keys,
            rank_correlation=agreement(
                [train[k]["intention_effect"] for k in keys], [test[k]["action_effect"] for k in keys]
            ),
        )


class Schedule(Record):
    planned: Bit
    baseline: Nonnegative
    scheduled: list[Bit] = Field(min_length=14, max_length=14)
    visits: list[Count] = Field(min_length=14, max_length=14)


class Planning(Record):
    rows: list[Schedule] = Field(min_length=2)

    def run(self):
        volume = [
            dict(person=i, planned=r.planned, baseline=r.baseline, total=sum(r.visits))
            for i, r in enumerate(self.rows)
        ]
        days = [
            dict(person=i, day=str(t), scheduled=s, visited=int(r.visits[t] > 0))
            for i, r in enumerate(self.rows)
            if r.planned
            for t, s in enumerate(r.scheduled)
        ]
        return dict(
            volume=glm(volume, "total", "planned baseline"),
            timing=glm(days, "visited", "scheduled @person @day", "binary", ridge=0.05),
        )


class Village(Record):
    village: Label
    arm: Literal["control", "camps", "incentives"]
    sessions: Count
    attended: Bit
    completed: Bit
    travel: Nonnegative
    nearby: Bit
    cost: Nonnegative
    age: Positive


class Camps(Record):
    """Cost is total village cost, repeated on each child record."""

    rows: list[Village]

    def run(self):
        by = groups(self.rows, lambda r: r.village)
        require(
            by and all(len({(r.arm, r.cost, r.sessions) for r in rs}) == 1 for rs in by.values()),
            "Inconsistent village data",
        )
        return dict(
            contrasts=[
                {key: contrast(self.rows, "arm", key, a, b, "village") for key in ("attended", "completed")}
                for a, b in (("control", "camps"), ("camps", "incentives"))
            ],
            spillover=contrast(
                [r for r in self.rows if r.arm == "control"], "nearby", "completed", 0, 1, "village"
            ),
            costs={
                k: ratio(sum(rs[0].cost for rs in by.values() if rs[0].arm == k), sum(r.completed for r in block))
                for k, block in groups(self.rows, lambda r: r.arm).items()
            },
        )


class Aid(Record):
    household: Label
    arm: Label
    filed: Bit | None
    received: Bit | None
    enrolled: Bit | None
    filing_time: Nonnegative | None = None
    receipt_time: Nonnegative | None = None
    enrollment_time: Nonnegative | None = None


class Assistance(Record):
    rows: list[Aid] = Field(min_length=2)

    def run(self):
        require(
            all(len({r.arm for r in rs}) == 1 for rs in groups(self.rows, lambda r: r.household).values()),
            "Preserve household assignment",
        )

        def delay(a, b):
            d = [getattr(r, b) - getattr(r, a) for r in self.rows if None not in (getattr(r, b), getattr(r, a))]
            return dict(observed=len(d), mean=ratio(sum(d), len(d)))

        return dict(
            comparisons=[
                {k: contrast(self.rows, "arm", k, a, b, "household") for k in ("filed", "received", "enrolled")}
                for a, b in combinations(sorted({r.arm for r in self.rows}), 2)
            ],
            filing_to_receipt=delay("filing_time", "receipt_time"),
            receipt_to_enrollment=delay("receipt_time", "enrollment_time"),
        )


class Outreach(Record):
    student: Label
    campaign: Label
    assigned: Bit
    delivered: Bit | None
    application: Bit | None
    receipt: Bit | None
    enrollment: Bit | None


class Campaigns(Record):
    rows: list[Outreach] = Field(min_length=2)
    minimum: Prob
    local_effect: float

    def run(self):
        result = {}
        for k, rs in groups(self.rows, lambda r: r.campaign).items():
            require(len({r.student for r in rs}) == len(rs), "Use one row per assigned student per campaign")
            effects = {
                key: contrast(rs, "assigned", key, 0, 1, "student")
                for key in ("delivered", "application", "receipt", "enrollment")
            }
            target = effects["enrollment"]
            ci = target.get("interval95")
            result[k] = dict(
                effects=effects,
                excludes_useful=bool(ci[1] < self.minimum) if ci is not None else None,
                local_compatible=bool(ci[0] <= self.local_effect <= ci[1]) if ci is not None else None,
            )
        return result


class Weeks(Record):
    person: Label
    arm: Label
    baseline: list[Count] = Field(min_length=1)
    during: list[Count] = Field(min_length=1)
    after: list[Count] = Field(min_length=1)
    holdout: bool = False


class Visits(Record):
    """One participant per row. Include zero weeks. Use pre/post changes or estimated ANCOVA slope."""

    rows: list[Weeks]
    placebo: Label
    change_scores: bool = False

    def run(self):
        from scipy.optimize import minimize_scalar
        from scipy.special import ndtr

        require(len(self.rows) == len({r.person for r in self.rows}), "Use each participant once")
        train = [r for r in self.rows if not r.holdout]
        labels = sorted({r.arm for r in train} - {self.placebo})
        arms = labels + [self.placebo]
        require(
            labels and all(sum(r.arm == k for r in train) >= 2 for k in arms),
            "Need replicated treatment and placebo arms",
        )

        def estimate(phase):
            x = np.array([np.mean(r.baseline) for r in train])
            y = np.array([np.mean(getattr(r, phase)) for r in train])
            z = np.array([[r.arm == k for k in arms] for r in train], float)
            within = x - z @ ((z.T @ x) / z.sum(0))
            adjust = not self.change_scores and within @ within > 1.0e-10
            X = np.column_stack((z, x - x.mean())) if adjust else z
            if self.change_scores:
                y = y - x
            B = np.linalg.solve(X.T @ X, X.T)
            b = B @ y
            slope = 1.0 if self.change_scores else b[-1] if adjust else 0.0
            C = np.eye(len(labels), len(b))
            C[:, len(labels)] = -1
            effects = C @ b
            influence = (C @ B) * (y - X @ b)
            V = influence @ influence.T * len(y) / (len(y) - X.shape[1])
            # Marginal likelihood for arm deviations around an unknown shared mean.
            se = np.sqrt(np.diag(V))

            def posterior(tau2):
                cov = V + (tau2 + 1.0e-12) * np.eye(len(labels))
                precision = np.linalg.inv(cov)
                center = (precision @ effects).sum() / precision.sum()
                delta = effects - center
                return np.linalg.slogdet(cov)[1] + delta @ precision @ delta, center + tau2 * (precision @ delta)

            fit = minimize_scalar(
                lambda t: posterior(t)[0], bounds=(0, max(1, 4 * np.var(effects))), method="bounded"
            )
            tau = fit.x if posterior(fit.x)[0] < posterior(0)[0] else 0.0
            pooled = posterior(tau)[1]

            def ordered(values):
                return [labels[i] for i in np.argsort(-values, kind="stable")]

            test = groups([r for r in self.rows if r.holdout], lambda r: r.arm)
            validation = None
            if all(k in test for k in arms):

                def adjusted(k):
                    return np.mean([np.mean(getattr(r, phase)) - slope * np.mean(r.baseline) for r in test[k]])

                observed = [adjusted(k) - adjusted(self.placebo) for k in labels]
                validation = dict(
                    raw=score(observed, effects),
                    shrunk=score(observed, pooled),
                    raw_order=agreement(observed, effects),
                    shrunk_order=agreement(observed, pooled),
                )
            return dict(
                raw=effects,
                covariance=V,
                se=se,
                pooled=pooled,
                between_arm_variance=tau,
                bonferroni_p=[
                    min(1.0, 4 * len(labels) * ndtr(-abs(d / s))) if s > 0 else None for d, s in zip(effects, se)
                ],
                raw_ranking=ordered(effects),
                pooled_ranking=ordered(pooled),
                validation=validation,
                slope=slope,
            )

        during, after = estimate("during"), estimate("after")
        return dict(arms=labels, during=during, after=after, change=after["raw"] - during["raw"])


class Balance(Record):
    participating: Bit
    exit: Bit
    rate: Prob
    deposit: Nonnegative
    vested: Nonnegative
    withdrawal: Nonnegative
    rollover: Nonnegative


class Employee(Record):
    cohort: Count
    periods: list[Balance] = Field(min_length=1)


class Savings(Record):
    accounts: list[Employee]
    cutoff: Count

    def run(self):
        require(all(not any(v.exit for v in r.periods[:-1]) for r in self.accounts), "Exit is terminal")
        train = [r for r in self.accounts if r.cohort < self.cutoff]
        test = [r for r in self.accounts if r.cohort >= self.cutoff]
        require(train and test, "Need later cohorts")

        def net(r):
            return sum(v.deposit + v.vested - v.withdrawal for v in r.periods)

        def model(key):
            totals = groups(train, key)
            return score(
                [net(r) for r in test],
                np.array([np.mean([net(s) for s in totals.get(key(r), train)]) for r in test]),
            )

        transitions = [(x, y) for r in train for x, y in zip(r.periods, r.periods[1:])]
        # Learn net flows and transitions from earlier cohorts alone. Each
        # active state can lose mass to permanent job exit at period end.
        horizon = max(len(r.periods) for r in train)
        states = groups([v for r in train for v in r.periods], lambda v: v.participating)
        flow = np.zeros(2)
        transition = np.zeros((2, 2))
        for s, observations in states.items():
            flow[s] = np.mean([v.deposit + v.vested - v.withdrawal for v in observations])
            destinations = [y.participating for x, y in transitions if x.participating == s]
            if destinations:
                retained = 1 - np.mean([v.exit for v in observations])
                transition[s] = retained * np.bincount(destinations, minlength=2) / len(destinations)
        forecast = np.zeros(2)
        for _ in range(horizon):
            forecast = flow + transition @ forecast
        complete = [
            r for r in test if len(r.periods) == horizon or (len(r.periods) < horizon and r.periods[-1].exit)
        ]
        valid = [r for r in complete if r.periods[0].participating in states]
        return dict(
            transition=transition,
            horizon=horizon,
            flow=flow,
            excluded=len(test) - len(valid),
            projected=score(
                [net(r) for r in valid], np.array([forecast[r.periods[0].participating] for r in valid])
            ),
            enrollment_only=model(lambda r: r.periods[0].participating),
            enrollment_and_rate=model(lambda r: (r.periods[0].participating, r.periods[0].rate)),
            hazards=[
                dict(
                    from_status=s,
                    exits=rate([v.exit for r in train for v in r.periods if v.participating == s]),
                    next_participating=rate([y.participating for x, y in transitions if x.participating == s]),
                )
                for s in (0, 1)
            ],
            retained=[net(r) for r in self.accounts],
            transfers=[sum(v.rollover for v in r.periods) for r in self.accounts],
        )


class Session(Record):
    meditation: Bit
    minutes: Positive
    baseline: dict[Label, float]
    after: dict[Label, float]


class Duration(Record):
    """Assess 20 vs 10 minutes within meditation using 90% Wald intervals for two one-sided 5% tests."""

    rows: list[Session]
    margins: dict[Label, Positive]

    def run(self):
        require(
            self.margins and all(set(r.after) == set(r.baseline) == set(self.margins) for r in self.rows),
            "Specify a margin for each endpoint",
        )
        result = {}
        for key, margin in self.margins.items():
            rows = [
                dict(
                    person=i,
                    meditation=r.meditation,
                    long=int(r.minutes == 20),
                    dose=r.minutes,
                    baseline=r.baseline[key],
                    after=r.after[key],
                )
                for i, r in enumerate(self.rows)
            ]
            fit = glm(
                [r for r in rows if r["dose"] in (10, 20)], "after", "baseline meditation long meditation*long"
            )
            require("covariance" in fit, "Need all duration and instruction groups")
            terms = ["long", "meditation*long"]
            effect = sum(fit["coefficients"][t] for t in terms)
            se = np.sqrt(max(0, sum(fit["covariance"][s][t] for s, t in product(terms, repeat=2))))
            interval = effect + 1.64485363 * se * np.array([-1, 1])
            result[key] = dict(
                fit=fit,
                effect=effect,
                interval90=interval,
                equivalent=bool(max(abs(interval)) < margin),
                linear=glm(rows, "after", "baseline meditation dose meditation*dose"),
                curved=glm(
                    rows, "after", "baseline meditation dose dose*dose meditation*dose meditation*dose*dose"
                ),
            )
        return result


class Experience(Record):
    occurred: Bit | None
    attributed: Bit | None
    negative: Bit | None
    impaired: Bit | None
    duration: Nonnegative | None


class Interview(Record):
    arm: Label
    structured: Bit
    withdrawn: Bit
    items: list[Experience] = Field(min_length=44, max_length=44)


class Effects(Record):
    rows: list[Interview] = Field(min_length=1)
    horizons: list[Nonnegative] = Field(min_length=1)

    def run(self):
        def flag(r, attr, name, t):
            known = True
            for v in r.items:
                values = [v.occurred, v.attributed if attr else 1]
                if name == "duration":
                    values.append(int(v.duration > t) if v.duration is not None else None)
                elif name:
                    values.append(getattr(v, name))
                if 0 in values:
                    continue
                if None not in values:
                    return 1
                known = False
            return 0 if known else None

        return dict(
            arms=[
                dict(
                    arm=k,
                    structured=s,
                    attributed_only=a,
                    withdrawn=sum(r.withdrawn for r in rs),
                    **{
                        name: rate([flag(r, a, name, None) for r in rs])
                        for name in ("occurred", "impaired", "negative")
                    },
                    persistent=[
                        dict(horizon=t, **rate([flag(r, a, "duration", t) for r in rs])) for t in self.horizons
                    ],
                )
                for (k, s), rs in groups(self.rows, lambda r: (r.arm, r.structured)).items()
                for a in (False, True)
            ]
        )


def weeks():
    rng = np.random.default_rng(42)
    return dict(
        placebo="control",
        rows=[
            dict(
                person=a + str(i),
                arm=a,
                holdout=i >= 12,
                baseline=rng.poisson(1, 4).tolist(),
                during=rng.poisson(1 + j, 4).tolist(),
                after=rng.poisson(1 + 0.2 * j, 4).tolist(),
            )
            for j, a in enumerate(("control", "a", "b", "c"))
            for i in range(18)
        ],
    )


METHODS = {
    "I09": (
        Intentions,
        lambda: dict(
            control="0",
            heldout="B",
            rows=[
                dict(arm=str(i), setting=s, before=0, after=i, complete=int(j < i))
                for i, s, j in product(range(4), "AB", range(4))
            ],
        ),
    ),
    "I11": (
        Planning,
        lambda: dict(
            rows=[
                dict(
                    planned=i % 2,
                    baseline=i % 3,
                    scheduled=[int(t % 3 == i % 3) for t in range(14)],
                    visits=[int((t + i) % 4 == 0) for t in range(14)],
                )
                for i in range(12)
            ]
        ),
    ),
    "I15": (
        Camps,
        lambda: dict(
            rows=[
                dict(
                    village=a + str(i),
                    arm=a,
                    sessions=j,
                    attended=int(i < j + 2),
                    completed=int(i < j + 1),
                    travel=1 + i,
                    nearby=i % 2,
                    cost=10 * j,
                    age=2,
                )
                for j, a in enumerate(("control", "camps", "incentives"))
                for i in range(5)
            ]
        ),
    ),
    "I16": (
        Assistance,
        lambda: dict(
            rows=[
                dict(
                    household=str(i),
                    arm=str(i % 3),
                    filed=int(i % 4 > 0),
                    received=i % 2,
                    enrolled=i % 2,
                    filing_time=1,
                    receipt_time=4,
                )
                for i in range(20)
            ]
        ),
    ),
    "I17": (
        Campaigns,
        lambda: dict(
            minimum=0.05,
            local_effect=0.1,
            rows=[
                dict(
                    student=str(i),
                    campaign=k,
                    assigned=i % 2,
                    delivered=i % 2,
                    application=i // 2 % 2,
                    receipt=i // 3 % 2,
                    enrollment=i // 4 % 2,
                )
                for i, k in product(range(24), "AB")
            ],
        ),
    ),
    "I18": (Visits, lambda: dict(**weeks(), change_scores=True)),
    "D07": (Visits, weeks),
    "I19": (
        Savings,
        lambda: dict(
            cutoff=2,
            accounts=[
                dict(
                    cohort=i // 4,
                    periods=[
                        dict(
                            participating=i % 2,
                            rate=0.1,
                            deposit=10 * (i % 2),
                            vested=i % 2,
                            withdrawal=t,
                            rollover=5,
                            exit=int(i % 3 == 1 and t == 2),
                        )
                        for t in range(3)
                    ],
                )
                for i in range(12)
            ],
        ),
    ),
    "P10": (
        Duration,
        lambda: dict(
            margins={"state": 0.5},
            rows=[
                dict(meditation=a, minutes=m, baseline=dict(state=i), after=dict(state=i + a + 0.01 * m + i % 2))
                for a, m, i in product(range(2), (10, 15, 20), range(10))
            ],
        ),
    ),
    "P16": (
        Effects,
        lambda: dict(
            horizons=[1, 7],
            rows=[
                dict(
                    arm="a",
                    structured=i % 2,
                    withdrawn=int(i == 3),
                    items=[
                        dict(
                            occurred=int(j == i) if i != 3 else None,
                            attributed=i % 2,
                            negative=1,
                            impaired=i % 2,
                            duration=3 if i != 3 else None,
                        )
                        for j in range(44)
                    ],
                )
                for i in range(4)
            ],
        ),
    ),
}
