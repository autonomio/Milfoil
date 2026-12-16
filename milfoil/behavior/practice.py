"""R09–R11. Repeated practice, adaptive trial regimes and finite support schedules."""

from itertools import product
import math
from typing import Literal

import numpy as np
from pydantic import Field

from formalgen.phenomena import renewal, switching
from .common import (
    Bit,
    Label,
    Nonnegative,
    Positive,
    Prob,
    Record,
    features,
    groups,
    optimize,
    rate,
    ratio,
    require,
    score,
)


class History(Record):
    pattern: Label
    direction: Literal["wanted", "unwanted"]
    states: list[Bit | None] = Field(min_length=2)
    known_start: bool = False
    phase: Label = "all"


def _duration(runs, seconds, age, horizon):
    """Discrete observation intervals. An exit at d occurred in (d-1,d]."""
    complete = sum(done for _, done in runs)
    summary = dict(events=complete, censored=len(runs) - complete)
    if not complete:
        return summary
    d = np.array([length for length, _ in runs], float)
    event = np.array([done for _, done in runs], bool)
    # Product-limit estimate with ties and censoring after the at-risk interval.
    table = []
    remaining, survival = len(d), 1.0
    for length, subset in sorted(groups(runs, lambda r: r[0]).items()):
        count = sum(done for _, done in subset)
        survival *= 1 - count / remaining
        table.append(dict(steps=length, at_risk=remaining, events=count, survival=survival))
        remaining -= len(subset)
    summary["survival"] = table
    if len(set(d[event])) < 2:
        return summary

    def loss(x):
        scale, k = math.exp(x[0]), x[1]
        left = ((d - event.astype(int)) / scale) ** k
        delta = (d[event] / scale) ** k - left[event]
        return left.sum() - np.log(-np.expm1(-delta)).sum()

    start = math.log(d.mean())
    x, fit = optimize(loss, [[start, 1.0]], [(math.log(0.01), math.log(d.max() * 1e4)), (0.1, 10.0)])
    scale, shape = math.exp(x[0]) * seconds, x[1]
    # A geometric duration is the shape-one model on the same known-onset spells.
    constant = complete / d.sum()
    summary["constant"] = dict(
        exit_per_step=constant,
        loss=-complete * math.log(constant) - (d.sum() - complete) * math.log1p(-constant),
        event=-math.expm1(horizon / seconds * math.log1p(-constant)),
    )
    summary["weibull"] = dict(
        scale=scale, shape=shape, fit=fit, event=renewal.predict(age, horizon, scale, shape)["event"]
    )
    return summary


class Effort(Record):
    """One equally spaced sequence per person, pattern and phase. A gap breaks the link.
    Only known onsets enter duration estimates. All time inputs and fitted scales are seconds.
    """

    histories: list[History] = Field(min_length=1)
    seconds: Positive
    age: Nonnegative = 0
    horizon: Nonnegative
    forecast_steps: int = Field(ge=0, le=10000)
    initial: Prob

    def run(self):
        results = []
        for (pattern, direction, phase), rows in groups(
            self.histories, lambda r: (r.pattern, r.direction, r.phase)
        ).items():
            links = [[], []]
            spells = [[], []]
            for row in rows:
                previous, start = None, None
                for i, state in enumerate(row.states):
                    if previous is not None and state is not None:
                        links[previous].append(state != previous)
                    if state != previous:
                        if start is not None and previous is not None:
                            duration = i - start - int(state is None)
                            if duration > 0:
                                spells[previous].append((duration, state is not None))
                        start = (
                            i
                            if state is not None and (previous is not None or (i == 0 and row.known_start))
                            else None
                        )
                    previous = state
                if start is not None and i > start:
                    spells[previous].append((i - start, False))
            entry, exit = [rate(row) for row in links]
            enter, leave = entry["risk"], exit["risk"]
            identified = enter is not None and leave is not None
            results.append(
                dict(
                    pattern=pattern,
                    phase=phase,
                    direction=direction,
                    enter=entry,
                    leave=exit,
                    efforts={"cultivate": enter, "sustain": None if leave is None else 1 - leave}
                    if direction == "wanted"
                    else {"prevent": None if enter is None else 1 - enter, "abandon": leave},
                    stationary=ratio(enter, enter + leave) if identified else None,
                    forecast=switching.predict(self.initial, enter, leave, self.forecast_steps)
                    if identified
                    else None,
                    inactive=_duration(spells[0], self.seconds, self.age, self.horizon),
                    active=_duration(spells[1], self.seconds, self.age, self.horizon),
                )
            )
        return dict(patterns=results)


class Stage(Record):
    history: Label
    assigned: Label
    probabilities: dict[Label, Prob]
    opted_out: bool = False


class Participant(Record):
    path: list[Stage] = Field(min_length=1)
    outcome: float


class Strategies(Record):
    """One independent participant per row. Encode stage and history together in each decision key.
    Rules map pre-assignment histories to an action. Include opt-out as a deterministic terminal stage.
    """

    participants: list[Participant] = Field(min_length=1)
    rules: dict[Label, dict[Label, Label]] = Field(min_length=1, max_length=32)

    def run(self):
        for row in self.participants:
            for i, s in enumerate(row.path):
                require(
                    math.isclose(sum(s.probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-10)
                    and s.probabilities.get(s.assigned, 0) > 0,
                    "Invalid assignment distribution",
                )
                if s.opted_out:
                    require(
                        s.probabilities[s.assigned] == 1 and i == len(row.path) - 1,
                        "Withdrawal must be terminal and deterministic",
                    )
        results, terms = {}, {}

        def estimate(x):
            return dict(mean=x.mean(), se=x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else None)

        for key, rule in sorted(self.rules.items()):
            w = np.ones(len(self.participants))
            unsupported = set()
            for i, row in enumerate(self.participants):
                for s in row.path:
                    if s.opted_out:
                        break
                    action = rule.get(s.history)
                    require(action is not None, "Missing decision for reachable history " + s.history)
                    p = s.probabilities.get(action, 0)
                    if not p:
                        unsupported.add(s.history)
                    if s.assigned != action:
                        w[i] = 0
                        break
                    w[i] /= p
            results[key] = dict(
                matched=int(sum(w > 0)),
                unsupported=sorted(unsupported),
                effective_n=ratio(w.sum() ** 2, w @ w),
                value=None,
            )
            if not unsupported and w.sum():
                # Unmatched paths contribute zero to the full randomized denominator.
                terms[key] = w * np.array([r.outcome for r in self.participants])
                results[key]["value"] = estimate(terms[key])
        contrasts = [
            dict(first=a, second=b, **estimate(terms[a] - terms[b]))
            for i, a in enumerate(terms)
            for b in list(terms)[i + 1 :]
        ]
        return dict(n=len(self.participants), rules=results, contrasts=contrasts)


class Response(Record):
    state: float
    support: Nonnegative
    next_state: float
    previous_support: Nonnegative = 0
    time: float = 0
    holdout: bool = False


class Dynamics(Record):
    intercept: float
    persistence: float
    effect: float
    delayed: float = 0
    trend: float = 0
    effect_trend: float = 0


class Control(Record):
    """Offline scalar ARX. Choose only among consented support levels. Zero always means no support.
    Use a common time origin and step length for response data, initial time and goals.
    """

    responses: list[Response] = Field(default_factory=list)
    dynamics: Dynamics | None = None
    delayed: bool = False
    varying: bool = False
    ridge: Nonnegative = 0
    initial: float
    previous_support: Nonnegative = 0
    start: float = 0
    goals: list[float] = Field(min_length=1, max_length=24)
    levels: list[Nonnegative] = Field(min_length=1)
    costs: list[Nonnegative] = Field(min_length=1)
    max_burden: Nonnegative
    limits: list[float] = Field(min_length=2, max_length=2)
    cost_weight: Nonnegative | None = None
    consent: bool
    withdrawal_steps: int = Field(default=1, ge=0, le=24)

    def run(self):
        if not self.consent:
            return dict(status="withdrawn", schedule=None)
        lo, hi = self.limits
        require(lo <= hi, "Order the state limits")
        if not lo <= self.initial <= hi:
            return dict(status="outside limits", schedule=None)
        require(
            len(self.levels) == len(self.costs) == len(set(self.levels)) and self.levels[0] == self.costs[0] == 0,
            "Pair distinct levels with costs, beginning with free no support",
        )
        require(len(self.levels) ** len(self.goals) <= 65536, "Too many schedules. Shorten the planning horizon.")
        require(bool(self.responses) != bool(self.dynamics), "Supply dynamics or fit responses")
        fits = {}
        dynamics = self.dynamics
        if self.responses:
            x, u, y, lag, t = np.array(
                [[r.state, r.support, r.next_state, r.previous_support, r.time] for r in self.responses]
            ).T
            train = np.array([not r.holdout for r in self.responses])
            require(train.any(), "Provide training responses")
            for varying in [False, True] if self.varying else [False]:
                names = ["intercept", "persistence", "effect"]
                cols = [x, u]
                if self.delayed:
                    names.append("delayed")
                    cols.append(lag)
                if self.varying:
                    names.append("trend")
                    cols.append(t)
                if varying:
                    names.append("effect_trend")
                    cols.append(t * u)
                X = features(*cols)
                A = X[train]
                require(np.linalg.matrix_rank(A) == len(names), "Cannot identify lagged response without variation")
                b = np.linalg.solve(A.T @ A + self.ridge * np.diag([0] + [1] * len(cols)), A.T @ y[train])
                dynamics = Dynamics(**dict(zip(names, b)))
                fits["varying" if varying else "constant"] = dict(
                    coefficients=dynamics.model_dump(),
                    train=score(y[train], A @ b),
                    holdout=score(y[~train], X[~train] @ b),
                )

        def evaluate(plan):
            state, previous, burden, loss = self.initial, self.previous_support, 0.0, 0.0
            path = []
            for j, index in enumerate(plan + (0,) * self.withdrawal_steps):
                u, t = self.levels[index], self.start + j
                burden += self.costs[index]
                d = dynamics
                state = (
                    d.intercept
                    + d.persistence * state
                    + (d.effect + t * d.effect_trend) * u
                    + d.delayed * previous
                    + d.trend * t
                )
                if not lo <= state <= hi or burden > self.max_burden:
                    return None
                path.append(state)
                if j < len(plan):
                    loss += (state - self.goals[j]) ** 2
                previous = u
            return dict(
                support=[self.levels[i] for i in plan],
                path=path,
                burden=burden,
                squared_error=loss,
                objective=None if self.cost_weight is None else loss + self.cost_weight * burden,
            )

        candidates = {}
        feasible = 0
        for plan in product(range(len(self.levels)), repeat=len(self.goals)):
            item = evaluate(plan)
            if item is not None:
                feasible += 1
                cost = item["burden"]
                if cost not in candidates or item["squared_error"] < candidates[cost]["squared_error"]:
                    candidates[cost] = item
        frontier = []
        for _, item in sorted(candidates.items()):
            if not frontier or frontier[-1]["squared_error"] > item["squared_error"]:
                frontier.append(item)
        best = min(frontier, key=lambda r: r["objective"]) if frontier and self.cost_weight is not None else None
        return dict(
            status="simulation" if feasible else "infeasible",
            fits=fits,
            feasible=feasible,
            no_support=evaluate((0,) * len(self.goals)),
            frontier=frontier,
            schedule=best,
        )
