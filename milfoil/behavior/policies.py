"""Adaptive trials and observational policies with explicit support checks."""

from collections import Counter, defaultdict
import math
from itertools import product

import numpy as np
from pydantic import Field

from .common import Count, Label, Prob, Record, groups, require
from .practice import Participant, Strategies


def summary(values, clusters=None):
    v = np.asarray(values, float)
    if clusters is None:
        clusters = range(len(v))
    _, i = np.unique(list(clusters), return_inverse=True)
    s = np.bincount(i, weights=v - v.mean())
    n = len(s)
    return dict(
        mean=v.mean(), se=math.sqrt(n / (n - 1) * (s @ s)) / len(v) if n > 1 else None, n=len(v), clusters=n
    )


class TrialCase(Participant):
    holdout: bool = False


class Adaptive(Strategies):
    """Use stage-specific history keys including prior decisions. Histories must encode
    all tailoring information. No recommendations are made after withdrawal.
    """

    participants: list[TrialCase] = Field(min_length=1)
    maximize: bool = True

    def run(self):
        super().run()  # Validate assignment probabilities, support and terminal withdrawals.
        fit = [r for r in self.participants if not r.holdout]
        test = [r for r in self.participants if r.holdout]
        require(fit, "Supply training paths")
        stages = {}
        for r in self.participants:
            for t, s in enumerate(r.path):
                require(stages.setdefault(s.history, t) == t, "Use unique history keys across decision stages")
        horizon = max(len(r.path) for r in self.participants)

        def backward(rule):
            next_value = np.array([r.outcome for r in fit])
            q = {}
            for t in reversed(range(horizon)):
                indices = [i for i, r in enumerate(fit) if len(r.path) > t and not r.path[t].opted_out]
                for h, ids in groups(indices, lambda i: fit[i].path[t].history).items():
                    by = groups(ids, lambda i: fit[i].path[t].assigned)
                    q[h] = {a: next_value[j].mean() for a, j in sorted(by.items())}
                    if rule is None:
                        action = (max if self.maximize else min)(q[h], key=q[h].get)
                    else:
                        action = rule.get(h)
                    next_value[ids] = q[h].get(action, np.nan)
            return q

        learned = backward(None)
        best = {h: (max if self.maximize else min)(v, key=v.get) for h, v in learned.items()}
        rules = dict(self.rules)
        require("optimized" not in rules, "The optimized name is reserved")
        # Never score the selected strategy on the same people used to choose it.
        if test and all(s.opted_out or s.history in best for r in test for s in r.path):
            rules["optimized"] = best
        rows = test or fit
        raw = Strategies(participants=rows, rules=rules).run()
        values = {}
        for name, rule in sorted(rules.items()):
            q = backward(rule)
            estimates = []
            for row in rows:
                value = row.outcome
                for s in reversed(row.path):
                    if s.opted_out:
                        continue
                    a = rule.get(s.history)
                    expected = q.get(s.history, {}).get(a, math.nan)
                    value = expected + ((value - expected) / s.probabilities[a] if a == s.assigned else 0)
                estimates.append(value)
            ok = raw["rules"][name]["value"] is not None and np.isfinite(estimates).all()
            raw["rules"][name]["augmented"] = summary(estimates) if ok else None
            if ok:
                values[name] = np.array(estimates)
        return dict(
            **raw,
            optimal_on_training=best,
            action_values=learned,
            held_out=bool(test),
            augmented_contrasts=[
                dict(first=a, second=b, **summary(values[a] - values[b]))
                for i, a in enumerate(values)
                for b in list(values)[i + 1 :]
            ],
        )


class Logged(Record):
    person: Label
    context: Label
    action: Label
    logging: dict[Label, Prob]
    reward: float
    burden: float = 0.0
    fold: Count
    holdout: bool = False


class Bandit(Record):
    """Frozen one-step policies, with empirical action values estimated on other people.
    logging lists actual probabilities for *all* options, including no prompt.
    """

    rows: list[Logged] = Field(min_length=2)
    policy: dict[Label, dict[Label, Prob]]
    cost_weight: float = 0

    def run(self):
        seen = {}
        for r in self.rows:
            require(
                seen.setdefault(r.person, (r.fold, r.holdout)) == (r.fold, r.holdout),
                "Keep people in a single split",
            )
            require(
                math.isclose(sum(r.logging.values()), 1) and r.logging.get(r.action, 0) > 0,
                "Invalid logging distribution",
            )
            require(
                r.context in self.policy and math.isclose(sum(self.policy[r.context].values()), 1),
                "A frozen distribution is required for every context",
            )
        train = [r for r in self.rows if not r.holdout]
        hold = [r for r in self.rows if r.holdout]
        require(len({r.fold for r in train}) >= 2, "Use at least two training folds")

        def reward(r):
            return r.reward - self.cost_weight * r.burden

        def evaluate(rows, logging):
            w, dr, direct, ips = [], [], [], []
            missing = set()
            for fold, batch in groups(rows, lambda r: r.fold).items():
                other = train if batch[0].holdout else [r for r in train if r.fold != fold]
                fits = {
                    key: np.mean([reward(r) for r in cell])
                    for key, cell in groups(other, lambda r: (r.context, r.action)).items()
                }
                for r in batch:
                    pi = r.logging if logging else self.policy[r.context]
                    if any(prob and not r.logging.get(a, 0) for a, prob in pi.items()):
                        return dict(identified=False, unsupported_context=r.context)
                    weight = pi.get(r.action, 0) / r.logging[r.action]
                    w.append(weight)
                    ips.append(weight * reward(r))
                    for a, p in pi.items():
                        if p and (r.context, a) not in fits:
                            missing.add((r.context, a))
                    value = sum(p * fits.get((r.context, a), 0) for a, p in sorted(pi.items()))
                    direct.append(value)
                    dr.append(value + weight * (reward(r) - fits.get((r.context, r.action), 0)))
            ids = [r.person for batch in groups(rows, lambda r: r.fold).values() for r in batch]
            return dict(
                identified=True,
                matched=int(np.count_nonzero(w)),
                effective_n=sum(w) ** 2 / np.dot(w, w) if sum(w) else 0,
                ips=summary(ips, ids),
                direct=None if missing else summary(direct, ids),
                doubly_robust=None if missing else summary(dr, ids),
                missing_outcome_models=sorted(missing),
            )

        return {
            key: dict(
                observed=np.mean([reward(r) for r in rows]),
                policy=evaluate(rows, False),
                logging_policy=evaluate(rows, True),
            )
            for key, rows in (("cross_fit", train), ("new_people", hold))
            if rows
        }


class Visit(Record):
    history: Label
    dose: Count
    censored: bool = False
    event: bool = False


class Path(Record):
    visits: list[Visit] = Field(min_length=1, max_length=32)
    outcome: float | None
    fold: Count = 0


class Longitudinal(Record):
    """Discrete g-computation. Marginalize empirical transition laws exactly, including absorbing events.
    Histories contain observed pre-dose covariates. Last outcome is defined at the horizon or terminal event.
    """

    paths: list[Path] = Field(min_length=1)
    horizon: int = Field(ge=1, le=32)
    regimes: dict[Label, dict[Label, Count]]
    lag: int = Field(default=0, ge=0, le=5)

    def run(self):
        states = defaultdict(list)

        def state(r, t):
            return (t, r.visits[t].history, tuple((v.history, v.dose) for v in r.visits[max(0, t - self.lag) : t]))

        for r in self.paths:
            end = r.visits[-1]
            require(
                len(r.visits) <= self.horizon
                and (len(r.visits) == self.horizon or end.censored or end.event)
                and not (end.censored and end.event)
                and (r.outcome is None) == end.censored
                and all(not (v.censored or v.event) for v in r.visits[:-1]),
                "Invalid censoring or event clock",
            )
            for t in range(len(r.visits)):
                states[state(r, t)].append(r)

        def propagate(rule, keep_censoring):
            distribution = Counter(state(r, 0) for r in self.paths)
            distribution = {k: n / len(self.paths) for k, n in distribution.items()}
            paths = []
            observed = value = events = censored = 0.0
            for t in range(self.horizon):
                following = defaultdict(float)
                for key, mass in distribution.items():
                    cell = states[key]
                    if rule is not None:
                        require(key[1] in rule, "Specify the rule at every reachable history")
                        cell = [r for r in cell if r.visits[t].dose == rule[key[1]]]
                    if not cell:
                        return dict(unsupported=key, mean=None)
                    for dose, subset in groups(cell, lambda r: r.visits[t].dose).items():
                        submass = mass * len(subset) / len(cell)
                        rows = subset if keep_censoring else [r for r in subset if not r.visits[t].censored]
                        if not rows:
                            return dict(unsupported=key, mean=None)
                        w = submass / len(rows)
                        for row in rows:
                            v = row.visits[t]
                            if v.censored:
                                censored += w
                            elif v.event or t + 1 == self.horizon:
                                observed += w
                                value += w * row.outcome
                                events += w * int(v.event)
                            else:
                                following[state(row, t + 1)] += w
                paths.append(dict(at_risk=sum(distribution.values()), cumulative_events=events, censored=censored))
                distribution = following
            return dict(mean=value / observed if observed else None, observed=observed, path=paths)

        natural = propagate(None, False)
        results = {name: propagate(rule, False) for name, rule in self.regimes.items()}
        for entry in results.values():
            if entry["mean"] is not None and natural["mean"] is not None:
                entry["vs_natural"] = entry["mean"] - natural["mean"]
        return dict(observed_course=propagate(None, True), natural=natural, regimes=results)


class Shift(Record):
    """Cross-fitted sequential doubly robust estimation for discrete modified policies.
    History keys must include the pre-dose confounders and relevant prior decisions.
    Each path is one person. Censoring occurs after the current dose.
    """

    paths: list[Path] = Field(min_length=2)
    decrease: Count = 1
    caps: list[float] = Field(default_factory=list, max_length=12)

    def run(self):
        folds = groups(range(len(self.paths)), lambda i: self.paths[i].fold)
        require(2 <= len(folds) <= 25 and all(c > 0 for c in self.caps), "Use 2–25 folds and positive caps")
        horizon = max(len(r.visits) for r in self.paths)
        for r in self.paths:
            require(
                (r.visits[-1].censored or len(r.visits) == horizon)
                and r.visits[-1].censored == (r.outcome is None)
                and not any(v.event for v in r.visits)
                and not any(v.censored for v in r.visits[:-1]),
                "Invalid observation or censoring path",
            )

        def estimate(step, cap):
            # Fit the whole backward recursion outside each held fold.
            influence = np.empty(len(self.paths))
            diagnostics = []

            def shift(a):
                return max(0, a - step)

            for fold, held in folds.items():
                pseudo = np.array([r.outcome or 0 for r in self.paths], float)
                for t in reversed(range(horizon)):
                    updated = pseudo.copy()
                    train = [i for i, r in enumerate(self.paths) if r.fold != fold and len(r.visits) > t]
                    risk = groups(train, lambda i: self.paths[i].visits[t].history)
                    tables = {}
                    for key, ids in risk.items():
                        by = groups(ids, lambda i: self.paths[i].visits[t].dose)
                        pushed = Counter(shift(self.paths[i].visits[t].dose) for i in ids)
                        q, ratios = {}, {}
                        for dose, index in by.items():
                            seen = [i for i in index if not self.paths[i].visits[t].censored]
                            if seen:
                                q[dose] = pseudo[seen].mean()
                                ratios[dose] = pushed[dose] / len(seen)
                        tables[key] = (q, ratios)
                    for i, row in enumerate(self.paths):
                        if len(row.visits) <= t:
                            continue
                        v = row.visits[t]
                        q, ratios = tables.get(v.history, ({}, {}))
                        changed = shift(v.dose)
                        if changed not in q or v.dose not in q:
                            return dict(
                                mean=None, unsupported=dict(time=t, history=v.history, dose=v.dose, shifted=changed)
                            )
                        w = ratios[v.dose]
                        if row.fold == fold:
                            diagnostics.append(dict(time=t, history=v.history, dose=v.dose, fold=fold, ratio=w))
                        updated[i] = q[changed]
                        if not v.censored:
                            updated[i] += (min(w, cap) if cap else w) * (pseudo[i] - q[v.dose])
                    pseudo = updated
                influence[held] = pseudo[held]
            return dict(**summary(influence), ratios=diagnostics, values=influence)

        def compare(cap):
            observed, shifted = estimate(0, cap), estimate(self.decrease, cap)
            a, b = observed.pop("values", None), shifted.pop("values", None)
            return dict(
                cap=cap,
                natural=observed,
                shifted=shifted,
                contrast=summary(b - a) if a is not None and b is not None else None,
            )

        return dict(uncapped=compare(None), sensitivity=[compare(c) for c in self.caps])


def adaptive_example():
    from . import _records

    rows = _records("examples")["R10"]["data"]
    return dict(
        rules=rows["rules"],
        participants=rows["participants"] + [dict(p, holdout=True) for p in rows["participants"]],
    )


def paths():
    return [
        dict(fold=k, visits=[dict(history="start", dose=a), dict(history=str(a), dose=b)], outcome=a + 2 * b)
        for k, a, b in product(range(2), repeat=3)
    ]


METHODS = {
    "M04": (Adaptive, adaptive_example),
    "B09": (Adaptive, adaptive_example),
    "M05": (
        Bandit,
        lambda: dict(
            policy={"x": {"yes": 0.75, "no": 0.25}},
            rows=[
                dict(
                    person=f"{i}-{j}",
                    context="x",
                    reward=j,
                    action=("no", "yes")[j],
                    logging={"no": 0.5, "yes": 0.5},
                    fold=i,
                    holdout=i == 2,
                )
                for i, j in product(range(3), range(2))
            ],
        ),
    ),
    "M06": (Longitudinal, lambda: dict(paths=paths(), horizon=2, regimes={"switch": {"start": 1, "1": 0}})),
    "M07": (Shift, lambda: dict(paths=paths(), caps=[1, 2])),
}
