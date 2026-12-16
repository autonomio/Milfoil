"""R12–R14. Effects require a design, a population and a prespecified comparison."""

from itertools import product
from math import isclose
from typing import Literal

import numpy as np
from pydantic import Field

from .common import Bit, Label, Nonnegative, Prob, Record, groups, rate, require, score


class Member(Record):
    person: Label
    cluster: Label
    assigned: Bit
    neighbors: dict[Label, Nonnegative]
    outcome: float
    # In order (control low, control high, assigned low, assigned high).
    joint: list[Prob] | None = Field(default=None, min_length=4, max_length=4)


class Rollout(Record):
    time: int
    adoption: int | None
    outcome: float
    unit: Label


def _rollout(panel, never_only=False):
    series = {}
    starts = {}
    for r in panel:
        require(
            (r.unit, r.time) not in series and starts.get(r.unit, r.adoption) == r.adoption,
            "Require a single observation per unit and time and fixed adoption dates",
        )
        series[r.unit, r.time] = r.outcome
        starts[r.unit] = r.adoption
    estimates = []
    times = sorted({r.time for r in panel})
    for start in sorted(set(starts.values()) - {None}):
        base = start - 1
        require(base in times, "Include the period immediately before adoption")
        for t in times:
            if t == base:
                continue
            delta = [[], []]
            for u, when in starts.items():
                target = when == start
                if not target and when is not None and (never_only or when <= max(t, base)):
                    continue
                require((u, t) in series and (u, base) in series, "Supply a balanced rollout panel")
                delta[int(target)].append(series[u, t] - series[u, base])
            estimates.append(
                dict(
                    cohort=start,
                    time=t,
                    pretrend=t < base,
                    control=len(delta[0]),
                    treated=len(delta[1]),
                    difference=np.mean(delta[1]) - np.mean(delta[0]) if all(delta) else None,
                )
            )
    return estimates


def _high(weights, p, threshold):
    """Probability of high exposure under independent Bernoulli assignment."""
    n = len(weights)
    if len(set(weights)) == 1:
        from scipy.stats import binom

        # Match the exposure rule at exact threshold ties.
        first = next(k for k in range(n + 1) if k / n >= threshold)
        return float(binom.sf(first - 1, n, p))
    require(n <= 14, "Provide joint exposure probabilities for large weighted neighborhoods")
    return sum(
        p ** sum(z) * (1 - p) ** (n - sum(z))
        for z in product((0, 1), repeat=n)
        if sum(a * b for a, b in zip(weights, z)) / sum(weights) >= threshold
    )


class Network(Record):
    """Use a pre-assignment graph. Supply independent assignment probability or known joint
    probabilities under the actual randomization design. The exposure threshold is inclusive.
    """

    members: list[Member] = Field(default_factory=list)
    independent: Prob | None = None
    threshold: Prob = 0.5
    rollout: list[Rollout] = Field(default_factory=list)

    def run(self):
        require(self.members or self.rollout, "Supply network or rollout data")
        out = dict(rollout=_rollout(self.rollout))
        if not self.members:
            return out
        index = {r.person: r for r in self.members}
        require(len(index) == len(self.members), "Repeated member")
        if self.independent is not None:
            require(0 < self.independent < 1, "Both assignments must be possible")
        exposures, isolates = [], []
        probabilities, observed = [], []
        for r in self.members:
            require(
                r.person not in r.neighbors and r.neighbors.keys() <= index.keys(),
                "Invalid pre-assignment neighbor",
            )
            weights = [w for w in r.neighbors.values() if w]
            if not weights:
                isolates.append(r)
                continue
            g = sum(w * index[j].assigned for j, w in r.neighbors.items()) / sum(weights)
            high = g >= self.threshold
            cell = 2 * r.assigned + int(high)
            p = self.independent
            if p is not None:
                require(r.joint is None, "Choose a single assignment design")
                h = _high(weights, p, self.threshold)
                joint = [(1 - p) * (1 - h), (1 - p) * h, p * (1 - h), p * h]
            else:
                joint = r.joint
                require(joint and isclose(sum(joint), 1, abs_tol=1e-10), "Missing or invalid joint probabilities")
            require(joint[cell] > 0, "Observed exposure impossible under supplied design")
            probabilities.append(joint)
            observed.append((r, cell))
            exposures.append(dict(person=r.person, share=g, high=high, probability=joint[cell]))
        cells = {}
        for j in range(4):
            rows = [(r, p[j]) for (r, cell), p in zip(observed, probabilities) if cell == j]
            support = all(p[j] > 0 for p in probabilities)
            cells[str(j)] = dict(
                observed=len(rows),
                clusters=len({r.cluster for r, _ in rows}),
                positive=support,
                mean=sum(r.outcome / p for r, p in rows) / len(observed) if rows and support else None,
                hajek=(sum(r.outcome / p for r, p in rows) / sum(1 / p for _, p in rows)) if rows and support else None,
            )

        def contrast(a, b):
            left, right = cells[str(a)]["mean"], cells[str(b)]["mean"]
            return left - right if None not in (left, right) else None

        return out | dict(
            exposures=exposures,
            isolates=[r.person for r in isolates],
            cells=cells,
            direct_low=contrast(2, 0),
            direct_high=contrast(3, 1),
            spillover_control=contrast(1, 0),
            spillover_assigned=contrast(3, 2),
        )


class Followup(Record):
    person: Label
    assigned: Bit
    setting: Label
    horizon: Label
    subgroup: Label = "all"
    benefit: Bit | None
    adhered: Bit | None
    autonomy: Bit | None
    harm: Bit | None
    cost_to_others: Nonnegative | None


def _difference(a, b):
    if not a["n"] or not b["n"]:
        return dict(estimate=None, bounds=None)
    lo, hi = a["bounds"]
    bl, bh = b["bounds"]
    return dict(estimate=lo - bl if lo == hi and bl == bh else None, bounds=[lo - bh, hi - bl])


def _followup(rows, limits):
    summary = {k: rate([getattr(r, k) for r in rows]) for k in ("benefit", "adhered", "autonomy", "harm")}
    costs = [r.cost_to_others for r in rows if r.cost_to_others is not None]
    summary.update(
        loss=1 - summary["benefit"]["observed"] / len(rows),
        cost_mean=np.mean(costs) if costs else None,
        cost_missing=len(rows) - len(costs),
    )
    # No average gain overrides a hard constraint. Unknown risk is never certified safe.
    breaches = []
    unknown = []
    for key, limit in limits.items():
        if key == "cost_to_others":
            if costs and max(costs) > limit:
                breaches.append(key)
            elif len(costs) < len(rows):
                unknown.append(key)
        else:
            lo, hi = summary[key]["bounds"]
            if key == "autonomy":
                lo, hi, limit = 1 - hi, 1 - lo, 1 - limit
            if lo > limit:
                breaches.append(key)
            elif hi > limit:
                unknown.append(key)
    return dict(**summary, violated=breaches, unresolved=unknown)


class Transfer(Record):
    """One row per randomized person in every setting at each horizon, including losses as nulls.
    User limits are maximum harm risk, minimum autonomy rate and maximum individual cost to others.
    """

    rows: list[Followup] = Field(min_length=1)
    trained: Label
    max_harm: Prob
    min_autonomy: Prob
    max_cost: Nonnegative

    def run(self):
        participants = {}
        for r in self.rows:
            require(
                participants.setdefault(r.person, (r.assigned, r.subgroup)) == (r.assigned, r.subgroup),
                "Preserve assignment and baseline subgroup",
            )
        limits = dict(harm=self.max_harm, autonomy=self.min_autonomy, cost_to_others=self.max_cost)
        results = []
        for horizon, rows in groups(self.rows, lambda r: r.horizon).items():
            panels = groups(rows, lambda r: r.setting)
            require(self.trained in panels, "Missing trained setting")
            for panel in panels.values():
                require(
                    len(panel) == len({r.person for r in panel}) == len(participants),
                    "Retain every assigned person exactly once per setting and follow-up",
                )
            subsets = [(None, rows), *groups(rows, lambda r: r.subgroup).items()]
            for group, subset in subsets:
                settings = {}
                for name, block in groups(subset, lambda r: r.setting).items():
                    arms = [[r for r in block if r.assigned == z] for z in (0, 1)]
                    summaries = [_followup(v, limits) if v else None for v in arms]
                    contrast = {
                        k: _difference(
                            rate([getattr(r, k) for r in arms[1]]), rate([getattr(r, k) for r in arms[0]])
                        )
                        for k in ("benefit", "adhered", "autonomy", "harm")
                    }
                    settings[name] = dict(control=summaries[0], assigned=summaries[1], difference=contrast)
                base = settings[self.trained]["difference"]["benefit"]["bounds"]
                for name, s in settings.items():
                    target = s["difference"]["benefit"]["bounds"]
                    if name != self.trained and target and base:
                        s["transfer_bounds"] = [target[0] - base[1], target[1] - base[0]]
                        s["transfer"] = (
                            s["transfer_bounds"][0] if s["transfer_bounds"][0] == s["transfer_bounds"][1] else None
                        )
                results.append(dict(horizon=horizon, subgroup=group, settings=settings))
        assessed = [s["assigned"] for panel in results for s in panel["settings"].values() if s["assigned"]]
        status = (
            "violated"
            if any(a["violated"] for a in assessed)
            else (
                "unresolved" if not assessed or any(a["unresolved"] for a in assessed) else "within supplied limits"
            )
        )
        return dict(constraints=status, comparisons=results)


class Point(Record):
    person: Label
    available: bool = True
    assigned: Bit
    probability: Prob
    outcome: float | None
    baseline: list[float] = Field(default_factory=list, max_length=15)
    moderators: list[float] = Field(default_factory=list, max_length=8)
    target: Prob | None = None
    holdout: bool = False


def _cluster_error(A, y, weight, ids, beta):
    # Refit after deleting each independent person via crossproducts.
    # This is the cluster leverage correction, not an iid trial standard error.
    H = A.T @ (weight[:, None] * A)
    scores = []
    for group in groups(range(len(ids)), lambda i: ids[i]).values():
        X = A[group]
        WX = X.T * weight[group]
        bread = H - WX @ X
        if np.linalg.matrix_rank(bread, tol=np.linalg.norm(H) * 1e-12) < len(beta):
            return None
        scores.append(np.linalg.solve(bread, WX @ (y[group] - X @ beta)))
    return np.linalg.norm(scores, axis=0)


def _paired_losses(y, first, second, ids, seed):
    if not len(y):
        return None
    delta = (first - y) ** 2 - (second - y) ** 2
    _, ix = np.unique(ids, return_inverse=True)
    total, n = np.bincount(ix, weights=delta), np.bincount(ix)
    interval = None
    if len(n) > 1:
        rng = np.random.default_rng(seed)
        sims = []
        for _ in range(500):
            sample = rng.integers(len(n), size=len(n))
            sims.append(total[sample].sum() / n[sample].sum())
        interval = np.quantile(sims, [0.025, 0.975])
    return dict(mean=delta.mean(), person_bootstrap95=interval)


class Longitudinal(Record):
    baseline: Label
    first: Bit
    history: Label
    second: Bit
    outcome: float


class Rule(Record):
    first: Bit
    second: dict[Label, Bit]


def _g_formula(rows, rule):
    """Two-stage g computation. Marginalize intermediate history under the first action."""
    value = 0.0
    missing = []
    for key, subset in groups(rows, lambda r: r.baseline).items():
        first = [r for r in subset if r.first == rule.first]
        if not first:
            missing.append([key])
        for h, block in groups(first, lambda r: r.history).items():
            require(h in rule.second, "Provide second decision for reachable history")
            y = [r.outcome for r in block if r.second == rule.second[h]]
            if y:
                value += len(subset) / len(rows) * len(block) / len(first) * np.mean(y)
            else:
                missing.append([key, h])
    return dict(value=None if missing else value, unsupported=missing)


class Identification(Record):
    """Available randomized points use known assignment and optional target probabilities.
    Hold out later points or whole people. For observational data state the assumed adjustment history.
    """

    points: list[Point] = Field(default_factory=list, max_length=50000)
    endpoint: Literal["binary", "continuous"] = "continuous"
    seed: int = Field(default=411, ge=0)
    bias_bound: Nonnegative | None = None
    observational: list[Longitudinal] = Field(default_factory=list)
    rules: dict[Label, Rule] = Field(default_factory=dict, max_length=32)
    adjustment: Label | None = None

    def run(self):
        require(self.points or self.observational, "Provide decision points or two-stage observations")
        require(bool(self.observational) == bool(self.rules), "Supply observational rules and data together")
        require(not self.rules or self.adjustment, "State the baseline and intermediate adjustment assumptions")
        out = {}
        if self.rules:
            out["adjustment"] = self.adjustment
            out["g_formula"] = {name: _g_formula(self.observational, r) for name, r in self.rules.items()}
            out["requires"] = "Consistency, sequential exchangeability, positivity and no interference."
        if not self.points:
            return out
        rows = [r for r in self.points if r.available]
        require(
            rows and all(0 < r.probability < 1 and (r.target is None or 0 < r.target < 1) for r in rows),
            "Require available points with overlap",
        )
        require(
            len({(len(r.baseline), len(r.moderators), r.target is None) for r in rows}) == 1,
            "Keep predictor lengths and target specification constant",
        )
        binary = self.endpoint == "binary"
        require(
            not binary or all(r.outcome in (0, 1, None) for r in rows), "Binary outcomes must be 0, 1 or missing"
        )
        ids = np.array([r.person for r in rows])
        z, p, q = np.array(
            [[r.assigned, r.probability, r.probability if r.target is None else r.target] for r in rows]
        ).T
        w = np.where(z, q / p, (1 - q) / (1 - p))
        nuisance = np.array([[1, *r.baseline] for r in rows])
        F = np.array([[1, *r.moderators] for r in rows])
        y = np.array([r.outcome for r in rows], float)
        missing = np.isnan(y)
        fit = np.array([not r.holdout for r in rows])
        train, test = fit & ~missing, ~fit & ~missing
        require(fit.any() and (binary or train.any()), "Provide training outcomes")
        seen_test = set()
        for r in rows:
            if r.holdout:
                seen_test.add(r.person)
            require(r.holdout or r.person not in seen_test, "Use a future suffix or whole-person holdout")
        X = np.column_stack((nuisance, (z - q)[:, None] * F))
        models, pred = {}, {}
        base = nuisance.shape[1]
        for name, count in (("none", 0), ("constant", 1), ("moderated", F.shape[1])):
            if name == "moderated" and count == 1:
                continue
            A = X[:, : base + count]
            W = np.sqrt(w[train])
            b, _, rank, _ = np.linalg.lstsq(A[train] * W[:, None], y[train] * W, rcond=None)
            identified = rank == len(b)
            require(
                identified or (binary and np.linalg.matrix_rank(A[fit]) == len(b)),
                "Baseline or treatment terms not identified",
            )
            item = dict(coefficients=None, person_se=None, train=None, holdout=None)
            if identified:
                se = _cluster_error(A[train], y[train], w[train], ids[train], b)
                pred[name] = A @ b
                item.update(
                    coefficients=b,
                    person_se=se,
                    train=score(y[train], pred[name][train]),
                    holdout=score(y[test], pred[name][test]),
                )
            if count:
                target = F[fit, :count].mean(axis=0)
                value = b[base:] @ target if identified else None
                item["mean_effect"] = value
                if self.bias_bound is not None and identified:
                    item["bias_sensitivity"] = [value - self.bias_bound, value + self.bias_bound]
                if binary:
                    # Each coefficient is linear in all scheduled outcomes for fixed design.
                    # Choose 0 or 1 separately according to its signed contribution.
                    weight = w[fit]
                    contrast = np.r_[np.zeros(base), target]
                    influence = weight * (A[fit] @ np.linalg.solve(A[fit].T @ (weight[:, None] * A[fit]), contrast))
                    observed = influence @ np.nan_to_num(y[fit])
                    delta = influence[missing[fit]]
                    item["binary_missing_bounds"] = [
                        observed + delta[delta < 0].sum(),
                        observed + delta[delta > 0].sum(),
                    ]
                    if identified:
                        item["outside_unit_interval"] = int(sum((pred[name] < 0) | (pred[name] > 1)))
            models[name] = item
        out.update(
            available=len(rows),
            unavailable=len(self.points) - len(rows),
            missing=int(sum(missing)),
            training_people=len(set(ids[train])),
            new_people=len(set(ids[test]) - set(ids[train])),
            models=models,
            holdout_difference_vs_constant={
                k: _paired_losses(y[test], v[test], pred["constant"][test], ids[test], self.seed)
                for k, v in pred.items()
                if k != "constant" and "constant" in pred
            },
        )
        return out
