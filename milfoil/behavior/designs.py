"""Randomized designs, graph adjustment, robustness and validation."""

from itertools import combinations
import math

import numpy as np
from pydantic import Field

from .common import Bit, Count, Label, Nonnegative, Prob, Record, features, groups, rate, require, score
from .observation import Detection
from .impact import _difference


class Adjustment(Record):
    """Enumerate inclusion-minimal back-door sets among measured non-descendants.
    Node names absent from the sample, including latent causes, must still be in the graph.
    Supply a binary exposure and numeric outcome in rows, or omit rows to examine identification alone.
    """

    edges: list[list[Label]]
    exposure: Label
    outcome: Label
    measured: list[Label]
    rows: list[dict[Label, str | float]] = Field(default_factory=list)

    def run(self):
        import networkx as nx

        a, y = self.exposure, self.outcome
        require(a != y and all(len(e) == 2 for e in self.edges), "Specify distinct variables and directed pairs")
        graph = nx.DiGraph()
        graph.add_nodes_from([a, y, *self.measured])
        graph.add_edges_from(self.edges)
        require(nx.is_directed_acyclic_graph(graph), "Causal graph must be acyclic")
        excluded = nx.descendants(graph, a)
        # Back-door paths are tested after removing all arrows leaving the exposure.
        graph.remove_edges_from(list(graph.out_edges(a)))
        candidates = sorted(
            (set(self.measured) - excluded - {a, y}) & (nx.ancestors(graph, a) | nx.ancestors(graph, y))
        )
        require(len(candidates) <= 16, "Limit candidate ancestors to 16 for exhaustive enumeration")
        sets = []
        for k in range(len(candidates) + 1):
            for subset in combinations(candidates, k):
                if any(set(z) <= set(subset) for z in sets):
                    continue
                if nx.is_d_separator(graph, {a}, {y}, set(subset)):
                    sets.append(list(subset))
        results = []
        if self.rows:
            require(
                all(r.get(a) in (0, 1) and isinstance(r.get(y), float) for r in self.rows),
                "Every row needs binary exposure and numeric outcome",
            )
            for z in sets:
                require(all(set(z) <= r.keys() for r in self.rows), "Supply all measured adjustment variables")
                strata = groups(self.rows, lambda r: tuple(r[v] for v in z))
                means = [0.0, 0.0]
                unsupported = 0
                for rows in strata.values():
                    for action in (0, 1):
                        outcomes = [r[y] for r in rows if r[a] == action]
                        if outcomes:
                            means[action] += np.mean(outcomes) * len(rows) / len(self.rows)
                        else:
                            unsupported += 1
                results.append(
                    dict(
                        adjust=z,
                        unsupported_cells=unsupported,
                        means=None if unsupported else means,
                        difference=None if unsupported else means[1] - means[0],
                    )
                )
        return dict(
            minimal_sets=sets, excluded_descendants=sorted(excluded & set(self.measured)), standardized=results
        )


class Randomization(Record):
    """Exact randomization test on the supplied equiprobable schedules.
    Use one column per independent unit or period. Use masked positions for fixed washouts.
    """

    outcomes: list[float | None]
    assigned: list[Bit]
    schedules: list[list[Bit]] = Field(min_length=1, max_length=100000)
    lags: list[Count] = Field(default_factory=lambda: [0])
    washout: Count = 0

    def run(self):
        n = len(self.outcomes)
        require(
            n == len(self.assigned)
            and self.assigned in self.schedules
            and all(len(v) == n for v in self.schedules),
            "Assignment must be an allowed full schedule",
        )
        require(len(set(map(tuple, self.schedules))) == len(self.schedules), "Duplicate allowed assignment")
        result = []
        for lag in self.lags:

            def effect(schedule):
                cells = [[], []]
                for i, y in enumerate(self.outcomes[lag:]):
                    if y is not None and (
                        not self.washout
                        or i == 0
                        or all(x == schedule[i] for x in schedule[max(0, i - self.washout) : i])
                    ):
                        cells[schedule[i]].append(y)
                require(all(cells), "Both arms must remain observed under every allowed assignment")
                return np.mean(cells[1]) - np.mean(cells[0])

            actual = effect(self.assigned)
            extreme = sum(abs(effect(s)) >= abs(actual) - 1e-12 for s in self.schedules)
            result.append(dict(lag=lag, difference=actual, extreme=extreme, p=extreme / len(self.schedules)))
        return dict(schedules=len(self.schedules), tests=result)


class Observation(Record):
    person: Label
    arm: Bit
    history: Label = "all"
    eligible: bool = True
    outcome: Bit | None
    follow_up: Bit | None = None


class Imputation(Record):
    """Paired delta sensitivity. Each grid point is [control shift, intervention shift] in log odds.
    Beta(.5,.5) smoothing in each observed arm by history stratum. A Gaussian copula
    couples imputed observations within people. The supplied correlation is a sensitivity assumption.
    """

    rows: list[Observation]
    shifts: list[list[float]] = Field(min_length=1, max_length=101)
    repeats: int = Field(default=500, ge=2, le=5000)
    correlation: Prob = 0
    seed: Count = 0
    decision: float = 0

    def run(self):
        from scipy.special import expit, logit, ndtr

        rows = [r for r in self.rows if r.eligible]
        require(all(len(s) == 2 for s in self.shifts), "Specify two shifts per scenario")
        require({r.arm for r in rows} == {0, 1}, "Need eligible observations in both arms")
        cells = groups(rows, lambda r: (r.arm, r.history))
        n = sum(r.outcome is None for r in rows)
        require(
            self.repeats * (n + len(cells)) <= 5000000 and self.repeats * n * len(self.shifts) <= 50000000,
            "Reduce repeats or grid length",
        )
        rng = np.random.default_rng(self.seed)
        people = sorted({r.person for r in rows if r.outcome is None})
        effects = {p: rng.normal(size=self.repeats) for p in people}
        totals = [sum(r.arm == a for r in rows) for a in range(2)]
        known = [sum(r.outcome == 1 and r.arm == a for r in rows) for a in range(2)]
        samples = []
        checks = []
        for (arm, history), block in cells.items():
            missing = [r for r in block if r.outcome is None]
            if not missing:
                continue
            seen = [r.outcome for r in block if r.outcome is not None]
            require(seen, "Unobserved arm-history cell has no reference odds")
            logits = logit(rng.beta(sum(seen) + 0.5, len(seen) - sum(seen) + 0.5, size=self.repeats))
            u = ndtr(
                np.array(
                    [
                        math.sqrt(self.correlation) * effects[r.person]
                        + math.sqrt(1 - self.correlation) * rng.normal(size=self.repeats)
                        for r in missing
                    ]
                )
            )
            samples.append((arm, logits, u))
            checks.append(
                dict(
                    arm=arm,
                    history=history,
                    observed=rate(seen),
                    independent_follow_up=rate([r.follow_up for r in missing]),
                )
            )
        scenarios = []
        for shift in self.shifts:
            counts = np.repeat(np.asarray(known)[:, None], self.repeats, axis=1)
            for arm, logits, u in samples:
                counts[arm] += (u < expit(logits + shift[arm])).sum(axis=0)
            delta = counts[1] / totals[1] - counts[0] / totals[0]
            scenarios.append(
                dict(
                    shift=shift,
                    difference=delta.mean(),
                    imputation95=np.quantile(delta, [0.025, 0.975]),
                    exceeds=bool(delta.mean() > self.decision),
                )
            )
        reversal = next((x["shift"] for x in scenarios if x["exceeds"] != scenarios[0]["exceeds"]), None)
        return dict(eligible=totals, missing=n, scenarios=scenarios, first_reversal=reversal, validation=checks)


class OLSRow(Record):
    exposure: float
    outcome: float
    controls: list[float] = Field(default_factory=list, max_length=40)


class OmittedCause(Record):
    """Linear sensitivity for independent units. Strength pairs are partial R² with exposure,
    then outcome conditional on exposure. Bias is in the direction reducing the fitted coefficient.
    """

    rows: list[OLSRow]
    strengths: list[list[Prob]]
    threshold: float = 0

    def run(self):
        require(self.rows and len({len(r.controls) for r in self.rows}) == 1, "Provide equal length controls")
        x = np.array([r.exposure for r in self.rows])
        y = np.array([r.outcome for r in self.rows])
        X = features(x, np.asarray([r.controls for r in self.rows]))
        df = len(x) - X.shape[1]
        require(
            df > 0 and np.linalg.matrix_rank(X) == X.shape[1], "Residual degrees of freedom and full rank required"
        )

        def rss(A, v):
            error = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
            return error @ error

        b = np.linalg.lstsq(X, y, rcond=None)[0][1]
        W = np.delete(X, 1, axis=1)
        unexplained = rss(X, y)
        require(unexplained > np.finfo(float).eps * np.var(y) * len(y), "No residual outcome variation")
        se = math.sqrt(unexplained / df / rss(W, x))
        f = abs(b / se) / math.sqrt(df)
        rv = 2 * f / (math.sqrt(f * f + 4) + f)

        def adjust(pair):
            require(
                len(pair) == 2 and pair[0] < 1, "Provide (exposure, outcome) strengths with exposure R² below one"
            )
            rx, ry = pair
            bound = se * math.sqrt(df * rx * ry / (1 - rx))
            return dict(
                r2=pair, bias=bound, interval=[b - bound, b + bound], crosses=bool(abs(b - self.threshold) <= bound)
            )

        benchmarks = []
        for j in range(1, W.shape[1]):
            rx = 1 - rss(W, x) / rss(np.delete(W, j, axis=1), x)
            ry = 1 - unexplained / rss(np.delete(X, j + 1, axis=1), y)
            benchmarks.append(adjust([max(0.0, rx), max(0.0, ry)]))
        return dict(
            coefficient=b,
            se=se,
            df=df,
            robustness_value=rv,
            benchmarks=benchmarks,
            sensitivity=[adjust(s) for s in self.strengths],
        )


class ForecastRow(Record):
    person: Label
    site: Label
    origin: float
    available_at: float
    label_at: float
    predictors: list[float]
    outcome: Bit


class Future(Record):
    """Rolling forecast with a label embargo and separate person or site transfer evaluation.
    Predictors must be available as of the row origin. All estimated quantities use training data alone.
    """

    rows: list[ForecastRow]
    cuts: list[float] = Field(min_length=1, max_length=100)
    gap: Nonnegative = 0
    width: float = 1
    people: list[Label] = Field(default_factory=list)
    sites: list[Label] = Field(default_factory=list)

    def run(self):
        from .common import logit
        from scipy.special import expit

        rows = sorted(self.rows, key=lambda r: r.origin)
        require(
            self.width > 0 and len({len(r.predictors) for r in rows}) == 1,
            "Use positive width and aligned predictors",
        )
        require(
            all(r.available_at <= r.origin < r.label_at for r in rows),
            "Feature or label time crosses forecast origin",
        )
        require(len({(r.person, r.origin) for r in rows}) == len(rows), "Duplicate person and origin")
        output = []
        for cut in self.cuts:
            for field, held in (("future", []), ("person", self.people), ("site", self.sites)):
                if field != "future" and not held:
                    continue
                train = [
                    r for r in rows if r.label_at <= cut - self.gap and (not held or getattr(r, field) not in held)
                ]
                test = [
                    r
                    for r in rows
                    if cut < r.origin <= cut + self.width and (not held or getattr(r, field) in held)
                ]
                require(train and test, "Each split needs both resolved training and future outcomes")
                base = np.mean([r.outcome for r in train])
                last = {r.person: r.outcome for r in sorted(train, key=lambda r: r.label_at)}
                X = features(np.array([r.predictors for r in train + test]))
                b, _ = logit(X[: len(train)], np.array([r.outcome for r in train]), penalty=0.01)
                y = np.array([r.outcome for r in test])
                output.append(
                    dict(
                        cut=cut,
                        split=field,
                        n_train=len(train),
                        base=score(y, np.full(len(test), base)),
                        last=score(y, np.array([last.get(r.person, base) for r in test])),
                        model=score(y, expit(X[len(train) :] @ b)),
                    )
                )
        return dict(folds=output)


class Calibration(Record):
    """Simulate validated action histories under independent uniform priors. Draw the
    exact conditional posteriors of entry, exit and sensitivity, plus stationary share.
    Use reverse_reports only as a deliberately wrong likelihood to check diagnostic power.
    """

    people: int = Field(ge=1, le=5000)
    windows: int = Field(ge=2, le=10000)
    replicates: int = Field(ge=2, le=5000)
    draws: int = Field(ge=2, le=1000)
    seed: Count = 0
    reverse_reports: bool = False

    def run(self):
        require(self.replicates * (self.people * self.windows + self.draws) <= 10000000, "Reduce simulation size")
        rng = np.random.default_rng(self.seed)
        ranks, variance, covered = [], [], []
        for _ in range(self.replicates):
            enter, leave, se = rng.random(3)
            truth = np.array([enter, leave, se, enter / (enter + leave)])
            active = 0
            counts = np.zeros((3, 2), int)
            for t in range(self.windows):
                starts = rng.binomial(self.people - active, enter)
                losses = rng.binomial(active, leave)
                counts[0] += [starts, self.people - active - starts]
                counts[1] += [losses, active - losses]
                active += starts - losses
                reported = rng.binomial(active, se)
                counts[2] += [reported, active - reported]
            if self.reverse_reports:
                counts[2] = counts[2, ::-1]
            e, leave, s = rng.beta(1 + counts[:, 0, None], 1 + counts[:, 1, None], (3, self.draws))
            posterior = np.array([e, leave, s, e / (e + leave)])
            rank = (posterior < truth[:, None]).sum(axis=1)
            ties = (posterior == truth[:, None]).sum(axis=1)
            ranks.append(rank + rng.integers(ties + 1))
            variance.append(posterior.var(axis=1, ddof=1))
            ends = np.quantile(posterior, [0.025, 0.975], axis=1)
            covered.append((ends[0] <= truth) & (truth <= ends[1]))
        r = np.array(ranks)
        # For U,V iid uniform, Var[U/(U+V)] = 3/4 - log(2).
        prior = np.array([1 / 12] * 3 + [0.75 - math.log(2)])
        from scipy.stats import chisquare

        results = {}
        for i, k in enumerate(("enter", "leave", "sensitivity", "stationary")):
            hist = np.bincount(r[:, i], minlength=self.draws + 1)
            results[k] = dict(
                histogram=hist,
                mean_rank=r[:, i].mean(),
                coverage95=np.mean(covered, axis=0)[i],
                contraction=1 - np.mean(variance, axis=0)[i] / prior[i],
                uniform_p=chisquare(hist).pvalue if hist.sum() >= len(hist) * 5 else None,
            )
        return dict(
            expected_per_rank=self.replicates / (self.draws + 1), expected_rank=self.draws / 2, parameters=results
        )


class DetectorArm(Detection):
    arm: Label


class Detectors(Record):
    arms: list[DetectorArm] = Field(min_length=1)

    def run(self):
        require(len({a.arm for a in self.arms}) == len(self.arms), "Use one calibration per arm")
        result = {a.arm: a.run() for a in self.arms}
        return dict(arms=result)


class Bounds(Record):
    control: list[Bit | None] = Field(min_length=1)
    treated: list[Bit | None] = Field(min_length=1)

    def run(self):
        a, b = rate(self.control), rate(self.treated)
        d = _difference(b, a)
        return dict(control=a, treated=b, difference=d, both_signs=bool(d["bounds"][0] < 0 < d["bounds"][1]))


class Assignment(Record):
    arm: Bit
    assigned_at: float
    later: Bit
    measured_at: float
    outcome: Bit | None
    outcome_at: float


class Selection(Record):
    rows: list[Assignment]

    def run(self):
        require(
            all(r.assigned_at < r.measured_at < r.outcome_at for r in self.rows),
            "Order assignment, selection, outcome",
        )

        def summarize(rows):
            cells = [rate([r.outcome for r in rows if r.arm == a]) for a in range(2)]
            return dict(arms=cells, difference=_difference(cells[1], cells[0]))

        require({r.arm for r in self.rows} == {0, 1}, "Need both assignment arms")
        return dict(assignment=summarize(self.rows), selected=summarize([r for r in self.rows if r.later]))


METHODS = {
    "M01": (
        Adjustment,
        lambda: dict(
            edges=[["access", "offer"], ["access", "action"], ["offer", "noticed"], ["noticed", "action"]],
            measured=["access", "noticed"],
            exposure="offer",
            outcome="action",
            rows=[dict(access=i, offer=z, action=i + z) for i in range(2) for z in range(2)],
        ),
    ),
    "M02": (
        Randomization,
        lambda: dict(
            outcomes=[0, 1, 0, 1, 1, 0],
            assigned=[0, 1, 0, 1, 1, 0],
            schedules=[[int(i in chosen) for i in range(6)] for chosen in combinations(range(6), 3)],
        ),
    ),
    "M10": (
        Imputation,
        lambda: dict(
            rows=[
                dict(arm=a, person=str(i), outcome=y)
                for a, v in enumerate([[0, 1, 0, None, None], [1, 1, 0, None, None]])
                for i, y in enumerate(v)
            ],
            shifts=[[0, 0], [1, -1], [3, -3]],
        ),
    ),
    "M14": (
        OmittedCause,
        lambda: dict(
            rows=[dict(exposure=i % 2, outcome=i % 2 + i / 5 + (i % 3) * 0.1, controls=[i]) for i in range(20)],
            strengths=[[0.1, 0.2], [0.6, 0.8]],
        ),
    ),
    "M15": (
        Future,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    site=str(i % 2),
                    origin=t,
                    label_at=t + 0.25,
                    available_at=t,
                    predictors=[i + t],
                    outcome=(i + t) % 2,
                )
                for i in range(4)
                for t in range(8)
            ],
            cuts=[4, 5],
            width=2,
            gap=0.5,
            people=["1"],
            sites=["0"],
        ),
    ),
    "M16": (Calibration, lambda: dict(people=8, windows=8, replicates=150, draws=19)),
    "M17": (
        Detectors,
        lambda: dict(
            arms=[
                dict(arm="baseline", reported=0.25, sensitivity=0.5, specificity=1),
                dict(arm="trained", reported=0.4, sensitivity=0.8, specificity=1),
            ]
        ),
    ),
    "M18": (Bounds, lambda: dict(control=[1, 0, None], treated=[0, 1, 1, None])),
    "M19": (
        Selection,
        lambda: dict(
            rows=[
                dict(arm=a, assigned_at=0, measured_at=1, later=int(i <= a), outcome=i % 2, outcome_at=2)
                for a in range(2)
                for i in range(4)
            ]
        ),
    ),
}
