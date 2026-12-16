"""R01–R04. Keep access, experience, report and response distinct."""

from math import sqrt
from typing import Literal

import numpy as np
from pydantic import Field

from formalgen.phenomena import behavior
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
    ratio,
    require,
    score,
)


class Window(Record):
    arm: Label = "all"
    eligible: Bit | None
    state: Bit | None = None
    action: Bit | None = None


class Exposure(Record):
    arm: Label = "all"
    time: Positive
    attempts: Count
    completed: Count


def _wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    middle = (k + z * z / 2) / (n + z * z)
    half = z * sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [max(0.0, middle - half), min(1.0, middle + half)]


class Opportunity(Record):
    """Use one row per scheduled window. Exposure counts use a common unit of logged time."""

    windows: list[Window] = Field(default_factory=list)
    exposures: list[Exposure] = Field(default_factory=list)

    def run(self):
        require(self.windows or self.exposures, "Provide scheduled windows or exposure counts")
        results = {}
        for arm, rows in groups(self.windows, lambda r: r.arm).items():
            require(
                all(r.eligible == 1 or (r.state is None and r.action in (None, 0)) for r in rows),
                "A state or action requires a known eligible opportunity",
            )
            valid = [r for r in rows if r.eligible]
            observed = [r for r in valid if r.state is not None and r.action is not None]
            by_state = {str(s): rate([r.action for r in observed if r.state == s]) for s in (0, 1)}
            for v in by_state.values():
                v["wilson95_independent"] = _wilson(v["events"], v["n"])
            s = ratio(sum(r.state for r in observed), len(observed))
            o = rate([r.eligible for r in rows])
            prediction = None
            if len(observed) == len(valid) and o["observed"] == len(rows):
                # Empty branches have zero mass. Never report the placeholder as a fitted rate.
                prediction = behavior.predict(
                    o["risk"], s or 0, by_state["1"]["risk"] or 0, by_state["0"]["risk"] or 0
                )["action"]
            results[arm] = dict(
                eligibility=o,
                state_complete_pairs=s,
                branches=by_state,
                eligible_incomplete=len(valid) - len(observed),
                reconstructed=prediction,
                scheduled=rate([0 if r.eligible == 0 else r.action for r in rows]),
            )
        for arm, rows in groups(self.exposures, lambda r: r.arm).items():
            require(all(r.completed <= r.attempts for r in rows), "More completions than attempts")
            time, n, k = sum(r.time for r in rows), sum(r.attempts for r in rows), sum(r.completed for r in rows)
            results.setdefault(arm, {})["counts"] = dict(
                time=time,
                attempts=n,
                completed=k,
                attempts_per_time=n / time,
                completed_per_time=k / time,
                completion_per_attempt=ratio(k, n),
                wilson95_independent=_wilson(k, n),
            )
        return results


class Prompt(Record):
    person: Label
    motivation: float
    ease: float
    assigned: Bit
    action: Bit
    delivered: Bit | None = None
    noticed: Bit | None = None
    holdout: bool = False


class PromptFit(Record):
    """Eligible decisions. Models use assignment and baseline measurements only."""

    rows: list[Prompt] = Field(min_length=2)
    ridge: Nonnegative = 0

    def run(self):
        from scipy.special import expit

        m, f, z, y = np.array([[r.motivation, r.ease, r.assigned, r.action] for r in self.rows]).T
        train = np.array([not r.holdout for r in self.rows])
        require(train.any(), "Provide training rows")
        ids = np.array([r.person for r in self.rows])
        X = features(m, f, z, m * f)
        models = {}
        for name, k in (("constant", 1), ("additive", 4), ("interaction", 5)):
            b, se = logit(X[train, :k], y[train], clusters=ids[train], penalty=self.ridge)
            pred = expit(X[:, :k] @ b)
            test = ~train if (~train).any() else train
            calibration = {}
            for level, idx in groups(np.flatnonzero(test), lambda i: f[i]).items():
                calibration[str(level)] = score(y[idx], pred[idx])
            base = X[test, :k] @ b
            shift = b[3] if k > 3 else 0
            models[name] = dict(
                coefficients=b,
                person_se=se,
                calibration=calibration,
                fit=score(y[train], pred[train]),
                holdout=score(y[~train], pred[~train]),
                standardized_risks=[expit(base + (a - z[test]) * shift).mean() for a in (0, 1)],
            )
        return dict(
            terms=["intercept", "motivation", "ease", "assigned", "motivation_ease"],
            new_people=len(set(ids[~train]) - set(ids[train])),
            models=models,
            delivered=rate([r.delivered for r in self.rows]),
            noticed=rate([r.noticed for r in self.rows]),
        )


class Probe(Record):
    report: Bit | None
    criterion: Bit | None = None
    lag: Nonnegative | None = None
    kind: Label = "probe"


class Signal(Record):
    """Equally spaced observations and externally supplied Markov probabilities."""

    initial: Prob
    enter: Prob
    leave: Prob
    observations: list[Bit | None] = Field(min_length=1)

    def smooth(self, sensitivity, false_positive):
        require(abs(sensitivity - false_positive) > 1e-14, "State signals must be distinguishable")
        transition = np.array([[1 - self.enter, self.enter], [self.leave, 1 - self.leave]])
        emission = np.array([false_positive, sensitivity])
        likelihood = 0.0
        posterior = []
        prior = np.array([1 - self.initial, self.initial])
        for obs in self.observations:
            weights = prior if obs is None else prior * (emission if obs else 1 - emission)
            require(weights.sum() > 0, "Sequence impossible under supplied rates")
            likelihood += np.log(weights.sum())
            posterior.append(weights / weights.sum())
            prior = posterior[-1] @ transition
        # Backward recursion conditions on the full sequence. Only filtered values
        # can be used to predict at the time of each observation.
        smoothed = np.array(posterior)
        for i in reversed(range(len(posterior) - 1)):
            predicted = posterior[i] @ transition
            weights = np.divide(smoothed[i + 1], predicted, out=np.zeros(2), where=predicted > 0)
            smoothed[i] = posterior[i] * (transition @ weights)
        return dict(filtered=np.array(posterior)[:, 1], smoothed=smoothed[:, 1], log_likelihood=likelihood)


class Detection(Record):
    """Conditional on eligibility. Supply fixed rates or inclusive ranges, or paired criterion data."""

    reported: Prob | None = None
    sensitivity: Prob | list[Prob] | None = None
    specificity: Prob | list[Prob] | None = None
    probes: list[Probe] = Field(default_factory=list)
    signal: Signal | None = None

    def run(self):
        by = {}
        for name, rows in groups(self.probes, lambda r: r.kind).items():
            lags = [r.lag for r in rows if r.lag is not None]
            by[name] = dict(reports=rate([r.report for r in rows]), mean_lag=np.mean(lags) if lags else None)
        f = self.reported if self.reported is not None else rate([r.report for r in self.probes])["risk"]
        require(f is not None or self.signal, "Supply the reported fraction, observed probes or a signal")

        def interval(value, state):
            paired = [r.report == state for r in self.probes if r.criterion == state and r.report is not None]
            if value is None:
                value = np.mean(paired) if paired else [0.0, 1.0]
            bounds = value if isinstance(value, list) else [value, value]
            require(len(bounds) == 2 and bounds[0] <= bounds[1], "Expected two ordered endpoints")
            return bounds

        se, sp = interval(self.sensitivity, 1), interval(self.specificity, 0)
        fp = [1 - sp[1], 1 - sp[0]]
        result = dict(reported=f, sensitivity=se, specificity=sp, probes=by)
        if self.signal:
            require(se[0] == se[1] and sp[0] == sp[1], "Provide fixed detection rates for a signal")
            result["signal"] = self.signal.smooth(se[0], fp[0])
        if f is None:
            return result
        lo, hi = 0.0, 1.0
        # For a fixed prevalence, the smallest and largest report rates are
        # affine. Intersect both inequalities, including reversed detectors.
        for sign, i in ((1, 0), (-1, 1)):
            a, b = sign * (se[i] - fp[i]), sign * (f - fp[i])
            if abs(a) < 1e-14:
                if b < -1e-14:
                    lo = 2.0
            elif a > 0:
                hi = min(hi, b / a)
            else:
                lo = max(lo, b / a)
        ok = lo <= hi + 1e-12
        if ok and hi < lo:
            lo = hi = min(1.0, max(0.0, (lo + hi) / 2))
        return dict(
            **result,
            compatible=ok,
            prevalence_bounds=[lo, hi] if ok else None,
            prevalence=lo if ok and hi == lo else None,
        )


Tone = Literal["unpleasant", "neutral", "pleasant"]
STAGES = ("contact", "feeling", "craving", "clinging", "intention", "action")
LEVELS = {s: ("unpleasant", "neutral", "pleasant") if s == "feeling" else ("0", "1") for s in STAGES}


class Episode(Record):
    person: Label
    arm: Label
    context: Label = "all"
    contact: Bit
    feeling: Tone
    prior_urge: Bit
    craving: Bit
    clinging: Bit
    intention: Bit
    eligible: Bit
    action: Bit
    noticed: Bit | None = None
    relief: float | None = None
    holdout: bool = False


def _transitions(rows, inputs, outcome):
    result = []
    for state, group in groups(rows, lambda r: tuple(getattr(r, i) for i in inputs)).items():
        result.append(dict(given=dict(zip(inputs, state)), **rate([getattr(r, outcome) for r in group])))
    return result


def _matrix(rows, left, right):
    rows = [r for r in rows if r.eligible or right != "action"]
    counts = groups(rows, lambda r: str(getattr(r, left)))
    return {
        i: {j: sum(str(getattr(r, right)) == j for r in subset) / len(subset) for j in LEVELS[right]}
        for i, subset in counts.items()
    }


def _propagate(matrices, contact, eligible):
    marginal = {"contact": {"0": 1 - contact, "1": contact}}
    for left, right in zip(STAGES, STAGES[1:]):
        source = marginal[left]
        matrix = matrices[right]
        missing = [k for k, mass in source.items() if mass and k not in matrix]
        if missing and not (right == "action" and eligible == 0):
            return dict(marginals=marginal, missing=dict(stage=right, given=missing), action=None)
        weights = {j: sum(source[k] * row[j] for k, row in matrix.items()) for j in LEVELS[right]}
        if right == "action":
            weights["1"] *= eligible
            weights["0"] = 1 - weights["1"]
        marginal[right] = weights
    return dict(marginals=marginal, action=marginal["action"]["1"], missing=None)


class Rating(Record):
    person: Label
    current: int
    next_rating: int | None
    predictors: list[float] = Field(default_factory=list, max_length=12)
    holdout: bool = False


def _lagged(rows, ordinal):
    """Center within person using only past measurements, including unpaired baseline observations."""
    from scipy.special import expit

    require(len({len(r.predictors) for r in rows}) == 1, "Use a common predictor list")
    past = groups([r for r in rows if not r.holdout], lambda r: r.person)
    means = {k: np.mean([[r.current, *r.predictors] for r in group], axis=0) for k, group in past.items()}
    pairs = [r for r in rows if r.next_rating is not None]
    require(all(r.person in means for r in pairs), "Supply baseline measurements for every person")
    X = np.array([[means[r.person][0], *([r.current, *r.predictors] - means[r.person])] for r in pairs])
    y = np.array([r.next_rating for r in pairs])
    train = np.array([not r.holdout for r in pairs], bool)
    require(train.any(), "Provide linked training pairs")
    categories = np.unique(y[train])
    require(2 <= len(categories) <= 20, "Provide two through twenty observed ordered levels")
    out = {}
    for name, F in (("prior", X[:, :2]), ("full", X)):
        A = features(F)
        require(np.linalg.matrix_rank(A[train]) == A.shape[1], "Lag predictors lack independent variation")
        if ordinal:
            # P(Y <= j) = logistic(cut[j] - X beta). Positive spacings keep cut points ordered.
            m = len(categories) - 1

            def distribution(p):
                cuts = p[:1] + np.r_[0, np.cumsum(np.exp(p[1:m]))]
                cdf = expit(cuts - (F @ p[m:])[:, None])
                return np.diff(cdf, axis=1, prepend=0.0, append=1.0), cuts

            idx = np.searchsorted(categories, y[train])

            def loss(p):
                p_train = distribution(p)[0][train]
                return -np.log(np.maximum(1e-300, p_train[np.arange(len(idx)), idx])).mean()

            p, fit = optimize(
                loss,
                [np.zeros(m + F.shape[1])],
                [(-20.0, 20.0)] + [(-8.0, 4.0)] * (m - 1) + [(-20.0, 20.0)] * F.shape[1],
            )
            probs, cuts = distribution(p)
            pred = probs @ categories
            item = dict(coefficients=p[m:], cuts=cuts, levels=categories, fit=fit)
        else:
            b = np.linalg.lstsq(A[train], y[train], rcond=None)[0]
            pred = np.clip(A @ b, categories.min(), categories.max())
            item = dict(coefficients=b)
        out[name] = dict(**item, train=score(y[train], pred[train]), holdout=score(y[~train], pred[~train]))
    return out


class Pathway(Record):
    """Measure ordered episodes by context and training arm. Replace one or more conditional laws.
    Each replacement maps preceding levels to distributions over the named stage's levels.
    Eligibility gates action. The propagation assumes adjacent-stage sufficiency and exogenous access.
    """

    rows: list[Episode] = Field(default_factory=list)
    ratings: list[Rating] = Field(default_factory=list)
    ordinal: bool = True
    replace: dict[str, dict[str, dict[str, Prob]]] = Field(default_factory=dict)

    def run(self):
        require(self.rows or self.ratings, "Supply ordered episodes or lagged ratings")
        require(not self.replace or self.rows, "Stage changes require episodes")
        for stage, matrix in self.replace.items():
            require(stage in STAGES[1:] and matrix, "Replace a stage from feeling through action")
            previous = STAGES[STAGES.index(stage) - 1]
            for k, distribution in matrix.items():
                require(
                    k in LEVELS[previous]
                    and set(distribution) == set(LEVELS[stage])
                    and abs(sum(distribution.values()) - 1) < 1e-12,
                    "Invalid transition distribution",
                )
        require(all(r.eligible or not r.action for r in self.rows), "Action requires opportunity")
        arms = {}
        for (arm, context), rows in groups(self.rows, lambda r: (r.arm, r.context)).items():
            train = [r for r in rows if not r.holdout]
            test = [r.action for r in rows if r.holdout]
            require(train, "Every arm and context needs training observations")
            contact = np.mean([r.contact for r in train])
            eligible = np.mean([r.eligible for r in train])
            laws = {b: _matrix(train, a, b) for a, b in zip(STAGES, STAGES[1:])}
            baseline = _propagate(laws, contact, eligible)
            changes = {}
            for stage, matrix in self.replace.items():
                changes[stage] = laws[stage] | matrix
            scenario = _propagate(laws | changes, contact, eligible)
            relief = [r.relief for r in train if r.relief is not None]
            arms.setdefault(arm, {})[context] = dict(
                observed=rate([r.action for r in train]),
                noticed=rate([r.noticed for r in train]),
                relief=np.mean(relief) if relief else None,
                eligibility=eligible,
                kernels=laws,
                onset_persistence=_transitions(train, ["feeling", "prior_urge"], "craving"),
                response=_transitions(train, ["eligible", "prior_urge"], "action"),
                reverse=_transitions(train, ["feeling", "craving"], "prior_urge"),
                adjacent_model=baseline,
                scenario=scenario,
                holdout=score(test, np.full(len(test), baseline["action"]))
                if baseline["action"] is not None
                else None,
            )
        return dict(arms=arms, lagged=_lagged(self.ratings, self.ordinal) if self.ratings else None)
