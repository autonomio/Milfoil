"""Shared models for predefined study designs. All formula terms are internal constants."""

from itertools import product
from dataclasses import dataclass
import numpy as np
from pydantic import Field, create_model
from .common import Bit, Count, Label, Nonnegative, Positive, Prob, Record, require, score, groups, ratio


def design(rows, terms, train):
    """Treat strings as factors, @ as pooled deviations, ~ as training-person centering."""
    X = {"intercept": np.ones(len(rows))}
    cache = {}

    def factor(term):
        if term in cache:
            return cache[term]
        key = term.lstrip("@~")
        raw = np.array([r[key] for r in rows])
        if term.startswith("~"):
            by = groups(np.where(train)[0], lambda i: rows[i]["person"])
            centers = {k: raw[ix].mean() for k, ix in by.items()}
            overall = raw[train].mean()
            cols = {term: raw - np.array([centers.get(r["person"], overall) for r in rows])}
        elif term.startswith("@") or isinstance(rows[0][key], str):
            levels = sorted(set(raw[train]))
            if not term.startswith("@"):
                require(set(raw) <= set(levels), f"Unknown test category in {key}")
                levels = levels[1:]
            cols = {f"{term}[{v}]": (raw == v).astype(float) for v in levels}
        else:
            cols = {term: raw.astype(float)}
        cache[term] = cols
        return cols

    for term in terms.split():
        for pair in product(*(factor(c).items() for c in term.split("*"))):
            X["*".join(k for k, _ in pair)] = np.prod([a for _, a in pair], axis=0)
    return list(X), np.column_stack(list(X.values()))


def glm(
    rows,
    outcome,
    terms,
    family="linear",
    *,
    total=None,
    exposure=None,
    cluster="person",
    pool=1.0,
    ridge=0.0,
    levels=None,
):
    """Cluster sandwich for the fixed, penalized likelihood. @ coefficients have precision pool."""
    from scipy.special import expit, gammaln, softmax
    from scipy.optimize import minimize

    n_all = len(rows)
    rows = [r for r in rows if r[outcome] is not None and (not total or r[total])]
    train = np.array([not r.get("holdout") for r in rows], bool)
    require(train.any(), f"No observed training data for {outcome}")
    names, raw = design(rows, terms, train)
    y0 = np.array([r[outcome] for r in rows])
    n = np.array([r[total] if total else 1 for r in rows], float)
    require(all(n > 0), "Positive denominators required")
    if family in ("binary", "poisson", "positive", "negative_binomial"):
        require(np.all((y0 >= 0) & (y0 == np.floor(y0))), "Counts must be nonnegative integers")
    if family == "binary":
        require(all(y0 <= n), "Events exceed eligible trials")
    if family == "positive":
        require(all(y0 > 0), "Expect positive counts")
    off = np.log(np.array([r[exposure] if exposure else 1 for r in rows], float))
    penalty = np.array([0.0 if j == 0 else pool if "@" in name else ridge for j, name in enumerate(names)])
    # Precondition without changing the penalty in the original units.
    scale = np.sqrt(np.mean(raw[train] ** 2, axis=0))
    scale[scale == 0] = 1.0
    x = raw / scale
    X = x[train]
    y = y0[train]
    reg = penalty / scale**2
    unpen = reg == 0
    if np.linalg.matrix_rank(X[:, unpen]) < unpen.sum():
        return dict(status="aliased predictors", terms=names, n=len(X), outcome=outcome)

    def packed(values):
        return dict(zip(names, values))

    def solve(obj, start, bounds=None):
        fit = minimize(
            obj,
            start,
            bounds=bounds,
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=1200, ftol=1.0e-10, gtol=1.0e-7),
        )
        require(fit.success and np.isfinite(fit.fun), f"Unstable fit for {outcome}")
        return fit.x

    info = dict(
        outcome=outcome,
        family=family,
        n=len(y),
        missing_or_ineligible=n_all - len(y0),
        pooled_precision=pool if any("@" in k for k in names) else None,
        ridge=ridge,
    )
    if family == "multinomial":
        keys = sorted(set(y))
        require(len(keys) > 1 and set(y0) <= set(keys), "All response categories must occur in training")
        target = (y0[:, None] == keys).astype(float)

        def logits(b, x):
            return np.column_stack((np.zeros(len(x)), x @ b))

        def objective(flat):
            from scipy.special import log_softmax

            b = flat.reshape(len(names), -1)
            lp = log_softmax(logits(b, X), axis=1)
            return (
                -np.sum(target[train] * lp) + 0.5 * np.sum(reg[:, None] * b * b),
                (X.T @ (np.exp(lp) - target[train])[:, 1:] + reg[:, None] * b).ravel(),
            )

        b = solve(objective, np.zeros(len(names) * (len(keys) - 1))).reshape(len(names), -1)
        p = softmax(logits(b, x), axis=1)
        return dict(
            **info,
            reference=keys[0],
            coefficients={k: packed(v / scale) for k, v in zip(keys[1:], b.T)},
            heldout_brier=np.mean(np.sum((p[~train] - target[~train]) ** 2, axis=1)) if any(~train) else None,
            categories=keys,
            probabilities=p,
        )
    if family == "ordinal":
        # Fix the intercept to zero, estimate ordered thresholds by positive gaps.
        from scipy.optimize import minimize as fit_ord

        m = levels - 1
        require(set(y) == set(range(levels)) and set(y0) <= set(y), "Need each ordinal category in training")

        def unpack(v):
            return np.r_[v[0], v[0] + np.cumsum(np.exp(v[1:m]))], np.r_[0.0, v[m:]]

        def prob(v, x):
            cuts, b = unpack(v)
            return np.diff(expit(cuts[None, :] - (x @ b)[:, None]), axis=1, prepend=0.0, append=1.0)

        def nll(v):
            return -np.log(prob(v, X)[np.arange(len(y)), y].clip(1.0e-100)).sum() + 0.5 * np.dot(
                reg[1:], v[m:] ** 2
            )

        fit = fit_ord(
            nll,
            np.r_[-m / 2, np.zeros(m + len(names) - 2)],
            method="L-BFGS-B",
            bounds=[(-30, 30)] + [(-8, 4)] * (m - 1) + [(-30, 30)] * (len(names) - 1),
        )
        require(fit.success, "Check ordinal response scale")
        cuts, b = unpack(fit.x)
        p = prob(fit.x, x)
        return dict(
            **info,
            cutpoints=cuts,
            coefficients=packed(b / scale),
            heldout=score(y0[~train], p[~train] @ np.arange(levels)),
        )

    def response(b, x, offset, alpha):
        z = x @ b + offset
        if family == "linear":
            return z, np.ones_like(z)
        if family == "binary":
            p = expit(z)
            return p, p * (1 - p)
        mu = np.exp(z)
        if family == "positive":
            mean = mu / -np.expm1(-mu)
            return mean, mean * (1 + mu - mean)
        return mu, mu

    if family == "linear":
        b = np.linalg.solve(X.T @ X + np.diag(reg), X.T @ y)
        alpha = 0.0
    else:

        def objective(theta):
            from scipy.special import digamma

            b = theta[: len(names)]
            z = X @ b + off[train]
            if family == "binary":
                loss = n[train] * np.logaddexp(0, z) - y * z
                grad = n[train] * expit(z) - y
            else:
                mu = np.exp(z)
                loss = mu - y * z
                grad = mu - y
                if family == "positive":
                    normalizer = -np.expm1(-mu)
                    loss += np.log(normalizer)
                    grad = mu / normalizer - y
                elif family == "negative_binomial":
                    k = np.exp(theta[-1])
                    loss = gammaln(k) - gammaln(y + k) + (y + k) * np.log(k + mu) - k * np.log(k) - y * z
                    grad *= k / (k + mu)
                    dk = k * (digamma(k) - digamma(y + k) + np.log1p(mu / k) + (k + y) / (k + mu) - 1)
            gradient = X.T @ grad + reg * b
            if family == "negative_binomial":
                gradient = np.r_[gradient, dk.sum()]
            return loss.sum() + 0.5 * reg @ (b * b), gradient

        nb = family == "negative_binomial"
        theta = solve(
            objective, np.zeros(len(names) + int(nb)), [(None, None)] * len(names) + ([(-8, 10)] if nb else [])
        )
        b = theta[: len(names)]
        alpha = np.exp(-theta[-1]) if nb else 0.0
        if nb:
            info["dispersion"] = alpha
        if family == "binary" and max(abs(b)) > 25 and not ridge:
            return dict(**info, status="possible separation")
    mu, derivative = response(b, x, off, alpha)
    weights = 1 / (1 + alpha * mu[train])
    residual = (y - n[train] * mu[train]) * weights
    h = X.T @ ((n[train] * derivative[train] * weights)[:, None] * X) + np.diag(reg)
    observed = [r for r, t in zip(rows, train) if t]
    by = groups(range(len(y)), lambda i: observed[i][cluster])
    se = None
    if len(by) > 1:
        scores = np.array([residual[ix] @ X[ix] for ix in by.values()])
        influence = np.linalg.solve(h, scores.T).T / scale
        se = packed(np.linalg.norm(influence, axis=0))
        info["covariance"] = {k: packed(row) for k, row in zip(names, influence.T @ influence) if "@" not in k}
    return dict(
        **info,
        coefficients=packed(b / scale),
        cluster_se=se,
        clusters=len(by),
        training=score(y / n[train], mu[train]),
        heldout=score(y0[~train] / n[~train], mu[~train]),
    )


@dataclass(frozen=True)
class Equation:
    outcome: str
    terms: str
    family: str = "linear"
    total: str | None = None
    exposure: str | None = None
    subset: tuple = ()
    cluster: str = "person"

    def estimate(self, rows, pool, ridge):
        return glm(
            [r for r in rows if all(r[k] == v for k, v in self.subset)],
            self.outcome,
            self.terms,
            self.family,
            total=self.total,
            exposure=self.exposure,
            cluster=self.cluster,
            pool=pool,
            ridge=ridge,
        )


class Observation(Record):
    person: Label
    holdout: bool = False


def panel(key, description, fields, equations, strata="", derive=None, extra=None, demo=None):
    """Generate an exact input schema for each design. No user-provided formulas."""
    row = create_model(key + "Observation", __base__=Observation, **{k: (v, ...) for k, v in fields.items()})

    class Design(Record):
        rows: list[row] = Field(min_length=2)
        pooled_precision: Positive = 1.0
        ridge: Nonnegative = 0.0

        def run(self):
            raw = [r.model_dump() for r in self.rows]
            rows = [dict(r, **derive(r)) for r in raw] if derive else raw
            fits = {label: eq.estimate(rows, self.pooled_precision, self.ridge) for label, eq in equations.items()}
            arms = []
            if strata:
                splits = strata.split()
                for cell, block in groups(rows, lambda r: tuple(r[k] for k in splits)).items():
                    means = {}
                    for eq in equations.values():
                        sample = [
                            r for r in block if r[eq.outcome] is not None and all(r[k] == v for k, v in eq.subset)
                        ]
                        if eq.family == "multinomial" or not sample:
                            continue
                        denom = sum(
                            r[eq.total] if eq.total else r[eq.exposure] if eq.exposure else 1 for r in sample
                        )
                        means[eq.outcome] = dict(
                            n=len(sample), mean=ratio(sum(r[eq.outcome] for r in sample), denom)
                        )
                    arms.append(dict(cell=dict(zip(splits, cell)), n=len(block), observed=means))
            return dict(models=fits, groups=arms, **(extra(rows, fits) if extra else {}))

    Design.__name__ = key + "Design"
    Design.__doc__ = description

    def example():
        rng = np.random.default_rng(int.from_bytes(key.encode()))

        def draw(t):
            from typing import get_args

            if t == Bit:
                return int(rng.integers(2))
            if t == Label:
                return str(rng.integers(3))
            if t == Count:
                return int(rng.integers(1, 6))
            if t == Positive or t == Nonnegative:
                return float(1 + 5 * rng.random())
            if t == Prob:
                return float(rng.random())
            if t is float:
                return float(rng.standard_normal())
            return str(rng.choice(get_args(t)))

        rows = []
        for i in range(120):
            r = dict(person=str(i % 10), holdout=i >= 96, **{k: draw(t) for k, t in fields.items()})
            if demo:
                demo(r, i, rng)
            rows.append(r)
        return dict(rows=rows, ridge=0.05)

    return Design, example
