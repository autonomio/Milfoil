"""Shared input domains and estimators. Rows are in observation order within person."""

from collections import defaultdict
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Bit = Annotated[int, Field(ge=0, le=1)]
Prob = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Count = Annotated[int, Field(ge=0)]
Label = Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def groups(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return dict(out)


def ratio(num, denom):
    return num / denom if denom else None


def rate(bits):
    """Binary risk with worst-case missing-outcome bounds over the supplied population."""
    n = len(bits)
    yes = bits.count(1)
    seen = n - bits.count(None)
    return dict(
        n=n, observed=seen, events=yes, risk=ratio(yes, seen), bounds=[yes / n, (yes + n - seen) / n] if n else None
    )


def features(*cols):
    return np.column_stack((np.ones(len(cols[0])), *cols))


def score(y, estimates):
    if not len(y):
        return None
    return dict(
        n=len(y), mean=np.mean(y), predicted=np.mean(estimates), mse=np.mean((np.asarray(y) - estimates) ** 2)
    )


def optimize(loss, starts, bounds, *, options=None):
    from scipy.optimize import minimize

    trials = [minimize(loss, x, bounds=bounds, method="L-BFGS-B", options=options) for x in starts]
    good = [fit for fit in trials if fit.success and np.isfinite(fit.fun)]
    require(good, "Fit failed to converge. Check variation and scale.")
    fit = min(good, key=lambda x: x.fun)
    hits = [
        i
        for i, (low, high) in enumerate(bounds)
        if any(v is not None and np.isclose(fit.x[i], v) for v in (low, high))
    ]
    return fit.x, dict(loss=fit.fun, at_bound=hits)


def logit(X, y, totals=None, clusters=None, penalty=0.0):
    """Independent working correlation. Cluster sandwich uses person-level scores."""
    from scipy.special import expit

    n = np.ones(len(y)) if totals is None else totals
    require(np.linalg.matrix_rank(X) == X.shape[1], "Predictors do not vary independently")
    require(0 < sum(y) < sum(n), "Need both outcomes to fit log odds")
    beta = np.zeros(X.shape[1])
    ridge = np.diag([0.0] + [penalty] * (len(beta) - 1))
    for _ in range(80):
        p = expit(X @ beta)
        info = X.T @ ((n * p * (1 - p))[:, None] * X) + ridge
        if np.linalg.matrix_rank(info) < len(beta):
            break
        delta = np.linalg.solve(info, X.T @ (y - n * p) - ridge @ beta)
        beta += delta
        if np.max(abs(delta)) < 1e-8:
            se = None
            if clusters is not None:
                _, idx = np.unique(clusters, return_inverse=True)
                scores = np.zeros((idx.max() + 1, len(beta)))
                np.add.at(scores, idx, (y - n * p)[:, None] * X)
                if len(scores) > 1:
                    se = np.linalg.norm(np.linalg.solve(info, scores.T), axis=1)
            return beta, se
    raise ValueError("Logistic fit is singular or separated. Check predictors or specify a ridge penalty.")
