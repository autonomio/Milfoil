"""Item models. Use the same response coding and a declared item order throughout."""

from itertools import product
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, groups, require, optimize
from .regression import glm


class ScaleResponse(Record):
    person: Label
    group: Label
    items: list[Count]
    holdout: bool = False


def graded(rows, items, levels, mode):
    """Marginal likelihood under a unit normal in every group, one facet at a time.
    Integrate over the latent score. Equal score distributions are an identifying assumption.
    """
    from scipy.special import expit, logsumexp
    from scipy.optimize import minimize

    grid, weights = np.polynomial.hermite.hermgauss(21)
    grid = grid * np.sqrt(2.0)
    weights = np.log(weights / np.sqrt(np.pi))
    train = np.array([not r.holdout for r in rows])
    labels = sorted({r.group for r in rows})
    groups_idx = np.array([labels.index(r.group) for r in rows])
    require(len(set(groups_idx[train])) == len(labels), "Supply training observations for every measurement group")
    y = np.array([r.items for r in rows])[:, items]
    k = levels - 1
    n, m = y.shape
    g = len(labels)
    shared_slopes = mode != "configural"
    shared_cuts = mode == "scalar"
    slopes = (1 if shared_slopes else g) * m

    def decode(v):
        a = np.exp(v[:slopes].reshape(-1, m))
        q = v[slopes:].reshape(-1, m, k)
        cuts = np.cumsum(np.concatenate((q[:, :, :1], np.exp(q[:, :, 1:])), axis=2), axis=2)
        return a, q, cuts

    def objective(v, report=False):
        a, q, cuts = decode(v)
        da = np.zeros_like(a)
        dc = np.zeros_like(cuts)
        losses = np.empty(n)
        scores = np.empty(n)
        for j in range(g):
            take = np.flatnonzero((groups_idx == j) & (train | report))
            h = 0 if shared_slopes else j
            cut_index = 0 if shared_cuts else j
            # P(Y <= c | theta) = sigmoid(threshold_c - a * theta).
            F = expit(cuts[cut_index, :, :, None] - a[h, :, None, None] * grid)
            p = np.diff(F, axis=1, prepend=0.0, append=1.0).clip(1.0e-14)
            selected = p[np.arange(m), y[take]]
            joint = np.log(selected).sum(1) + weights
            ll = logsumexp(joint, axis=1)
            losses[take] = -ll
            posterior = np.exp(joint - ll[:, None])
            if report:
                scores[take] = posterior @ grid
                continue
            counts = np.zeros_like(p)
            np.add.at(counts, (np.arange(m), y[take]), posterior[:, None, :])
            derivative = counts / p
            d = (derivative[:, 1:] - derivative[:, :-1]) * F * (1 - F)
            dc[cut_index] += d.sum(2)
            da[h] -= (d * grid).sum((1, 2)) * a[h]
        if report:
            return losses, scores
        dq = np.cumsum(dc[:, :, ::-1], axis=2)[:, :, ::-1]
        dq[:, :, 1:] *= np.exp(q[:, :, 1:])
        return losses[train].sum(), np.r_[da.ravel(), dq.ravel()]

    blocks = (1 if shared_cuts else g) * m
    start = np.r_[np.zeros(slopes), np.tile(np.r_[-(k - 1) / 2, np.zeros(k - 1)], blocks)]
    bounds = [(-3, 2)] * slopes + ([(-8, 8)] + [(-5, 3)] * (k - 1)) * blocks
    fit = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds)
    require(fit.success, "Check ordinal response model and group support")
    loss, latent = objective(fit.x, True)
    a, _, cuts = decode(fit.x)
    return dict(
        loadings=a,
        thresholds=cuts,
        groups=labels,
        loss=fit.fun,
        parameters=len(start),
        at_bound=[i for i, (lo, hi) in enumerate(bounds) if min(fit.x[i] - lo, hi - fit.x[i]) < 1.0e-6],
        heldout_loss=loss[~train].sum() if any(~train) else None,
    ), latent


class OrdinalScale(Record):
    """Prespecify anchor item indices, begin ratings at zero and code group as language, population or occasion.
    Independently fit each declared facet. No cross-group latent mean comparisons.
    """

    rows: list[ScaleResponse] = Field(min_length=2)
    facets: list[Label] = Field(min_length=2)
    levels: int = Field(ge=2, le=12)
    anchors: list[Count] = Field(min_length=1)
    tolerance: Positive

    def fit(self):
        require(
            all(len(r.items) == len(self.facets) and max(r.items) < self.levels for r in self.rows),
            "Check item count and ordinal range",
        )
        require(max(self.anchors) < len(self.facets), "Unknown anchor item")
        results = {}
        scores = {}
        for name, ids in groups(range(len(self.facets)), lambda i: self.facets[i]).items():
            require(
                len(ids) >= 2 and set(ids) & set(self.anchors),
                "Each facet needs two items and a prespecified anchor",
            )
            config, _ = graded(self.rows, ids, self.levels, "configural")
            metric, values = graded(self.rows, ids, self.levels, "metric")
            scalar, _ = graded(self.rows, ids, self.levels, "scalar")
            anchors = {}
            for j, i in enumerate(ids):
                if i not in self.anchors:
                    continue
                gap = np.ptp(metric["thresholds"][:, j], axis=0).max()
                slope = np.ptp(config["loadings"][:, j])
                anchors[str(i)] = dict(
                    threshold_range=gap,
                    loading_range=slope,
                    within_tolerance=bool(len(metric["groups"]) > 1 and max(gap, slope) <= self.tolerance),
                )
            results[name] = dict(
                configural=config,
                equal_loadings=metric,
                equal_thresholds=scalar,
                anchors=anchors,
                loading_deviance=2 * (metric["loss"] - config["loss"]),
                threshold_deviance=2 * (scalar["loss"] - metric["loss"]),
            )
            scores[name] = values
        return results, scores


class Vignette(ScaleResponse):
    vignette: Label
    interpretation: Label


class Meaning(OrdinalScale):
    rows: list[Vignette] = Field(min_length=2)

    def run(self):
        train = {r.vignette for r in self.rows if not r.holdout}
        test = {r.vignette for r in self.rows if r.holdout}
        require(test and not train & test, "Hold out complete vignettes")
        for rs in groups(self.rows, lambda r: r.vignette).values():
            require({r.group for r in rs} == {r.group for r in self.rows}, "Match vignettes across languages")
        return dict(
            facets=self.fit()[0],
            meanings={
                v: sorted({r.interpretation for r in rs})
                for v, rs in groups(self.rows, lambda r: r.vignette).items()
            },
        )


class Facets(OrdinalScale):
    def run(self):
        require(len(set(self.facets)) == 5, "Preserve all five facets")
        return dict(facets=self.fit()[0])


class AutomaticResponse(ScaleResponse):
    cue: Bit
    history: Nonnegative
    context: Label
    action: Bit


class Automaticity(OrdinalScale):
    rows: list[AutomaticResponse] = Field(min_length=2)

    def run(self):
        require(len(set(self.facets)) == 1, "Specify one automaticity factor")
        facets, z = self.fit()
        rows = [dict(r.model_dump(), automaticity=v) for r, v in zip(self.rows, next(iter(z.values())))]
        return dict(
            facets=facets,
            **{
                name: glm(rows, "action", "cue history context @person " + extra, "binary", ridge=0.05)
                for name, extra in (("history", ""), ("factor", "automaticity"))
            },
        )


class Component(Record):
    person: Label
    order: list[Count] = Field(min_length=4, max_length=4)
    previous: list[float] = Field(min_length=4, max_length=4)
    current: list[float] = Field(min_length=4, max_length=4)
    later_action: Bit
    holdout: bool = False


class Components(Record):
    """Canonical positions 0–3 are tone, recognition, intention and focus. Order records actual administration."""

    rows: list[Component]

    def run(self):
        require(all(sorted(r.order) == list(range(4)) for r in self.rows), "Supply item permutations")
        names = ["tone", "recognition", "intention", "focus"]
        rows = []
        for r in self.rows:
            rows.append(
                dict(
                    person=r.person,
                    action=r.later_action,
                    holdout=r.holdout,
                    total=np.mean(r.current),
                    **dict(zip(names, r.current)),
                    **{"prior_" + k: v for k, v in zip(names, r.previous)},
                    **{"position_" + k: r.order.index(i) for i, k in enumerate(names)},
                )
            )
        X = np.array([r.current for r in self.rows if not r.holdout])
        require(len(X) > 4 and any(r.holdout for r in self.rows), "Need training and held-out episodes")
        # Score the same four-dimensional outcome under each restriction.
        current = np.array([r.current for r in self.rows])
        previous = np.array([r.previous for r in self.rows])
        train = np.array([not r.holdout for r in self.rows])

        def likelihood(residual, covariance):
            sigma = covariance + 1.0e-8 * np.eye(4)
            held = residual[~train]
            mahalanobis = np.sum(held * np.linalg.solve(sigma, held.T).T, axis=1)
            return dict(
                covariance=covariance,
                heldout_log_density=-0.5
                * (4 * np.log(2 * np.pi) + np.linalg.slogdet(sigma)[1] + mahalanobis.mean()),
            )

        # One shared latent score vs unrestricted contemporaneous dependence.
        centered = current - X.mean(0)
        factor, projection = factor_model(centered[train], [0] * 4)
        values = (centered @ projection).ravel()
        for r, v in zip(rows, values):
            r["factor"] = v
        measurement = dict(
            one_factor=likelihood(centered, factor["observed_covariance"]),
            correlated=likelihood(centered, np.cov(X.T, bias=True)),
        )
        sequence = np.empty_like(current)
        prior = " ".join("prior_" + k for k in names)
        links = {}
        for i, k in enumerate(names):
            restricted = "prior_" + names[max(0, i - 1)]
            predecessor = np.column_stack((np.ones(len(rows)), previous[:, max(0, i - 1)]))
            beta = np.linalg.lstsq(predecessor[train], X[:, i], rcond=None)[0]
            sequence[:, i] = current[:, i] - predecessor @ beta
            links[k] = dict(
                strict=glm(rows, k, restricted),
                unrestricted=glm(rows, k, prior),
                order=glm(rows, k, restricted + " position_" + k + " " + restricted + "*position_" + k),
            )
        measurement["strict"] = likelihood(sequence, np.diag(np.mean(sequence[train] ** 2, axis=0)))
        return dict(
            measurement=measurement,
            covariance=np.cov(X.T),
            lagged=links,
            **{
                label: glm(rows, "action", terms, "binary", ridge=0.05)
                for label, terms in (
                    ("single", "total"),
                    ("latent", "factor"),
                    ("separate", " ".join(names)),
                    ("strict", "focus"),
                )
            },
        )


class Snapshot(Record):
    person: Label
    items: list[float] = Field(min_length=6, max_length=6)
    affect: float
    stress: float
    time: Nonnegative
    delay: Nonnegative
    novice: bool = False
    holdout: bool = False


def factor_model(X, groups):
    # Gaussian simple-structure factor likelihood, independent residual variances.
    m = X.shape[1]
    n = max(groups) + 1

    def decode(v):
        L = np.eye(n)[groups] * v[:m, None]
        cov = np.eye(n)
        if n > 1:
            cov[1, 0] = cov[0, 1] = np.tanh(v[-1])
        sigma = L @ cov @ L.T + np.diag(np.exp(v[m : m * 2]))
        return L, cov, sigma

    S = X.T @ X / len(X)

    def loss(v):
        _, _, sigma = decode(v)
        return 0.5 * len(X) * (np.linalg.slogdet(sigma)[1] + np.trace(np.linalg.solve(sigma, S)))

    start = [0.4] * m + [0.0] * m + [0.0] * (n - 1)
    v, fit = optimize(loss, [start], [(-6, 6)] * len(start))
    L, cov, sigma = decode(v)
    return dict(loadings=L, covariance=cov, observed_covariance=sigma, fit=fit), np.linalg.solve(sigma, L @ cov)


class ExperienceSampling(Record):
    """First three items and last three form the two proposed scales. Hold out future prompts."""

    rows: list[Snapshot]

    def run(self):
        train = [r for r in self.rows if not r.holdout]
        require(len(train) > 6, "Need training prompts")
        overall = np.mean([r.items for r in train], axis=0)
        centers = {p: np.mean([r.items for r in rs], axis=0) for p, rs in groups(train, lambda r: r.person).items()}
        x = np.array([r.items - centers.get(r.person, overall) for r in self.rows])
        istrain = np.array([not r.holdout for r in self.rows])
        result = {}
        for name, structure in (("one", [0] * 6), ("two", [0] * 3 + [1] * 3)):
            fit, B = factor_model(x[istrain], structure)
            z = x @ B
            pairs = []
            for ids in groups(range(len(x)), lambda i: self.rows[i].person).values():
                for i, j in zip(ids, ids[1:]):
                    a, b = self.rows[i], self.rows[j]
                    require(
                        a.time < b.time and not (a.holdout and not b.holdout), "Preserve time and holdout order"
                    )
                    pairs.append(
                        dict(
                            person=a.person,
                            holdout=b.holdout,
                            affect=a.affect,
                            stress=a.stress,
                            time=a.time,
                            delay=a.delay,
                            gap=b.time - a.time,
                            later=b.affect,
                            **{f"f{k}": v for k, v in enumerate(z[i])},
                            **{f"later{k}": v for k, v in enumerate(z[j])},
                        )
                    )
            terms = "affect stress time delay gap @person " + " ".join(f"f{k}" for k in range(z.shape[1]))
            transfer = {}
            for novice in (False, True):
                block = [i for i, r in enumerate(self.rows) if r.novice == novice and not r.holdout]
                if len(block) > 6:
                    transfer[str(novice)] = factor_model(x[block], structure)[0]
            result[name] = dict(
                measurement=fit,
                by_experience=transfer,
                forward=glm(pairs, "later", terms, ridge=0.05),
                reverse=[glm(pairs, f"later{k}", terms, ridge=0.05) for k in range(z.shape[1])],
            )
        return result


def ordinal(key):
    rng = np.random.default_rng(42)
    m = 15 if key == "P09" else 4
    rows = []
    for i in range(80):
        z = rng.standard_normal(5)
        items = [int(z[j // 3 if m == 15 else 0] + rng.standard_normal() > 0) for j in range(m)]
        r = dict(person=str(i // 2), group="AB"[i % 2], holdout=i >= 60, items=items)
        if key == "A12":
            r.update(vignette=str(i // 10), interpretation=str(i % 4))
        if key == "C01":
            r.update(cue=i // 3 % 2, history=i % 5, context=str(i % 3), action=int(sum(items) > 2))
        rows.append(r)
    return dict(
        rows=rows,
        levels=2,
        anchors=list(range(0, m, 3)),
        tolerance=0.25,
        facets=[str(j // 3 if m == 15 else 0) for j in range(m)],
    )


def episodes():
    rng = np.random.default_rng(1)
    return dict(
        rows=[
            dict(
                person=str(i % 6),
                order=rng.permutation(4).tolist(),
                previous=rng.normal(size=4).tolist(),
                current=rng.normal(size=4).tolist(),
                later_action=i % 2,
                holdout=i >= 60,
            )
            for i in range(80)
        ]
    )


def snapshots():
    rng = np.random.default_rng(42)
    return dict(
        rows=[
            dict(
                person=str(i),
                time=t,
                delay=rng.random(),
                novice=i % 2 == 1,
                items=rng.normal(size=6).tolist(),
                affect=rng.standard_normal(),
                stress=rng.standard_normal(),
                holdout=t >= 8,
            )
            for i, t in product(range(8), range(12))
        ]
    )


METHODS = {
    "A12": (Meaning, lambda: ordinal("A12")),
    "P09": (Facets, lambda: ordinal("P09")),
    "C01": (Automaticity, lambda: ordinal("C01")),
    "B12": (Components, episodes),
    "P07": (ExperienceSampling, snapshots),
}
