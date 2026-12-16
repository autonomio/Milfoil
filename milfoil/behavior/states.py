"""Filtering, continuous-time transition models and observation error."""

import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Prob, Record, groups, score, require, optimize


class Block(Record):
    eligible: Count
    actions: Count | None
    weekday: int = Field(ge=0, le=6)
    complete: bool = True


class Drift(Record):
    """Equally spaced blocks. Estimate innovation scale on a training prefix;
    update beliefs after, never before, predicting each future observation.
    """

    blocks: list[Block]
    training: int = Field(ge=2)
    scales: list[Nonnegative] = Field(default=[0, 0.1, 0.3, 0.6, 1], min_length=1, max_length=64)

    def run(self):
        from scipy.special import expit, logsumexp

        require(self.training < len(self.blocks), "Need future blocks")
        for r in self.blocks:
            require(r.actions is None or r.actions <= r.eligible, "Actions cannot exceed opportunities")
        grid = np.linspace(-12, 12, 241)
        p = expit(grid)

        def seen(r):
            return r.complete and r.actions is not None and r.eligible > 0

        prefix = [r for r in self.blocks[: self.training] if seen(r)]
        require(
            prefix and any(seen(r) for r in self.blocks[self.training :]), "Need complete blocks in each period"
        )

        def predict(sd, blocks):
            from scipy.special import ndtr

            if sd:
                cdf = ndtr(((grid[:-1] + 0.05)[None, :] - grid[:, None]) / sd)
                step = np.diff(cdf, axis=1, prepend=0.0, append=1.0)
            weights = np.exp(-(grid**2) / 8)
            weights /= weights.sum()
            loss = 0.0
            forecast = []
            for i, r in enumerate(blocks):
                if i and sd:
                    weights = weights @ step
                mu = weights @ p
                if not seen(r):
                    continue
                n = r.eligible
                var = n * mu * (1 - mu) + n * (n - 1) * (weights @ (p - mu) ** 2)
                likelihood = r.actions * np.log(p) + (n - r.actions) * np.log1p(-p)
                good = weights > 0
                lp = likelihood[good] + np.log(weights[good])
                total = logsumexp(lp)
                loss -= total
                weights[good] = np.exp(lp - total)
                if i >= self.training:
                    forecast.append(
                        dict(index=i, p=mu, variance=var, standardized=(r.actions - n * mu) / np.sqrt(var))
                    )
            return loss, forecast

        losses = [predict(sd, self.blocks[: self.training])[0] for sd in self.scales]
        best = self.scales[np.argmin(losses)]
        _, out = predict(best, self.blocks)

        def fixed(rows):
            return (sum(r.actions for r in rows) + 0.5) / (sum(r.eligible for r in rows) + 1)

        baseline = fixed(prefix)
        days = groups(prefix, lambda r: r.weekday)
        rs = [self.blocks[f["index"]] for f in out]

        def metrics(ps):
            return dict(
                score=score([r.actions / r.eligible for r in rs], np.asarray(ps)),
                log_loss=-sum(
                    r.actions * np.log(q) + (r.eligible - r.actions) * np.log1p(-q) for r, q in zip(rs, ps)
                )
                / sum(r.eligible for r in rs),
            )

        z = np.array([f["standardized"] for f in out])
        return dict(
            scale=best,
            training_losses=losses,
            forecast=out,
            drifting=metrics([f["p"] for f in out]),
            fixed=metrics([baseline] * len(rs)),
            weekday=metrics([fixed(days.get(r.weekday, prefix)) for r in rs]),
            dispersion=np.mean(z * z),
            lag_product=np.mean(z[1:] * z[:-1]) if len(z) > 1 else None,
        )


class Visit(Record):
    time: Nonnegative
    report: Bit | None
    truth: Bit | None = None
    instrument: Label = "default"


class Series(Record):
    visits: list[Visit] = Field(min_length=2)
    weight: Positive = 1


class Accuracy(Record):
    sensitivity: Prob
    specificity: Prob


def probability(a, b, dt, p):
    return p + (a / (a + b) - p) * (-np.expm1(-(a + b) * dt))


def continuous(paths, accuracy, hold=()):
    # Condition on first visit with an estimated starting prevalence.
    from scipy.special import expit

    for row in [*paths, *hold]:
        require(all(r.time < s.time for r, s in zip(row.visits, row.visits[1:])), "Visits must increase")

    def forward(theta, rows, collect=False):
        a, b = np.exp(theta[:2])
        loss = 0.0
        y, pred = [], []
        for row in rows:
            p = expit(theta[2])
            last = row.visits[0].time
            for i, r in enumerate(row.visits):
                if i:
                    p = probability(a, b, r.time - last, p)
                last = r.time
                if r.report is None and (r.truth is None or accuracy is None):
                    continue
                if accuracy is None:
                    e0, e1 = 0.0, 1.0
                else:
                    require(r.instrument in accuracy, "Missing calibration for instrument")
                    acc = accuracy[r.instrument]
                    e0, e1 = 1 - acc.specificity, acc.sensitivity
                if collect and i and r.report is not None:
                    pred.append((1 - p) * e0 + p * e1)
                    y.append(r.report)
                if r.report is None:
                    e0, e1 = 1.0, 1.0
                elif not r.report:
                    e0, e1 = 1 - e0, 1 - e1
                if accuracy is not None and r.truth is not None:
                    if r.truth:
                        e0 = 0.0
                    else:
                        e1 = 0.0
                total = (1 - p) * e0 + p * e1
                require(total > 0, "Observation incompatible with calibrated emission matrix")
                loss -= row.weight * np.log(total)
                p = p * e1 / total
        return (loss, score(y, np.array(pred))) if collect else loss

    require(
        all(any(r.report == v for row in paths for r in row.visits) for v in (0, 1)), "Need both reported states"
    )
    theta, fit = optimize(lambda x: forward(x, paths), [[-2, -2, 0]], [(-12, 6)] * 2 + [(-10, 10)])
    return dict(
        entry_rate=np.exp(theta[0]),
        exit_rate=np.exp(theta[1]),
        initial=expit(theta[2]),
        fit=fit,
        heldout=forward(theta, hold, True)[1] if hold else None,
    )


class Switching(Record):
    paths: list[Series] = Field(min_length=1)
    calibration: dict[Label, Accuracy] = Field(default_factory=dict)

    def run(self):
        obs = [r for row in self.paths for r in row.visits if r.report is not None and r.truth is not None]
        accuracy = dict(self.calibration)
        for k, rs in groups(obs, lambda r: r.instrument).items():
            if k in accuracy:
                continue
            if {r.truth for r in rs} == {0, 1}:

                def correct(v):
                    return (sum(r.report == r.truth == v for r in rs) + 0.5) / (sum(r.truth == v for r in rs) + 1)

                accuracy[k] = Accuracy(sensitivity=correct(1), specificity=correct(0))
        departures = []
        for row in self.paths:
            last = None
            since = None
            for r in row.visits:
                if last and last.report is not None and r.report is not None:
                    if since is not None:
                        departures.append(
                            (last.report, last.time - since, r.time - last.time, last.report != r.report)
                        )
                    if last.report != r.report:
                        since = r.time
                else:
                    since = None
                last = r
        return dict(
            perfect=continuous(self.paths, None),
            calibrated=continuous(self.paths, accuracy),
            accuracy={k: r.model_dump() for k, r in accuracy.items()},
            reported_duration=[
                dict(
                    state=s,
                    previously_repeated=repeat,
                    departures=sum(r[3] for r in rs),
                    exposure=sum(r[2] for r in rs),
                    visits=len(rs),
                )
                for (s, repeat), rs in groups(departures, lambda v: (v[0], v[1] > 0)).items()
            ],
        )


class Interview(Record):
    time: Nonnegative
    wave: Count
    smoking: int | None


class Panel(Record):
    country: Label
    interviews: list[Interview] = Field(min_length=2)
    retention: Prob = 1


class Survey(Record):
    panel: list[Panel]
    hold_country: Label

    def run(self):
        def paths(omit, weighted):
            result = {}
            for r in self.panel:
                require(r.retention > 0, "Retention probability must be positive")
                visits = [
                    Visit(time=v.time, report={1: 1, 5: 0}.get(v.smoking)) for v in r.interviews if v.wave != omit
                ]
                visits = [v for v in visits if v.report is not None]
                if len(visits) > 1:
                    result.setdefault(r.country, []).append(
                        Series(visits=visits, weight=1 / r.retention if weighted else 1)
                    )
            return result

        def pooled(table):
            train = [r for c, rs in table.items() if c != self.hold_country for r in rs]
            require(self.hold_country in table, "Need held-out country with repeat interviews")
            return continuous(train, None, table[self.hold_country])

        full = paths(None, False)
        return dict(
            pooled=pooled(full),
            omit_wave_six=pooled(paths(6, False)),
            weighted=pooled(paths(None, True)),
            filtered_or_missing=sum(v.smoking not in (1, 5) for r in self.panel for v in r.interviews),
            country={
                k: continuous(rows, None)
                for k, rows in full.items()
                if k != self.hold_country and len({v.report for row in rows for v in row.visits}) == 2
            },
        )


def patterns():
    return [[0, 0, 1, 1], [1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]]


METHODS = {
    "M11": (
        Drift,
        lambda: dict(
            training=16, blocks=[dict(weekday=i % 7, eligible=10, actions=i // 4 + i % 3) for i in range(24)]
        ),
    ),
    "M12": (
        Switching,
        lambda: dict(
            paths=[
                dict(visits=[dict(time=t * t, report=v, truth=v if t % 2 else None) for t, v in enumerate(row)])
                for row in patterns()
            ]
        ),
    ),
    "D16": (
        Survey,
        lambda: dict(
            hold_country="C",
            panel=[
                dict(
                    country=c,
                    retention=0.7 + 0.05 * i,
                    interviews=[dict(time=t * t + 1, wave=4 + t, smoking=1 if v else 5) for t, v in enumerate(row)],
                )
                for c in "ABC"
                for i, row in enumerate(patterns())
            ],
        ),
    ),
}
