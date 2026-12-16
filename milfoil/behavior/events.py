"""Event times in user-specified units, closed right endpoints, censor after tied events."""

from typing import Literal
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, groups, rate, require, optimize


class Interval(Record):
    """Known event at L=R or in (L,R]. With no cause, right censored at L."""

    lower: Nonnegative
    upper: Nonnegative | None = None
    cause: Label | None = None
    arm: Label = "all"


def incidence(rows, causes):
    # Discrete nonparametric likelihood. Allocate mass at possible right
    # endpoints and one tail point. With exact events use product limits.
    for r in rows:
        require(
            (r.cause is None and r.upper is None)
            or (r.cause in causes and r.upper is not None and r.upper >= r.lower),
            "Invalid cause or time interval",
        )
    at = len(rows)
    table = []
    if all(r.cause is None or r.lower == r.upper for r in rows):
        survival = 1.0
        cif = dict.fromkeys(causes, 0.0)
        for t, block in sorted(groups(rows, lambda r: r.lower).items()):
            for k in causes:
                cif[k] += survival * sum(r.cause == k for r in block) / at
            survival *= 1 - sum(r.cause is not None for r in block) / at
            table.append(dict(time=t, at_risk=at, survival=survival, incidence=cif.copy()))
            at -= len(block)
        return dict(n=len(rows), method="Aalen-Johansen", curve=table)
    support = sorted({(r.upper, r.cause) for r in rows if r.cause})
    compatible = []
    for r in rows:
        if r.cause:
            compatible.append(
                [
                    i
                    for i, (t, k) in enumerate(support)
                    if k == r.cause and (r.lower < t <= r.upper or t == r.upper == r.lower)
                ]
            )
        else:
            compatible.append([i for i, (t, k) in enumerate(support) if t > r.lower] + [len(support)])
    # Multiplicity compression keeps repeated probe grids cheap.
    from collections import Counter

    patterns = Counter(tuple(s) for s in compatible)
    sets = [(np.array(indices), n / at) for indices, n in patterns.items()]
    mass = np.ones(len(support) + 1) / (len(support) + 1)
    for iteration in range(5000):
        updated = np.zeros_like(mass)
        for indices, weight in sets:
            updated[indices] += weight * mass[indices] / mass[indices].sum()
        change = max(abs(updated - mass))
        mass = updated
        if change < 1e-9:
            break
    cif = dict.fromkeys(causes, 0.0)
    for t, items in groups(enumerate(support), lambda q: q[1][0]).items():
        for i, (_, k) in items:
            cif[k] += mass[i]
        table.append(dict(time=t, survival=1 - sum(cif.values()), incidence=cif.copy()))
    return dict(
        n=at,
        method="interval EM, upper endpoint support",
        curve=table,
        tail=mass[-1],
        iterations=iteration + 1,
        converged=change < 1e-9,
        log_likelihood=sum(at * w * np.log(mass[ix].sum()) for ix, w in sets),
    )


class Probe(Record):
    time: Positive
    kind: Literal["probe", "spontaneous"]
    status: Literal["present", "absent", "missed", "uncertain"]


class Episode(Record):
    arm: Label
    after_resolution: list[Probe] = Field(min_length=1)


class Recurrence(Record):
    episodes: list[Episode] = Field(min_length=1)

    def run(self):
        def arm(rows):
            all_probes = [p for r in rows for p in r.after_resolution if p.kind == "probe"]
            report = rate([{"absent": 0, "present": 1}.get(p.status) for p in all_probes])

            def first(episode, include_logs):
                left = 0
                previous = 0
                for p in episode.after_resolution:
                    require(p.time > previous, "Supply reports in time order")
                    previous = p.time
                    if not include_logs and p.kind != "probe":
                        continue
                    if p.status == "present":
                        return Interval(lower=left, upper=p.time, cause="recurrence")
                    if p.status == "absent":
                        left = p.time
                return Interval(lower=left)

            return dict(
                probes=report,
                missed=sum(p.status == "missed" for p in all_probes),
                spontaneous=sum(
                    p.kind == "spontaneous" and p.status == "present" for r in rows for p in r.after_resolution
                ),
                **{
                    name: incidence([first(r, flag) for r in rows], ["recurrence"])
                    for flag, name in enumerate(["probe_only", "combined"])
                },
            )

        return {k: arm(rows) for k, rows in groups(self.episodes, lambda r: r.arm).items()}


class Challenge(Record):
    arm: Label
    end: Positive
    recognition: Nonnegative | None = None
    impulse: Nonnegative | None = None
    correction: Nonnegative | None = None
    harm: Bit | None


class Recognition(Record):
    trials: list[Challenge] = Field(min_length=1)

    def run(self):
        def arm(rows):
            times = []
            for r in rows:
                require(
                    all(t is None or t <= r.end for t in (r.recognition, r.impulse, r.correction)),
                    "Report only in-window actions",
                )
                observed = [
                    (t, k) for k, t in (("recognized", r.recognition), ("impulse", r.impulse)) if t is not None
                ]
                if not observed:
                    times.append(Interval(lower=r.end))
                else:
                    t, k = min(observed)
                    times.append(Interval(lower=t, upper=t, cause="tie" if r.recognition == r.impulse else k))
            return dict(
                first=incidence(times, ["recognized", "impulse", "tie"]),
                harm=rate([r.harm for r in rows]),
                corrected=rate([r.correction is not None for r in rows]),
                harm_by_first={
                    k: rate([rows[i].harm for i in ids])
                    for k, ids in groups(range(len(rows)), lambda i: times[i].cause or "censored").items()
                },
            )

        return {k: arm(rows) for k, rows in groups(self.trials, lambda r: r.arm).items()}


class Disruption(Interval):
    intensity: Count
    spacing: Positive
    continued: Bit | None
    report: str = ""


class Recovery(Record):
    episodes: list[Disruption] = Field(min_length=1)

    def run(self):
        def estimate(rows):
            return dict(
                initial=np.mean([r.intensity for r in rows]),
                continued=rate([r.continued for r in rows]),
                **incidence(rows, ["steady", "disengaged"]),
            )

        return {
            a: dict(
                overall=estimate(rows),
                matched=[
                    dict(intensity=i, spacing=d, **estimate(block))
                    for (i, d), block in groups(rows, lambda r: (r.intensity, r.spacing)).items()
                ],
            )
            for a, rows in groups(self.episodes, lambda r: r.arm).items()
        }


class AtRisk(Record):
    person: Label
    order: int = Field(ge=1)
    start: Nonnegative
    end: Positive
    event: Bit
    predictors: list[float] = Field(min_length=1)


class Recurrent(Record):
    """One endpoint. Split risk intervals for exposure changes or pauses. Clock origin is study entry."""

    intervals: list[AtRisk] = Field(min_length=2)

    def run(self):
        from scipy.special import logsumexp

        rows = self.intervals
        origins = np.zeros(len(rows))
        by = groups(range(len(rows)), lambda i: rows[i].person)
        for ids in by.values():
            order, last, origin = 1, 0, 0
            for i in ids:
                r = rows[i]
                require(last <= r.start < r.end and order == r.order, "Risk intervals or event order invalid")
                origins[i] = origin
                last = r.end
                if r.event:
                    order += 1
                    origin = last
        x = np.array([r.predictors for r in rows])
        width = x.shape[1]

        def fit(gap, stratified):
            start = np.array([r.start for r in rows]) - gap * origins
            end = np.array([r.end for r in rows]) - gap * origins
            strata = np.array([r.order if stratified else 0 for r in rows])
            failures = groups([i for i, r in enumerate(rows) if r.event], lambda i: (strata[i], end[i]))
            sets = [
                (s, t, ids, np.where((start < t) & (end >= t) & (strata == s))[0])
                for (s, t), ids in sorted(failures.items())
            ]
            require(sets, "No events")

            def nll(b):
                v = x @ b
                return sum(len(ids) * logsumexp(v[ix]) - v[ids].sum() for s, t, ids, ix in sets)

            b, info = optimize(nll, [np.zeros(width)], [(-30, 30)] * width)
            scores = np.zeros_like(x, float)
            h = np.zeros((width, width))
            baseline = []
            for s, t, ids, ix in sets:
                v = x[ix] @ b
                denom = logsumexp(v)
                weights = np.exp(v - denom)
                mean = weights @ x[ix]
                centered = x[ix] - mean
                h += len(ids) * centered.T @ (weights[:, None] * centered)
                scores[ids] += x[ids] - mean
                scores[ix] -= len(ids) * weights[:, None] * centered
                baseline.append(
                    dict(order=s, time=t, events=len(ids), risk=len(ix), increment=len(ids) * np.exp(-denom))
                )
            require(np.linalg.matrix_rank(h) == width, "Need variation within risk sets")
            influence = np.array([scores[ids].sum(0) for ids in by.values()]) @ np.linalg.inv(h)
            return dict(
                beta=b,
                cluster_se=np.linalg.norm(influence, axis=0) if len(by) > 1 else None,
                fit=info,
                baseline=baseline,
            )

        return dict(
            gap_by_order=fit(True, True),
            calendar_by_order=fit(False, True),
            common=fit(False, False),
            by_order=[
                dict(order=k, events=sum(r.event for r in rs), time=sum(r.end - r.start for r in rs))
                for k, rs in groups(rows, lambda r: r.order).items()
            ],
        )


def risks():
    return dict(
        intervals=[
            dict(person=str(i), order=k, start=s, end=e, event=int(k == 1 or i % 3 > 0), predictors=[i % 2])
            for i in range(10)
            for k, s, e in [(1, 0, i % 5 + 1), (2, i % 5 + 1, i % 5 + 2 + (11 - i) % 4)]
        ]
    )


METHODS = {
    "M13": (Recurrent, risks),
    "B03": (
        Recurrence,
        lambda: dict(
            episodes=[
                dict(
                    arm=str(i % 2),
                    after_resolution=[
                        dict(kind="probe", status="absent", time=1),
                        dict(
                            kind="spontaneous" if i % 2 else "probe",
                            status="present" if i < 4 else "missed",
                            time=2,
                        ),
                        dict(kind="probe", status="present" if i < 2 else "absent", time=3),
                    ],
                )
                for i in range(6)
            ]
        ),
    ),
    "B15": (
        Recognition,
        lambda: dict(
            trials=[
                dict(
                    arm=str(i % 2),
                    end=10,
                    recognition=3 - i % 2 if i < 4 else None,
                    impulse=2.5 if i % 3 else None,
                    harm=int(i % 3 > 0 and i % 2 == 0),
                )
                for i in range(8)
            ]
        ),
    ),
    "B20": (
        Recovery,
        lambda: dict(
            episodes=[
                dict(
                    arm=str(i % 2),
                    lower=1,
                    upper=2 if i < 6 else None,
                    cause=("steady" if i % 3 else "disengaged") if i < 6 else None,
                    spacing=1 + i // 4,
                    intensity=i // 2 % 2,
                    continued=int(i % 3 > 0),
                )
                for i in range(8)
            ]
        ),
    ),
}
