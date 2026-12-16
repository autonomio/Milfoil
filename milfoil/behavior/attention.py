"""Linked states, dwell time, detection and self-reported depth."""

import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, optimize, groups, rate, ratio, require, score
from .practice import Effort, History


class Depth(History):
    intensities: list[Nonnegative | None]


class Qualities(Effort):
    histories: list[Depth] = Field(min_length=1)

    def run(self):
        result = super().run()
        for row in result["patterns"]:
            shift = []
            stays = []
            for h in self.histories:
                if (h.pattern, h.direction, h.phase) != (row["pattern"], row["direction"], row["phase"]):
                    continue
                require(
                    len(h.states) == len(h.intensities)
                    and all(y is None or s == 1 for s, y in zip(h.states, h.intensities)),
                    "Match intensities to active states",
                )
                for i, (before, after) in enumerate(zip(h.states, h.states[1:])):
                    if before is None or after is None:
                        continue
                    shift.append(after - before)
                    if before and after:
                        stays.append(h.intensities[i + 1])
            row.update(
                incidence_contribution=ratio(shift.count(1), len(shift)),
                departure_contribution=ratio(-shift.count(-1), len(shift)),
                depth_when_sustained=ratio(sum(x for x in stays if x is not None), len(stays) - stays.count(None)),
                unreported_depth=stays.count(None),
            )
        return result


class Session(Record):
    minutes: Positive
    catches: Count
    probes: list[Bit | None] = Field(min_length=1)
    spacing: Positive


class Catches(Record):
    """Sessions ordered as observed. One common Poisson detection hazard per off-task minute."""

    sessions: list[Session] = Field(min_length=1)

    def run(self):
        from scipy.special import expit

        rows = self.sessions
        y = np.array([r.probes.count(1) for r in rows])
        n = np.array([len(r.probes) - r.probes.count(None) for r in rows])
        c = np.array([r.catches for r in rows])
        m = np.array([r.minutes for r in rows])
        require(y.sum() and c.sum() and min(n) > 0, "Need off-task reports, catches and answered probes")

        def estimate(shared):
            def loss(x):
                p = expit(x[1:])
                mu = np.exp(x[0]) * m * p
                return np.sum(mu - c * np.log(mu) - y * np.log(p) - (n - y) * np.log1p(-p))

            width = 2 if shared else len(n) + 1
            x, fit = optimize(loss, [np.zeros(width)], [(-15, 15)] * width)
            return dict(detection=np.exp(x[0]), occupancy=expit(x[1:]), fit=fit)

        return dict(
            pooled=estimate(True),
            separate=estimate(False),
            sessions=[
                dict(spacing=r.spacing, observed=rate(r.probes), per_minute=r.catches / r.minutes) for r in rows
            ],
        )


class Attention(Record):
    """Ordered, equal observation windows. A missing probe is unobserved, an explicit catch marks notice."""

    off_task: Bit | None
    caught: Bit
    error: Bit | None


class Track(Record):
    observations: list[Attention] = Field(min_length=2)
    holdout: bool = False


class Lapse(Record):
    """Three states at a common resolution. Detection, task error, and return are distinct."""

    tracks: list[Track]
    seconds: Positive

    def run(self):
        train = [r for r in self.tracks if not r.holdout]
        test = [r for r in self.tracks if r.holdout]
        require(train and test, "Need training and holdout tracks")

        def run(rows):
            transitions = [[], [], []]
            errors = [[], [], []]
            for row in rows:
                last = None
                for r in row.observations:
                    state = 2 if r.caught else r.off_task
                    if state is not None and r.error is not None:
                        errors[state].append(r.error)
                    if last is not None and state is not None:
                        transitions[last].append(state)
                    last = state
            return transitions, errors

        counts, errors = run(train)
        require(all(counts) and all(errors), "Need observed transitions and task errors from each state")
        matrix = np.array([np.bincount(v, minlength=3) / len(v) for v in counts])
        e = np.array([np.mean(v) for v in errors])

        def evaluate(m):
            probes = []
            err = []
            y = []
            z = []
            for row in test:
                p = None
                for r in row.observations:
                    state = 2 if r.caught else r.off_task
                    if p is not None:
                        p = p @ m
                        if r.off_task is not None:
                            probes.append(1 - p[0])
                            y.append(r.off_task)
                        if r.error is not None:
                            err.append(p @ e)
                            z.append(r.error)
                    if state is not None:
                        p = np.eye(3)[state]
            return dict(probes=score(y, np.array(probes)), errors=score(z, np.array(err)))

        pooled = np.tile(np.average(matrix, axis=0, weights=list(map(len, counts))), (3, 1))
        alternatives = {}
        for i, name in enumerate(("lapse", "detection", "return")):
            fixed = matrix.copy()
            fixed[i] = pooled[i]
            alternatives[name] = evaluate(fixed)
        return dict(
            transition=matrix,
            lapse=1 - matrix[0, 0],
            detection=matrix[1, 2],
            returned=matrix[2, 0],
            noticed_dwell_seconds=ratio(self.seconds, 1 - matrix[2, 2]),
            heldout=evaluate(matrix),
            pooled=evaluate(pooled),
            replace_one_row=alternatives,
        )


class Dwell(Record):
    current: Label
    duration: Positive
    following: Label | None
    intensity: Nonnegative
    probe_only: bool = False


class Succession(Record):
    """One row per sojourn. Null following means right censored. Split chronologically."""

    spells: list[Dwell]
    training: int = Field(ge=2)

    def run(self):
        before = self.spells[: self.training]
        after = self.spells[self.training :]
        require(after, "Need future spells")
        labels = {r.current for r in before} | {r.following for r in before if r.following}

        def estimate(rows, memoryless):
            d = np.array([r.duration for r in rows])
            observed = np.array([r.following is not None for r in rows])
            require(any(observed), "Need a completed duration in each training state")

            def nll(x):
                scale, k = np.exp(x)
                return sum((d / scale) ** k) - np.sum(
                    (np.log(k) - np.log(scale) + (k - 1) * np.log(d / scale))[observed]
                )

            scale = d.sum() / observed.sum()
            if memoryless:
                k = 1.0
            else:
                x, _ = optimize(nll, [[np.log(scale), 0]], [(np.log(scale) - 5, np.log(scale) + 5), (-2, 2)])
                scale, k = np.exp(x)
            return dict(
                scale=scale,
                shape=k,
                next_probability={
                    v: (sum(r.following == v for r in rows) + 0.5) / (observed.sum() + 0.5 * (len(labels) + 1))
                    for v in sorted(labels)
                },
                other=0.5 / (observed.sum() + 0.5 * (len(labels) + 1)),
            )

        def compare(independent, memoryless):
            pooled = estimate(before, memoryless)
            fits = (
                {}
                if independent
                else {s: estimate(rs, memoryless) for s, rs in groups(before, lambda r: r.current).items()}
            )
            sequence = duration = 0.0
            for r in after:
                f = fits.get(r.current, pooled)
                k, scale = f["shape"], f["scale"]
                duration -= (r.duration / scale) ** k
                if r.following:
                    duration += np.log(k / scale) + (k - 1) * np.log(r.duration / scale)
                    sequence += np.log(f["next_probability"].get(r.following, f["other"]))
            return dict(
                states=fits, pooled=pooled, sequence_log_likelihood=sequence, duration_log_likelihood=duration
            )

        return dict(
            semi_markov=compare(False, False),
            independent=compare(True, False),
            memoryless=compare(False, True),
            missed_without_probes=sum(r.probe_only for r in self.spells),
        )


METHODS = {
    "B06": (
        Qualities,
        lambda: dict(
            seconds=60,
            initial=0.5,
            horizon=60,
            forecast_steps=3,
            histories=[
                dict(
                    pattern=k,
                    direction=d,
                    known_start=True,
                    states=s,
                    intensities=[i if v else None for i, v in enumerate(s)],
                )
                for k, d, s in [
                    ("goodwill", "wanted", [0, 1, 1, 0, 1, 1, 1, 0]),
                    ("hostility", "unwanted", [1, 0, 0, 1, 0, 0, 0, 1]),
                ]
            ],
        ),
    ),
    "P04": (
        Catches,
        lambda: dict(
            sessions=[
                dict(minutes=10, catches=i + 1, probes=[1] * i + [0, 0, None], spacing=5 - i) for i in [1, 2, 3]
            ]
        ),
    ),
    "A06": (
        Lapse,
        lambda: dict(
            seconds=2,
            tracks=[
                dict(
                    holdout=i == 2,
                    observations=[
                        dict(caught=int(v == 2), off_task=int(v > 0), error=int(v == 1))
                        for v in [0, 0, 1, 1, 2, 2, 0, 1, 2, 0]
                    ],
                )
                for i in range(3)
            ],
        ),
    ),
    "W05": (
        Succession,
        lambda: dict(
            training=12,
            spells=[
                dict(current="ab"[i % 2], duration=1 + i % 5, intensity=1, following="ba"[i % 2] if i % 7 else None)
                for i in range(18)
            ],
        ),
    ),
}
