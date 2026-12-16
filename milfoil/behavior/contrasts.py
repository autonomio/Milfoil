"""Denominators, assigned comparisons and follow-up. Preserve assigned arms through missing visits."""

from itertools import product
from typing import Literal
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Prob, Record, groups, rate, ratio, require
from .impact import _difference
from .policies import summary
from .regression import glm
from .observation import PromptFit


def contrast(rows, arm, outcome, a, b, unit):
    """Difference b minus a. Sandwich from independent sampling-unit contributions."""
    sample = [r for r in rows if getattr(r, arm) in (a, b)]
    arms = [[r for r in sample if getattr(r, arm) == k] for k in (a, b)]
    means = [rate([getattr(r, outcome) for r in block]) for block in arms]
    result = dict(reference=a, comparison=b, arms=means, **_difference(means[1], means[0]))
    influence = {}
    for sign, block, m in zip((-1, 1), arms, means):
        for r in block:
            y = getattr(r, outcome)
            if y is None:
                continue
            u = getattr(r, unit)
            influence[u] = influence.get(u, 0) + sign * (y - m["risk"]) / m["observed"]
    if result["estimate"] is not None and len(influence) > 1:
        se = np.linalg.norm(list(influence.values())) * np.sqrt(len(influence) / (len(influence) - 1))
        result.update(se=se, interval95=result["estimate"] + np.array([-1, 1]) * 1.96 * se)
    return result


class Surface(PromptFit):
    probabilities: list[Prob] = Field(default=[0.25, 0.5, 0.75], min_length=1)

    def run(self):
        result = super().run()
        a, b, c, d, e = result["models"]["interaction"]["coefficients"]
        m = [r.motivation for r in self.rows if not r.holdout]
        f = [r.ease for r in self.rows if not r.holdout]
        curves = []
        for z, p in product((0, 1), self.probabilities):
            require(0 < p < 1, "Use interior contour probabilities")
            points = []
            for x in np.linspace(min(m), max(m), 101):
                if abs(c + e * x) < 1.0e-12:
                    continue
                y = (np.log(p / (1 - p)) - a - b * x - d * z) / (c + e * x)
                if min(f) <= y <= max(f):
                    points.append([x, y])
            curves.append(dict(assigned=z, probability=p, motivation_ease=points))
        return dict(**result, contours=curves)


class Reply(Record):
    person: Label
    arm: Literal["immediate", "wait", "inspect"]
    inclination: Bit
    delay: Nonnegative
    revised: Bit
    sent: Bit
    regret: Bit | None
    useful_lost: Bit

    @property
    def regretted_send(self):
        return self.regret if self.sent else 0


class Inspection(Record):
    rows: list[Reply] = Field(min_length=1)

    def run(self):
        return dict(
            comparisons=[
                {
                    k: contrast(self.rows, "arm", k, a, b, "person")
                    for k in ("regretted_send", "useful_lost", "sent", "revised")
                }
                for a, b in (("immediate", "wait"), ("wait", "inspect"), ("immediate", "inspect"))
            ],
            delay={k: np.mean([r.delay for r in rs]) for k, rs in groups(self.rows, lambda r: r.arm).items()},
        )


class Exchange(Record):
    person: Label
    trained: Bit
    after: Bit
    distracted: Bit
    familiar: Bit
    considerate: Bit


class Distraction(Record):
    rows: list[Exchange] = Field(min_length=1)

    def run(self):
        result = []
        for f, rows in groups(self.rows, lambda r: r.familiar).items():
            means = np.empty((2, 2, 2))
            for z, t, d in product(range(2), repeat=3):
                cell = [r.considerate for r in rows if (r.trained, r.after, r.distracted) == (z, t, d)]
                require(cell, "Need all assignment, time and distraction cells")
                means[z, t, d] = np.mean(cell)
            penalty = means[:, :, 0] - means[:, :, 1]
            change = means[:, 1] - means[:, 0]
            effect = change[1] - change[0]
            result.append(
                dict(
                    familiar=f,
                    risks=means,
                    penalty=penalty,
                    change_in_penalty=penalty[:, 1] - penalty[:, 0],
                    net_quiet=effect[0],
                    net_distracted=effect[1],
                    penalty_effect=effect[0] - effect[1],
                    improvement_without_quiet_loss=bool(effect[1] > 0 and effect[0] >= 0),
                )
            )
        return dict(settings=result)


class Bell(Record):
    cue: Literal["bell", "neutral", "silent", "withdrawn"]
    delivered: Bit
    heard: Bit
    paused: Bit
    attended: Bit


class Breath(Record):
    windows: list[Bell] = Field(min_length=1)

    def run(self):
        result = {}
        for cue, rs in groups(self.windows, lambda r: r.cue).items():
            require(
                all(r.heard <= r.delivered and (not r.delivered or cue in ("bell", "neutral")) for r in rs),
                "A heard cue requires delivery",
            )
            sent = [r for r in rs if r.delivered]
            heard = [r for r in sent if r.heard]
            paused = [r for r in heard if r.paused]
            practice = sum(r.attended for r in paused)
            result[cue] = dict(
                heard=ratio(len(heard), len(sent)),
                paused=ratio(len(paused), len(heard)),
                attended=ratio(practice, len(paused)),
                prompted_path=ratio(practice, len(sent)),
                all_pauses=rate([r.paused for r in rs]),
                all_practice=rate([r.attended for r in rs]),
            )
        return result


class Hour(Record):
    mute: Bit
    friction: Bit
    delivered: Count
    noticed: Count
    attempted: Bit
    opened: Bit
    override: Bit


class Shielding(Record):
    hours: list[Hour] = Field(min_length=1)

    def run(self):
        require(
            all(r.noticed <= r.delivered and r.opened <= r.attempted for r in self.hours),
            "Invalid cue or opening sequence",
        )
        cells = []
        for (m, f), rs in groups(self.hours, lambda r: (r.mute, r.friction)).items():
            attempts = sum(r.attempted for r in rs)
            opened = sum(r.opened for r in rs)
            cells.append(
                dict(
                    mute=m,
                    friction=f,
                    n=len(rs),
                    attempt=attempts / len(rs),
                    conditional=ratio(opened, attempts),
                    open=opened / len(rs),
                    noticed=ratio(sum(r.noticed for r in rs), sum(r.delivered for r in rs)),
                    override=rate([r.override for r in rs]),
                )
            )
        return dict(
            cells=cells,
            assignment={
                k: glm(
                    [r.model_dump() | {"person": i} for i, r in enumerate(self.hours)],
                    k,
                    "mute friction mute*friction",
                )
                for k in ("attempted", "opened")
            },
        )


class Start(Record):
    arm: Literal["early", "late", "even"]
    reached: int = Field(ge=1)
    outcome: Literal["completion", "lapse", "censored"]
    rework: Count


class Checkpoints(Record):
    tasks: list[Start] = Field(min_length=1)

    def run(self):
        return {
            k: dict(
                starts=len(rs),
                failed=sum(r.outcome == "lapse" for r in rs),
                rework=sum(r.rework for r in rs),
                stages=[
                    dict(
                        stage=s,
                        risk=len(risk),
                        **{
                            event: sum(r.reached == s and r.outcome == event for r in risk) / len(risk)
                            for event in ("completion", "lapse", "censored")
                        },
                    )
                    for s in sorted({r.reached for r in rs})
                    for risk in [[r for r in rs if r.reached >= s]]
                ],
            )
            for k, rs in groups(self.tasks, lambda r: r.arm).items()
        }


class Opportunity(Record):
    person: Label
    immediate: Bit
    elapsed: Nonnegative
    support: Bit
    enacted: Bit


class FirstPractice(Record):
    rows: list[Opportunity]

    def run(self):
        first = []
        again = []
        people = []
        for person, rs in groups(self.rows, lambda r: r.person).items():
            done = False
            require(
                all(a.elapsed < b.elapsed and a.immediate == b.immediate for a, b in zip(rs, rs[1:])),
                "Preserve time and assignment",
            )
            for t, r in enumerate(rs):
                (again if done else first).append(dict(r.model_dump(), number=t + 1))
                done = done or bool(r.enacted)
            people.append(
                dict(
                    person=person,
                    immediate=rs[0].immediate,
                    n=len(rs),
                    persisted=int(any(r.enacted and not r.support for r in rs))
                    if any(not r.support for r in rs)
                    else None,
                )
            )

        def fit(rows):
            return glm(rows, "enacted", "number elapsed immediate", "binary", ridge=0.05) if rows else None

        return dict(
            initiation=fit(first),
            repetition=fit(again),
            opportunities=[r["n"] for r in people],
            persistence=glm(people, "persisted", "immediate"),
        )


class Flow(Record):
    assigned: Count
    early: Count
    entered: Count
    late: Count
    lost: Count
    alternative_entered: Count | None = None

    def rates(self, n):
        require(
            n + self.early <= self.assigned and n >= self.late + self.lost and self.assigned > 0,
            "Counts incompatible with trial flow",
        )
        y = self.late + self.early
        unknown = self.assigned - self.early - n + self.lost
        return dict(
            post_course=ratio(self.late, n),
            events=y,
            unknown=unknown,
            assigned=self.assigned,
            bounds=[y / self.assigned, (y + unknown) / self.assigned],
        )


class Denominators(Record):
    """Early events occur before follow-up entry. Recompute using both published denominators when disputed."""

    control: Flow
    treatment: Flow

    def run(self):
        out = []
        for a, b in product(
            [self.control.entered, self.control.alternative_entered],
            [self.treatment.entered, self.treatment.alternative_entered],
        ):
            if a is None or b is None:
                continue
            x, y = self.control.rates(a), self.treatment.rates(b)
            out.append(
                dict(
                    entered=[a, b],
                    arms=[x, y],
                    post_course=y["post_course"] - x["post_course"] if a * b else None,
                    bounds=[y["bounds"][0] - x["bounds"][1], y["bounds"][1] - x["bounds"][0]],
                )
            )
        return dict(scenarios=out)


class Wash(Record):
    cluster: Label
    household: Label
    assigned: Bit
    eligible: Bit
    water: Bit
    soap: Bit | None


class Washing(Record):
    rows: list[Wash] = Field(min_length=1)

    def run(self):
        for rs in groups(self.rows, lambda r: r.cluster).values():
            require(len({r.assigned for r in rs}) == 1, "Cluster assignment changed")
        rows = [r for r in self.rows if r.eligible]
        units = []
        for h, rs in groups(self.rows, lambda r: (r.cluster, r.household)).items():
            observed = [r.soap for r in rs if r.eligible and r.soap is not None]
            units.append(
                dict(
                    cluster=h[0],
                    assigned=rs[0].assigned,
                    fraction=np.mean(observed) if observed else None,
                    opportunities=sum(r.eligible for r in rs),
                )
            )
        return dict(
            events=contrast(rows, "assigned", "soap", 0, 1, "cluster"),
            households=glm(units, "fraction", "assigned", cluster="cluster"),
            opportunity=glm(units, "opportunities", "assigned", cluster="cluster"),
            water=[
                contrast([r for r in rows if r.water == w], "assigned", "soap", 0, 1, "cluster") for w in (0, 1)
            ],
        )


class Steps(Record):
    arm: Bit
    target: Positive
    baseline: Nonnegative
    follow_up: Nonnegative | None
    excluded: bool = False


class Attainment(Record):
    rows: list[Steps]

    def run(self):
        def scenario(delta):
            out = []
            for i, r in enumerate(self.rows):
                y = (
                    r.follow_up
                    if r.follow_up is not None and not r.excluded
                    else r.baseline + delta
                    if delta is not None
                    else None
                )
                out.append(
                    dict(
                        person=i,
                        arm=r.arm,
                        baseline=r.baseline,
                        steps=y,
                        met=int(y >= r.target) if y is not None else None,
                    )
                )
            arms = [rate([r["met"] for r in out if r["arm"] == a]) for a in range(2)]
            return dict(
                delta=delta,
                assigned=arms,
                difference=_difference(arms[1], arms[0]),
                adjusted=glm(out, "steps", "arm baseline"),
                below=[
                    summary([r["steps"] - r["baseline"] for r in rs]) if rs else None
                    for a in range(2)
                    for rs in [[r for r in out if r["arm"] == a and r["met"] == 0]]
                ],
            )

        return dict(
            observed=scenario(None),
            baseline_carried=scenario(0),
            upper_gain=scenario(max(r.target for r in self.rows)),
        )


def prompt():
    from . import _records

    return _records("examples")["R02"]["data"]


METHODS = {
    "I01": (Surface, prompt),
    "B14": (
        Inspection,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    arm=a,
                    inclination=1,
                    delay=5 * int(a != "immediate"),
                    revised=i % 2,
                    sent=int(i > 0),
                    regret=int(i == 1 and a != "inspect"),
                    useful_lost=int(i == 0),
                )
                for a in ("wait", "inspect", "immediate")
                for i in range(4)
            ]
        ),
    ),
    "B16": (
        Distraction,
        lambda: dict(
            rows=[
                dict(person=str(z), trained=z, after=t, familiar=f, distracted=d, considerate=int(not d or z * t))
                for z, t, f, d in product(range(2), repeat=4)
            ]
        ),
    ),
    "B18": (
        Breath,
        lambda: dict(
            windows=[
                dict(
                    cue=k, delivered=int(j < 2), heard=int(j < 2 and i > 0), paused=int(i > 1), attended=int(i == 3)
                )
                for j, k in enumerate(("bell", "neutral", "silent", "withdrawn"))
                for i in range(4)
            ]
        ),
    ),
    "W01": (
        Shielding,
        lambda: dict(
            hours=[
                dict(
                    mute=m,
                    friction=f,
                    delivered=1 - m,
                    noticed=1 - m,
                    attempted=int(i >= m),
                    opened=int(i >= m + f),
                    override=0,
                )
                for m, f, i in product(range(2), range(2), range(3))
            ]
        ),
    ),
    "W14": (
        FirstPractice,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    immediate=i % 2,
                    elapsed=t * t + 1,
                    support=int(t < 3),
                    enacted=int((i + t) % 4 == 0),
                )
                for i in range(10)
                for t in range(6)
            ]
        ),
    ),
    "A05": (
        Checkpoints,
        lambda: dict(
            tasks=[
                dict(arm=k, reached=1 + i % 3, outcome=("completion", "lapse", "censored")[i // 3], rework=i % 2)
                for k in ("early", "even", "late")
                for i in range(9)
            ]
        ),
    ),
    "A13": (
        Denominators,
        lambda: dict(
            control=dict(assigned=120, early=6, entered=112, alternative_entered=111, late=30, lost=2),
            treatment=dict(assigned=123, early=1, entered=122, late=20, lost=3),
        ),
    ),
    "A15": (
        Washing,
        lambda: dict(
            rows=[
                dict(cluster=str(i), household=str(j), assigned=i % 2, eligible=1, water=j % 2, soap=t % 2)
                for i, j in product(range(6), range(4))
                for t in range(j + 1)
            ]
        ),
    ),
    "A16": (
        Attainment,
        lambda: dict(
            rows=[
                dict(arm=i % 2, target=7000, baseline=3000 + i * 500, follow_up=3000 + i * 600, excluded=i < 2)
                for i in range(12)
            ]
        ),
    ),
}
