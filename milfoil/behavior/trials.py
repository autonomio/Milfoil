"""Excursion effects, rollout comparisons and peer exposure."""

from itertools import product
import math

import numpy as np
from pydantic import Field

from .common import Bit, Count, Label, Nonnegative, Prob, Record, groups, rate, require
from .designs import Randomization
from .impact import Identification, Network, Point, Rollout, _rollout


class Occasion(Point):
    previous_assignment: Bit | None = None


class Proximal(Record):
    """Known assignment probabilities. Give linear day and any flexible basis in moderators
    in that order. The baseline regression is identical across effect specifications."""

    points: list[Occasion]

    def run(self):
        rows = self.points
        y = Identification(points=rows).run()
        if len(next(r for r in rows if r.available).moderators) > 1:
            linear = [r.model_copy(update={"moderators": r.moderators[:1]}) for r in rows]
            y["linear"] = Identification(points=linear).run()["models"]["moderated"]
        y["missing_by_assignment"] = {
            str(a): rate([int(r.outcome is None) for r in rows if r.available and r.assigned == a])
            for a in range(2)
        }
        y["availability_by_prior_assignment"] = {
            str(a): rate([int(r.available) for r in rows if r.previous_assignment == a]) for a in range(2)
        }
        return y


class Activity(Record):
    person: Label
    day: Count
    available: bool
    assigned: Bit
    probability: Prob
    prior: Nonnegative
    phone: Nonnegative | None
    wrist: Nonnegative | None = None
    holdout: bool = False


class Steps(Record):
    """Nonnegative counts from equal-length windows. Compare missing with explicit zero imputation."""

    rows: list[Activity]

    def run(self):
        out = {}
        for sensor in ("phone", "wrist"):
            if not any(getattr(r, sensor) is not None for r in self.rows):
                continue
            for zero in (False, True):
                points = []
                last = {}
                for r in self.rows:
                    value = getattr(r, sensor)
                    points.append(
                        Occasion(
                            person=r.person,
                            assigned=r.assigned,
                            probability=r.probability,
                            outcome=math.log((value or 0) + 0.5) if value is not None or zero else None,
                            baseline=[math.log(r.prior + 0.5), float(r.day)],
                            moderators=[float(r.day)],
                            available=r.available,
                            previous_assignment=last.get(r.person),
                            holdout=r.holdout,
                        )
                    )
                    last[r.person] = r.assigned if r.available else None
                out[sensor + ("_zero" if zero else "_observed")] = Proximal(points=points).run()
        require(out, "Supply at least one observed outcome")
        return out


class Message(Record):
    person: Label
    day: float
    # Zero is silence. Supply the entire randomization distribution, never realized prob_A.
    assigned: Count
    probabilities: list[Prob] = Field(min_length=2, max_length=10)
    opened: Bit | None
    later: Bit | None = None
    controls: list[float] = Field(default_factory=list, max_length=12)


def _emee(rows, by_type, day):
    """One-decision EMEE with equal target probabilities, Qian et al. (2021).
    Solve the log-risk estimating equations directly and form the cluster sandwich.
    """
    from scipy.optimize import root

    outcome = np.array([v for _, v in rows])
    probs = np.array([r.probabilities for r, _ in rows])
    assigned = np.array([r.assigned for r, _ in rows])
    if not by_type:
        assigned = (assigned != 0).astype(int)
        probs = np.column_stack([probs[:, 0], 1 - probs[:, 0]])
    K = probs.shape[1]
    require(
        set(assigned) == set(range(K)) and all(outcome[assigned == a].sum() > 0 for a in range(K)),
        "A finite log risk ratio needs events in each arm",
    )
    z = np.array([[1, *r.controls] for r, _ in rows])
    f = np.array([[1, r.day] if day else [1] for r, _ in rows])
    a = np.eye(K)[assigned, 1:]

    def cross(mat):
        return (mat[:, :, None] * f[:, None, :]).reshape(len(rows), -1)

    x = cross(a)
    instrument = np.column_stack([z, cross(a - 1 / K)])
    require(np.linalg.matrix_rank(instrument) == instrument.shape[1], "Time or control effects are aliased")
    w = 1 / (K * probs[np.arange(len(rows)), assigned])

    def terms(b):
        baseline = np.exp(z @ b[: z.shape[1]])
        response = outcome * np.exp(-x @ b[z.shape[1] :])
        scores = instrument * (w * (response - baseline))[:, None]
        derivative = instrument.T @ (w[:, None] * np.column_stack([baseline[:, None] * z, response[:, None] * x]))
        return scores, derivative

    start = np.zeros(instrument.shape[1])
    start[0] = math.log(outcome.mean())
    fit = root(lambda b: terms(b)[0].sum(axis=0), start, jac=lambda b: -terms(b)[1])
    scores, bread = terms(fit.x)
    require(
        fit.success and np.max(np.abs(fit.fun)) / len(rows) < 1e-7 and np.linalg.matrix_rank(bread) == len(start),
        "Excursion equations did not identify finite parameters",
    )
    ids, ix = np.unique([r.person for r, _ in rows], return_inverse=True)
    total = np.zeros((len(ids), len(start)))
    np.add.at(total, ix, scores)
    se = np.linalg.norm(np.linalg.solve(bread, total.T), axis=1)
    # Push the within-person leverage adjustment through the instrument
    # matrix. This solves in coefficient space instead of trial space.
    adjusted = []
    mean = np.exp(z @ fit.x[:z.shape[1]])
    weighted = (w * mean)[:, None] * np.column_stack((z, x))
    for j, indices in groups(range(len(rows)), lambda i: ix[i]).items():
        reduced = bread - instrument[indices].T @ weighted[indices]
        if np.linalg.matrix_rank(reduced, tol=np.linalg.norm(bread)*1e-12) < len(start):
            adjusted = []
            break
        adjusted.append(np.linalg.solve(reduced, total[j]))
    use = slice(z.shape[1], None)
    return dict(
        log_ratio=fit.x[use],
        ratio=np.exp(fit.x[use]),
        person_se=se[use] if len(ids) > 1 else None,
        adjusted_se=np.linalg.norm(adjusted, axis=0)[use] if adjusted and len(ids)>1 else None,
        baseline=fit.x[: z.shape[1]],
        people=len(ids),
    )


class Messages(Record):
    rows: list[Message] = Field(min_length=2)
    day_interaction: bool = True

    def run(self):
        require(
            len({(len(r.probabilities), len(r.controls)) for r in self.rows}) == 1
            and all(
                min(r.probabilities) > 0
                and math.isclose(sum(r.probabilities), 1.0)
                and r.assigned < len(r.probabilities)
                for r in self.rows
            ),
            "Invalid assignment or missing support",
        )
        out = {}
        for endpoint in ("opened", "later"):
            valid = [(r, getattr(r, endpoint)) for r in self.rows if getattr(r, endpoint) is not None]
            if valid:
                fits = {
                    kind + ("_day" if day else ""): _emee(valid, kind == "types", day)
                    for kind in (["pooled", "types"] if len(self.rows[0].probabilities) > 2 else ["pooled"])
                    for day in ([False, True] if self.day_interaction else [False])
                }
                out[endpoint] = dict(n=len(valid), missing=len(self.rows) - len(valid), **fits)
        require(out, "No observed endpoints")
        return out


class Peers(Network):
    """Compare any exposure with the threshold under independent assignment.
    With a dependent design supply the corresponding joint probabilities for each mapping."""

    any_joint: dict[Label, list[Prob]] = Field(default_factory=dict)

    def run(self):
        require(self.members, "Supply the pre-intervention network")
        out = {"threshold": super().run()}
        if self.independent is not None or self.any_joint:
            members = [m.model_copy(update={"joint": self.any_joint.get(m.person)}) for m in self.members]
            out["any"] = Network(
                members=[m.model_dump() for m in members],
                independent=self.independent,
                threshold=math.nextafter(0, 1),
            ).run()
        for result in out.values():
            cells = result["cells"]

            def delta(a, b):
                u, v = cells[str(a)]["hajek"], cells[str(b)]["hajek"]
                return u - v if None not in (u, v) else None

            result["hajek"] = dict(
                spillover_control=delta(1, 0),
                spillover_assigned=delta(3, 2),
                direct_low=delta(2, 0),
                direct_high=delta(3, 1),
            )
        return out


class Panel(Rollout):
    stratum: Label = "all"
    owner: Label | None = None


class Adoption(Record):
    """Cohort differences relative to event time -1. Match on prespecified baseline strata.
    If outcomes are separate goals, identify their owner to inspect other goals around each adoption."""

    rows: list[Panel]
    common_horizons: bool = False

    def run(self):
        require(
            self.rows
            and len({(r.unit, r.stratum, r.owner) for r in self.rows}) == len({r.unit for r in self.rows}),
            "Strata and owner must precede rollout",
        )
        cohorts = {r.adoption for r in self.rows if r.adoption is not None}
        require(cohorts, "At least one adopting cohort is required")

        def compare(never):
            parts = [e for block in groups(self.rows, lambda r: r.stratum).values() for e in _rollout(block, never)]
            table = []
            for (g, t), cells in groups(parts, lambda r: (r["cohort"], r["time"])).items():
                n = sum(c["treated"] for c in cells)
                att = (
                    sum(c["difference"] * c["treated"] for c in cells) / n
                    if all(c["control"] for c in cells)
                    else None
                )
                table.append(dict(cohort=g, time=t, event_time=t - g, att=att, n=n))
            by_time = []
            for horizon, est in sorted(groups(table, lambda r: r["event_time"]).items()):
                ok = [r for r in est if r["att"] is not None]
                if not ok or self.common_horizons and len(ok) != len(cohorts):
                    continue
                by_time.append(
                    dict(
                        time=horizon,
                        cohorts=len(ok),
                        att=np.average([r["att"] for r in ok], weights=[r["n"] for r in ok]),
                    )
                )
            return dict(group_time=table, dynamic=by_time)

        spill = []
        for owner, panel in groups(self.rows, lambda r: r.owner).items():
            if owner is None:
                continue
            outcomes = {(r.unit, r.time): r.outcome for r in panel}
            for start in sorted({r.adoption for r in panel if r.adoption is not None}):
                for label in ("earlier", "waiting"):
                    delta = [
                        r.outcome - outcomes[r.unit, start - 1]
                        for r in panel
                        if r.time == start
                        and r.adoption != start
                        and (r.adoption is not None and r.adoption < start) == (label == "earlier")
                    ]
                    if delta:
                        spill.append(dict(owner=owner, start=start, status=label, change=np.mean(delta)))
        return dict(not_yet=compare(False), never=compare(True), other_goals=spill)


class School(Record):
    invited: Bit
    events: Count
    students: Count
    seeds: Count
    attention: Nonnegative


class Schools(Record):
    """Supply allowed group assignments and pre-intervention attention to invited peers."""

    schools: list[School]
    schedules: list[list[Bit]]

    def run(self):
        rows = self.schools
        require(all(r.students > 0 for r in rows), "Positive school sizes required")
        rates = np.array([r.events / r.students for r in rows])
        result = Randomization(
            outcomes=rates.tolist(), assigned=[r.invited for r in rows], schedules=self.schedules
        ).run()
        fits = {}
        for key in ("seeds", "attention"):
            X = np.array([[1, getattr(r, key) / r.students] for r in rows])
            if np.linalg.matrix_rank(X) == 2:
                b = np.linalg.lstsq(X, rates, rcond=None)[0]
                fits[key] = dict(coefficients=b, mse=np.mean((rates - X @ b) ** 2))
        same = {
            str(n): np.corrcoef([r.attention for r in v], [r.events / r.students for r in v])[0, 1]
            for n, v in groups(rows, lambda r: r.seeds).items()
            if len({r.attention for r in v}) > 1 and len({r.events / r.students for r in v}) > 1
        }
        return dict(randomization=result, mappings=fits, attention_at_equal_seeds=same)


def _points():
    return dict(
        points=[
            dict(
                person=str(i),
                probability=0.5,
                assigned=a,
                baseline=[t, t * t],
                moderators=[t, t * t],
                outcome=i + t + a * (1 - 0.5 * t),
                previous_assignment=(i + t) % 2,
            )
            for i, t, a in product(range(4), range(4), range(2))
        ]
    )


def _adoption():
    return dict(
        rows=[
            dict(unit=str(i), time=t, adoption=g, outcome=t + int(g is not None and t >= g), owner="one")
            for i, g in enumerate([2, 3, None])
            for t in range(5)
        ]
    )


def _peers():
    from . import _records

    return _records("examples")["R12"]["data"]


METHODS = {
    "C10": (Proximal, _points),
    "M03": (Proximal, _points),
    "D01": (
        Steps,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    day=t,
                    available=True,
                    assigned=a,
                    probability=0.5,
                    prior=i,
                    phone=(i + t + a) % 7,
                    wrist=i + t + a,
                )
                for i, t, a in product(range(4), range(4), range(2))
            ]
        ),
    ),
    "D02": (
        Messages,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    day=t,
                    assigned=a,
                    probabilities=[0.4, 0.3, 0.3],
                    opened=int(i <= a),
                    later=int(i % 2 == 0),
                )
                for i, t, a in product(range(5), range(3), range(3))
            ]
        ),
    ),
    "M08": (Peers, _peers),
    "W13": (Adoption, _adoption),
    "M09": (Adoption, _adoption),
    "I13": (
        Schools,
        lambda: dict(
            schools=[
                dict(invited=a, events=i + 1, students=100, seeds=a * 2, attention=i * a)
                for i, a in enumerate([0, 1, 1, 0])
            ],
            schedules=[[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]],
        ),
    ),
}
