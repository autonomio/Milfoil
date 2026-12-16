"""Explicit constraints. No thresholds are imported from a source or inferred from participation."""

from typing import Literal
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Prob, Record, groups, rate, require


class Assessment(Record):
    option: Label
    person: Label
    reporter: Label
    delayed: bool
    completion: Bit | None
    benefit: Bit | None
    harms: dict[Label, Bit | None]


class Consequences(Record):
    rows: list[Assessment] = Field(min_length=1)
    limits: dict[Label, Prob]
    reporters: list[Label] = Field(min_length=2)

    def run(self):
        require(
            self.limits and len(set(self.reporters)) == len(self.reporters), "Name limits and independent reporters"
        )
        options = {}
        for option, rows in groups(self.rows, lambda r: r.option).items():
            people = {r.person for r in rows}
            checks = []
            require(
                all(r.reporter in self.reporters and set(r.harms) <= set(self.limits) for r in rows),
                "Specify limits for each harm and preserve all reporting channels",
            )
            for reporter in self.reporters:
                for delayed in (False, True):
                    reports = [r for r in rows if r.reporter == reporter and r.delayed == delayed]
                    require(len(reports) == len({r.person for r in reports}), "Duplicate assessment")
                    missing = [None] * (len(people) - len(reports))
                    harms = {k: rate([r.harms.get(k) for r in reports] + missing) for k in self.limits}
                    checks.append(
                        dict(
                            reporter=reporter,
                            delayed=delayed,
                            harms=harms,
                            completion=rate([r.completion for r in reports] + missing),
                            benefit=rate([r.benefit for r in reports] + missing),
                            admissible=all(harms[k]["bounds"][1] <= v for k, v in self.limits.items()),
                        )
                    )
            lower = [c["benefit"]["bounds"][0] for c in checks if c["delayed"]]
            options[option] = dict(
                reports=checks,
                completion=checks[0]["completion"]["bounds"][0],
                guaranteed_benefit=min(lower),
                disagreement=max(lower) - min(lower),
                admissible=all(c["admissible"] for c in checks),
            )
        return ranking(options, "completion", "guaranteed_benefit")


def ranking(options, baseline, key):
    def best(safe):
        values = {k: v[key if safe else baseline] for k, v in options.items() if not safe or v["admissible"]}
        return [k for k, v in values.items() if v == max(values.values())]

    return dict(options=options, unrestricted=best(False), eligible=best(True))


class Reflection(Record):
    protocol: Label
    repair: Bit | None
    harm: Bit | None
    distress: Bit | None
    withdrew: Bit
    burden: Nonnegative | None
    confidential: bool
    can_opt_out: bool


class Repair(Record):
    rows: list[Reflection] = Field(min_length=1)
    harm_limit: Prob
    distress_limit: Prob
    burden_limit: Nonnegative
    neutral: Label

    def run(self):
        options = {}
        for k, rs in groups(self.rows, lambda r: r.protocol).items():
            harm, distress, repair, withdrawal = [
                rate([getattr(r, v) for r in rs]) for v in ("harm", "distress", "repair", "withdrew")
            ]
            ok = all(
                r.confidential and r.can_opt_out and r.burden is not None and r.burden <= self.burden_limit
                for r in rs
            )
            options[k] = dict(
                admissible=ok
                and harm["bounds"][1] <= self.harm_limit
                and distress["bounds"][1] <= self.distress_limit,
                repair=repair,
                harm=harm,
                distress=distress,
                withdrawal=withdrawal,
                minimum_repair=repair["bounds"][0],
            )
        require(self.neutral in options, "Missing neutral reflection")
        a, b = options[self.neutral]["repair"]["bounds"]
        for v in options.values():
            x, y = v["repair"]["bounds"]
            v["vs_neutral"] = [x - b, y - a]
        return ranking(options, "minimum_repair", "minimum_repair")


class Message(Record):
    option: Label
    silence: bool
    time: Nonnegative
    accurate: bool
    permitted: bool
    welcome: bool
    burden: Nonnegative
    immediate: float
    recipient_value: float


class Speech(Record):
    options: list[Message]
    maximum_burden: Nonnegative

    def run(self):
        require(
            len(self.options) == len({r.option for r in self.options})
            and sum(r.silence for r in self.options) == 1,
            "Include exactly one silence alternative",
        )
        return ranking(
            {
                r.option: dict(
                    admissible=r.silence
                    or (r.accurate and r.permitted and r.welcome and r.burden <= self.maximum_burden),
                    time=r.time,
                    immediate=r.immediate,
                    recipient_value=r.recipient_value,
                )
                for r in self.options
            },
            "immediate",
            "recipient_value",
        )


class Load(Record):
    work: Nonnegative
    minutes: Nonnegative
    burden: Nonnegative
    completion: Prob
    return_probability: Prob


class Week(Record):
    available: Nonnegative
    maximum_burden: Nonnegative
    alternatives: list[Load] = Field(min_length=1)


class WorkLog(Record):
    person: Label
    arm: Literal["fixed", "adaptive"]
    week: int = Field(ge=1, le=4)
    available: Nonnegative
    assigned: Nonnegative
    completed: Nonnegative
    burden: Nonnegative
    returned: Bit | None


def four_weeks(log):
    for rs in groups(log, lambda r: r.person).values():
        require(
            sorted(r.week for r in rs) == [1, 2, 3, 4] and len({r.arm for r in rs}) == 1,
            "Keep one assignment and all four weeks per person, including zero-work weeks",
        )
        require(all(r.completed <= r.assigned for r in rs), "Completed work exceeds assignment")
    arms = {}
    for k, rs in groups(log, lambda r: r.arm).items():
        n = len(rs) // 4
        arms[k] = dict(
            people=n,
            minutes=sum(r.available for r in rs) / n,
            completed=sum(r.completed for r in rs) / n,
            mean_burden=np.mean([r.burden for r in rs]),
            voluntary_returns=rate([r.returned for r in rs]),
            after_fourth_week=rate([r.returned for r in rs if r.week == 4]),
        )
    require(len(arms) == 2, "Supply both schedules")
    a, b = arms["adaptive"], arms["fixed"]
    return dict(
        arms=arms,
        available_minutes_difference=a["minutes"] - b["minutes"],
        work_difference=a["completed"] - b["completed"],
    )


class Work(Record):
    """Finite schedule over supplied sessions. Nonreturn is absorbing. Match fixed schedules by workload."""

    weeks: list[Week] = Field(min_length=1)
    observations: list[WorkLog] | None = None

    def run(self):
        allowed = [
            [r for r in w.alternatives if r.minutes <= w.available and r.burden <= w.maximum_burden]
            for w in self.weeks
        ]
        require(all(allowed), "No feasible schedule")

        def optimize(level):
            total = 0.0
            plan = []
            for rs in reversed(allowed):
                choices = [r for r in rs if level is None or r.work == level]

                def value(r):
                    return r.work * r.completion + r.return_probability * total

                best = max(choices, key=value)
                total = value(best)
                plan.append(best)
            return dict(
                work=[r.work for r in reversed(plan)],
                completed=total,
                retention=np.prod([r.return_probability for r in plan]),
            )

        common = set.intersection(*[{r.work for r in rs} for rs in allowed])
        return dict(
            adaptive=optimize(None),
            fixed=[optimize(level) for level in sorted(common)],
            observed=four_weeks(self.observations) if self.observations is not None else None,
        )


class Correction(Record):
    initial: float
    target: list[float] = Field(min_length=2, max_length=2)
    maximum: Positive
    gradual: Prob
    approach: Positive
    maintain: Prob
    minutes: list[Positive] = Field(min_length=1)
    disruptions: list[float]
    withdrawal: Count

    def run(self):
        lo, hi = self.target
        require(
            lo < hi and len(self.disruptions) == len(self.minutes) + self.withdrawal,
            "Align disturbances to all practice and follow-up steps",
        )

        def simulate(switch):
            x = self.initial
            entered = 0 if lo <= x <= hi else None
            path = []
            overshoot = 0.0
            for i, noise in enumerate(self.disruptions):
                gain = (self.maintain if entered is not None else self.approach) if switch else self.gradual
                move = (
                    np.clip(gain * ((lo + hi) / 2 - x), -self.maximum, self.maximum)
                    if i < len(self.minutes)
                    else 0.0
                )
                before = x
                x += move + noise
                if before < lo:
                    overshoot += max(0.0, x - hi)
                if before > hi:
                    overshoot += max(0.0, lo - x)
                if entered is None and lo <= x <= hi:
                    entered = i + 1
                path.append(dict(state=x, adjustment=move, in_range=bool(lo <= x <= hi)))
            return dict(
                first_entry=entered,
                overshoot=overshoot,
                path=path,
                withdrawal_in_range=sum(r["in_range"] for r in path[len(self.minutes) :]),
            )

        return dict(total_minutes=sum(self.minutes), two_stage=simulate(True), gradual=simulate(False))


METHODS = {
    "B01": (
        Consequences,
        lambda: dict(
            limits=dict(harm=0.1),
            reporters=["self", "other"],
            rows=[
                dict(
                    option=k,
                    person="a",
                    reporter=v,
                    delayed=d,
                    completion=int(k == "a"),
                    benefit=1,
                    harms=dict(harm=int(d and k == "a" and v == "other")),
                )
                for k in "ab"
                for d in (False, True)
                for v in ("self", "other")
            ],
        ),
    ),
    "B21": (
        Speech,
        lambda: dict(
            maximum_burden=1,
            options=[
                dict(
                    option=k,
                    silence=i == 0,
                    time=i,
                    accurate=True,
                    permitted=i != 1,
                    welcome=True,
                    burden=0,
                    immediate=[0, 5, 1][i],
                    recipient_value=[0, 3, 2][i],
                )
                for i, k in enumerate(["silent", "now", "later"])
            ],
        ),
    ),
    "A11": (
        Repair,
        lambda: dict(
            harm_limit=0.2,
            distress_limit=0.3,
            burden_limit=1,
            neutral="neutral",
            rows=[
                dict(
                    protocol=k,
                    repair=i % 2,
                    harm=0,
                    distress=0,
                    withdrew=0,
                    burden=1,
                    confidential=True,
                    can_opt_out=True,
                )
                for k in ("neutral", "repair")
                for i in range(4)
            ],
        ),
    ),
    "W06": (
        Work,
        lambda: dict(
            weeks=[
                dict(
                    available=t,
                    maximum_burden=2,
                    alternatives=[
                        dict(work=i, minutes=i * 5, burden=i, completion=0.9, return_probability=1 - 0.1 * i)
                        for i in range(1, 4)
                    ],
                )
                for t in (10, 5, 15, 10)
            ],
            observations=[
                dict(
                    person=arm,
                    arm=arm,
                    week=i,
                    available=t,
                    assigned=amount,
                    completed=amount,
                    burden=amount,
                    returned=int(i < 4 or arm == "adaptive"),
                )
                for arm in ("fixed", "adaptive")
                for i, t in enumerate((10, 5, 15, 10), 1)
                for amount in [1 if arm == "fixed" else min(2, t // 5)]
            ],
        ),
    ),
    "W08": (
        Correction,
        lambda: dict(
            initial=0,
            target=[4, 5],
            maximum=3,
            gradual=0.4,
            approach=1.1,
            maintain=0.1,
            minutes=[5, 5, 5, 5],
            disruptions=[0, 0, 0.2, -0.1, 0.2, -0.4],
            withdrawal=2,
        ),
    ),
}
