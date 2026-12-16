"""Form risk sets, not just event counts, from observed application and sensor logs."""

from collections import Counter
from itertools import product
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, groups, rate, require
from .regression import glm


class Answer(Record):
    user: Label
    timestamp: Nonnegative
    solving_id: Label
    question_id: Label
    user_answer: Label
    action_type: Label = "respond"
    item_id: Label | None = None
    paid: Bit
    holdout: bool = False


class EdNet(Record):
    rows: list[Answer]
    answer_key: dict[Label, Label]
    window: Positive
    observed_until: dict[Label, Nonnegative]
    gain: Positive = 0.25

    def run(self):
        actions = [r for r in self.rows if r.action_type == "respond"]
        cohorts = groups(actions, lambda r: r.user)
        responses = []
        sessions = []
        for person, rs in cohorts.items():
            require(
                person in self.observed_until and max(r.timestamp for r in rs) <= self.observed_until[person],
                "Include observed follow-up boundary for each learner",
            )
            bundles = list(groups(sorted(rs, key=lambda r: r.timestamp), lambda r: r.solving_id).values())
            correct = 0
            n = 0
            ability = 0.0
            for j, bundle in enumerate(bundles):
                require(
                    len({(r.holdout, r.paid) for r in bundle}) == 1
                    and (
                        j == 0
                        or (
                            bundles[j - 1][-1].timestamp <= bundle[0].timestamp
                            and bundles[j - 1][-1].holdout <= bundle[0].holdout
                        )
                    ),
                    "Hold out whole future bundles",
                )
                outcomes = []
                for r in bundle:
                    key = r.item_id or r.question_id
                    require(key in self.answer_key, "Unknown question")
                    y = int(r.user_answer == self.answer_key[key])
                    responses.append(
                        dict(
                            person=person,
                            paid=r.paid,
                            outcome=y,
                            item=key,
                            skill=ability,
                            prior=(correct + 1) / (n + 2),
                            holdout=r.holdout,
                        )
                    )
                    outcomes.append(y)
                correct += sum(outcomes)
                n += len(outcomes)
                from scipy.special import expit

                ability += self.gain * (np.mean(outcomes) - expit(ability))
                r = bundle[-1]
                end = r.timestamp + self.window
                started = j + 1 < len(bundles) and bundles[j + 1][0].timestamp <= end
                if started or self.observed_until[person] >= end:
                    sessions.append(
                        dict(
                            person=person,
                            paid=r.paid,
                            skill=ability,
                            number=j + 1,
                            started=int(started),
                            holdout=r.holdout or (j + 1 < len(bundles) and bundles[j + 1][0].holdout),
                        )
                    )

        def compare(rs):
            return dict(
                prior=glm(rs, "outcome", "prior @item", "binary", ridge=0.1),
                learned=glm(rs, "outcome", "skill @item", "binary", ridge=0.1),
            )

        return dict(
            all=compare(responses),
            access={
                str(k): compare(rs)
                for k, rs in groups(responses, lambda r: r["paid"]).items()
                if any(not r["holdout"] for r in rs)
            },
            return_hazard=glm(sessions, "started", "skill number paid @person", "binary", ridge=0.1),
        )


class Clicks(Record):
    date: int
    sum_click: Count


class Enrollment(Record):
    student: Label
    module: Label
    presentation: Label
    start: int
    end: int
    deadlines: list[int]
    clicks: list[Clicks]
    date_unregistration: int | None = None


class Activity(Record):
    enrollments: list[Enrollment]
    hold_presentation: Label

    def run(self):
        rows = []
        unused = 0
        for r in self.enrollments:
            require(
                0 <= r.end - r.start <= 5000
                and (r.date_unregistration is None or r.date_unregistration >= r.start),
                "Invalid enrollment period",
            )
            clicks = Counter()
            for v in r.clicks:
                if (
                    v.date < r.start
                    or v.date > r.end
                    or (r.date_unregistration is not None and v.date >= r.date_unregistration)
                ):
                    unused += 1
                    continue
                clicks[v.date] += v.sum_click
            gap = 0
            last = 0
            for day in range(r.start, r.end + 1):
                exit = int(day == r.date_unregistration)
                active = int(clicks[day] > 0)
                rows.append(
                    dict(
                        person=r.student,
                        module=r.module,
                        last=last,
                        gap=gap,
                        deadline=int(day in r.deadlines),
                        exit=exit,
                        active=None if exit else active,
                        holdout=r.presentation == self.hold_presentation,
                    )
                )
                if exit:
                    break
                gap = 0 if active else gap + 1
                last = active
        require(any(r["holdout"] for r in rows), "Supply a held-out presentation")

        def compare(k):
            return {
                name: glm(rows, k, "deadline @module " + term, "binary", ridge=0.1)
                for name, term in [("last", "last"), ("duration", "last gap")]
            }

        return dict(
            ignored_click_rows=unused,
            observed_days=len(rows),
            activity=compare("active"),
            withdrawal=compare("exit"),
            transitions={
                str(s): rate([r["active"] for r in rows if r["last"] == s and not r["exit"]]) for s in (0, 1)
            },
        )


class Reading(Record):
    apartment: Label
    hour: int
    group: Bit
    kWh: Nonnegative
    hour_temp: float
    pctmissing: float = Field(ge=0, le=100)
    dashboard: Bit | None = None


class Electricity(Record):
    readings: list[Reading]
    post_hour: int
    placebo_hours: list[int] = Field(min_length=1)

    def run(self):
        require(all(p < self.post_hour for p in self.placebo_hours), "Use pre-intervention placebo dates")
        require(
            all(
                len({r.group for r in rs}) == 1 and len({r.hour for r in rs}) == len(rs)
                for rs in groups(self.readings, lambda r: r.apartment).values()
            ),
            "Check assignment and duplicate hours",
        )

        def analyze(width):
            rows = []
            for (p, t), rs in groups(self.readings, lambda r: (r.apartment, r.hour // width)).items():
                require(
                    t * width + width <= self.post_hour or t * width >= self.post_hour,
                    "Intervention must align to time bins",
                )
                rows.append(
                    dict(
                        person=p,
                        clock=str(t),
                        time=t * width,
                        post=int(t * width >= self.post_hour),
                        arm=rs[0].group,
                        energy=sum(r.kWh for r in rs),
                        weather=np.mean([r.hour_temp for r in rs]),
                        missing=100 - (100 - np.mean([r.pctmissing for r in rs])) * len(rs) / width,
                    )
                )
            pre = [r for r in rows if not r["post"]]
            base = "weather missing @person @clock arm "
            return dict(
                change=glm(rows, "energy", base + "post arm*post", ridge=0.001),
                trends=glm(pre, "energy", base + "time arm*time", ridge=0.001),
                placebo=[
                    dict(
                        hour=t,
                        fit=glm(
                            [dict(r, fake=int(r["time"] >= t)) for r in pre],
                            "energy",
                            base + "fake arm*fake",
                            ridge=0.001,
                        ),
                    )
                    for t in self.placebo_hours
                ],
            )

        return dict(hourly=analyze(1), daily=analyze(24))


class Contact(Record):
    t: Count
    i: Label
    j: Label
    day: Count


class Diary(Record):
    sender: Label
    receiver: Label
    w: Count


class Reporting(Record):
    contacts: list[Contact]
    classes: dict[Label, Label]
    diaries: list[Diary]
    reporters: list[Label]
    friends: list[list[Label]]

    def run(self):
        require(all(len(pair) == 2 for pair in self.friends), "Need directed friendship pairs")
        durations = Counter()
        observed = set()
        for r in self.contacts:
            if r.day != 4:
                continue
            require(r.i != r.j and r.i in self.classes and r.j in self.classes, "Check participants")
            pair = tuple(sorted([r.i, r.j]))
            if (r.t, pair) not in observed:
                durations[pair] += 20
            observed.add((r.t, pair))
        reports = {(r.sender, r.receiver): r.w for r in self.diaries}
        require(
            len(reports) == len(self.diaries) and all(k[0] in self.reporters for k in reports), "Check diary roster"
        )
        rows = []
        absent = 0
        for (i, j), duration in durations.items():
            for a, b in ((i, j), (j, i)):
                if a not in self.reporters:
                    absent += 1
                    continue
                rows.append(
                    dict(
                        person=a,
                        receiver=b,
                        seconds=duration,
                        log_duration=np.log(duration),
                        friend=int([a, b] in self.friends),
                        same=int(self.classes[a] == self.classes[b]),
                        category=reports.get((a, b), 0),
                        reported=int((a, b) in reports),
                    )
                )

        def fit(terms):
            return glm(rows, "reported", "log_duration @person @receiver " + terms, "binary", ridge=0.1)

        return dict(
            absent=absent,
            unreported=sum(not r["reported"] for r in rows),
            duration=fit(""),
            social=fit("friend same friend*log_duration"),
            by_category={
                str(k): np.mean([r["seconds"] for r in rs])
                for k, rs in groups(rows, lambda r: r["category"]).items()
            },
        )


def questions():
    return dict(
        answer_key={"q": "a"},
        window=2,
        observed_until={str(i): 50 for i in range(6)},
        rows=[
            dict(
                user=str(i),
                solving_id=str(t),
                timestamp=t + t // 3 * 3,
                question_id="q",
                user_answer="a" if (t + i) % 3 else "b",
                paid=i % 2,
                holdout=t >= 9,
            )
            for i, t in product(range(6), range(12))
        ],
    )


METHODS = {
    "D09": (EdNet, questions),
    "D10": (
        Activity,
        lambda: dict(
            hold_presentation="later",
            enrollments=[
                dict(
                    student=str(i),
                    module="a",
                    presentation="later" if i >= 6 else "early",
                    start=0,
                    end=12,
                    deadlines=[4, 8],
                    date_unregistration=9 if i % 2 else None,
                    clicks=[dict(date=t, sum_click=t % 3) for t in range(i % 3, 13, 2)],
                )
                for i in range(9)
            ],
        ),
    ),
    "D11": (
        Electricity,
        lambda: dict(
            post_hour=72,
            placebo_hours=[24],
            readings=[
                dict(
                    apartment=str(i),
                    hour=t,
                    group=i % 2,
                    kWh=1 + (i % 2) * (t >= 72) + 0.01 * t,
                    hour_temp=t % 24,
                    pctmissing=0,
                )
                for i, t in product(range(4), range(96))
            ],
        ),
    ),
    "D12": (
        Reporting,
        lambda: dict(
            classes={str(i): str(i % 2) for i in range(5)},
            reporters=["0", "1", "2", "3"],
            contacts=[dict(t=20 * t, i=str(i), j=str(i + 1), day=4) for i in range(4) for t in range(i + 1)],
            diaries=[dict(sender=str(i), receiver=str(i + 1), w=1) for i in range(3)],
            friends=[["0", "1"], ["1", "2"]],
        ),
    ),
}
