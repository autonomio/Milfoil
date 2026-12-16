"""Participant-level resampling, within-day lag pairs and reproducible survey exclusions."""

import csv
import io
import re
from collections import Counter
from itertools import product
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, groups, rate, require
from .regression import glm
from .impact import _difference


class Attempt(Record):
    participantUuid: Label
    week: int = Field(ge=1)
    action: Label
    secondsSinceOneSecSetup: Nonnegative | None = None


class Openings(Record):
    rows: list[Attempt]
    replicates: int = Field(default=500, ge=1, le=5000)
    seed: Count = 42

    def run(self):
        rng = np.random.default_rng(self.seed)
        users = groups(self.rows, lambda r: r.participantUuid)

        def counts(rs):
            n = len(rs)
            opens = sum(r.action == "openedApp" for r in rs)
            return [n, opens, sum(r.action == "dismissedAppOpening" for r in rs)]

        week = []
        for k, rs in sorted(groups(self.rows, lambda r: r.week).items()):
            n, y, d = counts(rs)
            u = len({r.participantUuid for r in rs})
            week.append(
                dict(
                    week=k,
                    attempts=n,
                    opens=y,
                    dismissed=d,
                    other=n - y - d,
                    attempts_per_observed=n / u,
                    conditional=y / n,
                    expected_opens_per_observed=(n / u) * (y / n),
                    time_bins={
                        str(t): counts(block)
                        for t, block in groups(
                            [r for r in rs if r.secondsSinceOneSecSetup is not None],
                            lambda r: int(r.secondsSinceOneSecSetup // 86400),
                        ).items()
                    },
                )
            )
        x = np.array([[counts([r for r in rs if r.week == k])[:2] for k in (1, 6)] for rs in users.values()])
        require(x.size and np.all(x.sum(0)[0] > 0), "Need first-week attempts and openings")

        def compare(block):
            if not len(block):
                return None

            def change(v):
                first, last = v.sum(0)
                return (
                    [1 - last[1] / first[1], 1 - last[1] / first[0], 1 - last[0] / first[0]] if first[1] else None
                )

            estimates = []
            for _ in range(self.replicates):
                trial = change(block[rng.integers(len(block), size=len(block))])
                if trial is not None:
                    estimates.append(trial)
            return dict(
                n=len(block),
                reduction=change(block),
                valid=len(estimates),
                percentile95=np.quantile(estimates, [0.025, 0.975], axis=0) if estimates else None,
            )

        return dict(
            weekly=week,
            terms=["opens_vs_opens", "opens_vs_attempts", "attempts_vs_attempts"],
            all_users=compare(x),
            paired=compare(x[(x[:, :, 0] > 0).all(1)]),
        )


class Report(Record):
    person: Label
    day: Count
    time: Nonnegative


class Smoking(Report):
    craving_smoking: float
    trigger: Bit
    motivated_quit_smoking: float
    cigs: Count


class Drinking(Report):
    want_to_drink: float
    craving: float
    pressure_to_drink: float
    drink_number: Count


def pairs(rows, cut):
    for person, rs in groups(rows, lambda r: r.person).items():
        ordered = sorted(rs, key=lambda r: r.time)
        for a, b in zip(ordered, ordered[1:]):
            require(b.time > a.time and b.day >= a.day, "Check timestamps and day order")
            yield (
                a,
                b,
                dict(
                    a.model_dump(),
                    gap=b.time - a.time,
                    overnight=int(a.day != b.day),
                    holdout=b.day >= cut,
                    hour=np.sin((a.time % 24) * np.pi / 12),
                ),
            )


class SmokingDiary(Record):
    """Time is continuous hours since origin. Predict the next report without using intervening answers."""

    rows: list[Smoking]
    cutoff_day: Count
    maximum_gaps: list[Positive] = Field(min_length=1)

    def run(self):
        all_rows = [
            dict(row, smoked=int(b.cigs > 0), next_count=b.cigs) for a, b, row in pairs(self.rows, self.cutoff_day)
        ]

        def fit(maximum):
            rows = [r for r in all_rows if r["gap"] <= maximum]

            def parts(terms):
                return dict(
                    onset=glm(rows, "smoked", terms, "binary", ridge=0.1),
                    positive=glm([r for r in rows if r["smoked"]], "next_count", terms, "positive", ridge=0.1),
                )

            base = "cigs hour gap overnight @person"
            return dict(
                maximum=maximum,
                retained=len(rows),
                baseline=parts(base),
                craving=parts(base + " ~craving_smoking ~craving_smoking*@person trigger motivated_quit_smoking"),
            )

        return dict(
            overnight=sum(r["overnight"] for r in all_rows),
            pairs=len(all_rows),
            sensitivity=[fit(t) for t in self.maximum_gaps],
        )


class DrinkDiary(Record):
    rows: list[Drinking]
    cutoff_day: Count
    hold_people: list[Label]

    def run(self):
        rows = [
            dict(r, count=b.drink_number, combined=(a.craving + a.want_to_drink) / 2)
            for a, b, r in pairs(self.rows, self.cutoff_day)
        ]

        def compare(people):
            block = [
                dict(r, holdout=r["person"] in self.hold_people if people else r["holdout"])
                for r in rows
                if people or r["person"] not in self.hold_people
            ]
            require(any(r["holdout"] for r in block), "Missing test observations")

            def fit(terms):
                return glm(block, "count", terms, "poisson", ridge=0.1)

            base = "hour gap @person pressure_to_drink"
            return dict(
                clock=fit("hour"), single=fit(base + " ~combined"), separate=fit(base + " ~craving ~want_to_drink")
            )

        return dict(future=compare(False), new_people=compare(True))


class Daily(Record):
    craving: float
    cigarettes: Count | None


class Diary(Record):
    person: Label
    arm: Bit
    days: list[Daily] = Field(min_length=1)
    abstinent: Bit | None


class Craving(Record):
    people: list[Diary]
    high_count: Count

    def run(self):
        require(len(self.people) == len({r.person for r in self.people}), "One endpoint per person")
        arms = [rate([r.abstinent for r in self.people if r.arm == a]) for a in range(2)]

        def model(fill, center=True):
            rows = [
                dict(
                    person=r.person,
                    arm=r.arm,
                    craving=d.craving,
                    y=d.cigarettes if d.cigarettes is not None else fill,
                )
                for r in self.people
                for d in r.days
            ]
            x = "~craving" if center else "craving"
            return glm(rows, "y", f"arm {x} arm*{x} @person", "poisson", ridge=0.01)

        return dict(
            six_month=arms,
            difference=_difference(arms[1], arms[0]),
            centered=model(None),
            raw=model(None, False),
            missing_zero=model(0),
            missing_high=model(self.high_count),
        )


class Beep(Record):
    id: Label
    day: Count
    beep: Count
    time: Nonnegative
    miss_status: Bit
    attention_present: Count | None
    nonjudgmental_feelings: Count | None
    ruminate_feelings: Count | None


class Rumination(Record):
    """Use 1 for missed prompts. Nonjudgment is already reversed. Ratings use integer levels 0 through 6."""

    rows: list[Beep]
    cutoff_day: Count

    def run(self):
        pairs = []
        skipped = 0

        def usable(r):
            items = [r.attention_present, r.nonjudgmental_feelings, r.ruminate_feelings]
            require(all(v is None or v <= 6 for v in items), "Ratings must be 0–6")
            return not r.miss_status and None not in items

        for key, rs in groups(self.rows, lambda r: (r.id, r.day)).items():
            ordered = sorted(rs, key=lambda r: r.beep)
            for a, b in zip(ordered, ordered[1:]):
                require(a.beep < b.beep, "Duplicate beep")
                if not usable(a) or not usable(b) or a.beep + 1 != b.beep:
                    skipped += 1
                    continue
                require(b.time > a.time, "Prompt time must advance")
                pairs.append(
                    dict(
                        person=a.id,
                        attention=a.attention_present,
                        nonjudgment=a.nonjudgmental_feelings,
                        lag=a.ruminate_feelings,
                        rumination=b.ruminate_feelings,
                        later_attention=b.attention_present,
                        gap=b.time - a.time,
                        holdout=a.day >= self.cutoff_day,
                    )
                )

        def fit(y, terms):
            return glm(pairs, y, terms, "ordinal", levels=7, ridge=0.05)

        return dict(
            skipped=skipped,
            missed=sum(r.miss_status for r in self.rows),
            lag=fit("rumination", "lag"),
            forward=fit("rumination", "lag ~attention ~nonjudgment gap"),
            reverse=fit("later_attention", "attention ~lag ~nonjudgment gap"),
        )


class Sites(Record):
    """The semicolon-delimited finaldata format. Only anonymous counts and model statistics are returned."""

    csv_text: str
    held_sites: list[Label] = Field(min_length=1)
    precision: Positive = 1.0

    def run(self):
        records = csv.DictReader(io.StringIO(self.csv_text), delimiter=";")
        columns = [f"{name}{i}" for name in ("ipip", "stai") for i in range(1, 21)]
        require(
            set(columns + ["responseid", "age", "site", "group", "story"]) <= set(records.fieldnames or []),
            "Check finaldata.csv headers",
        )
        counts = Counter()
        rows = []
        ids = set()

        def missing(v):
            return v is None or v.strip() in ("", "NA")

        def clean(v):
            return "absent" if missing(v) else re.sub(r"[\W_]", "", v.lower())

        for r in records:
            counts["raw"] += 1
            if missing(r["responseid"]) or missing(r["group"]):
                counts["unassigned"] += 1
                continue
            if missing(r["age"]) or r["age"].strip() == "999":
                counts["age"] += 1
                continue
            if r["responseid"] in ids:
                counts["duplicates"] += 1
            ids.add(r["responseid"])
            items = [None if missing(r[k]) else int(r[k]) for k in columns]
            if items.count(None) >= 20:
                counts["missing"] += 1
                continue
            # MainScript.R lines 57–76 tabulate a one-row data frame jointly.
            # No joint cell exceeds one, so this check excludes no rows.
            # Report the effect of a different (modal response) rule separately.
            if any(
                max(Counter(x for x in block if x is not None).values(), default=0) > 10
                for block in (items[:20], items[20:])
            ):
                counts["flagged_by_alternative_modal_rule"] += 1
            values = [
                5 - x if i in (1, 2, 5, 8, 10, 11, 15, 16, 19, 20) else x
                for i, x in enumerate(items[20:], 1)
                if x is not None
            ]
            require(values and all(1 <= x <= 4 for x in values), "Invalid STAI scoring")
            site = r["site"] if not missing(r["site"]) else "absent"
            arm = clean(r["group"])
            if arm.startswith("condition5"):
                arm = "0_control"
            rows.append(
                dict(
                    person=len(rows),
                    site=site,
                    arm=arm,
                    story=clean(r["story"]),
                    score=np.mean(values),
                    holdout=site in self.held_sites,
                )
            )
        counts["retained"] = len(rows)
        require(any(r["holdout"] for r in rows), "Hold out at least one observed site")

        def fit(terms):
            return glm(rows, "score", terms, pool=self.precision)

        return dict(
            flow=dict(counts),
            sites=len({r["site"] for r in rows}),
            arms={
                k: dict(n=len(rs), mean=np.mean([r["score"] for r in rs]))
                for k, rs in groups(rows, lambda r: r["arm"]).items()
            },
            pooled=fit("arm @site @story"),
            heterogeneous=fit("arm @site @story arm*@site"),
        )


def example_site():
    columns = ["responseid", "age", "site", "group", "story"] + [
        f"{s}{i}" for s in ("ipip", "stai") for i in range(1, 21)
    ]
    text = [";".join(columns)]
    for i in range(40):
        text.append(
            ";".join(
                [str(i), "21", str(i % 4), "condition5" if i % 3 == 0 else "condition2", str(i % 2)]
                + [str((j + i) % 4 + 1) for j in range(40)]
            )
        )
    return dict(csv_text="\n".join(text), held_sites=["3"])


def diaries(smoking):
    rng = np.random.default_rng(42)
    rows = []
    for i, t in product(range(5), range(30)):
        r = dict(person=str(i), day=t // 3, time=24 * (t // 3) + 6 * (t % 3) + rng.random())
        if smoking:
            r.update(
                craving_smoking=rng.random(),
                trigger=t % 2,
                motivated_quit_smoking=rng.random(),
                cigs=int(rng.poisson(1)),
            )
        else:
            r.update(
                want_to_drink=rng.random(),
                craving=rng.random(),
                pressure_to_drink=rng.random(),
                drink_number=int(rng.poisson(1)),
            )
        rows.append(r)
    return dict(rows=rows, cutoff_day=7, **(dict(maximum_gaps=[8, 18]) if smoking else dict(hold_people=["4"])))


def beeps():
    rng = np.random.default_rng(42)
    return dict(
        cutoff_day=5,
        rows=[
            dict(
                id=str(j),
                day=d,
                beep=i,
                time=i + rng.random(),
                miss_status=0,
                attention_present=int(rng.integers(7)),
                nonjudgmental_feelings=int(rng.integers(7)),
                ruminate_feelings=int(rng.integers(7)),
            )
            for j, d, i in product(range(5), range(7), range(6))
        ],
    )


METHODS = {
    "P12": (Sites, example_site),
    "P06": (Rumination, beeps),
    "D04": (SmokingDiary, lambda: diaries(True)),
    "D05": (DrinkDiary, lambda: diaries(False)),
    "P02": (
        Craving,
        lambda: dict(
            high_count=10,
            people=[
                dict(
                    person=str(i),
                    arm=i % 2,
                    abstinent=i % 3 % 2,
                    days=[dict(craving=t, cigarettes=(t + i) % 4 if t != 2 else None) for t in range(6)],
                )
                for i in range(12)
            ],
        ),
    ),
    "D03": (
        Openings,
        lambda: dict(
            rows=[
                dict(participantUuid=str(i), week=w, action="openedApp" if i % 2 else "dismissedAppOpening")
                for i, w in product(range(8), (1, 6))
                if i or w == 1
            ]
        ),
    ),
}
