"""Event timing from locked screens, coarsened locations and distinct purchase invoices."""

from datetime import datetime, timedelta
from itertools import product
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, groups, require
from .regression import glm


class Screen(Record):
    participant: Label
    timestamp: Count
    screen_status: Count
    locked: bool
    asleep: Bit


class Notice(Record):
    participant: Label
    timestamp: Count
    package_category: Label
    survey: bool = False


class Unlock(Record):
    """Use milliseconds. Locked and asleep describe the interval following the screen record.
    Close each observation period with a final screen record.
    """

    screens: list[Screen] = Field(min_length=1)
    notifications: list[Notice]
    window: int = Field(gt=0)

    def run(self):
        from bisect import bisect_left, bisect_right

        rows = []
        notices = groups(self.notifications, lambda r: r.participant)
        hour = 3600000
        for person, rs in groups(self.screens, lambda r: r.participant).items():
            ordered = sorted(rs, key=lambda r: r.timestamp)
            events = notices.get(person, [])
            times = sorted(r.timestamp for r in events)
            surveys = sorted(r.timestamp for r in events if r.survey)
            points = sorted({t + offset for t in times for offset in (-self.window, 0, self.window)})
            for a, b in zip(ordered, ordered[1:]):
                require(
                    a.timestamp < b.timestamp and not (a.screen_status == 3 and a.locked),
                    "Inconsistent screen history",
                )
                if not a.locked:
                    continue
                left, h = a.timestamp, b.timestamp
                cuts = {left, h, *points[bisect_right(points, left) : bisect_left(points, h)]}
                cuts.update(range((left // hour + 1) * hour, h, hour))
                edges = sorted(cuts)
                for start, end in zip(edges, edges[1:]):
                    i = bisect_right(times, start)
                    survey = bisect_left(surveys, start + self.window) > bisect_right(surveys, start - self.window)
                    rows.append(
                        dict(
                            person=person,
                            clock=str(start // hour % 24),
                            asleep=a.asleep,
                            prior=str(a.screen_status),
                            duration=(end - start) / 60000,
                            unlocked=int(end == h and b.screen_status == 3),
                            survey=survey,
                            after=int(i > 0 and times[i - 1] > start - self.window),
                            before=int(i < len(times) and times[i] < start + self.window),
                        )
                    )

        def estimate(rs):
            if not rs or not any(r["unlocked"] for r in rs):
                return None
            return glm(
                rs,
                "unlocked",
                "after before asleep prior @person @clock",
                "poisson",
                exposure="duration",
                ridge=0.1,
            )

        matched = []
        for (person, clock), block in groups(rows, lambda r: (r["person"], r["clock"])).items():
            if len({r["after"] for r in block}) == 2:
                matched.append(
                    dict(
                        person=person,
                        clock=clock,
                        rates=[
                            sum(r["unlocked"] for r in block if r["after"] == z)
                            / sum(r["duration"] for r in block if r["after"] == z)
                            for z in (0, 1)
                        ],
                    )
                )
        return dict(
            all=estimate(rows),
            no_surveys=estimate([r for r in rows if not r["survey"]]),
            matched=matched,
            locked_minutes=sum(r["duration"] for r in rows),
            unlocks=sum(r["unlocked"] for r in rows),
            categories={k: len(v) for k, v in groups(self.notifications, lambda r: r.package_category).items()},
        )


class Location(Record):
    person: Label
    time: Nonnegative
    x: float
    y: float


class Return(Record):
    """Seconds from midnight on day zero. Use projected positions in the same units as grid widths."""

    visits: list[Location]
    widths: list[Positive] = Field(min_length=1)
    maximum_gaps: list[Positive] = Field(min_length=1)
    holdout_day: Count

    def run(self):
        def analyze(width, gap):
            rows = []
            missing = unfamiliar = 0
            for person, rs in groups(self.visits, lambda r: r.person).items():
                visits = {}
                departed = {}
                last = None
                time = None
                for r in sorted(rs, key=lambda r: r.time):
                    cell = str((int(np.floor(r.x / width)), int(np.floor(r.y / width))))
                    if time is not None:
                        require(r.time > time, "Timestamp must advance")
                        if r.time - time > gap:
                            missing += 1
                            departed.clear()
                            last = None
                    if last is not None:
                        for dest, t in departed.items():
                            rows.append(
                                dict(
                                    person=person,
                                    current=last,
                                    destination=dest,
                                    returned=int(cell == dest),
                                    elapsed=np.log1p(time - t),
                                    visits=visits[dest],
                                    daytime=np.sin(2 * np.pi * time / 86400),
                                    interval=r.time - time,
                                    holdout=r.time >= 86400 * self.holdout_day,
                                )
                            )
                    if cell != last:
                        if last is not None:
                            departed[last] = r.time
                        unfamiliar += int(cell not in visits)
                        departed.pop(cell, None)
                        visits[cell] = visits.get(cell, 0) + 1
                    time = r.time
                    last = cell

            def fit(terms):
                return glm(
                    rows,
                    "returned",
                    "@person @current @destination @current*@destination " + terms,
                    "binary",
                    ridge=0.1,
                )

            require(any(r["holdout"] for r in rows), "Need future return opportunities")
            return dict(
                width=width,
                gap=gap,
                unobserved=missing,
                first_visits=unfamiliar,
                opportunities=len(rows),
                first_order=fit("interval"),
                semi_markov=fit("interval elapsed visits daytime"),
            )

        return dict(sensitivity=[analyze(w, g) for w, g in product(self.widths, self.maximum_gaps)])


class Item(Record):
    customer: Label | None
    invoice: Label
    InvoiceDate: Label
    product: Label
    price: Nonnegative
    quantity: int


class Purchases(Record):
    """ISO dates. Start risk after the first observed purchase, censor at the last observation date."""

    items: list[Item] = Field(min_length=1)
    cutoff: Label
    end: Label
    wholesale: int = Field(ge=1)

    def run(self):
        end = datetime.fromisoformat(self.end).date()
        cut = datetime.fromisoformat(self.cutoff).date()
        require(cut <= end, "Invalid cutoff")
        valid = []
        missing = cancelled = 0
        for r in self.items:
            if r.customer is None:
                missing += 1
            if r.invoice.upper().startswith("C") or r.quantity <= 0:
                cancelled += 1
            elif r.customer is not None:
                valid.append(r)
        invoices = []
        for (person, k), rs in groups(valid, lambda r: (r.customer, r.invoice)).items():
            dates = {datetime.fromisoformat(r.InvoiceDate).date() for r in rs}
            require(len(dates) == 1 and max(dates) <= end, "Check invoice dates")
            invoices.append(
                (person, dates.pop(), sum(r.quantity for r in rs), sum(r.price * r.quantity for r in rs))
            )

        def estimate(data):
            rows = []
            for person, rs in groups(data, lambda r: r[0]).items():
                dates = groups(rs, lambda r: r[1])
                last = min(dates)
                frequency = len(dates[last])
                t = last + timedelta(days=1)
                while t <= end:
                    season = 2 * np.pi * t.timetuple().tm_yday / 365.25
                    rows.append(
                        dict(
                            person=person,
                            recency=np.log((t - last).days),
                            frequency=np.log1p(frequency),
                            sin=np.sin(season),
                            cos=np.cos(season),
                            purchased=int(t in dates),
                            holdout=t >= cut,
                        )
                    )
                    if t in dates:
                        last = t
                        frequency += len(dates[t])
                    t += timedelta(days=1)
            if not rows or not any(not r["holdout"] for r in rows):
                return None
            return dict(
                invoices=len(data),
                gross=sum(r[3] for r in data),
                calendar=glm(rows, "purchased", "sin cos", "binary", ridge=0.1),
                hazard=glm(rows, "purchased", "recency frequency sin cos @person", "binary", ridge=0.1),
            )

        return dict(
            missing_customer_lines=missing,
            cancelled_lines=cancelled,
            all=estimate(invoices),
            retail=estimate([r for r in invoices if r[2] < self.wholesale]),
            wholesale=estimate([r for r in invoices if r[2] >= self.wholesale]),
        )


METHODS = {
    "D13": (
        Unlock,
        lambda: dict(
            window=60000,
            screens=[
                dict(
                    participant=str(i),
                    timestamp=t * 90000,
                    screen_status=3 if t % 2 else 1,
                    locked=t % 2 == 0,
                    asleep=int(t < 4),
                )
                for i, t in product(range(3), range(12))
            ],
            notifications=[
                dict(participant=str(i), timestamp=t * 90000 + 35000, package_category="social", survey=t == 4)
                for i, t in product(range(3), (2, 4, 8))
            ],
        ),
    ),
    "D14": (
        Return,
        lambda: dict(
            holdout_day=3,
            widths=[5, 10],
            maximum_gaps=[10000, 15000],
            visits=[dict(person="p", time=t * 7200, x=12 * (t % 3), y=t % 2) for t in range(60)],
        ),
    ),
    "D15": (
        Purchases,
        lambda: dict(
            cutoff="2025-02-01",
            end="2025-02-28",
            wholesale=50,
            items=[
                dict(
                    customer=str(i),
                    invoice=str(t),
                    product="a",
                    InvoiceDate=str((datetime(2025, 1, 1) + timedelta(days=t * (3 + i))).date()),
                    price=1,
                    quantity=1 if i else 60,
                )
                for i, t in product(range(5), range(8))
            ],
        ),
    ),
}
