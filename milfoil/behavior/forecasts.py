"""Inputs for the same forecasts evaluated by the four lens modules."""

from pydantic import Field

from formalgen.phenomena import behavior, causation, learning, renewal
from .common import Count, Nonnegative, Positive, Prob, Record


class Response(Record):
    if_present: Prob
    if_absent: Prob


class Rates(Response):
    opportunity: Prob


class Peer(Record):
    before: Rates
    after: Rates


class Transfer(Record):
    before: Rates
    opportunity: Prob
    state: Prob
    peers: list[Peer] = Field(min_length=1)

    def run(self):
        pairs = [(r.before.model_dump(), r.after.model_dump()) for r in self.peers]
        return behavior.transfer_response(self.before.model_dump(), self.opportunity, self.state, pairs)


class Intentions(Record):
    intention: Prob
    responses: list[Response]

    def run(self):
        return behavior.follow_through(self.intention, [(r.if_present, r.if_absent) for r in self.responses])


class Update(Record):
    gap: float
    move: float
    restart: bool = False


class Adjustment(Record):
    """Early history for the focal learner first, then any peers. Reset at breaks in each history."""

    histories: list[list[Update]] = Field(min_length=1)
    gap: float
    previous_gap: float
    previous_move: float

    def run(self):
        histories = []
        for rows in self.histories:
            history = []
            last = (0, 0)
            for row in rows:
                if row.restart:
                    last = (0, 0)
                history.append((row.gap, row.move, *last))
                last = row.gap, row.move
            histories.append(history)
        fit = learning.fit_updates(histories)[0]
        return dict(**fit, move=learning.next_move(self.gap, self.previous_gap, self.previous_move, **fit))


class Interval(Record):
    end: Positive
    risk: Nonnegative
    events: Count


class Ages(Record):
    intervals: list[Interval] = Field(min_length=1)

    def run(self):
        return renewal.age_forecast([0, *(r.end for r in self.intervals)], [(r.risk, r.events) for r in self.intervals])


class Stratum(Record):
    takers: Positive
    takers_mean: float
    others: Positive
    others_mean: float


class Sensitivity(Record):
    strata: list[Stratum] = Field(min_length=1)
    reference: float

    def run(self):
        return causation.selection_sensitivity(
            [(r.takers, r.takers_mean, r.others, r.others_mean) for r in self.strata], self.reference
        )


def transfer():
    base = dict(opportunity=.8, if_present=.7, if_absent=.2)
    return dict(before=base, opportunity=.7, state=.4, peers=[
        dict(before=base, after=dict(opportunity=.6, if_present=.8, if_absent=.3)),
        dict(before=base, after=dict(opportunity=.75, if_present=.72, if_absent=.2)),
    ])


MODELS = {
    "transfer_response": (
        Transfer,
        "Regress each change in log odds on the change in opportunity, shrink the slope by 20% and mix by current state.",
        "Requires current peer observations and interior peer response rates. Tested on commuting only.",
        ("I02", "M15"), transfer,
    ),
    "follow_through": (
        Intentions,
        "Project the intended share onto the range of action forecasts from at least two comparable studies.",
        "Supply one rate pair per independent study of the same action. Falls back to intention on disagreement or sparse evidence. "
        "The range describes the supplied studies. The expanded comparison found no clear gain from using median rates.",
        ("I09",), lambda: dict(intention=.7, responses=[dict(if_present=p, if_absent=.1) for p in (.5, .6)]),
    ),
    "next_move": (
        Adjustment,
        "Fit a regularized linear response to gap, surprise times gap, previous gap and previous move using early histories.",
        "Give the focal learner first. Use only observed history. Reset both lags to zero at a break. "
        "The signed move can overshoot and is not a probability.",
        ("P01", "M15"), lambda: dict(histories=[[dict(gap=g, move=m) for g, m in ((.5, .2), (-.2, -.1), (.3, .15))]],
                                     gap=.4, previous_gap=.3, previous_move=.15),
    ),
    "age_forecast": (
        Ages,
        "Weight the observed event fraction by events / (events + 5), splitting the rest between local exposure and a Weibull fit. "
        "The adjusted estimate uses nearby observed and expected event counts in interior spans.",
        "Start at age zero. Supply increasing interval ends and comparable risk sets, accounting for censoring. Tested on first events.",
        ("M13",), lambda: dict(intervals=[dict(end=t, risk=n, events=e) for t, n, e in ((1, 100, 8), (2, 92, 12), (4, 80, 20))]),
    ),
    "selection_sensitivity": (
        Sensitivity,
        "Repeat the adjustment for baseline selection once and average with an external effect in the same units. "
        "The bounded scenario limits the second correction to movement toward zero before averaging.",
        "Sensitivity scenario only. Residual selection is assumed. The scenario performed worse than the two-group forecast.",
        ("M14",), lambda: dict(strata=[dict(takers=n, takers_mean=y, others=100-n, others_mean=z)
                                       for n, y, z in ((80, .5, .4), (20, .9, .8))], reference=.05),
    ),
}
