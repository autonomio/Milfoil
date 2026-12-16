"""Prediction errors, habit traces, skill acquisition and degradation tests."""

from itertools import product
import numpy as np
from pydantic import Field
from .common import (
    Bit,
    Count,
    Label,
    Nonnegative,
    Positive,
    Prob,
    Record,
    groups,
    ratio,
    require,
    optimize,
    score,
)
from .regression import glm, Equation as E
from .panels import panel, binary


class Action(Record):
    person: Label
    context: Label
    available: list[Label] = Field(min_length=2)
    chosen: Label
    reward: float
    holdout: bool = False


class Reward(Action):
    urge: float
    reward: float = Field(ge=-10, le=10)
    potential: dict[Label, float]


def history(rows, models, signed=False, rng=None):
    """Use only previously available outcomes. Traces decay once per context visit."""
    from scipy.special import log_softmax

    train = np.array([not r.holdout for r in rows])
    require(any(train), "Need training decisions")
    actions = sorted({k for r in rows for k in r.available})
    for rs in groups(rows, lambda r: r.person).values():
        require(all(a.holdout <= b.holdout for a, b in zip(rs, rs[1:])), "Hold out a suffix per person")
    for r in rows:
        require(len(set(r.available)) == len(r.available) and r.chosen in r.available, "Choose an available action")
        if signed:
            require(
                set(r.available) == r.potential.keys() and all(abs(v) <= 10 for v in r.potential.values()),
                "Use a signed potential reward per offered action",
            )
    indices = [[actions.index(k) for k in r.available] for r in rows]

    def path(v, simulate=False):
        alpha, beta, eta, weight, sticky, surprise, trend = v
        states = {}
        logits = np.full((len(rows), len(actions)), -np.inf)
        choice = []
        generated = []
        from scipy.special import softmax

        for i, r in enumerate(rows):
            key = r.person, r.context
            if key not in states:
                states[key] = (np.zeros(len(actions)), np.zeros(len(actions)), None, 0)
            q, h, last, t = states[key]
            z = beta * q + weight * h
            if last is not None:
                z[last] += sticky
            z[0] += trend * t
            logits[i, indices[i]] = z[indices[i]]
            a = int(rng.choice(len(actions), p=softmax(logits[i]))) if simulate else actions.index(r.chosen)
            choice.append(a)
            y = r.potential[actions[a]] if simulate else r.reward
            if simulate:
                generated.append(r.model_copy(update={"chosen": actions[a], "reward": y}))
            delta = (y / 10 if signed else y) - q[a]
            q[a] += min(1.0, alpha + surprise * abs(delta)) * delta
            h *= 1 - eta
            h[a] += eta
            states[key] = q, h, a, t + 1
        lp = log_softmax(logits, axis=1)
        return -lp[np.arange(len(rows)), choice], np.exp(lp), generated

    out = {}
    for name, ids in models.items():

        def expand(params):
            v = np.zeros(7)
            v[ids] = params
            return v

        limits = [(0, 1), (0, 30), (0, 1), (-10, 10), (-10, 10), (0, 1), (-1, 1)]
        x, fit = optimize(
            lambda u: path(expand(u))[0][train].mean(),
            [np.array([a, 1, a, 1, 0, 0.1, 0])[ids] for a in (0.2, 0.7)],
            [limits[i] for i in ids],
        )
        loss, p, _ = path(expand(x))
        out[name] = dict(
            parameters=x, fit=fit, probabilities=p, holdout_loss=loss[~train].mean() if any(~train) else None
        )
    if rng is not None:
        simulated = path([0.4, 3, 0, 0, 0, 0, 0], True)[2]
        recovery = history(simulated, {"reward": [0, 1]}, True)["fits"]["reward"]
        out["reward"]["recovery"] = dict(true=[0.4, 3], fitted=recovery["parameters"])
    return dict(actions=actions, fits=out)


class Surprise(Record):
    rows: list[Reward] = Field(min_length=1)
    seed: Count = 42

    def run(self):
        return history(
            self.rows,
            dict(reward=[0, 1], surprise=[0, 1, 5], repetition=[2, 3], time=[6]),
            True,
            np.random.default_rng(self.seed),
        )


class Habit(Record):
    rows: list[Action] = Field(min_length=1)

    def run(self):
        return history(
            self.rows,
            dict(reward=[0, 1], trace=[2, 3], stickiness=[4], reward_sticky=[0, 1, 4], combined=[0, 1, 2, 3]),
        )


class Card(Record):
    subj: Label
    blk: Count
    trl: Count
    frcA: int = Field(ge=0)
    frcB: int = Field(ge=0)
    ch: int = Field(ge=-1)
    rw: float | None
    cond: Label
    holdout: bool = False


class Rejection(Record):
    """Use card identifiers for ch, not side. Missing choices do not update either card."""

    rows: list[Card] = Field(min_length=1)
    alpha: Prob = 0.3
    decay: Prob = 0.6

    def run(self):
        trials = []
        cards = sorted({k for r in self.rows for k in (r.frcA, r.frcB)})
        missing = 0
        for rs in groups(self.rows, lambda r: (r.subj, r.blk)).values():
            require(all(a.trl < b.trl and a.holdout <= b.holdout for a, b in zip(rs, rs[1:])), "Order each block")
            q = dict.fromkeys(cards, 0.0)
            h = q.copy()
            seen = set()
            for r in rs:
                a, b = r.frcA, r.frcB
                require(a != b and r.ch in (a, b, -1), "Invalid card offer or choice")
                if r.ch == -1:
                    missing += 1
                    continue
                require(r.rw is not None, "Need observed feedback")
                if not r.holdout or a in seen or b in seen:
                    trials.append(
                        dict(
                            person=r.subj,
                            left=int(r.ch == a),
                            value=q[a] - q[b],
                            reject=h[a] - h[b],
                            cond=r.cond,
                            holdout=r.holdout,
                            **{f"card{i}": int(a == c) - int(b == c) for i, c in enumerate(cards[1:])},
                        )
                    )
                q[r.ch] += self.alpha * (r.rw - q[r.ch])
                for c in cards:
                    h[c] *= self.decay
                h[b if r.ch == a else a] += 1
                seen.update((a, b))
        terms = "value cond value*cond @person " + " ".join(f"card{i}" for i in range(len(cards) - 1))
        return dict(
            missing=missing,
            cards=cards,
            chosen_only=glm(trials, "left", terms, "binary", ridge=0.1),
            rejection=glm(trials, "left", terms + " reject reject*cond", "binary", ridge=0.1),
        )


class Quality(Record):
    initial: Prob
    practice: list[Prob]
    unaided: Prob
    feedback: Bit
    holdout: bool = False


class Proficiency(Record):
    rows: list[Quality] = Field(min_length=1)

    def run(self):
        y = np.array([r.unaided for r in self.rows])
        train = np.array([not r.holdout for r in self.rows])
        require(any(train) and any(~train), "Need training and held-out unaided trials")

        def fit(name):
            from scipy.special import expit

            def predict(v):
                def outcome(r):
                    q = np.array(r.practice)
                    if name == "equal":
                        change = 1.0
                    elif name == "threshold":
                        change = np.maximum(0, q - v[1])
                    else:
                        change = expit(v[2] * (q - v[1]))
                    return 1 - (1 - r.initial) * np.prod(1 - v[0] * np.ones_like(q) * change)

                return np.array([outcome(r) for r in self.rows])

            d = {"equal": 1, "threshold": 2, "smooth": 3}[name]
            v, info = optimize(
                lambda x: np.mean((y - predict(x))[train] ** 2),
                [[0.3, t, 4][:d] for t in (0.15, 0.45, 0.75)],
                [(0, 1), (0, 1), (0, 40)][:d],
            )
            return dict(parameters=v, fit=info, heldout=score(y[~train], predict(v)[~train]))

        return dict(
            equal=fit("equal"),
            threshold=fit("threshold"),
            smooth=fit("smooth"),
            matched=[
                dict(feedback=a, repetitions=n, mean=np.mean([r.unaided for r in rs]))
                for (a, n), rs in groups(self.rows, lambda r: (r.feedback, len(r.practice))).items()
            ],
        )


class Pass(Record):
    person: Label
    difficulty: float
    correct: Bit
    graduated: Bit
    transfer: bool
    minutes: Positive


class Mastery(Record):
    rows: list[Pass] = Field(min_length=1)
    lower: float
    upper: float
    target: Prob
    initial: float = 0.0
    gain: Positive = 0.25

    def run(self):
        from scipy.special import expit, logit

        require(self.lower <= self.upper and 0 < self.target < 1, "Invalid agreed range or target")
        paths = []
        test = []
        for k, rs in groups(self.rows, lambda r: r.person).items():
            require(
                all(a.graduated == b.graduated and a.transfer <= b.transfer for a, b in zip(rs, rs[1:])),
                "Maintain assigned curriculum and reserve transfer",
            )
            ability = self.initial
            for r in rs:
                p = expit(ability - r.difficulty)
                choice = np.clip(ability - logit(self.target), self.lower, self.upper)
                paths.append(dict(person=k, prior=ability, p=p, recommended=choice))
                if not r.transfer:
                    ability += self.gain * (r.correct - p)
                else:
                    test.append((r, p))
        return dict(
            sequence=paths,
            transfer=[
                dict(
                    graduated=a,
                    practice_minutes=sum(r.minutes for r in self.rows if r.graduated == a and not r.transfer),
                    prediction=score([r.correct for r, p in rows], np.array([p for r, p in rows])),
                )
                for a, rows in groups(test, lambda v: v[0].graduated).items()
            ],
        )


class LearningRow(Record):
    person: Label
    dose: Nonnegative
    test: Bit
    changed: Bit
    exposure: Positive
    responses: Count
    acted: Count
    outcome_act: Count
    omitted: Count
    outcome_omit: Count


class Degradation(Record):
    rows: list[LearningRow] = Field(min_length=1)

    def run(self):
        require(
            all(r.outcome_act <= r.acted and r.outcome_omit <= r.omitted for r in self.rows),
            "Outcome counts exceed opportunities",
        )
        return dict(
            contingency=[
                ratio(r.outcome_act, r.acted) - ratio(r.outcome_omit, r.omitted) if r.acted and r.omitted else None
                for r in self.rows
            ],
            responses=glm(
                [r.model_dump() for r in self.rows],
                "responses",
                "dose changed test dose*changed dose*test changed*test dose*changed*test",
                "poisson",
                exposure="exposure",
            ),
        )


def residual(rows, fits):
    return dict(
        never_pursued=[
            p
            for p, rs in groups(rows, lambda r: r["person"]).items()
            if any(r["devalued"] for r in rs) and all(not r["responses"] for r in rs if r["devalued"])
        ]
    )


def threshold(rows, fits):
    out = []
    for z, rs in groups(rows, lambda r: r["after"]).items():
        m = glm(rs, "long", "duration", "binary", ridge=0.01)
        b = m["coefficients"]
        out.append(
            dict(
                after=z,
                mean=np.mean([r["duration"] for r in rs]),
                median=np.median([r["duration"] for r in rs]),
                halfway=ratio(-b["intercept"], b["duration"]),
            )
        )
    return dict(durations=out)


def actions(signed):
    rng = np.random.default_rng(42)
    rows = []
    for t in range(34):
        a, b = rng.integers(2, size=2)
        r = dict(
            person="one",
            context="a",
            available=["left", "right"],
            chosen=("left", "right")[a],
            reward=int(b),
            holdout=t >= 25,
        )
        if signed:
            r.update(urge=t % 3, reward=int(10 * (2 * b - 1)), potential=dict(left=-10, right=10))
        rows.append(r)
    return dict(rows=rows)


def cards():
    return dict(
        rows=[
            dict(
                subj=str(i),
                blk=i,
                trl=t,
                frcA=t % 4,
                frcB=(t + 1) % 4,
                ch=-1 if t == 2 else (t + t % 3 % 2) % 4,
                rw=t % 2,
                cond=str(i % 2),
                holdout=t >= 12,
            )
            for i, t in product(range(4), range(18))
        ]
    )


METHODS = {
    "P01": (Surprise, lambda: actions(True)),
    "Q06": (Habit, lambda: actions(False)),
    "Q05": (Rejection, cards),
    "Q07": (
        Degradation,
        lambda: dict(
            rows=[
                dict(
                    person=str(i),
                    dose=i % 3,
                    test=t,
                    changed=c,
                    exposure=10,
                    responses=3 + i % 2 + t - c,
                    acted=5,
                    omitted=5,
                    outcome_act=4 - c,
                    outcome_omit=2 + c,
                )
                for i, t, c in product(range(9), range(2), range(2))
            ]
        ),
    ),
    "Q08": panel(
        "Q08",
        "Count responses during a fixed test. Measure value before and after the change.",
        dict(dose=Nonnegative, devalued=Bit, before=float, after=float, responses=Count, exposure=Positive),
        dict(
            count=E("responses", "dose devalued dose*devalued @person", "poisson", exposure="exposure"),
            liking=E(
                "responses", "dose devalued dose*devalued after change @person", "poisson", exposure="exposure"
            ),
            diagnostic=E("change", "devalued dose"),
        ),
        "devalued",
        lambda r: dict(change=r["after"] - r["before"]),
        extra=residual,
    ),
    "W09": (
        Proficiency,
        lambda: dict(
            rows=[
                dict(
                    initial=0.1,
                    practice=[i / 20] * 4,
                    unaided=0.1 + 0.8 * i / 20,
                    feedback=i % 2,
                    holdout=i % 4 == 0,
                )
                for i in range(20)
            ]
        ),
    ),
    "W10": (
        Mastery,
        lambda: dict(
            lower=-1,
            upper=2,
            target=0.75,
            rows=[
                dict(
                    person=str(i),
                    difficulty=t / 10 if i % 2 else 0.0,
                    correct=int(t % 3 != 1),
                    graduated=i % 2,
                    minutes=1,
                    transfer=t >= 8,
                )
                for i, t in product(range(4), range(10))
            ],
        ),
    ),
    "B19": panel(
        "B19",
        "Independent duration measurements before and after instruction.",
        dict(after=Bit, duration=Positive, long=Bit),
        dict(
            discrimination=binary("long", "duration after after*duration @person"),
            duration=E("duration", "after @person"),
        ),
        "after",
        extra=threshold,
    ),
}
