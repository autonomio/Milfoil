"""Two-stage learning, reward as cue, latent-state inference, and agent recovery."""

import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Prob, Record, groups, require, optimize
from .regression import glm


class Choice(Record):
    person: Label
    first: Bit
    reward: Bit
    common: Bit
    session: Count = 1
    instruction: Bit = 0
    holdout: bool = False


def lagged(rows, lags, instruction=False):
    sample = []
    for rs in groups(rows, lambda r: (r.person, r.session)).values():
        for i, r in enumerate(rs):
            if i < lags:
                continue
            previous = rs[i - 1]
            row = dict(
                person=r.person,
                session=r.session,
                stay=int(r.first == previous.first),
                instruction=r.instruction,
                holdout=r.holdout,
            )
            for k in range(1, lags + 1):
                old = rs[i - k]
                sign = 1 if old.first == previous.first else -1
                row[f"reward{k}"] = sign * (2 * old.reward - 1)
                row[f"common{k}"] = 2 * old.common - 1
            sample.append(row)
    require(sample, "Insufficient within-session history")

    def fit(terms):
        return glm(sample, "stay", terms + " @person", "binary", ridge=0.1)

    terms = ["reward1 common1 reward1*common1"]
    for k in range(2, lags + 1):
        terms.append(f"reward{k} common{k} reward{k}*common{k}")
    results = dict(reward=fit("reward1"), interaction=fit(terms[0]), history=fit(" ".join(terms)))
    if instruction:
        base = terms[0] + " session session*reward1 session*common1 session*reward1*common1"
        results.update(
            practice=fit(base),
            instructed=fit(
                base
                + " instruction instruction*reward1 instruction*common1 instruction*reward1*common1 instruction*session*reward1*common1"
            ),
        )
    return results


class Stay(Record):
    trials: list[Choice] = Field(min_length=1)
    lags: int = Field(default=3, ge=1, le=20)

    def run(self):
        return lagged(self.trials, self.lags)


class Log(Record):
    person: Label
    session: Count
    instruction: Bit
    events: list[str]

    def parse(self):
        # Castro-Rodrigues: up and left are 1, common mapping can reverse across blocks.
        lines = [s.split(" :", 1)[-1].strip() for s in self.events]
        codes = [s for s in lines if s.startswith("trial-")]

        def binary(one, zero):
            return [int(s == one) for s in lines if s in (one, zero)]

        first = binary("triggered Up", "triggered Down")
        state = binary("triggered Left", "triggered Right")
        reward = binary("ons_msReward", "ons_msNoRwrd")
        require(codes and len(codes) == len(first) == len(state) == len(reward), "Incomplete trial events")
        result = []
        for code, a, b, y in zip(codes, first, state, reward):
            parts = code.split("/")
            require(len(parts) > 2 and parts[2].split(":")[-1] in ("0", "1"), "Invalid common mapping")
            common = int(int(a == b) == int(parts[2].split(":")[-1]))
            result.append(
                Choice(
                    person=self.person,
                    session=self.session,
                    instruction=self.instruction,
                    first=a,
                    common=common,
                    reward=y,
                )
            )
        return result


class Sessions(Record):
    logs: list[Log]
    hold_session: Count
    hold_people: list[Label]

    def run(self):
        require(len(self.logs) == len({(r.person, r.session) for r in self.logs}), "Duplicate session")
        rows = [t for r in self.logs for t in r.parse()]

        def fit(people):
            block = [
                r.model_copy(
                    update={"holdout": r.person in self.hold_people if people else r.session >= self.hold_session}
                )
                for r in rows
                if people or r.person not in self.hold_people
            ]
            require(any(r.holdout for r in block), "Missing test observations")
            return lagged(block, 1, True)

        return dict(trials=len(rows), session=fit(False), participants=fit(True))


class TwoStage(Record):
    person: Label
    first: int = Field(ge=1, le=2)
    second: int = Field(ge=1, le=4)
    reward: Bit
    holdout: bool = False
    schedule: list[Prob] = Field(min_length=4, max_length=4)


def hybrid(trials, p, v, rng=None):
    """Match the ts_par7 update order, including the post-update second-stage error."""
    from scipy.special import expit

    alpha, beta, second_alpha, second_beta, pi, w, eligibility = v
    q1 = [0.0, 0.0]
    q2 = [0.0] * 4
    prev = 0
    generated = []
    logits = []
    responses = []
    for r in trials:
        plan = (2 * p - 1) * (max(q2[2:]) - max(q2[:2]))
        first = beta * (w * plan + (1 - w) * (q1[1] - q1[0])) + pi * prev
        if rng is None:
            a = r.first - 1
            b = r.second - 1
            y = r.reward
            state = b // 2
        else:
            a = int(rng.random() < expit(first))
            state = a if rng.random() < p else 1 - a
        second = second_beta * (q2[2 * state + 1] - q2[2 * state])
        if rng is not None:
            b = 2 * state + int(rng.random() < expit(second))
            y = int(rng.random() < r.schedule[b])
            generated.append(r.model_copy(update=dict(first=a + 1, second=b + 1, reward=y)))
        logits.extend((first, second))
        responses.extend((a, b % 2))
        prev = 2 * a - 1
        q1[a] += alpha * (q2[b] - q1[a])
        q2[b] += second_alpha * (y - q2[b])
        q1[a] += eligibility * alpha * (y - q2[b])
    return np.array(logits), np.array(responses), generated


class Hybrid(Record):
    trials: list[TwoStage] = Field(min_length=1)
    common_probability: Prob
    generating: list[float] = Field(min_length=7, max_length=7)
    seed: Count = 7

    def run(self):
        rng = np.random.default_rng(self.seed)
        bounds = [(0, 1), (0, 20), (0, 1), (0, 20), (0, 5), (0, 1), (0, 1)]
        require(
            all(a <= x <= b for x, (a, b) in zip(self.generating, bounds)) and 0.5 < self.common_probability < 1,
            "Invalid generating values or common probability",
        )

        def estimate(rows, drop):
            train = np.repeat([not r.holdout for r in rows], 2)
            require(any(train), "Need training decisions")

            def nll(v, mask=train):
                z, y, _ = hybrid(rows, self.common_probability, v)
                return (np.logaddexp(0, z) - y * z)[mask].sum()

            limits = [(0, 0) if j == drop else bound for j, bound in enumerate(bounds)]
            v, fit = optimize(nll, [[0.4, 2, 0.4, 2, 0.5, 0.5, 0.5]], limits)
            return dict(
                parameters=v, w=v[5], pi=v[4], fit=fit, holdout_loss=nll(v, ~train) if any(~train) else None
            )

        out = {}
        for k, rs in groups(self.trials, lambda r: r.person).items():
            require(all(a.holdout <= b.holdout for a, b in zip(rs, rs[1:])), "Hold out a suffix")
            generated = hybrid(rs, self.common_probability, self.generating, rng)[2]
            recovery = estimate(generated, None)
            out[k] = dict(
                full=estimate(rs, None),
                no_planning=estimate(rs, 5),
                no_stickiness=estimate(rs, 4),
                recovery=dict(w=recovery["w"], pi=recovery["pi"], error=recovery["parameters"] - self.generating),
            )
        return dict(terms=["alpha1", "beta1", "alpha2", "beta2", "pi", "w", "eligibility"], people=out)


class Schedule(Record):
    person: Label
    reward: list[Prob] = Field(min_length=2, max_length=2)
    observed: bool = True
    test: bool = False


class Range(Record):
    low: float
    high: float


def trajectories(schedule, common, rng, agent, coefficient, actual=None):
    """Candidate log odds are a scaled, pre-decision feature. Unobserved opportunities skip learning."""

    states = {}
    rows = []
    choices = []
    for r in schedule:
        if not r.observed:
            continue
        if r.person not in states:
            states[r.person] = ([0.5, 0.5], [0.5, 0.5], 0.0, 0.5, 0.0)
        cached, values, cue, belief, last = states[r.person]
        features = dict(
            random=0.0,
            repeat=last,
            reward=cached[1] - cached[0],
            planning=(2 * common - 1) * (values[1] - values[0]),
            cue=cue,
            inference=2 * belief - 1,
        )
        if actual is None:
            a = int(rng.random() < np.exp(-np.logaddexp(0.0, -coefficient * features[agent])))
            usual = int(rng.random() < common)
        else:
            trial = actual[len(rows)]
            require(
                trial.person == r.person and trial.holdout == r.test and trial.session == 1,
                "Match observations to the observed schedule in order, one session per person",
            )
            a, usual = trial.first, trial.common
        state = a if usual else 1 - a
        y = int(rng.random() < r.reward[state]) if actual is None else trial.reward
        rows.append((features, a, r.test))
        choices.append(Choice(person=r.person, first=a, reward=y, common=usual, holdout=r.test))
        cached[a] += 0.4 * (y - cached[a])
        values[state] += 0.4 * (y - values[state])
        likelihood = 0.8 if state == y else 0.2
        posterior = belief * likelihood / (belief * likelihood + (1 - belief) * (1 - likelihood))
        states[r.person] = (cached, values, 1 if state == y else -1, 0.1 + 0.8 * posterior, 2 * a - 1)
    return rows, choices


def signatures(choices, lags):
    """Held-out probability of repeating the choice k steps back, by feedback."""
    cells = {}
    for rs in groups(choices, lambda r: r.person).values():
        for i, r in enumerate(rs):
            if not r.holdout:
                continue
            for k in range(1, min(lags, i) + 1):
                old = rs[i - k]
                key = f"lag={k},reward={old.reward},common={old.common}"
                cells.setdefault(key, []).append(int(r.first == old.first))
    return {k: np.mean(v) for k, v in cells.items()}


class Recovery(Record):
    schedule: list[Schedule] = Field(min_length=2)
    observations: list[Choice] | None = None
    common: Prob = 0.7
    replicates: int = Field(ge=1, le=1000)
    ranges: list[Range] = Field(min_length=1, max_length=12)
    seed: Count = 42
    lags: int = Field(default=2, ge=1, le=8)

    def run(self):
        from scipy.special import expit
        from scipy.optimize import minimize_scalar

        names = ["random", "repeat", "reward", "cue", "inference", "planning"]
        require(
            all(r.low <= r.high for r in self.ranges) and 0.5 < self.common < 1,
            "Check parameter range and transitions",
        )
        for block in groups(self.schedule, lambda r: r.person).values():
            require(
                all(a.test <= b.test for a, b in zip(block, block[1:])), "Reserve later opportunities for testing"
            )
        rng = np.random.default_rng(self.seed)

        def refit(rows, name):
            x = np.array([v[0][name] for v in rows])
            y = np.array([v[1] for v in rows])
            held = np.array([v[2] for v in rows])
            require(any(held) and any(~held), "Supply fitting and testing trials")

            def loss(b):
                return np.logaddexp(0, b * x) - b * x * y

            b = (
                0
                if name == "random"
                else minimize_scalar(lambda b: loss(b)[~held].sum(), method="bounded", bounds=(-30, 30)).x
            )
            p = expit(b * x)
            info = np.sum((p * (1 - p) * x * x)[~held])
            se = 1 / np.sqrt(info) if info > 0 else None
            return dict(
                coefficient=b,
                se=se,
                heldout=loss(b)[held].mean(),
                predicted=np.mean(p[held]),
                observed=np.mean(y[held]),
            )

        observed = None
        if self.observations is not None:
            require(
                len(self.observations) == sum(r.observed for r in self.schedule),
                "Supply one observation per observed trial",
            )
            data, choices = trajectories(self.schedule, self.common, None, None, None, self.observations)
            observed = dict(
                fits={k: refit(data, k) for k in names},
                lags=lagged(choices, self.lags),
                heldout=signatures(choices, self.lags),
            )

        def investigate(agent, limits):
            wins = dict.fromkeys(names, 0)
            biases = []
            covered = []
            losses = []
            comparisons = {}
            rep = None
            for _ in range(self.replicates):
                true = 0 if agent == "random" else rng.uniform(limits.low, limits.high)
                data, choices = trajectories(self.schedule, self.common, rng, agent, true)
                fits = {k: refit(data, k) for k in names}
                for cell, value in signatures(choices, self.lags).items():
                    comparisons.setdefault(cell, []).append(value)
                own = fits[agent]
                err = own["coefficient"] - true
                if own["se"] is not None:
                    biases.append(err)
                    covered.append(abs(err) <= 1.96 * own["se"])
                wins[min(names, key=lambda k: fits[k]["heldout"])] += 1
                losses.append([fits[k]["heldout"] for k in names])
                if rep is None:
                    rep = dict(fits=fits, lags=lagged(choices, self.lags))
            return dict(
                selection={k: v / self.replicates for k, v in wins.items()},
                bias=np.mean(biases) if biases else None,
                coverage=np.mean(covered) if covered else None,
                identified=len(biases),
                mean_losses=np.mean(losses, axis=0),
                heldout={
                    k: dict(
                        mean=np.mean(v),
                        replicates=len(v),
                        observed=observed["heldout"].get(k) if observed else None,
                    )
                    for k, v in comparisons.items()
                },
                first=rep,
            )

        return dict(
            candidates=names,
            observed=observed,
            by_range=[{k: investigate(k, r) for k in names} for r in self.ranges],
        )


def simulated():
    rng = np.random.default_rng(42)
    return [
        dict(
            person="a",
            first=int(rng.integers(1, 3)),
            second=int(rng.integers(1, 5)),
            reward=int(rng.integers(2)),
            schedule=[0.2, 0.7, 0.8, 0.3],
            holdout=t >= 40,
        )
        for t in range(50)
    ]


def sessions():
    rng = np.random.default_rng(42)
    records = []
    for i in range(5):
        for j in range(3):
            events = []
            for t in range(12):
                events.extend(
                    [
                        f"trial-{t}/r:1/t:1",
                        str(rng.choice(["triggered Up", "triggered Down"])),
                        str(rng.choice(["triggered Left", "triggered Right"])),
                        str(rng.choice(["ons_msReward", "ons_msNoRwrd"])),
                    ]
                )
            records.append(dict(person=str(i), session=j, instruction=int(i % 2 and j >= 1), events=events))
    return dict(logs=records, hold_session=2, hold_people=["4"])


def recovery():
    example = dict(
        replicates=3,
        ranges=[dict(low=1, high=5)],
        schedule=[
            dict(person=str(i), test=t >= 28, observed=t != 4, reward=[0.2, 0.8] if t % 12 < 6 else [0.8, 0.2])
            for i in range(2)
            for t in range(40)
        ],
    )
    schedule = [Schedule(**r) for r in example["schedule"]]
    choices = trajectories(schedule, 0.7, np.random.default_rng(1337), "planning", 4)[1]
    return dict(**example, observations=[r.model_dump() for r in choices])


METHODS = {
    "Q01": (
        Stay,
        lambda: dict(
            trials=[
                dict(
                    person="a",
                    first=r["first"] - 1,
                    reward=r["reward"],
                    common=int(r["first"] - 1 == (r["second"] - 1) // 2),
                    holdout=r["holdout"],
                )
                for r in simulated()
            ]
        ),
    ),
    "Q02": (Sessions, sessions),
    "Q03": (
        Hybrid,
        lambda: dict(trials=simulated(), common_probability=0.7, generating=[0.5, 3, 0.6, 3, 0.4, 0.7, 0.5]),
    ),
    "Q04": (Recovery, recovery),
    "Q17": (Recovery, lambda: dict(recovery(), ranges=[dict(low=0.1, high=0.6), dict(low=3, high=7)])),
}
