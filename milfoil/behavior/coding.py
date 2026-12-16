"""Paired coding, independent samples and synthesis restricted to compatible outcomes."""

from itertools import product, combinations
from typing import Literal
import numpy as np
from pydantic import Field
from .common import Bit, Count, Label, Nonnegative, Positive, Record, groups, ratio, require, score
from .regression import glm
from .followup import agreement


def paired(pairs):
    valid = [(x, y) for x, y in pairs if x is not None and y is not None]
    if not valid:
        return dict(n=0)
    x, y = np.array(valid).T
    same = np.mean(x == y)
    chance = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return dict(n=len(x), agreement=same, kappa=ratio(same - chance, 1 - chance))


class Technique(Record):
    arm: Label
    planned: dict[Label, Bit | None]
    delivered: dict[Label, Bit | None]
    second: dict[Label, Bit | None] = Field(default_factory=dict)
    difference: float


class Components(Record):
    arms: list[Technique] = Field(min_length=1)

    def run(self):
        names = sorted({k for r in self.arms for k in r.planned.keys() | r.delivered.keys()})
        require(
            names and len(self.arms) == len({r.arm for r in self.arms}), "Supply unique arms and coded techniques"
        )

        def analyze(which):
            matrix = [[getattr(r, which).get(k) for k in names] for r in self.arms]
            ids = [i for i, row in enumerate(matrix) if None not in row]
            x = np.array([matrix[i] for i in ids])
            rank = np.linalg.matrix_rank(x) if ids else 0
            beta = None
            if rank == len(names):
                beta = np.linalg.lstsq(x, [self.arms[i].difference for i in ids], rcond=None)[0]
            return dict(
                matrix=matrix,
                complete=ids,
                rank=rank,
                identified=rank == len(names),
                coefficients=beta,
                coincident=[
                    [names[a], names[b]]
                    for a, b in combinations(range(len(names)), 2)
                    if ids and np.all(x[:, a] == x[:, b])
                ],
            )

        return dict(
            columns=names,
            rows=[r.arm for r in self.arms],
            planned=analyze("planned"),
            delivered=analyze("delivered"),
            independent={k: paired([(r.planned.get(k), r.second.get(k)) for r in self.arms]) for k in names},
        )


class Effect(Record):
    study: Label
    endpoint: Label
    comparator: Label
    clock: Label
    effect: float
    se: Positive


def synthesis(rows):
    """Normal random effects with Paule–Mandel moment estimate. Independent studies in each cell."""
    from scipy.optimize import brentq

    require(len(rows) == len({r.study for r in rows}), "Supply one independent contrast per study in each cell")
    y = np.array([r.effect for r in rows])
    v = np.array([r.se**2 for r in rows])

    def excess(t):
        w = 1 / (v + t)
        return w @ (y - np.average(y, weights=w)) ** 2 - (len(y) - 1)

    t = 0.0 if excess(0) <= 1.0e-10 else brentq(excess, 0, 1 + sum((y - y.mean()) ** 2))
    w = 1 / (v + t)
    mu = np.average(y, weights=w)
    return dict(
        n=len(rows),
        mean=mu,
        se=np.sqrt(1 / w.sum()),
        tau2=t,
        shrunk={r.study: mu + t * (r.effect - mu) / (t + r.se**2) for r in rows},
    )


def cells(rows):
    return groups(rows, lambda r: (r.endpoint, r.clock, r.comparator))


class Trial(Effect):
    setting: Label
    behavior: Label
    population: Label
    intervention: Label
    description: Label


class Validation(Record):
    first: Label
    second: Label
    match: Bit


class Ontology(Record):
    """Edges go from specific class to parent. Query with one ancestor per matching dimension."""

    version: Label
    edges: list[list[Label]]
    contrasts: list[Trial] = Field(min_length=1)
    query: dict[Literal["behavior", "population", "intervention", "setting"], Label]
    hold_setting: Label
    review: list[Validation]

    def run(self):
        import networkx as nx

        require(all(len(e) == 2 for e in self.edges) and self.query, "Specify class pairs and matching criteria")
        graph = nx.DiGraph()
        graph.add_edges_from(self.edges)
        require(nx.is_directed_acyclic_graph(graph), "Subclass graph must be acyclic")

        def matches(r):
            return all(
                getattr(r, k) == v or (getattr(r, k) in graph and v in nx.descendants(graph, getattr(r, k)))
                for k, v in self.query.items()
            )

        candidates = [r for r in self.contrasts if matches(r)]
        selected = {r.study for r in candidates}
        comparisons = []
        for (endpoint, time, comp), rs in cells(candidates).items():
            train = [r for r in rs if r.setting != self.hold_setting]
            if not train:
                continue
            base = synthesis(train)
            y = [r.effect for r in rs if r.setting == self.hold_setting]
            comparisons.append(
                dict(
                    endpoint=endpoint,
                    clock=time,
                    comparator=comp,
                    fit=base,
                    heldout=score(y, np.full(len(y), base["mean"])),
                )
            )
        return dict(
            version=self.version,
            matches=sorted(selected),
            comparisons=comparisons,
            coding=paired([(v.match, int(v.first in selected and v.second in selected)) for v in self.review]),
        )


class Prosocial(Effect):
    independent: Bit
    blinded: Bit
    expectations_matched: Bit
    equal_contact: Bit


class Endpoints(Record):
    rows: list[Prosocial] = Field(min_length=1)

    def run(self):
        def combine(rs):
            return synthesis(rs) if rs else None

        return dict(
            comparisons=[
                dict(
                    endpoint=k,
                    clock=t,
                    comparator=c,
                    all=synthesis(rs),
                    credible=combine([r for r in rs if r.expectations_matched and r.equal_contact]),
                    independent=combine([r for r in rs if r.independent and r.blinded]),
                )
                for (k, t, c), rs in cells(self.rows).items()
            ]
        )


class Coding(Record):
    coder: Label
    features: dict[Label, Bit | None]


class Account(Record):
    speaker: Label
    codes: list[Coding] = Field(min_length=1)
    corrected: dict[Label, Bit | None] = Field(default_factory=dict)
    account: str = ""


class Episode(Account):
    practice: Label
    interpretation: Label
    blinded: bool
    redacted: bool
    holdout: bool = False


def encode(rows):
    labels = sorted({k for r in rows for c in r.codes for k in c.features})
    require(
        labels and all(len(r.codes) == len({c.coder for c in r.codes}) for r in rows), "Supply independent coders"
    )
    reliability = {}
    values = []
    for i, k in enumerate(labels):
        reliability[k] = dict(
            independent=paired(
                [(a.features.get(k), b.features.get(k)) for r in rows for a, b in combinations(r.codes, 2)]
            ),
            corrected=paired([(a.features.get(k), r.corrected.get(k)) for r in rows for a in r.codes]),
        )
    for r in rows:
        v = {}
        for i, k in enumerate(labels):
            obs = [a.features[k] for a in r.codes if a.features.get(k) is not None]
            v[f"x{i}"] = np.mean(obs) if obs else None
        values.append(v)
    return labels, reliability, values


class Blind(Record):
    rows: list[Episode] = Field(min_length=1)

    def run(self):
        require(
            all(r.blinded and r.redacted for r in self.rows), "Classification requires blinded, redacted coding"
        )
        train = {r.speaker for r in self.rows if not r.holdout}
        test = {r.speaker for r in self.rows if r.holdout}
        require(test and not train & test, "Hold out entire speakers")
        labels, reliability, features = encode(self.rows)
        summary = {}
        for k in labels:
            rows = [
                dict(
                    person=r.speaker,
                    coder=c.coder,
                    practice=r.practice,
                    present=c.features.get(k),
                    holdout=r.holdout,
                )
                for r in self.rows
                for c in r.codes
            ]
            summary[k] = glm(rows, "present", "practice @person @coder", "binary", ridge=0.1)
        rows = [
            dict(person=r.speaker, practice=r.practice, holdout=r.holdout, **v)
            for r, v in zip(self.rows, features)
            if None not in v.values()
        ]
        require(any(r["holdout"] for r in rows), "No complete held-out feature vectors")
        fit = glm(rows, "practice", " ".join(features[0]), "multinomial", ridge=0.1)
        return dict(
            labels=labels,
            agreement=reliability,
            prevalence=summary,
            classification=fit,
            omitted=len(self.rows) - len(rows),
        )


class Experience(Account):
    tradition: Label
    appraisal: float
    distress: float
    support: Bit
    duration: Nonnegative
    impaired: Bit
    holdout: bool = False


class Difficulty(Record):
    rows: list[Experience] = Field(min_length=1)

    def run(self):
        labels, reliability, features = encode(self.rows)
        rows = [
            dict(r.model_dump(), person=r.speaker, severity=r.distress + r.appraisal, **v)
            for r, v in zip(self.rows, features)
            if None not in v.values()
        ]

        def fit(terms):
            return glm(rows, "impaired", terms + " @tradition @person support duration", "binary", ridge=0.1)

        return dict(
            labels=labels,
            agreement=reliability,
            unclassified=len(self.rows) - len(rows),
            combined=fit("severity"),
            separate=fit("appraisal distress " + " ".join(features[0])),
        )


class Sequence(Record):
    person: Label
    occasion: Count
    result: Literal["correct", "reset", "uncaught"]
    duration: Positive
    attention: float
    holdout: bool = False


class Counting(Record):
    rows: list[Sequence] = Field(min_length=1)

    def run(self):
        data = [r.model_dump() for r in self.rows]
        tasks = []
        for (person, t), rs in groups(self.rows, lambda r: (r.person, r.occasion)).items():
            require(len({(r.attention, r.holdout) for r in rs}) == 1, "One external score and split per occasion")
            errors = [r for r in rs if r.result != "correct"]
            tasks.append(
                dict(
                    person=person,
                    occasion=t,
                    attention=rs[0].attention,
                    holdout=rs[0].holdout,
                    speed=len(rs) / sum(r.duration for r in rs),
                    accuracy=1 - len(errors) / len(rs),
                    error=len(errors) / len(rs),
                    reset=ratio(sum(r.result == "reset" for r in errors), len(errors)),
                )
            )

        def retest(k):
            pairs = (
                [
                    (a[k], b[k])
                    for rs in groups(tasks, lambda r: r["person"]).values()
                    for a, b in [sorted(rs, key=lambda r: r["occasion"])[:2]]
                    if None not in (a[k], b[k])
                ]
                if all(len(rs) >= 2 for rs in groups(tasks, lambda r: r["person"]).values())
                else []
            )
            return agreement(*zip(*pairs)) if pairs else None

        complete = [r for r in tasks if r["reset"] is not None]
        return dict(
            outcomes=glm(data, "result", "duration occasion @person", "multinomial", ridge=0.1),
            occasions=tasks,
            retest={k: retest(k) for k in ("accuracy", "reset")},
            baseline=glm(complete, "attention", "speed accuracy"),
            full=glm(complete, "attention", "speed accuracy reset"),
        )


class Power(Record):
    monk: Label
    interval: Count
    band: Label
    electrode: Label
    power: Positive
    holdout: bool = False


class Spectra(Record):
    rows: list[Power] = Field(min_length=1)
    regions: dict[Label, list[Label]]

    def run(self):
        from scipy.special import ndtr

        require(
            not {r.monk for r in self.rows if r.holdout} & {r.monk for r in self.rows if not r.holdout},
            "Hold out complete participants",
        )
        measures = []
        bands = sorted({r.band for r in self.rows})
        require(len(bands) >= 2, "At least two bands needed")
        for (m, t, e), rs in groups(self.rows, lambda r: (r.monk, r.interval, r.electrode)).items():
            require(sorted(r.band for r in rs) == bands, "Need one power per band in each interval")
            total = sum(r.power for r in rs)
            for r in rs:
                measures.append(
                    dict(
                        person=m,
                        interval=t,
                        band=r.band,
                        electrode=e,
                        absolute=np.log(r.power),
                        relative=np.log(r.power / total),
                        holdout=r.holdout,
                    )
                )
        tests = []
        for name, electrodes in self.regions.items():
            for omitted in [None] + (electrodes if len(electrodes) > 1 else []):
                for band, y in product(bands, ("absolute", "relative")):
                    rs = [
                        r
                        for r in measures
                        if r["electrode"] in electrodes and r["electrode"] != omitted and r["band"] == band
                    ]
                    trend = glm(rs, y, "interval @person")
                    se = (trend.get("cluster_se") or {}).get("interval")
                    tests.append(
                        dict(
                            region=name,
                            band=band,
                            measure=y,
                            excluded=omitted,
                            p=2 * ndtr(-abs(trend["coefficients"]["interval"] / se)) if se else None,
                            constant=glm(rs, y, "@person"),
                            trend=trend,
                        )
                    )
        for t in tests:
            t["bonferroni"] = min(1, len(tests) * t["p"]) if t["p"] is not None else None
        return dict(tests=tests)


def coding(blind):
    rng = np.random.default_rng(42)
    rows = []
    for i in range(40):
        common = dict(
            speaker=str(i),
            codes=[dict(coder=c, features={k: int(rng.integers(2)) for k in ("body", "shift")}) for c in "ab"],
            corrected={"body": i % 2},
            holdout=i >= 30,
        )
        if blind:
            common.update(practice=str(i % 2), interpretation="report", redacted=True, blinded=True)
        else:
            common.update(
                tradition=str(i % 3),
                appraisal=rng.random(),
                distress=rng.random(),
                support=i // 3 % 2,
                duration=i + 1,
                impaired=i % 2,
            )
        rows.append(common)
    return dict(rows=rows)


def effects(ontology):
    rows = []
    for i in range(9):
        r = dict(study=str(i), endpoint="behavior", clock="day", comparator="active", effect=0.1 * i, se=0.15)
        if ontology:
            r.update(
                setting=str(i % 3),
                behavior="walk",
                intervention="plan",
                population="adult",
                description="Walk to work",
            )
        else:
            r.update(independent=i % 2, blinded=i % 2, equal_contact=1, expectations_matched=i % 3 % 2)
        rows.append(r)
    if ontology:
        return dict(
            version="example",
            edges=[["walk", "activity"]],
            query=dict(behavior="activity"),
            contrasts=rows,
            hold_setting="2",
            review=[dict(first="0", second="1", match=1)],
        )
    return dict(rows=rows)


def counting():
    rng = np.random.default_rng(8)
    return dict(
        rows=[
            dict(
                person=str(i),
                occasion=t,
                duration=rng.random() + 1,
                attention=i % 3 + t,
                holdout=i >= 10,
                result="reset" if j == 0 else str(rng.choice(["correct", "reset", "uncaught"])),
            )
            for i, t, j in product(range(14), range(2), range(6))
        ]
    )


METHODS = {
    "I03": (
        Components,
        lambda: dict(
            arms=[
                dict(
                    arm=str(i),
                    planned=dict(cue=a, plan=b),
                    delivered=dict(cue=a, plan=a),
                    second=dict(cue=a, plan=b),
                    difference=a + 2 * b,
                )
                for i, (a, b) in enumerate(product(range(2), repeat=2))
            ]
        ),
    ),
    "I04": (Ontology, lambda: effects(True)),
    "P17": (Endpoints, lambda: effects(False)),
    "P08": (Blind, lambda: coding(True)),
    "P15": (Difficulty, lambda: coding(False)),
    "P05": (Counting, counting),
    "P13": (
        Spectra,
        lambda: dict(
            regions={"front": ["F1", "F2"]},
            rows=[
                dict(
                    monk=str(i),
                    interval=t,
                    band=b,
                    electrode=e,
                    power=1 + i + t * (1 + (b == "alpha")) + (e == "F2"),
                    holdout=i >= 4,
                )
                for i, t, b, e in product(range(6), range(4), ["alpha", "beta"], ["F1", "F2"])
            ],
        ),
    ),
}
