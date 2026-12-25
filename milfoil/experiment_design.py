"""Choose measurements from model predictions, independently of solver verdicts."""

from copy import deepcopy
from math import fsum
from sys import float_info, maxsize

from formalgen.discovery import measured_outcome, measurement_design, validate_thresholds
from formalgen.inference import Investigation, distribution, score
from formalgen.policy import replay
from .manifest import MAX_COUNT
from .surface import meets_targets


MAX_DESIGN_CELLS = 100_000


def _name(value):
    return isinstance(value, str) and value.strip()


def _number(value):
    return type(value) in (float, int) and -float_info.max <= value <= float_info.max


def _measurements(rows, label):
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ValueError(f"Supply {label} as an ordered list.")
    results = []
    for row in rows:
        if not isinstance(row, dict) or not {"test", "value"} <= row.keys() <= {"test", "value", "count"}:
            raise ValueError(f"Each entry in {label} needs a test and a value.")
        name, value, count = row["test"], row["value"], row.get("count", 1)
        if not _name(name) or (value is not None and not _number(value)):
            raise ValueError(f"Use named tests and finite measurements or null in {label}.")
        if type(count) is not int or not 1 <= count <= MAX_COUNT:
            raise ValueError(f"Count between 1 and {MAX_COUNT} identical results in {label}.")
        results.append((name, value, count))
    return results


def _validate_policy(policy, prior, check_test, test_count):
    """Check the menu and episode schema before evaluating any of the hypotheses."""
    required = {"validation", "episodes"}
    if not isinstance(policy, dict) or not required <= policy.keys() <= required | {"window"}:
        raise ValueError("Supply validation likelihoods, matched episodes and an optional window.")
    window = policy.get("window")
    if window is not None and (type(window) is not int or not 2 <= window <= maxsize):
        raise ValueError("The policy window must cover at least two completed episodes.")
    validation, episodes = policy["validation"], policy["episodes"]
    if not isinstance(validation, dict) or validation.keys() != prior.keys() or not isinstance(episodes, list):
        raise ValueError("Supply validation laws for the same hypotheses and a list of episodes.")
    labels = distribution(next(iter(validation.values()))).keys()
    for law in validation.values():
        if distribution(law).keys() != labels or not all(law.values()):
            raise ValueError("Use common validation outcomes with full support.")
    seen = set()
    cells = 0
    for episode in episodes:
        if not isinstance(episode, dict) or episode.keys() != {"id", "outcomes", "validation"}:
            raise ValueError("Each episode needs a unique id, matched outcomes and later validation.")
        name, outcomes, actual = episode["id"], episode["outcomes"], episode["validation"]
        if not _name(name) or name in seen:
            raise ValueError("Use a unique id for each independent episode.")
        seen.add(name)
        if not isinstance(outcomes, dict) or not outcomes or (test_count is not None and len(outcomes) != test_count):
            raise ValueError("Match each experiment menu exactly. Use null for missing results.")
        cells += len(outcomes) * len(prior) * len(labels)
        if cells > MAX_DESIGN_CELLS:
            raise ValueError(f"Policy replay exceeds {MAX_DESIGN_CELLS} validation forecast cells.")
        for test, outcome in outcomes.items():
            check_test(test)
            if outcome not in ("below", "at_or_above", None):
                raise ValueError("Use below, at_or_above or null for each matched measurement.")
        if actual is not None and (not _name(actual) or actual not in labels):
            raise ValueError("Use a declared validation outcome or null.")


def recommend(ranking, value, tried):
    """The best test worth running. If it repeats an earlier one, also name the best of those not tried yet."""
    useful = [row["test"] for row in ranking if row[value] > 0]
    advice = dict(next_test=useful[0] if useful else None)
    if advice["next_test"] in tried:
        advice["untried_test"] = next((name for name in useful if name not in tried), None)
    return advice


def _held_out(study, baseline, values, outcomes):
    """Score each reserved test under the same frozen posterior and prior."""
    history = []
    for name, value in values.items():
        forecast = study.estimate(name)["forecast"]
        row = dict(test=name, value=value, outcome=outcomes[name], prior_forecast=baseline[name],
                   forecast=forecast, status="missing")
        if value is not None:
            row.update(status="scored", prior_loss_bits=score(baseline[name], outcomes[name])["surprise_bits"],
                       loss_bits=score(forecast, outcomes[name])["surprise_bits"])
        history.append(row)
    scored = [row for row in history if row["status"] == "scored"]

    def total(field):
        # A Bernoulli forecast can assign zero probability to the observed event.
        losses = [row[field] for row in scored]
        if "infinity" in losses:
            return "infinity"
        return fsum(losses) if losses else None

    before, after = total("prior_loss_bits"), total("loss_bits")
    return dict(history=history, scored=len(scored), prior_loss_bits=before, loss_bits=after,
                saved_bits=before - after if _number(before) and _number(after) else None)


class Design:
    """One binary measurement per (zero-based sweep point, probe), as often as it is repeated.

    Construct before running the sweep. Only supplied observations update beliefs.
    Every entry is a further independent result. A count records identical ones together.
    A held-out score compares forecasts at unseen controls against the original
    prior. Matched policy replay instead chooses a first test for a new subject.
    """

    def __init__(self, prior, probes, units, *, cost_unit="measurement", observations=None, proposed=(),
                 holdout=None, policy=None, point_count=None, required_targets=None):
        self._prior = distribution(prior)
        if sum(p > 0 for p in self._prior.values()) < 2:
            raise ValueError("Provide at least two hypotheses with positive prior probability.")
        if not isinstance(probes, dict) or not probes or not isinstance(units, dict) or not _name(cost_unit):
            raise ValueError("Declare measurement probes, readout units and one common cost unit.")
        self._cost_unit = cost_unit
        self._probes = {}
        for readout, spec in probes.items():
            if not _name(readout) or not _name(units.get(readout)):
                raise ValueError(f"Unknown probe or missing unit for {readout!r}.")
            if not isinstance(spec, dict) or not _number(spec.get("cost")) or spec["cost"] <= 0:
                raise ValueError("Each probe needs a positive finite cost.")
            bernoulli = spec.keys() == {"law", "cost"} and spec["law"] == "bernoulli"
            gaussian = (spec.keys() - {"threshold", "thresholds"} == {"sigma", "cost"}
                        and _number(spec["sigma"]) and spec["sigma"] > 0)
            if not (bernoulli or gaussian):
                raise ValueError("Specify a positive finite sigma or a Bernoulli law for each probe.")
            if any(spec[k] is None for k in ("threshold", "thresholds") if k in spec):
                raise ValueError("Omit unused thresholds.")
            validate_thresholds(spec.get("threshold"), spec.get("thresholds"))
            self._probes[readout] = dict(deepcopy(spec), unit=units[readout])
        self._point_count = point_count
        # A cell is one boundary per hypothesis at one point.
        self.cells_per_point = len(prior) * sum(len(p.get("thresholds", [0])) for p in probes.values())
        limit = MAX_DESIGN_CELLS // self.cells_per_point
        if not limit or (point_count is not None and (type(point_count) is not int or not 1 <= point_count <= limit)):
            raise ValueError(f"Use positive point counts and at most {MAX_DESIGN_CELLS} design cells.")
        self._limit = point_count or limit
        self._observations = _measurements(observations, "observations")
        if len(self._observations) * len(prior) > MAX_DESIGN_CELLS:
            raise ValueError(f"Observations exceed {MAX_DESIGN_CELLS} design cells. Count identical results together.")
        held = _measurements(holdout, "holdout")
        self._holdout = {name: value for name, value, _ in held}
        if sum(count for _, _, count in held) != len(self._holdout):
            raise ValueError("Hold out a single result per test.")
        self._observed = {self._point(name) for name, _, _ in self._observations}
        self._reserved = {self._point(name) for name in self._holdout}
        for name in proposed:
            self._point(name)
        for name, value, _ in self._observations + held:
            if self._probes[name.partition(":")[2]].get("law") == "bernoulli" and value not in (0, 1, None):
                raise ValueError("A Bernoulli observation must be 0, 1 or null.")
        if self._observed & self._reserved:
            raise ValueError("Use disjoint points for observations and holdout.")
        if policy is not None:
            if self._observations or self._holdout:
                raise ValueError("Use policy replay for the first decision of an independent study.")
            test_count = point_count * len(probes) if point_count is not None else None
            _validate_policy(policy, self._prior, self._point, test_count)
        self._policy = deepcopy(policy)
        self._targets = required_targets or {}
        self._excluded = set()
        self._controls = {}
        self._settings = {}
        self._means = {k: {} for k in self._probes}

    def _point(self, name):
        point, _, readout = name.partition(":") if isinstance(name, str) else ("", "", "")
        if (readout not in self._probes or not point.isdecimal() or len(point) > len(str(self._limit))
                or int(point) >= self._limit or point != str(int(point))):
            raise ValueError(f"Unknown measurement test {name!r}. Use 'point:readout'.")
        return int(point)

    def add(self, index, controls, predictions, *, inputs=None):
        """Snapshot a point. Pass projected inputs to group equivalent settings for holdout."""
        if type(index) is not int or not 0 <= index < self._limit or index in self._controls:
            raise ValueError("Use a unique zero-based point index within the design.")
        for values in (controls,) if inputs is None else (controls, inputs):
            if not isinstance(values, dict) or not all(_name(k) and _number(v) for k, v in values.items()):
                raise ValueError("Supply named finite controls and projected inputs.")
        if (not isinstance(predictions, dict) or predictions.keys() != self._prior.keys()
                or not all(isinstance(row, dict) and all(_number(row.get(k)) for k in self._probes)
                           for row in predictions.values())):
            raise ValueError("Supply a finite prediction for every hypothesis and probe.")
        # A proposed measurement must be admissible under every declared hypothesis,
        # even when the constrained output is not itself a measurement probe.
        if self._targets and not meets_targets(predictions, self._targets):
            self._excluded.add(index)
        self._controls[index] = controls.copy()
        if self._holdout:
            self._settings[index] = frozenset((controls if inputs is None else inputs).items())
        for key in self._means:
            self._means[key][index] = {h: predictions[h][key] for h in self._prior}

    def _tests(self, count):
        tests, measurements = {}, {}
        for readout, spec in sorted(self._probes.items()):
            predictions = {f"{i}:{readout}": self._means[readout][i] for i in range(count)}
            if spec.get("law") == "bernoulli":
                # The cutoff encodes 0 and 1 in the existing binary outcome vocabulary.
                # The predictions themselves are probabilities, never thresholded.
                measurement = dict(noise="Bernoulli", thresholds=dict.fromkeys(predictions, 0.5))
                menu = {name: dict(likelihoods={h: dict(below=1 - p, at_or_above=p) for h, p in row.items()})
                        for name, row in predictions.items()}
            else:
                design = measurement_design(predictions, self._prior, readout=readout, unit=spec["unit"],
                                            sigma=spec["sigma"], costs=dict.fromkeys(predictions, spec["cost"]),
                                            cost_unit=self._cost_unit, threshold=spec.get("threshold"),
                                            thresholds=spec.get("thresholds"))
                measurement, menu = design["measurement"], design["tests"]
            measurements[readout] = measurement
            for i, (name, test) in enumerate(menu.items()):
                tests[name] = dict(spec, **test, point=i, controls=self._controls[i].copy(), readout=readout,
                                   noise=measurement["noise"], predictions=predictions[name].copy())
                key = "thresholds" if "thresholds" in spec else "threshold"
                tests[name][key] = measurement["thresholds"][name]
        return tests, measurements

    def report(self):
        count = self._point_count or len(self._controls)
        if not count or self._controls.keys() != set(range(count)):
            raise ValueError("Supply every point in the design before requesting a report.")
        if not self._observed | self._reserved <= self._controls.keys():
            raise ValueError("An observation or holdout references a point outside the sweep.")
        settings = {self._settings[i] for i in self._reserved}
        reserved = {i for i, setting in self._settings.items() if setting in settings}
        if self._observed & reserved:
            raise ValueError("Use disjoint model inputs for observations and holdout.")

        tests, measurements = self._tests(count)

        def outcome(name, value):
            return measured_outcome(measurements[tests[name]["readout"]], name, value)

        # Investigation preserves insertion order on ties. Prefer an untried test, then numeric point order.
        tried = {name for name, _, _ in self._observations}
        menu = {name: dict(cost=test["cost"], likelihoods=test["likelihoods"])
                for name, test in sorted(tests.items(), key=lambda item: (item[0] in tried, item[1]["point"]))}
        study = Investigation(self._prior, menu, self._cost_unit, repeatable=True)
        baseline = {name: study.estimate(name)["forecast"] for name in self._holdout}
        for name, value, repeats in self._observations:
            event = study.observe(name, outcome(name, value), repeats)
            event["value"] = value
            if study.conflict:
                break
        result = study.report()
        if self._holdout:
            outcomes = {name: outcome(name, value) for name, value in self._holdout.items()}
            result["holdout"] = None if study.conflict else _held_out(study, baseline, self._holdout, outcomes)
        if self._targets:
            result["target_excluded_points"] = sorted(self._excluded)
        # A tried test can be worth repeating. One whose latest reading failed waits for a result.
        failed = {event["test"]: event["status"] == "missing" for event in study.history}
        blocked = reserved | self._excluded
        ranking = result["ranking"] = [row for row in result["ranking"] if not failed.get(row["test"])
                                       and tests[row["test"]]["point"] not in blocked]
        advice = recommend(ranking, "expected_bits", tried)
        basis = "expected_bits_per_cost"
        if self._policy is not None and (advice["next_test"] or not self._excluded):
            policy = self._policy
            if self._excluded:
                # Replay every strategy on the same permitted menu. Dropping a
                # missing outcome must never give credit to an incomplete episode.
                allowed = {row["test"] for row in ranking}
                study = Investigation(self._prior, {k: v for k, v in menu.items() if k in allowed}, self._cost_unit)
                episodes = []
                for episode in policy["episodes"]:
                    outcomes = episode["outcomes"]
                    episodes.append(dict(id=episode["id"], outcomes={k: v for k, v in outcomes.items() if k in allowed},
                                         validation=None if None in outcomes.values() else episode["validation"]))
                policy = dict(policy, episodes=episodes)
            result["policy"] = replay(study, **policy)
            advice = dict(next_test=result["policy"]["next_test"])
            if result["policy"]["strategy"] != "per_cost":
                basis = "matched_validation"
        return dict(result, tests=tests, **advice, decision_basis=basis)
