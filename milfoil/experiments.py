"""Compile immutable, replayable experiment definitions and execute their plans."""

from copy import deepcopy
from email.parser import HeaderParser
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, distribution
import json
from math import copysign, floor
from pathlib import Path
import platform
import sys

import kernelplan
from formalgen import numerics, phenomena, world_sources
from formalgen.milfoil import CARDS, compile_claims, evaluate_plan

from . import __version__
from .causal_decision import decision
from .crossing import compile_crossing
from .experiment_design import Design
from .manifest import Manifest, canonical, digest, require_json
from .packed import compile_series
from .patterns import Patterns
from .surface import Comparison, Surface
from .sweep import Sweep, Thresholds


PLAN = "milfoil/plan/v1"
RECEIPT = "milfoil/receipt/v1"


@lru_cache(maxsize=1)
def _code_id():
    """Hash the code used by the installed engine, including model helpers."""
    package = Path(__file__).parent
    core = Path(phenomena.__file__).parent.parent
    files = [*package.glob("*.py"), *core.glob("*.py"), *(core / "phenomena").glob("*.py"), *(core / "solvers").glob("*.py"),
             core / "phenomena" / "standing.json"]
    code = {p.relative_to(package.parent).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
    for path in Path(kernelplan.__file__).parent.glob("*.py"):
        code["kernelplan/" + path.name] = sha256(path.read_bytes()).hexdigest()
    return digest(code)


@lru_cache(maxsize=16)
def _distribution(name, search_path):
    # Discovery walks the import path. Reuse its location, never a stale version.
    return distribution(name)


@lru_cache(maxsize=16)
def _metadata_version(metadata):
    # Cache the expensive header parse only while the distribution contents match.
    return HeaderParser().parsestr(metadata)["Version"]


def _identity(manifest):
    return engine_identity(claims=bool(manifest.claims))


def engine_identity(*, claims):
    """The engine a receipt names: Milfoil, Python, the packages it ran on and a hash of its code."""
    packages = ["pydantic", "numpy", "sympy"]
    if claims:  # What every solver runs on, each once.
        packages += [name for name in dict.fromkeys(name for card in CARDS.values() for name in card.packages) if name not in packages]
    deps = {}
    for package_name in packages:
        try:
            dist = _distribution(package_name, tuple(sys.path))
            metadata = dist.read_text("METADATA")
            if metadata is None:  # Upgrade removed a versioned dist-info path, or legacy package.
                _distribution.cache_clear()
                deps[package_name] = distribution(package_name).version
            else:
                deps[package_name] = _metadata_version(metadata)
        except PackageNotFoundError:
            deps[package_name] = None
    return dict(milfoil=__version__, python=platform.python_version(), dependencies=deps,
                code=_code_id())


def _bindings(manifest, trusted_base):
    if not manifest.claims:
        return {}
    from .agent import Evaluate

    plan = Evaluate.model_validate(dict(version="milfoil/v1", operation="evaluate", claims=manifest.claims))
    claims = plan.model_dump()["claims"]
    compile_claims({"claims": claims})
    files = {}
    for claim in claims:
        names = {name for stage in claim["stages"] for name in stage["solvers"]}
        if any(CARDS[name].files for name in names):
            if trusted_base is None:
                raise ValueError("Native solvers require a host-supplied trusted base")
            # The manifest cannot enable a native tool or select its base directory.
            files.update(world_sources.inputs(Path(trusted_base) / "manifest", claim)["files"])
    if None in files.values():
        raise ValueError("Missing external claim input")
    return files


def _graph(manifest):
    """Resolve edges in declaration order. A plain link needs the identical unit. Another unit needs a translation,
    so no conversion is implicit. No feedback loops."""
    inputs, outputs, nodes = {}, {}, []
    names = set()
    for prefix, ref, links in [("", manifest.model, {})] + [
        (step.name + ".", step.model, step.model_dump()["links"]) for step in manifest.steps
    ]:
        if prefix in names:
            raise ValueError(f"Duplicate step name: {prefix}")
        names.add(prefix)
        model = phenomena._resolve(ref)
        spec = phenomena.model(model).SPEC
        if manifest.worlds:
            spec = dict(inputs=manifest.worlds.inputs(),
                        outputs=dict.fromkeys(manifest.worlds.actions, "probability of success under assignment"),
                        domain="One action per occasion, consistent outcomes, stable mix and no carryover.")
        if not links.keys() <= spec["inputs"].keys():
            raise ValueError(f"Unknown link destination in {prefix}")
        external = {}
        for key, unit in spec["inputs"].items():
            if key in links:
                link = links[key]
                if isinstance(link, dict):
                    if link["output"] not in outputs:
                        raise ValueError(f"{prefix}{key} needs a preceding output. Choose from {sorted(outputs)}")
                elif link not in outputs or outputs[link] != unit:
                    raise ValueError(f"{prefix}{key} needs a preceding output in {unit}. For one in another unit give a "
                                     'translation: {"output":"NAME","times":1,"plus":0,"reason":"why it stands for this"}')
            else:
                external[key] = prefix + key
                inputs[prefix + key] = unit
        outputs.update({prefix + key: unit for key, unit in spec["outputs"].items()})
        nodes.append(dict(prefix=prefix, model=model, external=external, links=links,
                          domain=spec["domain"]))
    if len(set(manifest.displays)) != len(manifest.displays) or not set(manifest.displays) <= outputs.keys():
        raise ValueError("Expected distinct displays from the declared model outputs")
    return nodes, inputs, {name: outputs[name] for name in manifest.displays}


def _fed(link, outputs):
    """What a link hands to its input."""
    if isinstance(link, str):
        return outputs[link]
    value = link["plus"] + link["times"] * outputs[link["output"]]
    return floor(value + 0.5) if link["whole"] else value


def _neutral(m, nodes):
    """Inputs a lens gained after this manifest was written, at the values that leave its earlier equation unchanged."""
    stated = m.fixed.keys() | m.controls.keys() | m.projections.keys() | {k for v in m.hypotheses.values() for k in v}
    return {node["external"][key]: value for node in nodes for key, value in phenomena.neutral(node["model"]).items()
            if key in node["external"] and node["external"][key] not in stated}


def _validate_roles(m, inputs, grid, neutral):
    groups = {name: set(params) for name, params in m.hypotheses.items()}
    varying = next(iter(groups.values()), set())
    if groups and (not varying or any(not name.strip() or keys != varying for name, keys in groups.items())):
        raise ValueError("Hypotheses must bind the same nonempty set of uncertain inputs")
    fixed, controlled = set(m.fixed), set(grid.input_names)
    if fixed & controlled or varying & (controlled | fixed):
        raise ValueError("Each input must be fixed, controlled or uncertain exactly once")
    bound = fixed | controlled | varying | neutral.keys()
    if bound != inputs.keys():
        raise ValueError(f"Missing inputs {sorted(inputs.keys()-bound)}, unknown inputs {sorted(bound-inputs.keys())}")
    if not m.question.strip():
        raise ValueError("An experiment needs a question")
    for name, limits in m.targets.items():
        low, high = limits.min, limits.max
        if (name not in m.displays or (low is None and high is None)
                or (low is not None and high is not None and low > high)):
            raise ValueError(f"Invalid target or unobserved display: {name}")
    if not m.cutoffs.keys() <= set(m.displays):
        raise ValueError("Cutoffs require named displays")
    if m.design and m.design.prior.keys() != m.hypotheses.keys():
        raise ValueError("Provide a prior over exactly the named hypotheses")
    if m.design and m.design.require_targets and not m.targets:
        raise ValueError("design.require_targets needs at least one target")
    return dict(fixed=sorted(fixed), controlled=sorted(controlled), uncertain=sorted(varying))


def _check_targets(surface, targets, coverage):
    """Check a universal numerical statement only on the explicit finite domain."""
    for name, bounds in targets.items():
        limits = surface["ranges"][name]
        for side, bound in bounds.items():
            witness = limits[side]
            violated = witness["value"] < bound if side == "min" else witness["value"] > bound
            if violated:
                return dict(status="counterexample", display=name, bound=side, witness=witness)
    return dict(status="supported" if coverage == "exact" else "inconclusive")


class _Experiment:
    def __init__(self, source, trusted_base):
        require_json(source)
        compiled = isinstance(source, dict) and source.get("version") == PLAN
        raw = source.get("manifest") if compiled else source
        # Canonicalize mapping order before selecting tie breaks or assigning point IDs.
        m = self.manifest = Manifest.model_validate(json.loads(canonical(raw)))
        self.trusted_base = None if trusted_base is None else Path(trusted_base)
        nodes, inputs, displays = _graph(m)
        self.neutral = _neutral(m, nodes)
        engine = _identity(m)
        if any(node["model"] in {"renewal", "extremes", "percolation"} for node in nodes):
            engine["kernels"] = numerics.BACKEND.copy()
        spec = m.model_dump()
        self.grid = Sweep(spec["controls"], spec["projections"], budget=m.sweep.budget,
                          mode=m.sweep.mode, seed=m.sweep.seed)
        roles = _validate_roles(m, inputs, self.grid, self.neutral)
        self.cases = m.hypotheses or {"baseline": {}}
        profile = self.grid.profile()
        count = profile["evaluations"]
        profile["model_calls_upper_bound"] = count * len(nodes) * len(self.cases)
        profile["within_budget"] = count <= m.sweep.budget
        self.crossing = None
        if m.crossing:
            self.crossing = compile_crossing(m, nodes[0]["model"], self.grid)
            profile["crossing_probes_upper_bound"] = self.crossing.limit
            profile["model_calls_upper_bound"] += self.crossing.limit
            profile["within_budget"] = count + self.crossing.limit <= m.sweep.budget
        self.packed = compile_series(m, nodes[0]["model"], self.grid)
        if self.packed:
            engine["kernels"].update(self.packed.profile())
        self.regular = profile["coverage"] == "exact" and count == profile["logical_points"]
        self.patterns = {case: Patterns(spec["patterns"], displays, profile["cardinalities"],
                                        regular=self.regular, retain=m.sweep.retain)
                         for case in self.cases} if m.patterns else {}
        self.cutoffs = {
            case: {d: Thresholds(grid, retain=m.sweep.retain) for d, grid in spec["cutoffs"].items()}
            for case in self.cases
        }
        profile["cutoff_pairs_per_case"] = {
            d: profile["covered_points"] * grid.count for d, grid in m.cutoffs.items()
        }
        self.design = None
        if m.design:
            basis = digest({k: spec[k] for k in ("model", "steps", "controls", "projections", "hypotheses",
                                                 "fixed", "kind", "displays", "worlds") if k in spec} |
                           {"sweep": m.sweep.model_dump(exclude={"retain"}), "units": displays,
                            "probes": spec["design"]["probes"], "prior": m.design.prior,
                            "cost_unit": m.design.cost_unit, "code": engine["code"],
                            **({"kernels": engine["kernels"]} if "kernels" in engine else {})})
            if m.design.basis is not None and m.design.basis != basis:
                raise ValueError("The measurement basis changed. Rebind the observations to a fresh design.")
            if m.design.observations or m.design.holdout or m.design.policy or m.design.preference:
                spec["design"]["basis"] = basis
            if m.design.choice is not None and (not m.design.preference or m.design.policy is not None):
                raise ValueError("A current choice requires a preference comparison without policy replay")
            if m.design.preference is not None:
                from .experiment_preferences import validate_preference

                validate_preference(m.design.preference, m.design.probes, count)
                if m.design.choice is not None and m.design.choice not in m.design.preference["options"]:
                    raise ValueError("Choose one of the two preference tests")
            self.design = Design(units=displays, point_count=count,
                                 required_targets=m.targets if m.design.require_targets else {},
                                 **m.design.model_dump(exclude={"preference", "basis", "choice", "require_targets",
                                                                "objective"}))
            profile["design_cells"] = count * self.design.cells_per_point
        self.plan = dict(version=PLAN, manifest=spec, manifest_id=digest(spec), nodes=nodes,
                         inputs=inputs, roles=roles, displays=displays, profile=profile,
                         files=_bindings(m, self.trusted_base), engine=engine)
        if self.neutral:
            self.plan["neutral"] = self.neutral
        if m.design:
            self.plan["measurement_basis"] = basis
        self.plan["plan_id"] = digest(self.plan)
        if compiled and canonical(source) != canonical(self.plan):
            raise ValueError("Compiled plan differs from its manifest, inputs or runtime")

    def execute(self, limit):
        m, plan = self.manifest, self.plan
        profile = plan["profile"]
        if not profile["within_budget"]:
            if self.crossing:
                raise ValueError(f"Sweep and crossing need a budget of {profile['model_calls_upper_bound']}")
            raise ValueError(f"Exact sweep needs {profile['evaluations']} evaluations, over budget")
        if limit is not None and profile["model_calls_upper_bound"] > limit:
            raise ValueError(f"Experiment exceeds the host limit of {limit} model calls")
        targets = {name: bound.model_dump(exclude_none=True) for name, bound in m.targets.items()}
        surfaces = {name: Surface(m.displays, targets, profile["cardinalities"],
                                  regular=self.regular, retain=m.sweep.retain) for name in self.cases}
        comparison = Comparison(self.cases, m.displays, m.targets) if len(self.cases) > 1 else None
        if self.packed:
            rows = self.packed.execute(self.grid, surfaces["baseline"], m.displays[0], m.sweep.retain, self.crossing)
            total = covered = calls = self.packed.count
        else:
            rows, total, covered, calls = self._stream(surfaces, comparison)
        if total != profile["evaluations"] or covered != profile["covered_points"]:
            raise RuntimeError("Sweep accounting mismatch")
        self._forecast_ranges(rows)
        result = dict(covered_points=covered, evaluations=total, model_calls=calls,
                      rows=rows, omitted_rows=total-len(rows),
                      surfaces={k: surface.summary() for k, surface in surfaces.items()})
        if self.crossing:
            control, = m.controls
            display, = m.targets

            def evaluate(x):
                return phenomena.predict(plan["nodes"][0]["model"], m.fixed | {control: x})[display]

            refinement = self.crossing.refine(evaluate)
            result["crossing"] = dict(control=control, display=display, places=m.crossing.places,
                                      method="monotone_half_ticks", **refinement)
            result["model_calls"] += refinement["probes"]
        if comparison:
            result["comparison"] = comparison.report()
        if self.patterns:
            result["patterns"] = {k: pat.report() for k, pat in self.patterns.items()}
        if m.cutoffs:
            result["cutoffs"] = {k: {d: cutoffs.report() for d, cutoffs in thresholds.items()}
                                 for k, thresholds in self.cutoffs.items()}
        if targets:
            result["targets"] = dict(
                scope=("All declared grid points, numerical predictions only" if profile["coverage"] == "exact"
                       else "Sampled grid points only, numerical predictions only"),
                cases={k: _check_targets(s, targets, profile["coverage"])
                       for k, s in result["surfaces"].items()})
        if self.design:
            result["design"] = self.design.report()
            if m.design.preference is not None:
                from .experiment_preferences import apply_preference

                result["design"] = apply_preference(result["design"], m.design.preference, m.design.choice)
        if m.worlds:
            study = result.get("design", {})
            choice = decision(self.world_outcomes, study, m.worlds)
            if m.design and m.design.objective == "decision":
                study.update(information_next_test=study["next_test"], decision_basis="value_per_cost",
                             next_test=choice["next_test"] if choice else None)
                study.pop("untried_test", None)
                study.update({k: choice[k] for k in ("untried_test", "batch_test") if choice and k in choice})
            result["worlds"] = dict(m.worlds.report(study.get("next_test")), decision=choice)
        if m.claims:
            result["evidence"] = evaluate_plan({"claims": m.claims}, base=self.trusted_base)
            if _bindings(m, self.trusted_base) != plan["files"]:
                raise RuntimeError("External evidence inputs changed during execution")
        receipt = dict(version=RECEIPT, plan=plan, result=result)
        receipt["run_id"] = digest(receipt)
        return json.loads(canonical(receipt))

    def _forecast_ranges(self, rows):
        """Calibrate retained root predictions only, outside the sweep. A stated system forecasts nothing."""
        if self.manifest.stated:
            return
        name = self.plan["nodes"][0]["model"]
        judged = {r["output"] for r in phenomena.standing(name)["ranges"]}
        displays = [k for k in self.manifest.displays if k in judged]
        if not rows or not displays:
            return
        fixed = {case: self.neutral | self.manifest.fixed | values for case, values in self.cases.items()}
        for row in rows:
            for case, prediction in row["predictions"].items():
                inputs = fixed[case] | row["inputs"]
                for key in displays:
                    if span := phenomena.give_or_take(name, inputs, key, prediction[key]):
                        row.setdefault("forecast_ranges", {}).setdefault(case, {})[key] = span

    def _stream(self, surfaces, comparison):
        m, plan = self.manifest, self.plan
        rows = []
        inputs = {n["model"]: tuple(phenomena.model(n["model"]).SPEC["inputs"]) for n in plan["nodes"]}
        if m.worlds:
            inputs[m.model] = tuple(plan["inputs"])
            self.world_outcomes = {}
        # Cache only identical typed model inputs, within this execution. Projections
        # can merge distinct controls only when every effective input agrees.
        @lru_cache(maxsize=256, typed=True)
        def compute(name, negative_zeros, *values):
            args = dict(zip(inputs[name], values))
            return m.worlds.predict(args, exact=True) if m.worlds else phenomena.predict(name, args)

        total = covered = 0
        for index, (controls, projected, weight) in enumerate(self.grid.points()):
            predictions = {}
            for case, values in self.cases.items():
                supplied = self.neutral | m.fixed | values | projected
                outputs = {}
                for node in plan["nodes"]:
                    args = {k: supplied[v] for k, v in node["external"].items()}
                    args.update({k: _fed(v, outputs) for k, v in node["links"].items()})
                    name = node["model"]
                    try:
                        values_in_order = tuple(args[k] for k in inputs[name])
                        # typed=True distinguishes int from float, but treats +0.0 and -0.0 as equal.
                        signs = tuple(i for i, v in enumerate(values_in_order) if v == 0 and copysign(1, v) < 0)
                        result = compute(name, signs, *values_in_order)
                    except (ArithmeticError, ValueError, TypeError) as error:
                        fed = ", ".join(f"{k} {args[k]:.6g}" for k in node["links"])
                        raise ValueError(f"Point {index}, case {case}, model {name}{fed and f' fed {fed}'}: {error}") from error
                    outputs.update({node["prefix"] + k: v for k, v in result.items()})
                prediction = {d: outputs[d] for d in m.displays}
                if m.worlds:
                    # Preserve exact ties for the single causal setting, even with zero row retention.
                    self.world_outcomes[case] = prediction
                    prediction = {d: float(p) for d, p in prediction.items()}
                surfaces[case].add(index, controls, prediction, weight)
                if self.crossing:
                    self.crossing.observe(prediction[next(iter(m.targets))])
                if self.patterns:
                    self.patterns[case].add(index, controls, prediction)
                for d, cutoffs in self.cutoffs[case].items():
                    cutoffs.add(prediction[d], weight)
                predictions[case] = prediction
            if comparison:
                comparison.add(index, controls, predictions, weight)
            if self.design:
                self.design.add(index, controls, predictions, inputs=projected)
            if index < m.sweep.retain:
                rows.append(dict(index=index, controls=controls, ticks=self.grid.witness(controls),
                                 inputs=projected, multiplicity=weight, predictions=predictions))
            total += 1
            covered += weight
        return rows, total, covered, compute.cache_info().misses


def compile_experiment(manifest, *, trusted_base=None):
    """Resolve the domain and execution costs without invoking predictors or solvers."""
    return _Experiment(manifest, trusted_base).plan


def run_experiment(document, *, trusted_base=None, limit=None):
    """Compile source or verify a compiled plan before execution."""
    return _Experiment(document, trusted_base).execute(limit)


def _checked(receipt):
    require_json(receipt)
    if not isinstance(receipt, dict) or set(receipt) != {"version", "plan", "result", "run_id"}:
        raise ValueError("Expected an experiment receipt")
    body = {k: receipt[k] for k in ("version", "plan", "result")}
    if receipt["version"] != RECEIPT or receipt["run_id"] != digest(body):
        raise ValueError("Receipt integrity check failed")
    plan = receipt["plan"]
    if (not isinstance(plan, dict) or plan.get("version") != PLAN or not isinstance(plan.get("manifest"), dict)
            or not isinstance(plan.get("profile"), dict) or not isinstance(plan.get("engine"), dict)
            or plan.get("manifest_id") != digest(plan["manifest"])
            or plan.get("plan_id") != digest({k: v for k, v in plan.items() if k != "plan_id"})):
        raise ValueError("Plan integrity check failed")
    result = receipt["result"]
    if (not isinstance(result, dict) or not isinstance(result.get("surfaces"), dict)
            or not isinstance(result.get("design", {}), dict)):
        raise ValueError("Invalid experiment result")
    return plan


def replay(receipt, *, trusted_base=None, limit=None):
    """Fail closed on input or runtime drift, then compare the entire repeated result."""
    plan = _checked(receipt)
    repeated = run_experiment(plan, trusted_base=trusted_base, limit=limit)
    if repeated["run_id"] != receipt["run_id"]:
        raise ValueError("Replay diverged from the recorded result")
    return repeated


def open_tests(design, study):
    """Tests that can take a result, the recommended one first. Once proposed or tried, a test stays open."""
    names = [study.get("next_test"), study.get("batch_test"), study.get("untried_test"),
             *design.get("proposed", []), *(row["test"] for row in design["observations"])]
    return list(dict.fromkeys(name for name in names if name))


def fork(receipt, *, observation=None, choice=None):
    """Produce editable source with an explicit parent, leaving the receipt untouched.

    An observation is one new result or an ordered list. Each belongs to a test that
    this study or an earlier one froze, or repeats a test already observed.
    """
    plan = _checked(receipt)
    child = deepcopy(plan["manifest"]) | {"parent": receipt["run_id"]}
    design = child.get("design")
    study = receipt["result"].get("design", {})
    if choice is not None:
        preference = study.get("preference", {})
        if (observation is not None or not isinstance(design, dict) or not isinstance(choice, str)
                or not isinstance(preference, dict) or not isinstance(preference.get("alternatives"), dict)
                or choice not in preference["alternatives"]):
            raise ValueError("Choose a tied preference test before recording an observation")
        design["choice"] = choice
    if observation is not None:
        from .manifest import Observation

        measured = [Observation.model_validate(row)
                    for row in (observation if isinstance(observation, list) else [observation])]
        if (not measured or not isinstance(design, dict) or not isinstance(design.get("observations"), list)
                or design.get("policy") or study.get("conflict")
                or not {row.test for row in measured} <= {*open_tests(design, study)}):
            raise ValueError("Supply the frozen next test of a resolved, non-policy study, "
                             "or repeat a test it has already observed")
        design["observations"].extend(row.model_dump() for row in measured)
        observed = {row["test"] for row in design["observations"]}
        # A result can arrive after another one has changed the advice.
        waiting = [name for name in open_tests(design, study) if name not in observed]
        design.pop("proposed", None)
        if waiting:
            design["proposed"] = waiting
        design["basis"] = plan["measurement_basis"]
        design["choice"] = None
    return child


def compare(left, right):
    """List changed sections without interpreting a change of assumptions as evidence."""
    plans = [_checked(r) for r in (left, right)]
    a, b = [p["manifest"] for p in plans]

    def summary(r):
        result = r["result"]
        return dict(run_id=r["run_id"], profile=r["plan"]["profile"],
                    surfaces=result["surfaces"], next_test=result.get("design", {}).get("next_test"),
                    **({"crossing": result["crossing"]} if "crossing" in result else {}))

    return dict(changed=sorted(k for k in a.keys() | b.keys()
                               if k != "parent" and canonical(a.get(k)) != canonical(b.get(k))),
                same_engine=plans[0]["engine"] == plans[1]["engine"], left=summary(left), right=summary(right))
