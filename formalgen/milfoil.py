"""Evaluate explicit claims with Milfoil's registered evidence backends."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from importlib import import_module
import json
from pathlib import Path
import sys
from threading import Lock

from .solver_evidence import Claim, Evidence, QUESTIONS, STATUSES
from .inference import Investigation, investigate
from .solvers import cards


# Every solver, from its card in formalgen/solvers. Nothing below names one.
CARDS = dict(cards())
# Where each one's code lives, and the kind of evidence it gives.
BACKENDS = {name: ((card.run or card.model).__module__.removeprefix(f"{__package__}."), card.kind) for name, card in CARDS.items()}
# These read one small model in place of a binding each, so all of them answer the same question.
GENERAL = tuple(name for name, card in CARDS.items() if card.model)
# These must run one at a time in a process.
_ALONE = {name: Lock() for name, card in CARDS.items() if card.alone}
# The solvers that can take code beside the model.
CODE = tuple(name for name, card in CARDS.items() if card.code)
# Those of them that take it here. An agent writes that code, so only the local desk and the command line turn this on.
# A hosted desk refuses it. Input in a solver's own plain shape is parsed and never evaluated, so every desk takes that.
FULLER = ()
# Whether solvers that run only on this computer may run. The local desk and the command line turn this on too.
LOCAL = False
# Whether each claim runs in a process of its own, stopped past its computing and memory limits. A hosted desk turns this
# on, so a claim that never settles stops alone and the desk goes on answering. See formalgen/fence.py.
FENCED = False
# The most a solver may return in details.shows, for the page to turn, look up, count, weigh and replay.
SHOWS = 256 << 10


@dataclass(frozen=True)
class Stage:
    solvers: tuple[str, ...]
    requires_support: tuple[str, ...] = ()


def _plain(name, spec):
    """The solver's own plain input, if that is what was sent. It is parsed and never evaluated, so every desk takes it."""
    code = CARDS[name].code if name in CARDS else None
    return code.plain.field if code and code.plain and isinstance(spec, dict) and code.plain.field in spec else None


def _check_fuller(fuller, scheduled):
    plain = [f"{card.code.plain.field} for {name}" for name, card in CARDS.items() if card.code and card.code.plain]
    takes = " or ".join(plain + ([f"code for {' or '.join(FULLER)}"] if FULLER else [])) or "nothing on this desk"
    if not isinstance(fuller, dict) or not fuller:
        raise ValueError(f"fuller takes {takes}, each scheduled on the same claim")
    for name, spec in fuller.items():
        if not FULLER and name in CODE and not _plain(name, spec):
            field = CARDS[name].code.plain.field if CARDS[name].code.plain else None
            if not field and not (isinstance(spec, dict) and "code" in spec):
                raise ValueError(f"{CARDS[name].library} takes nothing beside the model on this desk. Leave fuller out")
            raise ValueError("Code beside a model runs only on a local desk or the command line. "
                             + (f"Send {field} in its place, or leave fuller out" if field else "Leave fuller out"))
        if name not in scheduled or not (_plain(name, spec) or name in FULLER):
            raise ValueError(f"fuller takes {takes}, each scheduled on the same claim")


def _validate_plan(claim, stages):
    if not isinstance(claim.id, str) or not claim.id.strip():
        raise ValueError("Claim id must be nonempty text")
    if not isinstance(claim.statement, str) or not claim.statement.strip():
        raise ValueError("Claim statement must be nonempty text")
    if claim.question not in QUESTIONS:
        raise ValueError(f"Unknown claim question {claim.question!r}")
    if not all(isinstance(item, str) for item in claim.assumptions):
        raise ValueError("Assumptions must be text")
    if not all(isinstance(item, dict) for item in (claim.domain, claim.units, claim.parameters)):
        raise ValueError("Domain, units, and parameters must be objects")
    if not stages:
        raise ValueError("Each claim needs at least one solver stage")
    shared, previous = "model" in claim.parameters, set()
    if shared and set(claim.parameters) - {"model", "fuller", "investigation"}:
        raise ValueError("A claim with a model takes no other solver parameters")
    for stage in stages:
        if not stage.solvers or len(set(stage.solvers)) != len(stage.solvers):
            raise ValueError("A stage needs unique solver names")
        for solver in stage.solvers:
            if solver not in BACKENDS:
                raise ValueError(f"Unknown solver {solver!r}")
            card = CARDS[solver]
            if not (card.hosted or LOCAL):
                raise ValueError(f"{solver} runs only on a local desk or the command line. Leave it out")
            if shared and card.model is None:
                raise ValueError(f"{solver} cannot read a model. Give it a claim of its own")
            if not shared and card.run is None:
                raise ValueError(f"{solver} reads a model. Supply parameters.model")
            if solver in previous or not isinstance(claim.parameters.get("model" if shared else solver), dict):
                raise ValueError(f"{solver} needs a unique stage and an object of parameters")
        if not set(stage.requires_support) <= previous:
            raise ValueError("Stage prerequisites must refer to an earlier stage")
        previous.update(stage.solvers)
    if "fuller" in claim.parameters:
        if not shared:
            raise ValueError("fuller goes beside a model. Supply parameters.model")
        _check_fuller(claim.parameters["fuller"], previous)


def _investigation(claim, stages):
    if "investigation" not in claim.parameters:
        return None
    design = claim.parameters["investigation"]
    if not isinstance(design, dict) or set(design) != {"prior", "tests", "cost_unit"}:
        raise ValueError("Provide prior, tests and cost_unit for solver routing.")
    study = Investigation(**design)
    if set(study.tests) != {name for stage in stages for name in stage.solvers}:
        raise ValueError("Model every scheduled solver exactly once.")
    for spec in study.tests.values():
        if next(iter(spec["likelihoods"].values())).keys() != {"supported", "counterexample"}:
            raise ValueError("Model supported and counterexample conditional on a decisive check.")
    return study


def _by_information(claim, names, study):
    """Replan between results without dropping checks or reordering the evidence profile."""
    remaining = list(names)
    results = {}
    while remaining:
        try:
            ranked = study.rank(remaining)
        except ValueError as error:
            # A probability calculation must never prevent collection of mandatory evidence.
            study.conflict = str(error)
            ranked = []
        name = ranked[0]["test"] if ranked else remaining[0]
        remaining.remove(name)
        result = results[name] = _evaluate_backend(name, claim)
        if not study.conflict:
            outcome = result.status if result.status in ("supported", "counterexample") else None
            study.observe(name, outcome)
    return {name: results[name] for name in names}


def _shows(evidence):
    """What a solver returned for its form on the page: a JSON object, small enough to send with every answer."""
    shows = evidence.details.get("shows")
    if shows is not None and (not isinstance(shows, dict) or len(json.dumps(shows, allow_nan=False)) > SHOWS):
        raise ValueError(f"details.shows must be a JSON object of at most {SHOWS >> 10} KB")


def _evaluate_backend(name, claim):
    card = CARDS[name]
    kind = card.kind
    source = "model" if "model" in claim.parameters else name
    try:
        solve = card.model if source == "model" else card.run
        backend = getattr(import_module(solve.__module__), solve.__name__)
        binding = replace(deepcopy(claim), parameters=deepcopy(claim.parameters[source]))
        with ThreadPoolExecutor(1) as beside:
            if code := name in claim.parameters.get("fuller", {}):
                fuller = import_module(".fuller_model", __package__)
                found = beside.submit(fuller.work_out, name, deepcopy(claim))  # In a process of its own.
            with _ALONE.get(name, nullcontext()):
                evidence = import_module(".fence", __package__).fenced(card.library, backend, binding) if FENCED else backend(binding)
        if (
            not isinstance(evidence, Evidence)
            or (evidence.solver, evidence.claim_id, evidence.kind) != (name, claim.id, kind)
            or evidence.status not in STATUSES
            or not isinstance(evidence.details, dict)
        ):
            raise RuntimeError("Backend returned evidence outside its contract")
        if code and evidence.status != "unavailable":
            evidence = fuller.beside(evidence, found.result())
        _shows(evidence)
        json.dumps(asdict(evidence), allow_nan=False)
        return evidence
    except Exception as error:
        # A ValueError is the solver saying what to correct in the request. Anything else is Milfoil itself failing on
        # a request the engine accepted, so the row names what failed, and nothing the agent sends can mend it.
        # A claim stopped at a limit was not run, and its words say which limit and what to narrow.
        fault = {} if isinstance(error, ValueError) else {"fault": type(error).__name__}
        said = {"says": str(error)} if getattr(error, "not_run", False) is True else {}
        return Evidence(name, claim.id, kind, "error", {"error": str(error), **fault, **said})


def evaluate(claim, stages, *, first=None):
    """Run fixed stages and return an evidence profile without a global verdict."""
    stages = tuple(stages)
    _validate_plan(claim, stages)
    study = _investigation(claim, stages)
    evidence = {}
    with ThreadPoolExecutor(max_workers=len(BACKENDS)) as executor:
        for stage in stages:
            unmet = [name for name in stage.requires_support if evidence[name].status != "supported"]
            if unmet:
                for name in stage.solvers:
                    evidence[name] = Evidence(
                        name, claim.id, BACKENDS[name][1], "skipped", {"requires_support": unmet},
                    )
                    if study is not None:
                        del study.tests[name]
                continue
            if study is not None:
                evidence.update(_by_information(claim, stage.solvers, study))
            elif first in stage.solvers and stage is stages[0]:
                # One of them first, then the others, for a router that learns which solver to trust.
                ordered = (first, *(name for name in stage.solvers if name != first))
                results = {name: _evaluate_backend(name, claim) for name in ordered}
                evidence.update((name, results[name]) for name in stage.solvers)
            else:
                jobs = {name: executor.submit(_evaluate_backend, name, claim) for name in stage.solvers}
                evidence.update((name, job.result()) for name, job in jobs.items())
    return {
        "claim": {name: value for name, value in asdict(claim).items() if name != "parameters"},
        "evidence": [asdict(item) for item in evidence.values()],
        **({"investigation": study.report()} if study is not None else {}),
    }


def _text_list(value, field):
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be an array of strings")
    return tuple(value)


def _describe(fields, scheduled):
    """Write a claim's words from its model, so they cannot say more than the calculation does."""
    from .small_model import Model, sentence

    if any(fields.get(key) for key in ("statement", "domain", "units")):
        raise ValueError("Leave out statement, domain and units. Milfoil writes them from the model")
    model = Model(fields["parameters"]["model"])
    decided = model.decided()  # Refuse now if a choice at its best value leaves no room for the rest.
    domain, units, notes = model.domain, model.units, model.assumptions
    if "fuller" in fields["parameters"]:
        from .fuller_model import describe

        _check_fuller(fields["parameters"]["fuller"], scheduled)
        extra, reported = describe(fields["parameters"]["fuller"], decided)
        domain |= {name: {key: row[key] for key in ("low", "best", "high")} for name, row in extra.items()}
        units |= {name: row["unit"] for name, row in extra.items() if row["unit"]}
        notes += tuple(reported)
    return fields | dict(statement=sentence(model.statement), domain=domain, units=units, assumptions=(*notes, *fields["assumptions"]))


def compile_claims(document, *, base=None):
    """Resolve and validate every claim before any evidence backend runs."""
    if not isinstance(document, dict) or not isinstance(document.get("claims"), list):
        raise ValueError("A plan needs a claims array")
    claims = {}
    for spec in document["claims"]:
        if not isinstance(spec, dict) or not isinstance(spec.get("stages"), list):
            raise ValueError("Each claim needs an object with a stages array")
        stages = []
        for item in spec["stages"]:
            if not isinstance(item, dict):
                raise ValueError("Each stage must be an object")
            stages.append(Stage(
                _text_list(item.get("solvers"), "solvers"),
                _text_list(item.get("requires_support", []), "requires_support"),
            ))
        fields = {name: deepcopy(value) for name, value in spec.items() if name != "stages"}
        fields["assumptions"] = _text_list(spec.get("assumptions", []), "assumptions")
        if base is not None and isinstance(fields.get("parameters"), dict):
            for name, card in CARDS.items():
                if card.files and isinstance(fields["parameters"].get(name), dict):
                    card.files.resolve(fields["parameters"][name], base)
        if isinstance(fields.get("parameters"), dict) and "model" in fields["parameters"]:
            fields = _describe(fields, {name for stage in stages for name in stage.solvers})
        claim = Claim(**fields)
        _validate_plan(claim, stages)
        _investigation(claim, stages)
        if claim.id in claims:
            raise ValueError(f"Duplicate claim id {claim.id!r}")
        claims[claim.id] = (claim, stages)
    return claims


def evaluate_plan(document, *, base=None, evaluate_claim=None):
    claims = compile_claims(document, base=base)
    profiles = {question: [] for question in QUESTIONS}
    evaluator = evaluate_claim or evaluate
    for claim, stages in claims.values():
        profiles[claim.question].append(evaluator(claim, stages))
    return {"profiles": profiles}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    from milfoil.experiment_cli import COMMANDS
    from milfoil.tracing import traced

    if argv and argv[0] in COMMANDS:
        from milfoil.experiment_cli import main as experiments

        return experiments(argv)
    if argv[:1] == ["texts"]:
        from milfoil.texts import main as texts

        return texts(argv[1:])
    if argv[:1] == ["chat"]:
        from milfoil.chat import main as chat

        return chat(argv[1:])
    if argv[:1] == ["agent"]:
        from milfoil.agent import main as agent

        return agent(argv[1:])
    if argv[:1] == ["behavior"]:
        from milfoil.behavior import main as behavior

        return behavior(argv[1:])
    if argv[:1] == ["investigate"]:
        parser = argparse.ArgumentParser(prog="milfoil investigate",
                                         description="Rank finite tests by expected information per cost.")
        parser.add_argument("plan", type=Path, help="Prior, cost unit, likelihoods and optional observations")
        args = parser.parse_args(argv[1:])
        try:
            import milfoil
            report = milfoil.investigate(**json.loads(args.plan.read_text()))
        except (OSError, ValueError, TypeError) as error:
            parser.exit(2, f"{parser.prog}: {error}\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if argv[:1] == ["phenomena"]:
        from .phenomena import main as phenomena

        return traced(phenomena, operation="phenomena")(argv[1:])
    if argv[:1] == ["relationships"]:
        from .relationships import main as relationships

        return traced(relationships, operation="relationships")(argv[1:])
    if argv[:1] == ["training"]:
        from .training import main as training

        return traced(training, operation="training")(argv[1:])
    if argv[:1] == ["fluids"]:
        from .solver_thermo import main as fluids

        return traced(fluids, operation="fluids")(argv[1:])
    if argv[:1] == ["compose"]:
        from .compose_cli import main as compose

        return traced(compose, operation="compose")(argv[1:])
    if argv[:1] == ["equations"]:
        from .equation_catalog import main as equations

        return traced(equations, operation="equations")(argv[1:])
    if argv[:1] == ["units"]:
        from .unit_catalog import main as units

        return traced(units, operation="units")(argv[1:])
    if argv[:1] == ["verify"]:
        from milfoil.workbench import verify_main

        return verify_main(argv[1:])
    if argv[:1] == ["workbench"]:
        from milfoil.workbench import main as workbench

        return workbench(argv[1:])
    if argv[:1] == ["world"]:
        from .world import main as world

        return world(argv[1:])
    from milfoil import __version__

    parser = argparse.ArgumentParser(
        prog="milfoil", description=__doc__,
        epilog="Experiments: " + ", ".join(COMMANDS) + ". Commands: agent, behavior, chat, compose, equations, fluids, investigate, phenomena, "
               "relationships, texts, training, units, verify, workbench, world. Use milfoil COMMAND --help for details.",
    )
    parser.add_argument("--version", action="version", version=f"Milfoil {__version__}")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("plan", type=Path, nargs="?", help="JSON file of claims and solver stages")
    mode.add_argument("--install-skill", action="store_true", help="Link the direct Milfoil Codex skill")
    args = parser.parse_args(argv)
    try:
        if args.install_skill:
            from milfoil.skills import install_skill

            print(install_skill("milfoil"))
            return
        plan = args.plan.resolve()
        import milfoil
        result = milfoil.evaluate_plan(json.loads(plan.read_text()), base=plan.parent)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    raise SystemExit(main())
