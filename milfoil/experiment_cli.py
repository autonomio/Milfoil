"""CLI and agent operations share the same compiler, including dry runs."""

import argparse
import json
from pathlib import Path

from formalgen.phenomena.interventions import intervention

from .manifest import Manifest, read_document, template


COMMANDS = ("experiment", "validate", "profile", "compile", "run", "replay", "fork", "compare")


def dispatch(action, document=None, *, name=None, other=None, observation=None, choice=None,
             trusted_base=None, limit=None):
    if (observation is not None or choice is not None) and action != "fork":
        raise ValueError("Only fork accepts an observation or a choice")
    if action in ("template", "schema", "describe"):
        if document is not None or other is not None or (action == "schema") != (name is None):
            raise ValueError("Provide only a model name for template or describe, no arguments for schema")
        if action == "schema":
            return Manifest.model_json_schema()
        return template(name) if action == "template" else intervention(name)
    if name is not None or not isinstance(document, dict) or (action == "compare") != (other is not None):
        raise ValueError("Provide one document, or two receipts for compare")
    from . import compare, compile_experiment, fork, replay, run_experiment

    if action == "run":
        return run_experiment(document, trusted_base=trusted_base, limit=limit)
    if action == "replay":
        return replay(document, trusted_base=trusted_base, limit=limit)
    if action == "fork":
        return fork(document, observation=observation, choice=choice)
    if action == "compare":
        return compare(document, other)
    if action not in ("compile", "validate", "profile"):
        raise ValueError(f"Unknown experiment action {action!r}")
    plan = compile_experiment(document, trusted_base=trusted_base)
    if action == "validate":
        return dict(valid=True, manifest_id=plan["manifest_id"], within_budget=plan["profile"]["within_budget"])
    if action == "profile":
        return plan["profile"]
    return plan


def main(argv):
    action = argv[0]
    parser = argparse.ArgumentParser(prog=f"milfoil {action}", description=__doc__)
    if action == "experiment":
        parser.add_argument("name", nargs="?", help="Phenomenon ID or number for a runnable template")
        choice = parser.add_mutually_exclusive_group()
        choice.add_argument("--schema", action="store_true", help="Print the experiment JSON Schema")
        choice.add_argument("--describe", action="store_true", help="Show proposed intervention, units and roles")
    else:
        parser.add_argument("document", type=Path, help="Manifest, compiled plan or receipt in JSON or YAML")
        if action == "compare":
            parser.add_argument("other", type=Path, help="Second receipt")
        if action == "fork":
            edit = parser.add_mutually_exclusive_group()
            edit.add_argument("--observe", nargs=2, action="append", metavar=("TEST", "VALUE"),
                              help="Append a result of the selected or an already observed test in its output unit, "
                                   "or null. Give one per independent trial")
            edit.add_argument("--choose", metavar="TEST", help="Resolve a tied preference for this decision")
        if action == "run":
            parser.add_argument("--dry-run", action="store_true", help="Compile without execution")
        if action not in ("compare", "fork"):
            parser.add_argument("--trusted-base", type=Path, help="Enable native evidence for a trusted plan")
    args = parser.parse_args(argv[1:])
    try:
        if action == "experiment":
            result = dispatch("schema" if args.schema else "describe" if args.describe else "template",
                              name=args.name)
        else:
            observation = None
            if getattr(args, "observe", None):
                observation = [dict(test=test, value=json.loads(value)) for test, value in args.observe]
            result = dispatch("compile" if getattr(args, "dry_run", False) else action,
                              read_document(args.document),
                              observation=observation, choice=getattr(args, "choose", None),
                              other=read_document(args.other) if action == "compare" else None,
                              trusted_base=getattr(args, "trusted_base", None))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, RecursionError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
