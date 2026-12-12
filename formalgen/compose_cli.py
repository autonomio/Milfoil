"""Compose mechanisms from local papers through the API or Codex CLI."""

import argparse
import json
from pathlib import Path

from .codex_client import make_client
from .composition import run
from .papers import paper_paths


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solvergen compose", description=__doc__)
    parser.add_argument("papers", nargs="+", type=Path, help="Local PDF or text files and corpus directories")
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--goal")
    goal.add_argument("--goal-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("api", "cli"), default="cli",
                        help="Model backend (default: %(default)s)")
    parser.add_argument("--model", default="gpt-6.1-sol",
                        help="Model ID for the selected backend (default: %(default)s)")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout-s", type=int, default=1800, help="Time limit per Codex CLI call")
    parser.add_argument("--representation", choices=("static_maps", "continuous_chain"))
    args = parser.parse_args(argv)
    if args.max_attempts < 1 or args.timeout_s < 1:
        parser.error("Attempt and timeout limits must be positive")
    try:
        papers = paper_paths(args.papers)
        objective = args.goal if args.goal is not None else args.goal_file.read_text(encoding="utf-8")
        client = make_client(args.backend, **({"timeout_s": args.timeout_s} if args.backend == "cli" else {}))
        result = run(client, papers, objective, args.output, max_attempts=args.max_attempts,
                     llm_model=args.model, required_representation=args.representation)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 2
