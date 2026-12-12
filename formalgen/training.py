"""Inspect measured ML training references and check paired comparisons."""

import argparse
from collections import defaultdict
from importlib.resources import files
import json

from .solver_evidence import Claim
from .solvergen import Stage, evaluate


def _metrics(row):
    # All pairs have equal token budgets and identical evaluation targets.
    return {
        "energy_mj": row["cpu_mj"] + row["gpu_mj"] + row["dram_mj"],
        "elapsed_ns": row["elapsed_ns"],
        "nll_micronats": row["nll_micronats"],
        "correct": row["correct"],
    }


def _comparisons(rows):
    groups = defaultdict(dict)
    for row in rows:
        dense, sparse = map(_metrics, (row["dense"], row["sparse"]))
        for metric in dense:
            delta = dense[metric] - sparse[metric]
            key = row["device"], row["width"], metric
            groups[key][f"seed_{row['seed']}"] = -delta if metric == "correct" else delta

    for (device, width, metric), gains in sorted(groups.items()):
        # Every convex combination includes the individual seeds as vertices.
        weights = {name: 1 for name in gains}
        constraints = [{"coefficients": {name: 1}, "op": ">=", "rhs": 0} for name in gains]
        constraints.append({"coefficients": weights, "op": "==", "rhs": 1})
        binding = {"variables": dict.fromkeys(gains, "real"), "assumptions": constraints,
                   "target": {"coefficients": gains, "op": ">", "rhs": 0}}
        claim = Claim(
            f"{device}-{width}-{metric}",
            f"Sparse improves {metric} for every mixture of the recorded paired seeds.",
            question="empirical_validity",
            domain={"device": device, "width": width, "paired_gains": gains},
            assumptions=("Trust the recorded measurements, including background activity.",),
            parameters={"z3": binding},
        )
        yield evaluate(claim, (Stage(("z3",)),))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solvergen training", description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu"))
    parser.add_argument("--check", action="store_true", help="Check the matched dense and sparse runs with Z3")
    args = parser.parse_args(argv)
    datasets = []
    for name in ("m1-max", "efficientllm"):
        path = files("formalgen").joinpath(f"data/training/{name}.json")
        dataset = json.loads(path.read_text(encoding="utf-8"))
        rows = [r for r in dataset["observations"] if not args.device or r["device"] == args.device]
        if rows:
            dataset["observations"] = rows
            if args.check and name == "m1-max":
                dataset["comparisons"] = list(_comparisons(rows))
            datasets.append(dataset)
    print(json.dumps(datasets, indent=2))
