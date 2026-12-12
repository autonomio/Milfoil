"""Replay all four possible states. Tests reveal one of two independent binary features."""

import json
from statistics import mean

from formalgen.inference import Investigation


def benchmark():
    states = ("00", "01", "10", "11")

    def reveals(index, cost):
        likelihoods = {h: {bit: int(h[index] == bit) for bit in "01"} for h in states}
        return dict(cost=cost, likelihoods=likelihoods)

    tests = {"expensive": reveals(0, 8), "quick": reveals(0, 1),
             "repeat": reveals(0, 1.5), "different": reveals(1, 2)}
    results = {}
    for mode in ("declared", "cheapest", "information"):
        costs = []
        for state in states:
            study = Investigation(dict.fromkeys(states, .25), tests, "relative")
            cost = 0
            remaining = list(tests)
            while remaining:
                if mode == "information":
                    name = study.rank(remaining)[0]["test"]
                elif mode == "cheapest":
                    name = min(remaining, key=lambda n: tests[n]["cost"])
                else:
                    name = remaining[0]
                remaining.remove(name)
                cost += tests[name]["cost"]
                row = tests[name]["likelihoods"][state]
                study.observe(name, max(row, key=row.get))
                if max(study.current.values()) == 1:
                    if study.current[state] != 1:
                        raise ValueError(f"{mode} identified the wrong state")
                    costs.append(cost)
                    break
        if len(costs) != len(states):
            raise ValueError(f"{mode} did not distinguish all hypotheses")
        results[mode] = mean(costs)
    return results


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
