"""Replay all four possible states. Tests reveal one of two independent binary features."""

import json
from math import expm1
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


def transfer():
    """Compare exponential and linear decay on omissions, then test on passive cooling."""
    from formalgen.discovery import compare_models, measurement_design
    from formalgen.phenomena import heat, learning

    rate = -expm1(-2 * 3 / 20)
    predictions = {str(n): dict(compound=(1 - rate)**n, linear=max(0, 1 - n * rate)) for n in range(1, 7)}
    design = measurement_design(predictions, {"compound": .5, "linear": .5}, readout="remaining",
                                unit="fraction", sigma=.1, costs=dict.fromkeys(predictions, 1),
                                cost_unit="observation")
    strength, source = 1, {}
    for n in (1, 2, 3):
        strength = learning.predict(strength, rate, 0)["next_expectation"]
        source[str(n)] = strength
    target = {str(n): (heat.predict(320, 300, 2, 20, 0, n * 3)["temperature_K"] - 300) / 20
              for n in (4, 5, 6)}
    return compare_models(design, source, target, codes={"linear": "0", "compound": "10"},
                          baseline="linear", unit="fraction")


if __name__ == "__main__":
    print(json.dumps(dict(mean_cost=benchmark(), simulated_transfer=transfer()), indent=2))
