"""Evaluate finite distributions and discrete channels. All internal logarithms are natural."""

from fractions import Fraction
import math

import numpy as np


def _array(value, rank):
    a = np.asarray(value, dtype=object)
    if a.ndim != rank or not a.size or any(type(v) not in (int, float) for v in a.flat):
        raise ValueError(f"Expected a nonempty rectangular numeric array of rank {rank}.")
    a = a.astype(float)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Inputs must be finite and nonnegative.")
    return a


def _distribution(value, rank=1, *, rows=False):
    a = _array(value, rank)
    mass = a.sum(axis=1 if rows else None, keepdims=True)
    if (a > 1).any() or (np.abs(mass - 1) > 1e-12).any():
        raise ValueError("Probabilities must sum to one per distribution.")
    return a / mass


def _entropy(p):
    positive = p[p > 0]
    return -float(positive @ np.log(positive))


def _kl(p, q):
    mask = p > 0
    if (q[mask] == 0).any():
        return math.inf
    return max(0., float(p[mask] @ (np.log(p[mask]) - np.log(q[mask]))))


def _measure(name, args):
    if name in {"surprisal", "binary-symmetric-capacity", "binary-erasure-capacity"}:
        x = float(_array(args["probability"], 0))
        if x > 1:
            raise ValueError("Probability exceeds one.")
        if name == "surprisal":
            return -math.log(x) if x else math.inf
        if name == "binary-erasure-capacity":
            return (1 - x) * math.log(2)
        return math.log(2) - _entropy(np.array([x, 1 - x]))

    if name == "conditional-mutual-information":
        p = _distribution(args["p"], 3)
        return max(0., _entropy(p.sum(axis=0)) + _entropy(p.sum(axis=1))
                   - _entropy(p.sum(axis=(0, 1))) - _entropy(p))
    if name in {"joint-entropy", "conditional-entropy", "mutual-information", "information-gain"}:
        p = _distribution(args["p"], 2)
        if name == "joint-entropy":
            return _entropy(p)
        if name == "conditional-entropy":
            return max(0., _entropy(p) - _entropy(p.sum(axis=0)))
        return max(0., _entropy(p.sum(axis=0)) + _entropy(p.sum(axis=1)) - _entropy(p))

    if name in {"kraft-sum", "expected-length"}:
        lengths = args["lengths"]
        if not isinstance(lengths, list) or not lengths or any(
                type(n) is not int or not 0 <= n <= 10000 for n in lengths):
            raise ValueError("Expected integer binary code lengths from 0 to 10000.")
        if name == "kraft-sum":
            total = sum(Fraction(1, 1 << n) for n in lengths)
            return {"exact": str(total), "prefix_code_possible": total <= 1, "unit": "1"}
        p = _distribution(args["p"])
        if len(p) != len(lengths):
            raise ValueError("Supply one code length per symbol.")
        return float(p @ lengths)

    p = _distribution(args["p"])
    if name == "entropy":
        return _entropy(p)
    if name == "min-entropy":
        return -math.log(float(p.max()))
    if name == "collision-entropy":
        return -math.log(float(p @ p))
    if name == "rate-distortion":
        return _rate_distortion(p, _array(args["distortion"], 2), float(_array(args["budget"], 0)))
    q = _distribution(args["q"])
    if p.shape != q.shape:
        raise ValueError("Distributions must share the same ordered alphabet.")
    if name == "kl-divergence":
        return _kl(p, q)
    if name == "jensen-shannon-divergence":
        m = (p + q) / 2
        return (_kl(p, m) + _kl(q, m)) / 2
    cross = _entropy(p) + _kl(p, q)
    if name == "cross-entropy":
        return cross
    if name == "perplexity":
        return math.exp(cross)
    raise ValueError(f"Unknown information measure {name}")


def _capacity(w):
    # Blahut-Arimoto. I(p;W) <= C <= max_x D(W_x || pW).
    p = np.full(len(w), 1 / len(w))
    row_h = np.array([_entropy(row) for row in w])
    lower, upper = 0., math.log(min(w.shape))
    for iteration in range(1, 2001):
        output = p @ w
        divergences = -row_h - w @ np.log(output, where=output > 0, out=np.zeros_like(output))
        lower = max(lower, float(p @ divergences))
        upper = min(upper, float(divergences.max()))
        if upper - lower <= 1e-10:
            break
        p = np.maximum(1e-100, p * np.exp(divergences - divergences.max()))
        p /= p.sum()
    return lower, upper, iteration


def _rate_distortion(p, costs, budget):
    # Finite iid source. Subtract the unavoidable row cost, then bisect the rate/distortion slope.
    if costs.shape[0] != len(p):
        raise ValueError("Supply one distortion row per source symbol.")
    keep = p > 0
    p, costs = p[keep], costs[keep]
    minimum = costs.min(axis=1)
    budget -= float(p @ minimum)
    costs = costs - minimum[:, None]
    if budget < 0:
        raise ValueError("Budget is below the minimum possible average distortion.")
    if budget >= (p @ costs).min():
        return 0., 0., 0
    scale = float(costs.max())
    costs, budget = costs / scale, budget / scale
    lower, upper = 0., _entropy(p)  # A deterministic minimum-cost mapping is always feasible.
    lo, hi, slope = 0., None, 1.
    iterations = 0
    for _ in range(50):
        kernel = (costs == 0).astype(float) if budget == 0 else np.exp(-slope * costs)
        q = np.full(costs.shape[1], 1 / costs.shape[1])
        for _ in range(500):
            iterations += 1
            normalizer = kernel @ q
            channel = kernel * q / normalizer[:, None]
            ratio = (p / normalizer) @ kernel
            # Scale the dual weights 1/Z(x) to satisfy every reproduction-symbol constraint.
            penalty = float(np.log(ratio.max()))
            dual = -float(p @ np.log(normalizer)) - penalty - slope * budget
            lower = max(lower, dual)
            q = np.maximum(p @ channel, 1e-100)
            q /= q.sum()
            if penalty <= 1e-11:
                break
        achieved = float(p @ (channel * costs).sum(axis=1))
        if achieved <= budget:
            upper = min(upper, _entropy(p @ channel) - float(p @ [_entropy(row) for row in channel]))
            hi = slope
        else:
            lo = slope
        if upper - lower <= 1e-9 or budget == 0:
            break
        slope = (lo + hi) / 2 if hi is not None else 2 * lo
    return lower, upper, iterations


def calculate(record, args):
    """Report floating point results separately from logical evidence."""
    if not isinstance(args, dict) or args.keys() != record["inputs"].keys():
        raise ValueError(f"Expected exactly {', '.join(record['inputs'])}.")
    unit = args.get("unit", record["unit"])
    if "unit" in args and unit not in ("bits", "nats"):
        raise ValueError("Use bits or nats.")
    divisor = math.log(2) if unit == "bits" else 1.
    name = record["id"]
    if name == "channel-capacity":
        result = _capacity(_distribution(args["channel"], 2, rows=True))
    else:
        result = _measure(name, args)
    if isinstance(result, dict):
        return result
    if isinstance(result, tuple):
        low, high, iterations = result
        if not math.isfinite(low + high) or low > high + 1e-10:
            raise ValueError("Numerical bounds are inconsistent.")
        high = max(low, high)
        return {"unit": unit, "lower": low / divisor, "upper": high / divisor,
                "gap": (high - low) / divisor, "iterations": iterations, "converged": high - low <= 1e-9}
    return {"unit": unit, "value": "infinity" if math.isinf(result) else result / divisor}
