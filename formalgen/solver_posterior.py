"""Compare a fresh PyMC fit with a pinned PosteriorDB reference posterior."""

from importlib import import_module
from importlib.util import find_spec
from importlib.resources import files
import json
import math

from .solver_evidence import Claim, Evidence


_LIMITATIONS = ("The evidence compares finite Monte Carlo samples for the named model and dataset.",)
_SEED = 2027
_CHAINS = 4
_WARMUP = 1000
_DRAWS = 800
_MAX_MEAN_ERROR_SD = 0.15
_MAX_QUANTILE_ERROR_SD = 0.30
_MAX_RHAT = 1.02
_MIN_BULK_ESS = 200


def _fit_eight_schools(pm, data):
    with pm.Model(coords={"school": list(range(1, data["J"] + 1))}):
        mu = pm.Normal("mu", mu=0, sigma=5)
        tau = pm.HalfCauchy("tau", beta=5)
        offset = pm.Normal("offset", mu=0, sigma=1, dims="school")
        theta = pm.Deterministic("theta", mu + tau * offset, dims="school")
        pm.Normal("y", mu=theta, sigma=data["sigma"], observed=data["y"], dims="school")
        return pm.sample(draws=_DRAWS, tune=_WARMUP, chains=_CHAINS, cores=1, random_seed=_SEED,
                         target_accept=0.98, progressbar=False, compute_convergence_checks=False)


# ArviZ's statistics alone: the whole of ArviZ loads matplotlib, which can fail on a busy Mac whose font cache is cold.
# Before ArviZ 1 they lived in arviz itself.
_STATISTICS = "arviz_stats" if find_spec("arviz_stats") else "arviz"


def _compare(samples, reference, np, az):
    variables = ["mu", "tau", "theta"]
    ess = az.ess(samples, var_names=variables, method="bulk")
    rhat = az.rhat(samples, var_names=variables)
    comparisons = {}
    for name, stats in reference.items():
        variable, bracket, index = name.partition("[")
        coordinates = {"school": int(index.rstrip("]"))} if bracket else {}
        values = samples.posterior[variable].sel(coordinates).values.flatten()
        mean = float(values.mean())
        quantiles = np.quantile(values, [0.05, 0.95]).tolist()
        mean_error = abs(mean - stats["mean"]) / stats["sd"]
        quantile_error = max(abs(a - b) for a, b in zip(quantiles, stats["q05_q95"], strict=True)) / stats["sd"]
        bulk_ess = float(ess[variable].sel(coordinates).item())
        rh = float(rhat[variable].sel(coordinates).item())
        if len(values) != _CHAINS * _DRAWS or not all(
            math.isfinite(value) for value in (mean, bulk_ess, rh, *quantiles)
        ):
            raise ValueError("Sampler did not return complete, finite results and diagnostics")
        comparisons[name] = {
            "mean": mean, "q05_q95": quantiles, "reference": stats, "rhat": rh, "bulk_ess": bulk_ess,
            "mean_error_sd": mean_error, "max_quantile_error_sd": quantile_error,
            "passed": (mean_error <= _MAX_MEAN_ERROR_SD and quantile_error <= _MAX_QUANTILE_ERROR_SD
                       and rh <= _MAX_RHAT and bulk_ess >= _MIN_BULK_ESS),
        }
    return comparisons


def compare_posterior(claim: Claim) -> Evidence:
    def evidence(status, **details):
        return Evidence("pymc", claim.id, "uncertainty", status, details, _LIMITATIONS)

    benchmark = claim.parameters["posterior_benchmark"]
    if benchmark != "posteriordb/eight-schools":
        return evidence("error", reason="Unknown posterior benchmark")

    try:
        pm, np, az = (import_module(name) for name in ("pymc", "numpy", _STATISTICS))
        asset = json.loads(files("formalgen").joinpath("data/posteriors/eight-schools.json").read_text())
        samples = _fit_eight_schools(pm, asset["data"])
        comparisons = _compare(samples, asset["reference"], np, az)
        divergences = int(samples.sample_stats.diverging.sum())
    except ImportError as error:
        return evidence("unavailable", reason=str(error))
    except (OSError, ValueError, RuntimeError) as error:
        return evidence("error", reason=str(error))

    status = "supported" if divergences == 0 and all(row["passed"] for row in comparisons.values()) else "inconclusive"
    return evidence(status, benchmark=benchmark, source=asset["source"], variables=comparisons,
                    divergences=divergences, seed=_SEED, chains=_CHAINS, draws_per_chain=_DRAWS,
                    warmup_per_chain=_WARMUP, pymc_version=pm.__version__, thresholds={
                        "mean_error_sd": _MAX_MEAN_ERROR_SD, "quantile_error_sd": _MAX_QUANTILE_ERROR_SD,
                        "rhat": _MAX_RHAT, "min_bulk_ess": _MIN_BULK_ESS, "max_divergences": 0,
                    })
