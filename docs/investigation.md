# Choosing the next observation

Rank experiments by the expected information about a named hypothesis per unit cost.
The [experiment plan](../examples/solvergen/investigation.json) models two possible rates.
The long test is more informative on its own. The short test yields more bits per minute.

```sh
solvergen investigate examples/solvergen/investigation.json
solvergen investigate examples/solvergen/adaptive-investigation.json
solvergen phenomena growth --generalize 2
solvergen phenomena heat --generalize 10
solvergen examples/solvergen/information-routing.json
codex-world lab --test-first engineering.fix direct alternative --costs 2 5
python -m benchmark.information_decisions
```

Declare a finite prior and a positive cost and outcome distribution per test and
hypothesis. Use one cost unit. Supply `observations` in order, e.g.
`[{"test":"short","outcome":"high"}]`. Each test can be consumed once. Use distinct
IDs for independent repeats. Test outcomes must be independent given each hypothesis.
A missing outcome (`null`) leaves the posterior unchanged. A zero-probability
observation stops inference and leaves the posterior undefined.

The [expected gain](https://arxiv.org/pdf/1606.06758#page=17) averages the
KL divergence from prior to posterior, with the posterior in the numerator.
The history records the forecast before observing each outcome, surprise in bits,
posterior KL and signed reduction in entropy. A surprising outcome can increase
uncertainty. These quantities depend on the supplied probability model.

For [solver plans](../examples/solvergen/information-routing.json), include
`parameters.investigation` to order the checks within each stage sequentially.
Model the status conditional on a decisive result. Only `supported` and
`counterexample` update the probabilities. Use this option for comparable
checks with the stated conditional independence. All required checks still run
and return evidence in declaration order. The standard parallel schedule,
prerequisites and proof requirements remain available. The chat receipt keeps
the calculation separate from solver evidence.

For simulations, pass `design` to `simulation.test` or `simulation.loop`.
Use the experiment plan plus a `points` object mapping each test ID to an
admissible `parameters` and `inputs` pair. The highest-ranked informative point
is fixed before simulation. A restart keeps the saved selection.

For competing models use `discovery.composition_design(candidates, points, prior,
readout="y", sigma=1, costs=costs, cost_unit="minutes")` with trusted static
compositions sharing an interface. Pass the result as `design`. The binary
measurement tests whether the common readout reaches the midpoint of the
extreme active predictions, assuming additive Gaussian noise of standard
deviation `sigma`. Only a mesh-stable readout with matching units updates the
comparison. This leaves the numerical verdict and proof obligations unchanged.
Rebuild the design when revising a candidate or point.

`phenomena --discriminate` replays one such decision on paired forecasts with
equal priors and costs. Noise in the examples is illustrative, in percentage
points for growth and W/m² for heat. Ranking uses predictions alone. The
selected measurement is then revealed for a retrospective update.

`--generalize SIGMA` selects a fixed forecast using
[two-part minimum description length](https://homepages.cwi.nl/~pdg/presentations/MDLtutorial.PDF#page=14).
It adds the model code length to calibration log loss. The two predefined
forecasts each cost one bit. It then scores the frozen choice against the
baseline on 2014–15 for growth or all 140 °C and 160 °C groups for heat.
The result measures threshold prediction under the stated assumptions.
For mutations and transfers, use [custom codes and splits](discovery.md).

The [adaptive example](../examples/solvergen/adaptive-investigation.json) compares
three ways to pick a first test. Each earlier episode must be an independent
repeat with the same prior, menu, likelihoods and costs. Record every outcome
and a separate later validation measurement, conditionally independent given
the hypothesis. Use a unique episode ID and positive validation probabilities.
Use `null` for missing results. Incomplete episodes earn no credit.

For each strategy the runtime compares validation log loss before and after
only its chosen probe. It divides bits saved by probe cost, excluding the common
cost of validation. Two complete episodes are required to depart from the
default of expected bits per cost. A positive leader over the last `window`
complete episodes can change the next choice. The report scores each decision
using only earlier episodes and retains the original information ranking.
Past trials never update the new subject's posterior. The simulation supervisor
checks the selected point against its frozen decision before accepting a result.
This replay needs matched trials. Selectively collected single-probe histories
cannot support that comparison.

## Learning signals in the [world model](world-model.md)

The learning phenomenon scores the Bernoulli interpretation of each reward.
Preference feedback records log loss from the saved forecast before applying
the answer. `--preferences` reports cumulative bits saved against a fair coin.
Rules, one-offs, deferrals and solver outcomes do not count as judgments.
For `--test-first`, specifying two costs selects the highest expected information
per cost about the corresponding support rate under independent Beta(1,1) priors
and exchangeable decisive trials. Omitting costs retains UCB1.
