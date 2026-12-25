# Compiled experiments

A manifest describes a question, what can change, competing assumptions, and the quantities to observe. Every experiment enters the same compiler through Python, the CLI or the stateless agent. Existing claim files and single predictions remain usable independently.

## Run and replay

Start with any of the [64 families](phenomena.md). The description shows the proposed contrast, roles, units and domain. The template supplies explicit inputs for a standalone experiment.

```sh
milfoil experiment 19 --describe
milfoil experiment 19 > study.json
milfoil experiment --schema > schema.json
milfoil validate study.json
milfoil profile study.json
milfoil compile study.json > plan.json
milfoil run plan.json > receipt.json
milfoil replay receipt.json > repeated.json
milfoil fork receipt.json > child.json
milfoil run child.json > child-receipt.json
milfoil compare receipt.json child-receipt.json
```

Edit the child before running it to test a change. Source files can be JSON or safe YAML with unique text keys, JSON-compatible values and no aliases. The compiler canonicalizes mapping order and makes defaults explicit. Use quoted decimals or rational strings for fine grid ticks. Quote YAML identifiers such as `"on"` and `"yes"`.

- **Validate** checks structure, roles, output names, units at connections, grid construction and the measurement design. The numerical model checks its physical domain at each evaluated point. An invalid point fails the run with its index. A successful validation can still describe a run larger than the budget.
- **Profile** reports grid cardinalities, logical settings, planned evaluations, upper bounds on model calls, cutoff pairs and declared coverage. These are counts, without wall-clock predictions. `run --dry-run` returns the complete compiled plan.
- **Run** accepts source or checks a compiled plan against the current compiler. The receipt contains the plan, source, result, representative settings and three SHA-256 identities. `manifest_id` covers the expanded source, `plan_id` also covers execution details and runtime identity, and `run_id` includes the result.
- **Replay** verifies the recorded identities, recompiles and executes, then requires the same result digest. Keep original inputs available. Engine identity includes package code, Python and selected dependency versions. Direct native files are hashed. Native toolchains, transitive external imports and hardware can also affect results. Digests detect change and do not authenticate the author.
- **Fork** copies source and records the parent run ID. **Compare** verifies the receipt digests and presents changed sections and results. Use replay to independently rerun either side.

## Declare the experiment

| Field | Contract |
| --- | --- |
| `version`, `question`, `model` | `milfoil/experiment/v1`, a nonempty question, and a family name or number string |
| `kind` | `simulation` by default, `observation` for sampling contexts or `control` for a prescribed intervention. A sweep alone establishes no real-world agency or causation. |
| `stated` | `true` when the question gives the system and every input, as in a textbook or what-if problem. Its rows then carry no forecast ranges, because the answer follows from the inputs exactly. Leave it out for measured or estimated systems. |
| `fixed` | Unchanged numeric inputs in model units |
| `controls` | Named axes. Each is a list of distinct numbers or a grid with `start`, nonzero `step` and positive integer `count`. An empty mapping gives one setting. |
| `projections` | Optional affine input mappings with an offset and control coefficients. Each term consumes its control. Remaining controls bind by name. Coefficients and offsets must produce the destination units. |
| `hypotheses` | Named alternatives binding the same uncertain inputs to different values. Only explicit probabilities in `design.prior` carry probability mass. |
| `worlds` | Generate [causal alternatives](#generate-causal-worlds) from a common table of action and outcome counts |
| `displays` | Distinct outputs to retain, in their declared units |
| `steps` | Optional ordered downstream models. A link connects an earlier output to an input, as it is in the same unit or through a [translation](#join-lenses-in-different-units). Other downstream inputs and outputs use `step.field` names. |
| `sweep` | `mode` defaults to `exact`, `budget` to 10,000 representative evaluations, `seed` to 0 and `retain` to 64 records per collection. Use zero retention for aggregates alone. |
| `targets` | Inclusive minima or maxima on displays, combined by conjunction |
| `crossing` | Optional decimal places for a continuous probability crossing on a known monotone axis |
| `cutoffs` | Ascending grids of thresholds per display. Counts use the inclusive comparison display ≥ threshold. |
| `patterns` | Named ordinal queries on a display within each ordered row |
| `design` | Optional prior, probes, cost unit, measurements, held-out tests, policy or preference snapshot |
| `claims` | Optional independent [solver bindings](plans.md) for the stated question |

Each free input has exactly one source. The compiler rejects missing inputs, overlapping roles, unknown fields and plain links between different units. An input that a lens gained later may stay unstated. The plan then records its neutral value under `neutral`, and the result equals that of the earlier equation. The [controller example](../examples/experiments/controller.yaml) connects a command to a thermal store and looks for a rise followed by a plateau. Each setting starts fresh. Time evolution needs explicit state inputs or a model that implements it.

### Join lenses in different units

What one lens gives is often what another starts from, though each counts it in its own unit. A translation says how the one becomes the other, so the unit changes in plain sight:

```yaml
model: balance
steps:
  - name: water
    model: heat
    links:
      C: {output: volume, times: 4186, reason: Each litre takes 4186 J to warm by one kelvin.}
```

The input is `plus + times × output`. Leave out `plus` for 0 and `times` for 1. Set `whole: true` for an input that counts, and the result is rounded to the nearest whole number. `reason` is required and stays in the receipt. A translated value outside the lens's domain stops the run and names the value it was fed.

## Native sweep execution

A Rust installation batches regular, increasing exact sweeps of one input to renewal, extremes or percolation. The input can be an affine projection of one varying control and fixed controls. Grid numerators and the denominator must fit the exact integer range of binary64. The compiler checks the model domain across the interval and splits at formula changes. Each batch specializes the graph to one varying input, hoists the fixed arithmetic and generates ticks without cumulative rounding.

The optimization accepts 16 through 1,048,576 points. One contiguous column holds up to 8 MiB of values. A single scan counts distinct levels and verifies monotonicity. The summary locates retained thresholds and first witnesses directly in that column. If the entire graph is independent of the varying input, one prediction represents every point and no scan is necessary. Hypotheses, linked steps, explicit cutoff grids, patterns, measurement designs and other unsupported layouts use the streaming evaluator. So do `worst_excess`, `largest` and any sweep that moves `independent`, `excess_scale`, `tail_shape` or `links` away from its neutral value. A reversal in the actual predictions switches to the general summary without repeating any predictions. Bounds on model calls and the interpretation of coverage stay the same.

For a batched run, `plan.engine.kernels.batches` counts native spans and `batch_points` counts outputs computed in those spans. A constant column uses one output. An exact endpoint handled outside the kernel and any refinement probes are excluded. The model-call budget still counts every distinct input and each refinement probe. The execution log records `kernel_batches` and `batch_points`. Replay checks the compiled plan including the native library digest.

## Refine a first crossing

This manifest asks when the probability of departure in the next minute first reaches 30% during a wait of up to ten minutes.

```json
{
  "version": "milfoil/experiment/v1", "model": "renewal",
  "question": "When does the next-minute probability first reach 30%?",
  "fixed": {"horizon": 60, "scale": 300, "shape": 1.5},
  "controls": {"age": {"start": 0, "step": 30, "count": 21}},
  "displays": ["event"], "targets": {"event": {"min": 0.30}},
  "crossing": {"places": 1}
}
```

The first passing grid point is 420 seconds. Between 390 and 420 seconds the model is increasing. Binary search tests the boundaries between possible rounded answers. Eight additional predictions place the crossing between 394.15 and 394.25 seconds, giving **394.2 seconds** to the nearest tenth. An exact tie goes to the lower tick. The rounded estimate can itself fall below the target.

Use one increasing regular grid aligned to the requested decimal places (0–15), one case, no projections or linked steps, and one probability target strictly between zero and one. Supported controls are renewal age or horizon, extremes tail probability and percolation bond probability. Use a minimum except for renewal age with shape below one, where the target is a maximum. An already satisfied target returns `met_at_start`. A target outside the scanned range returns `unreached`. Both require zero extra probes.

The budget and host limit reserve the worst-case probe count before execution. The grid retains its original coverage and statistics. The receipt includes the actual probes in `model_calls`, the bracket as control and prediction pairs, and the backend in `plan.engine.kernels`. Refinement is a numerical estimate subject to floating-point rounding. Replay checks the same backend and, for Rust, the binary digest.

## Read the surface

The [tank](../examples/experiments/tank.yaml) crosses its 19 L limit at the first sampled inflow above 3.75 L/s. The reported grid witness and the separate interval counterexample concern different domains. A finite check covers only evaluated numerical predictions. A sample can disprove a universal claim with a witness, while all passing samples leave it inconclusive. The `claims` bindings must independently express the intended assumptions. The compiler never infers a proof from a display. For reviewed Lean or CalculiX bindings, supply `--trusted-base DIRECTORY` from the host at each compile, run or replay. Native execution has no filesystem isolation.

Axes use sorted names and the last varying axis changes fastest. Regions and crossings follow the declared order within a row. A region can contain one setting. Sensitivities compare first and last levels at the reference corner. Pair interactions report the difference of those effects at the other axis's two endpoints, for up to 64 pairs. These local contrasts can miss interior effects. Samples and compressed representatives have no implied adjacency.

For each display, `observed_cutoffs` counts settings at or above each distinct predicted value, weighted by multiplicity. The receipt keeps the highest thresholds up to the retention limit. Above 100,000 distinct values the summary requests an explicit grid. This descriptive scan does not define the user's decision threshold. A `near_target` witness marks the first floating-point difference within four units in the last place of a bound. The original comparison still stands. Check close decisions independently.

On an ordered exact grid, `trends` counts rises, falls, ties and direction reversals along the fastest varying axis, ignoring ties between opposite directions. Each row starts fresh. For competing cases, `comparison.identical_by_display` groups predictions equal at every evaluated point. With targets, `common_hits` counts settings satisfying them in **all** cases, and `common_example` locates the first. These summaries include unretained settings and require no prior probabilities. A numerical difference alone says nothing about whether a noisy instrument could resolve it.

Ordinal ranks start at zero. Equal ranks require exact ties, and `null` leaves a slot free. Up to 32 patterns can each span 2–32 settings. Matches can overlap but cannot cross rows. Apply the same query to recorded values with `milfoil.patterns.match_series(values, [0, 1, 1])`. Keep amplitude, time and units when deciding whether two matching shapes share a mechanism.

## Explore large spaces

```sh
milfoil profile examples/experiments/resonance.yaml
milfoil run examples/experiments/resonance.yaml > resonance.json
```

The [differential adjustment example](../examples/experiments/resonance.yaml) defines 1,000,001 values for each of two knobs. Only their difference changes stiffness. The compiler groups equal complete projected inputs and preserves integer multiplicities. This reduces 1,000,002,000,001 settings to 2,000,001 evaluations. The expected count above or at 0.5 m is 34,982,535. The count applies to this discrete synthetic model. It does not certify the continuum between settings.

The planner handles constant columns, proportional pairs and groups of up to eight equal-magnitude signed steps at a time. More complex grids may require full enumeration. Exact arithmetic determines tick positions before conversion to model numbers. The runtime also shares identical model inputs within a run. Reuse never depends solely on matching a single observed output.

If an exact run exceeds budget, explicitly choose a coarser study or `mode: sample`. Sampling uses the declared seed and draws logical coordinates without replacement. When exact evaluation fits the budget it takes precedence. Check `coverage`, `covered_points` and `omitted_rows`. A representative includes its zero-based ticks and multiplicity. For a compressed plan, effects and ordinal queries requiring adjacency are unavailable.

Cutoffs vary the question asked of a display. Each observation contributes to a prefix of thresholds. The report merges adjacent tick indices with equal hit counts and records the total passing pairs. The [oscillation example](../examples/experiments/oscillation.yaml) asks about a trillion thresholds from four model predictions. Up to 100,000 distinct interior breaks per case and display are supported.

## Learn which measurement to make

```sh
milfoil run examples/experiments/heat.yaml > heat.json
milfoil fork heat.json --observe 0:outflow_W 25 > observed.json
milfoil run observed.json > updated.json
milfoil compare heat.json updated.json
```

Here 25 W is an illustrative reading. The two hypothetical stores have identical cooling times, so temperature alone gives zero information. Heat flow at five seconds gives about 0.935 expected bits under the declared noise model. In the oscillator, the most informative probe is phase lag at 1 rad/s. These predictions depend on the assumed priors, costs and noise scales.

Each retained row contains any applicable calibration ranges under `forecast_ranges[case][display]`, with `low`, `high` and the calibration population `on`. Missing entries have no applicable calibration. Milfoil derives them from the saved root predictions, including projected inputs. They assume exact inputs and do not propagate through linked lenses.

Each Gaussian probe supplies a positive standard deviation in the output unit and a positive cost. A reading at or above the threshold counts as positive. For a fixed detector, set `threshold` in the same unit, for example `{"sigma":0.07,"cost":1,"threshold":0.5}`. This uses 0.5 at every setting for that display. Omit `threshold` to use the midpoint between the lowest and highest predictions with positive prior weight at each setting. Tests are conditionally independent given the hypothesis. IDs take the form `zero-based-point:display`. Use the selected test ID with an actual reading or `null` for a missing reading. Forecasts alone never update a posterior. A recorded measurement basis guards against silently reinterpreting earlier observations when changing grids, priors, probes or models.

For a single noisy reading with several boundaries, use `{"sigma":0.1,"cost":1,"thresholds":[0.30,0.65]}`. Supply two or more strictly increasing finite values in the readout unit. Each point gives one categorical test with bins in order from `bin_0` upwards. Equality goes into the higher bin. Each boundary counts toward the design cell budget. They all share the same model predictions and the reading costs one test.

If a display predicts the probability of observing a one, use `{"law":"bernoulli","cost":1}` as its probe instead. This uses the predicted probability directly. Readings are 0, 1 or missing. A predicted number between zero and one still needs a scientific justification as a probability. An impossible held-out outcome has infinite log loss.

When targets are hard conditions for a proposed measurement, set `design.require_targets` to `true`. Only settings meeting every target under every declared hypothesis are eligible, including when a target is outside the probes. The report lists excluded points and leaves `next_test` empty if no eligible informative measurement remains. Past observations and held-out scores remain available. By default targets describe the sweep and do not restrict measurement selection.

Supply independent `design.holdout` measurements as a list of `{test, value}` objects. Reserved settings stay outside the next decision and their measurements score the frozen posterior against the prior. Alternatively, `design.policy` can replay [matched trials](investigation.md) to select a first measurement using realized validation bits saved per cost. This requires complete independent comparisons with separate validation. The design matrix is limited to 100,000 point–probe–hypothesis combinations. Profile a broad search first, then design the measurement on a smaller declared set.

### Repeat a measurement

Run any test Milfoil proposed, or one you already ran, as often as you like. Each result counts as further evidence. Give one `--observe` per trial:

```sh
milfoil fork updated.json --observe 0:outflow_W 24 --observe 0:outflow_W 26 > repeated.json
```

In a manifest or an agent request, an entry can carry a `count` of trials with the same result, for example `{"test":"0:listen","value":1,"count":7}`. Agent forks accept one `observation` or an ordered list. In `design.history`, the forecast and expected bits describe a single trial. The probability and surprise cover the whole count.

A tried test stays in the ranking, so `design.next_test` can recommend a repeat. `design.untried_test` then names the best test without a result, or null if none would help. A later result can change that advice. `design.proposed` in the forked manifest keeps an earlier proposal open until you report it. A `null` reading leaves the beliefs unchanged and takes its test out of the ranking until a later reading succeeds.

Only independent trials count separately. Reading the same sample twice with the same instrument error is one observation. Report the trials that failed as well as those that worked.

## Generate causal worlds

Run `milfoil run examples/experiments/couple.yaml` or open **What helps both partners** in the workbench. A couple wants a relationship in which both feel understood and free to pursue their own goals. Which conversation would help them learn the most?

The [example](../examples/experiments/couple.yaml) invents 24 evenings. On eight listening evenings both answered yes seven times, compared with five when supporting individual goals and four when planning together. No personal facts supplied those counts. The same 16 successes appear in all eight worlds.

On a comparable evening chosen in advance, try one mutually welcome activity for the same amount of time. For listening, take turns asking “What matters to you this week?” and reflect back what you heard before offering advice. For goal support, each asks for one practical form of help. For shared planning, agree on one thing to look forward to together. Afterwards, each privately answers “Did I feel understood and free to pursue a goal of my own?” Record 1 for two yeses, 0 otherwise, and leave the reading missing if either person skips it.

### What varies

Use a standalone `causation` simulation with empty `fixed` and `controls`. Set `worlds.basis` to `observed` or `illustrative`, define the binary `outcome`, and supply `successes` and `total` for 2–6 mutually exclusive, exhaustive `actions`. Each occasion contributes once. Use action names as displays. Milfoil generates the hypotheses.

For an action with s successes in n of N occasions, assigning it on every occasion gives success probability **(s + (N − n)q) / N**. Only q is unknown, the success rate on the other occasions under this assignment. Milfoil combines the following alternatives independently for each action.

- **Selection** preserves the other occasions' usual outcomes on average. Assignment yields the overall rate, here 16/24. Perhaps people already choose listening when the evening is going well.
- **Transfer** gives the other occasions the same rate as those where the action was chosen. For listening this gives 7/8.

An action's optional `otherwise: [0.2, 0.8]` replaces those defaults with specific values of q, allowing either direction of effect. A single value fixes that action. The combined grid must have 2–64 worlds. Inspect `result.rows[0].predictions` and `result.worlds.effect_bounds`. The latter compares assignment with the usual mix over **all** q from 0 to 1, even outside the grid. These are identification bounds conditional on the input table. Sampling error, carryover and changes in the mix of occasions are outside this model.

### Which intervention to try

Omit `design` for a comparison alone. To rank feasible interventions, give each a Bernoulli probe and cost. Use `prior: uniform` for equal weight per world or supply probabilities keyed by the generated names. With equal weights and costs, listening gives about 0.046 expected bits, planning together 0.021 and goal support 0.001. At triple the cost for listening, planning comes first. The ranking measures how much a reading could distinguish the worlds. It cannot establish which activity benefits this couple most.

Read `result.worlds.next_intervention` and `result.design.ranking`. Under the default information objective, if no remaining probe distinguishes the worlds the selection is null. Use the usual `fork --observe` workflow with the selected test ID such as `0:listen`, once per trial. You can [repeat](#repeat-a-measurement) the same activity. For real decisions use real counts, check alternative mechanisms and justify the prior. One conversation is weak evidence.

### Would learning change the choice?

Milfoil compares the displayed actions for one future occasion, treating a higher probability of success as better. Only display actions you could adopt. The probes specify which ones you can test. The calculation assumes the same world, independent outcomes given that world, and equal stakes for the final actions. Probe costs affect test priority. They do not measure the benefit or harm of an action.

In the couple example, listening wins outright in five worlds and ties for best in three. Its worst regret is zero. Even learning the exact world would add nothing to the chance of success from choosing optimally. This conclusion depends on the invented counts and alternatives. Changing the `otherwise` rates can change the choice.

Read `result.worlds.decision` in the receipt or open Evidence in the workbench. Beside the reading of the causation lens, the workbench draws the lowest, expected and highest chance of every action, across the worlds still possible. Without weights the mark is the chance nearest the action's own record.

- An action's regret in a world is the gap between its success probability and the best available one. A gap of 0.05 means five percentage points. `robust` lists actions with zero regret in every remaining world. `minimax_regret` lists actions with the smallest worst gap, including ties.
- Without a prior these comparisons use every generated world. With a design they use worlds with positive posterior weight. `best_expected` maximizes weighted success. Its expected regret is `perfect_information_value`, the maximum gain from knowing the world. A contradictory observation leaves the decision null.
- For each eligible test, `ranking` gives the best choices after a 1 or 0 (empty for an impossible reading). Its `value` is the current minimum expected regret minus the average minimum regret after seeing the outcome. Zero means this single reading cannot improve expected success. A different experiment or several readings together might still help.

Set `objective: decision` inside `design` to freeze the test with the highest positive `value_per_cost` for `fork --observe`. `design.untried_test` follows the same ranking. If none qualifies, `design.next_test` and `worlds.next_intervention` are null. One trial can be too weak to change the choice where several would. `design.batch_test` then names the activity whose [repeated trials](#repeat-a-measurement) could add the most, up to its value in `worlds.decision.assumption_values`. It accepts results like the selected test. If absent, repeating any one activity cannot improve the choice. The original information ranking and `design.information_next_test` remain available. This objective uses causal worlds without policy or preference replay.

### What could overturn the recommendation?

`result.worlds.decision.sensitivity` checks each best expected action, including ties. Without a prior it checks the minimax regret choices for losses in individual worlds. Only one action's missing success rate q changes at a time. Observed counts stay fixed.

- `robustness` gives a counterexample from an existing world if the choice already loses somewhere. Otherwise it searches the remaining worlds for each rate's nearest reversal. The named `world` fixes the starting assumptions. Replace just the indicated rate with `counterexample_rate` to obtain the displayed pair of success probabilities.
- `expected` varies the mean of one missing rate while keeping the other means and current world weights fixed. This asks when a rival would win on average. It does not update the posterior.

Milfoil solves for the `boundary` where the two actions tie. The choice loses strictly above or below that point, as indicated by `direction`. The `distance` is the change from the current rate to equality. The counterexample steps across it. Rates are ordered by shortest distance, breaking ties by the larger possible regret at the endpoint in that scenario. If even the endpoint can only tie, that change is omitted. An empty list rules out a strict reversal by a single rate. Several rates could still change together.

For the illustrative couple, consider evenings when they would normally do something else. At a listening success rate of **56.25%** on those evenings, listening ties planning in the all-selection world. At 56%, listening gives 66.5% overall versus 66.67% for planning. To lose **on average** to goal support, the mean missing rate for listening would have to fall below **53.125%**, down from 71.875%.

These challenges explore the full interval from zero to one, even beyond a supplied `otherwise` list. Judge whether each scenario is plausible before drawing conclusions. It adds no probability mass. To prioritize investigation **within** the model, `assumption_values` ranks the expected gain in success probability from learning one rate exactly. It accounts for correlations between actions and may exceed the value of a single noisy observation. In the couple example all values are zero because listening is already optimal in every declared world.

## Agent and Python

```python
from milfoil import compile_experiment, run_experiment, replay, fork, compare
from milfoil.manifest import template

plan = compile_experiment(template("heat"))
receipt = run_experiment(plan)
assert replay(receipt) == receipt
child = fork(receipt)
child["controls"]["C"].append(60)
print(compare(receipt, run_experiment(child))["changed"])
```

Use `milfoil agent` with `{"version":"milfoil/v1","operation":"experiment","action":"template","name":"heat"}`. Actions `describe` and `template` take a name, `schema` takes no additional fields. Other actions accept inline `document` values. Compare uses `other` for the second receipt. Fork optionally takes `observation` with `test` and `value`. Execution through the agent allows up to 100,000 potential model calls. The agent has no default access to memory or native tools.

## World model

Only in an opted-in chat, use `codex-world lab --experiment heat.json --key heat.study` to replay a numerical receipt and remember its identity, coverage and proposed next test. The chat journal stores a compact summary and tracks the file digest. A changed or missing file invalidates the fact and its dependents. Fresh execution is explicit. Experiment summaries cannot contribute solver rewards or count as human choices.

For two equally informative tests, map their IDs to existing option names with `codex-world lab --snapshot lab.timing 0:temperature_K early 1:temperature_K late --when default`. Use the relevant explicit condition. Put that JSON in `design.preference` only when the options mean the same thing. Review the exported labels before sharing. A snapshot is supplied input, with no live journal reads during replay. It can resolve an exact positive top-rate tie involving the original recommendation. Ambiguity produces a neutral card. Learned choices include a brief reason and keep the original scientific ranking. Only actual feedback updates the preference history.

An answer to a card resolves the current decision immediately. For example, if the user picks the later of two tied readings, run `milfoil fork pending.json --choose 1:temperature_K > chosen.json`, then `milfoil run chosen.json > decided.json`. Python and agent forks accept `choice` with that test ID. This also allows correcting an inferred choice. A deferral leaves the card open. Recording the measurement with `fork decided.json --observe` consumes the choice. Record the human feedback separately in World Model. Forks and replays never train the preference model.
