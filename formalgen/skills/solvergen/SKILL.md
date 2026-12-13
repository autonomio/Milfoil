---
name: solvergen
description: Use SolverGen directly to check scientific claims, calculate equations, run phenomenon models or compare proposed observations. Apply I Ching or BaZi to generate testable hypotheses about change and relationships. Use for explicit SolverGen requests and evidence checks that fit its models. Keeps chat memory off.
---

# SolverGen

Use the installed `solvergen` in the current turn. No worker, API key or chat history is needed. Leave persistent memory to the separately requested world-model workflow.

Start with the quantity the user needs, its units, the admissible inputs and what would disprove the claim. Check the installed interface with `solvergen --version` and `solvergen agent --schema`. Send one JSON object per call on stdin. Discover IDs with

```sh
echo '{"version":"solvergen/v1","operation":"catalog"}' | solvergen agent
```

- **Equation.** Set `operation` to `equation` and `reference` to `catalog/id`. Read the source, domain and units before adding `check`. For an executable information record, `example: true` runs the built-in case.
- **Prediction.** Use `phenomenon` and a model `name`. Omitting `inputs` runs the example. Replace it with a complete object in the declared units for the user's case. `check: true` replays fixed cases, which are separate from the user's prediction. Check the transfer limits before applying a model in a different domain.
- **Claim.** Use `evaluate` with an inline `claims` array. State assumptions explicitly and check that each solver binding expresses the intended claim. Use integers or rational strings for exact bounds. For an existing trusted local plan, `solvergen PLAN.json` resolves file references beside it. Only run Lean projects or CalculiX decks from trusted sources.
- **Next observation.** Use `investigate` with justified prior probabilities, conditional likelihoods and comparable costs. Report expected bits per cost and any conflict.

`ok` means a request ran. Inspect every evidence status and any counterexample, skipped prerequisite or missing dependency. Report the result with units, assumptions, limits and a reproducible input. Distinguish a mathematical bound, a simulation, a reference check and measured data.

## I Ching and BaZi

Use `operation: "symbolic"` for questions about change or relationships. State a focal activity in `subject`. These readings generate hypotheses only.

- For I Ching use `"iching":{"hexagram":63,"moving":[2,4]}` or six bottom-up `lines` (6–9). For a real comparison, fix six meaningful bottom-up `positions` before inspecting the result. Each needs a unique `name` and boolean `before` and `after`. For a model threshold use `model`, `output`, `at_least` and complete input objects in place of the two booleans. Explain the order and test sensitivity. Never fill gaps just to make six.
- For BaZi use normalized `year`, `month`, `day`, `hour` pairs with optional `period`, or describe the focal activity's peers, outputs, controlled assets, constraints and supports. Omit uncertain polarity. Example for a service desk

```sh
echo '{"version":"solvergen/v1","operation":"symbolic","subject":"Service desk","bazi":{"factors":[{"name":"exception reports","role":"output"},{"name":"backlog","role":"constraint"}]}}' | solvergen agent
```

Combine both objects in one request. A factor with `"when":"indicator"` follows the identically named position. Inspect `priority` and use `selected_tests` as zero-based indices into `bazi.tests`. With installed texts, set top-level `"excerpts":true` for the edition's passages. Use `solvergen texts find "phrase" --work iching` or `--work sanming` for context. Cite the passage separately from your mapping. Choose one proposed mechanism, a rival and a measurement that would discriminate. Check independently before drawing conclusions. Do not infer personal outcomes.
