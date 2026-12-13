---
name: solvergen
description: Use SolverGen directly to check scientific claims, calculate equations, run phenomenon models or compare proposed observations. Use for explicit SolverGen requests and evidence checks that fit its models. Keeps chat memory off.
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
