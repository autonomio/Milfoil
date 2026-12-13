# Plans and evidence

A plan groups related claims into a JSON object with a `claims` array. Use the same input for Python, the CLI and the [agent](agents.md). Start with [one bound](../examples/solvergen/tank.json) or [a spring checked five ways](../examples/solvergen/spring.json).

## Write a claim

```json
{
  "claims": [{
    "id": "range",
    "statement": "For x in [1, 3], x is at most 3.",
    "question": "mathematical_possibility",
    "parameters": {
      "interval": {"box": {"x": [1, 3]}, "expression": "x", "target": [1, 3]},
      "z3": {
        "variables": {"x": "real"},
        "assumptions": [
          {"coefficients": {"x": 1}, "op": ">=", "rhs": 1},
          {"coefficients": {"x": 1}, "op": "<=", "rhs": 3}
        ],
        "target": {"coefficients": {"x": 1}, "op": "<=", "rhs": 3}
      }
    },
    "stages": [
      {"solvers": ["interval"]},
      {"solvers": ["z3"], "requires_support": ["interval"]}
    ]
  }]
}
```

Save as `range.json` and run `solvergen range.json`. Both checks should report `supported` with the solvers extra installed. To collect independent results even when the first is inconclusive, put both names in the same `solvers` array in one stage.

| Field | Contract |
| --- | --- |
| `id`, `statement` | Nonempty strings. Use a unique ID per claim. |
| `question` | One of `logical_possibility`, `mathematical_possibility` (default), `physical_feasibility`, `practical_feasibility` or `empirical_validity`. This labels the question. It cannot change the strength of the evidence. |
| `assumptions`, `domain`, `units` | Optional list of strings and two objects. Copy the relevant constraints into the actual solver bindings. Text alone does not constrain a solver. |
| `parameters` | An object keyed by solver name. Supply a binding object for each scheduled solver. An optional [investigation](investigation.md) orders checks by expected gain. |
| `stages` | A nonempty array. Each stage lists one or more distinct solvers. Schedule each solver once per claim. Optional `requires_support` names solvers from earlier stages. All must report support for this stage to run. |

## Choose a backend

| Name | What it checks | Binding or example |
| --- | --- | --- |
| `interval` | Exact arithmetic enclosure over a closed box | [Tank](../examples/solvergen/tank.json). Use `box`, `expression`, `target` and optional `integer_variables`. Each binary node is `[operator, left, right]` with `+`, `-` or `*`. Maximum 63 nodes. |
| `z3` | Whether an affine target follows from affine assumptions | [Range](../examples/solvergen/information-routing.json). Declare `int` or `real` variables and comparisons with `coefficients`, `op` and `rhs`. Use `<`, `<=`, `==`, `!=`, `>=` or `>`. |
| `information` | Finite discrete entropy implications using Shannon inequalities | [Two implications](../examples/solvergen/information.json). Up to six variables. An abstract entropy vector may have no realizing distribution. |
| `lean` | A named theorem against a supplied proposition and allowed axioms | [Standalone](../examples/solvergen/spring.json) or [Mathlib project](../examples/equations/information-proofs.json). Supply certificate, theorem and proposition. Select standalone mode or a Lake project. |
| `scipy` | An undamped oscillator trajectory at one parameter point | [Spring](../examples/solvergen/spring.json). Supply mass, stiffness, time, initial displacement, expected displacement and absolute tolerance. |
| `calculix` | Simulation readouts and mesh convergence | [Pressure](../examples/calculix/pressure.json). Supply a model, protocol and at least two meshes using trusted decks or deck files. |
| `pymc` | A seeded spring prior prediction or a fitted posterior reference | [Spring](../examples/solvergen/spring.json) or [eight schools](../examples/solvergen/posteriordb-eight-schools.json). Keep diagnostics and comparison tolerances. |
| `coolprop` | A property at a supplied thermodynamic state | [Water](../examples/equations/coolprop-water.json). Use a canonical fluid, two distinct state properties, output code and target interval in SI units. |

For rational inputs use JSON integers or exact strings such as `"0.1"` and `"1/3"`. For a point use equal endpoints. Reusing the same variable in an interval expression can widen an enclosure. An enclosure that extends past the target needs a verified witness before it can disprove the claim.

The CLI resolves relative certificate, project and deck paths against the plan's directory. Use only trusted inputs for native tools. Preserve the plan with its referenced files. The output omits the parameter bindings.

## Read the result

Look under `profiles[question]` for the claim ID. Each profile returns the claim metadata, an ordered `evidence` array and, when requested, an investigation trace. Each evidence row has `solver`, `claim_id`, `kind`, `status`, `details`, `limitations` and an optional counterexample value.

| Status | Interpretation and next step |
| --- | --- |
| `supported` | The encoded check succeeded within its stated scope. Check the encoding against the original question. |
| `counterexample` | The solver found a violating case. Inspect the witness and replay its inputs. |
| `inconclusive` | The check cannot decide. Inspect the reason, assumptions or tolerance. |
| `unavailable` | A dependency or required resource is missing. Check the [installation](install.md). |
| `error` | A binding or execution failed. Inspect the details before retrying. |
| `skipped` | A prerequisite failed or a binding was omitted. Inspect earlier evidence. |

A failed prerequisite does not erase earlier evidence. Keep conflicting results visible. Different solvers can cover different domains, as in the spring example where the Lean theorem uses integer millimetres and the interval calculation covers continuous extensions.
