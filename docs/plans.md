# Plans and evidence

A plan groups related claims into a JSON object with a `claims` array. Use the same input for Python, the CLI and the [agent](agents.md). Start with [one bound](../examples/milfoil/tank.json) or [a spring checked five ways](../examples/milfoil/spring.json).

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

Save as `range.json` and run `milfoil range.json`. Both checks should report `supported` with the solvers extra installed. To collect independent results even when the first is inconclusive, put both names in the same `solvers` array in one stage.

| Field | Contract |
| --- | --- |
| `id`, `statement` | Nonempty strings. Use a unique ID per claim. Leave out the statement beside a shared model. |
| `question` | One of `logical_possibility`, `mathematical_possibility` (default), `physical_feasibility`, `practical_feasibility` or `empirical_validity`. This labels the question. It cannot change the strength of the evidence. |
| `assumptions`, `domain`, `units` | Optional list of strings and two objects. Copy the relevant constraints into the actual solver bindings. Text alone does not constrain a solver. |
| `parameters` | An object keyed by solver name. Supply a binding object for each scheduled solver, or one [shared model](#share-one-model). An optional [investigation](investigation.md) orders checks by expected gain. |
| `stages` | A nonempty array. Each stage lists one or more distinct solvers. Schedule each solver once per claim. Optional `requires_support` names solvers from earlier stages. All must report support for this stage to run. |

## Share one model

`sympy`, `z3`, `scipy`, `pymc` and `simpy` can all answer the same question. Write one small model in `parameters.model` and list them in one stage. [One example](../examples/milfoil/shift.json) asks whether an early shift gets you home on time more often than a split shift.

```json
{
  "claims": [{
    "id": "early-or-split",
    "parameters": {
      "model": {
        "quantities": {
          "early": {"low": 0, "high": 1},
          "split": {"low": 0, "high": 1}
        },
        "result": "lead",
        "formula": "early - split",
        "claim": [">", 0],
        "data": [
          {"of": "early", "yes": 8, "total": 10},
          {"of": "split", "yes": 7, "total": 10}
        ]
      }
    },
    "stages": [{"solvers": ["sympy", "z3", "scipy", "pymc", "simpy"]}]
  }]
}
```

Leave out `statement`, `domain` and `units`. Milfoil writes them from the model, so the claim says exactly what was calculated.

| Field | Contract |
| --- | --- |
| `quantities` | 1 to 12 names with `low` and `high`, how far each could plausibly be. Optional `best` defaults to the middle. Optional `unit`. Set `each_time` to true if it differs on every occasion. Otherwise it is one fixed unknown. Set `choice` to true if someone decides it. PyMC and SimPy then give the odds at `best`, and the values in its range with the best and the worst odds. |
| `result`, `unit` | The one number that answers the question and its optional unit. If luck decides, as with goals scored, make it the chance of a yes, write that chance out as the formula and claim `[">", 0.5]`. The average over the runs is then the odds. |
| `formula` | The result from the quantities. Use `+ - * / **`, numbers, `pi`, `exp`, `log`, `sqrt`, `sin`, `cos`, `floor`, `abs`, `min` and `max`. Every quantity must enter it. Milfoil parses this text and never executes it. |
| `claim` | What would make the answer yes, as `["<", number]`. Use `<`, `<=`, `>` or `>=`. |
| `while` | Optional comparisons that must hold for the formula to apply, such as `"load < 1"`. Up to six. |
| `occasions` | Optional. Average the result over up to 1,000 occasions. At least one quantity must differ each time. |
| `data` | Optional reported results, up to 20. Use `{"of": name, "yes": 8, "total": 10}`, `{"of": name, "events": 118, "over": 3}` or `{"of": name, "values": [4.1, 3.8]}`. Add `sd`, the error of one measurement, if the values do not differ. If results vary between occasions, put them on their typical level and add an `each_time` quantity for the swing around it. |

Reported results narrow the ranges for all five solvers. Milfoil refuses a formula without a value somewhere in the ranges, and results that do not fit the rest of the model. The message says what to change.

| Solver | Always | Cannot |
| --- | --- | --- |
| `sympy` | Gives the formula, where the answer flips and what moves it most | Give odds |
| `z3` | Looks for the nearest case where the answer fails, or proves there is none in the ranges | Say how likely a failure is |
| `scipy` | Finds the best and worst result | Prove those are the extremes |
| `pymc` | Updates the odds from the results, or says what to measure first | Learn without results |
| `simpy` | Plays it out 1,000 times with the uncertain quantities varying, and shows what the answer hinges on | Show that its rules match real life |

Read the finding in `details.says`. The numbers behind it are beside it. No solver can tell whether the model fits the situation, so check the formula and the ranges first.

Seeds are fixed and limits count steps, so a repeat gives the same numbers. Z3 reads a formula exactly if it has no `pi`, `exp`, `log`, `sin` or `cos` and its powers are square roots or whole numbers up to 12. For the others, and where it cannot settle one, intervals rounded outward cover the ranges instead and `details.method` says so. PyMC draws four chains and leaves the odds out if they do not settle.

## Add code to the model

`simpy` and `pymc` can also take code for what one formula cannot hold. SimPy plays out steps that feed each other, such as a queue, stock or rivals' prices. PyMC learns a trend, or how much groups differ, from reported results. Put the code in `parameters.fuller`, beside `parameters.model`. It works out the same `result`. [One example](../examples/milfoil/fuller.json) follows a fish pond year by year and forecasts sales from the last twelve months.

```json
"fuller": {
  "pymc": {
    "data": {"sales": [82, 85, 91, 88, 94, 99, 97, 103, 104, 110, 108, 115]},
    "code": "level = Normal('level', 100, 50)\nrise = Normal('monthly_rise', 0, 10)\nswing = HalfNormal('monthly_swing', 20)\nNormal('sales', level + rise*arange(12), swing, observed=data['sales'])\nsales_next_month = Normal('next_month', level + rise*12, swing)"
  }
}
```

| Field | Contract |
| --- | --- |
| `simpy.code` | Plays out one run and sets the result. Milfoil plays it 1,000 times. `env`, the resources of SimPy, draws such as `exponential(mean)` and the quantities of the model are ready by name. |
| `simpy.quantities` | Optional. Up to 12 unknowns that the formula leaves out, in the format of the model. |
| `pymc.code` | Says what could have produced the reported numbers and draws the result. Write the distributions of PyMC without `pm.` in front. |
| `pymc.data` | 1 to 20 named lists of reported numbers. |

The answer from the code comes first in `details.says`, then what the formula alone gives. If the formula does not allow that answer, the two disagree and the status is `inconclusive`. Find out which one is wrong and correct it. `details.small` keeps what the solver found from the formula.

Milfoil checks every word of the code against a short list before it runs. Imports, classes, files and hidden attributes are refused. The code then runs in a process of its own, without the settings and keys of the one that started it. One SimPy run may take 200,000 steps, where an event counts as ten. After 240 seconds of computing or 3 GB of memory the process is stopped, and the check returns an error instead of a partial answer.

Only a local desk and the command line take code. They need macOS or Linux for it. A solver that runs only on your computer is refused on a hosted desk in the same way.

## Choose a backend

| Name | What it checks | Binding or example |
| --- | --- | --- |
| `sympy`, `simpy` | A [shared model](#share-one-model) only | [Shift](../examples/milfoil/shift.json) |
| `interval` | Exact arithmetic enclosure over a closed box | [Tank](../examples/milfoil/tank.json). Use `box`, `expression`, `target` and optional `integer_variables`. Each binary node is `[operator, left, right]` with `+`, `-` or `*`. Maximum 63 nodes. |
| `z3` | A shared model, or whether an affine target follows from affine assumptions | [Range](../examples/milfoil/information-routing.json). Declare `int` or `real` variables and comparisons with `coefficients`, `op` and `rhs`. Use `<`, `<=`, `==`, `!=`, `>=` or `>`. |
| `information` | Finite discrete entropy implications using Shannon inequalities | [Two implications](../examples/milfoil/information.json). Up to six variables. An abstract entropy vector may have no realizing distribution. |
| `lean` | A named theorem against a supplied proposition and allowed axioms | [Standalone](../examples/milfoil/spring.json) or [Mathlib project](../examples/equations/information-proofs.json). Supply certificate, theorem and proposition. Select standalone mode or a Lake project. |
| `scipy` | A shared model, or an undamped oscillator trajectory at one parameter point | [Spring](../examples/milfoil/spring.json). Supply mass, stiffness, time, initial displacement, expected displacement and absolute tolerance. |
| `calculix` | Simulation readouts and mesh convergence | [Pressure](../examples/calculix/pressure.json). Supply a model, protocol and at least two meshes using trusted decks or deck files. |
| `pymc` | A shared model, a seeded spring prior prediction or a fitted posterior reference | [Spring](../examples/milfoil/spring.json) or [eight schools](../examples/milfoil/posteriordb-eight-schools.json). Keep diagnostics and comparison tolerances. |
| `coolprop` | A property at a supplied thermodynamic state | [Water](../examples/equations/coolprop-water.json). Use a canonical fluid, two distinct state properties, output code and target interval in SI units. |

For rational inputs use JSON integers or exact strings such as `"0.1"` and `"1/3"`. For a point use equal endpoints. Reusing the same variable in an interval expression can widen an enclosure. An enclosure that extends past the target needs a verified witness before it can disprove the claim.

The CLI resolves relative certificate, project and deck paths against the plan's directory. Use only trusted inputs for native tools. Preserve the plan with its referenced files. The output omits the parameter bindings.

## Add a solver

Each solver is one module in `formalgen/solvers` that defines `CARD`. Milfoil finds it there, and nothing else lists solvers. Helpers of its own, such as the code that runs in its engine's own process, go beside it in a module whose name starts with `_`. The card holds its name, its kind of evidence, its place in every list, the question people pick it by, what it always does and cannot do, and the function that reads the shared model or its own binding. It also holds what the agent is told: the binding and a guide to using it well, wherever it runs, and any code it takes beside the model, with its format and when to write it, only where that code runs. A solver may draw a [living form](../milfoil/web/solvers/README.md) beside its sentence on the desk.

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
