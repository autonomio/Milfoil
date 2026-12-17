# Interface reference

Use the Python API for values already in memory. Use the CLI to run saved files or pipe a report into another process. Use [the versioned JSON interface](agents.md) for a tool that needs discovery, validation and structured errors.

## Python

Import these names from `milfoil`. The [quickstart](quickstart.md) shows a prediction and a plan from end to end.

| Call | Return value |
| --- | --- |
| `predict(name, inputs)` | Output quantities for one named or numbered phenomenon. Supply **all** inputs in the declared units, except those the report lists under `neutral`. |
| `report(name, inputs=None, check=False, *, discriminate=None, generalize=None)` | Specification, example or supplied prediction, family descriptors and optional reference comparisons. The two comparison arguments take a positive noise scale for supported models. |
| `lookup(reference)` | One equation and its source metadata for a `catalog/id` string. |
| `equation(reference, *, check=None, example=False, dimensions=False)` | Record or calculation using the same options as `milfoil equations`. Supply a check object or request an information example. |
| `check_equation(record, bounds, target)` | Exact range checks for an algebraic record from `lookup`. |
| `evaluate_plan(document, *, base=None)` | Five question groups containing the [evidence profiles](plans.md). Use a `pathlib.Path` for the directory of a trusted plan with relative file references. |
| `evaluate(claim, stages)` | One profile for a `Claim` and a sequence of `Stage` objects. |
| `investigate(prior, tests, cost_unit, observations=(), *, policy=None)` | [Information ranking](investigation.md), posterior history and any conflict or policy replay. |

Use `QUESTIONS` and `STATUSES` for the supported vocabulary. `Evidence` is the record type used by backends. Profiles expose its fields as dictionaries. The scientific workflow modules and `supervise` are available from `milfoil.research`.

```python
from milfoil import Claim, Stage, evaluate

claim = Claim(
    id="square",
    statement="The square of x lies in [1, 9] for x in [1, 3].",
    parameters={"interval": {"box": {"x": [1, 3]}, "expression": ["*", "x", "x"], "target": [1, 9]}},
)
row = evaluate(claim, [Stage(("interval",))])["evidence"][0]
print(row["status"], row["details"]["enclosure"])
```

This prints `supported ['1', '9']`. Invalid plan structure raises an exception before any solver runs. A solver-specific error appears on that solver's evidence row.

## Command line

`milfoil` and `python -m milfoil` take the same arguments. Use `--help` after a command to see its complete options. The paths in these examples start at the checkout root.

| Command | Purpose |
| --- | --- |
| `milfoil examples/milfoil/tank.json` | Evaluate a trusted [plan](plans.md). |
| `milfoil workbench [FILE] [--repository OWNER/REPO]` | Serve the [shared local canvas](workbench.md) and optionally connect a desk to [private GitHub storage](workbench.md#generated-files-and-private-github-storage). |
| `milfoil verify PATH [--replay]` | Check a [portable inquiry](workbench.md#save-reopen-and-branch) or downloaded thread folder offline and optionally compare its calculations. |
| `milfoil agent --schema` | Print [request and response schemas](agents.md). |
| `milfoil experiment 19` | Generate a [runnable experiment](experiments.md) for a family by name or number. |
| `milfoil run examples/experiments/heat.yaml` | Compile, run and record a measurement design. See [the full lifecycle](experiments.md#run-and-replay). |
| `milfoil agent < examples/milfoil/changes.json` | Apply [I Ching and BaZi](symbolic.md) to a queue model. |
| `milfoil texts install` | Download and verify the three pinned sources for local reading. |
| `milfoil texts find "overreaching dragon" --work iching` | Search installed texts for a phrase. |
| `milfoil phenomena heat --check` | Run an example and replay [model checks](phenomena.md). |
| `milfoil equations information/entropy --example` | Calculate entropy from the packaged [equation](equations.md). |
| `milfoil units N` | Inspect the QUDT dimensions of a newton. |
| `milfoil fluids` | List fluids and the installed CoolProp revision. |
| `milfoil investigate examples/milfoil/investigation.json` | [Rank tests](investigation.md) by expected bits per cost. |
| `milfoil training --device cpu --check` | Compare [training runs](training.md). |
| `milfoil relationships --plan` | Generate a plan from [packaged evidence](relationships.md). |
| `milfoil compose --help` | See options for a [model-backed study](research.md). |
| `milfoil world --help` | Inspect the [scoped routing pilot](world-model.md#world-model-pilot). |
| `codex-world --help` | Manage an [opt-in chat](world-model.md), decisions and solver receipts. |
| `milfoil --install-skill` | Link the direct Codex skill into the current Codex home. |

Save JSON from stdout separately from diagnostics. For a plan, exit 0 means a report was written. Inspect every status. Invalid plan input exits 2. `phenomena --check` exits 1 for a failed reference check. The agent's exit codes and error body are [specified separately](agents.md#results-and-errors).

See [visual answers](workbench.md#visual-answers) for the figure schema and [accounts and research settings](workbench.md#accounts-and-research-settings) for local and hosted model selection.
