# From a prediction to a counterexample

[Install SolverGen](install.md) and run the examples from the checkout root. The base install is sufficient. No credentials, native tools or external data are required.

## Predict a final volume

A tank contains 12 L. It receives 3 L/s and releases 2 L/s for four seconds. The rates are constant. Its capacity is 20 L. Inspect the input names and units with `solvergen phenomena balance`, then run

```python
from solvergen import predict

inputs = dict(initial=12, inflow=3, outflow=2, duration=4, capacity=20)
print(predict("balance", inputs))
```

The volume increases by 4 L to **16 L**. This model rejects inputs that cross a capacity limit. It does not simulate spilling. The [agent example](../examples/solvergen/agent.json) sends the same inputs and asks for reference checks.

## Test a range

Suppose the inlet setting is uncertain. It stays constant throughout the run, somewhere from 3 to 4 L/s. The final volume is `12 + 4 × (inflow − 2)`. The [claim plan](../examples/solvergen/tank.json) encodes that expression and a target of 16 to 20 L, inclusive.

```sh
solvergen examples/solvergen/tank.json
```

Read `profiles.mathematical_possibility[0].evidence[0]`. The interval solver returns `supported` because its entire enclosure lies within the target. Its endpoints are exact rational strings. In this example the volume increases monotonically, so checking the final maximum is enough to rule out overflow throughout the run.

## Find a setting that breaks a tighter limit

Change only the claim and target in memory. Keep the original file for comparison.

```python
import json
from pathlib import Path
from solvergen import evaluate_plan

plan = json.loads(Path("examples/solvergen/tank.json").read_text())
claim = plan["claims"][0]
claim["statement"] = "The final volume is between 16 and 19 L."
claim["parameters"]["interval"]["target"] = [16, 19]
result = evaluate_plan(plan)
row = result["profiles"]["mathematical_possibility"][0]["evidence"][0]
print(row["status"], row["counterexample"])
```

At **4 L/s** the model gives **20 L**. A single admissible input disproves the tighter bound. The original prediction at 3 L/s still holds. Neither calculation tells us whether a real valve delivers the stated flow. That requires an observation.

Continue with [multi-solver plans](plans.md), [the same workflow from an agent](agents.md) or [choosing a measurement](investigation.md).
