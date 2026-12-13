# Change and compare models

<img alt="New and transferred maps join two compositions into a mutation, and Lean accepts it" width="80%" src="../figures/mutation.gif">

A mutation edits the maps or the connections of an accepted composition. Green maps are kept from a parent, gold maps are new, and pale yellow maps come from a donor. The three operators are those of Fig. 3a of the [original study](provenance.md).

| Operator | Diagram | Change |
|---|---|---|
| Addition | <img alt="Addition" width="220" src="../figures/addition.png"> | A new branch runs beside a kept map, and an assembly map joins their outputs |
| Substitution | <img alt="Substitution" width="220" src="../figures/substitution.png"> | A map is replaced at fixed domain and codomain |
| Crossover | <img alt="Crossover" width="220" src="../figures/crossover.png"> | A connected part of a donor composition moves into the recipient through entry and exit maps |

A mutation request goes through the same loop as a composition, with the accepted parents attached to the goal. Source review and Lean decide whether the candidate is accepted.

```python
import json
from pathlib import Path
from solvergen.research import supervise

goal = request + "\nAccepted parent compositions\n" + json.dumps(parents)
result = supervise(client, papers, goal, Path("results/mutation"))
```

`request` states the change and the response that it should establish. `parents` are records of the [registry](../examples/registry.json). `papers` are the PDFs of the parents and of any added law.

| Call | Use |
|---|---|
| `discovery.check_diagram_edit(parent, candidate, edit, donor)` | Check the map connections, and compare the retained equations and domains with the parents |
| `discovery.apply_edit(parent, edit, replacement, objects, params, conditions)` | Replace a path segment of a parent with new maps |
| `discovery.compare_outputs(values, pairs)` | Differences and ratios between selected outputs at fixed inputs |

The [Discovery notebook](../Discovery.ipynb) holds the request cell and compares the two fiber states of the worked example.

## Compare a fixed parent and mutation

Use trusted static candidates with matching interfaces. Declare admissible
points, units, noise scale and a prefix-free binary codebook before collecting
outcomes. Codes identify fully specified candidates shared by both parties.
Include the cost of any extra choices or fitted parameters in the codebook.

```python
from solvergen.research import discovery

design = discovery.composition_design(
    {"parent": parent, "mutant": mutant}, points, {"parent": .5, "mutant": .5},
    readout="y", sigma=1, costs=costs, cost_unit="minutes",
)
comparison = discovery.compare_models(
    design, calibration, holdout, unit="m", baseline="parent",
    codes={"parent": "0", "mutant": "10"},
)
```

Each point maps an ID to `inputs` and `parameters`. The two disjoint observation
maps take point IDs to measured readouts. Keep whole related groups on one side
of the split. Choose the codebook and predictions independently of holdout
values. Negative savings mean the selected candidate did worse on the holdout.
The result informs further testing. Source review and Lean still decide acceptance.

Run `python -m benchmark.information_decisions` for a simulated transfer from
omitted rewards to cooling. It compares two decay rules using normalized excess
temperature. This checks a mathematical mapping under the declared assumptions.
