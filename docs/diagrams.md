# Draw a model

<img alt="A paper becomes a composition of maps, and Lean accepts it" width="80%" src="../figures/compose.gif">

`scripts.draw_diagram.draw` computes the diagram layout, wires, and variable labels from the model's maps and connections. Parent records identify retained and transferred laws; a `provenance` record can assign colours explicitly. The renderer uses Matplotlib and NetworkX.

Given a loaded `candidate` and a list of `parents`, render an SVG and its accompanying JSON record.

```python
from scripts.draw_diagram import draw

draw(candidate, "diagram.svg", parents=parents)
```

Use an empty parent list when drawing a composition without an ancestry comparison. For a mutation, place the recipient first and then its donors. A supplied `provenance` record must identify the same candidate by its hash. The output suffix selects PNG, PDF, or SVG.

The command accepts either a candidate JSON record or a mutation claim containing `candidate`. Repeat `--parent` to supply the recipient and donors, or use `--provenance` for a recorded annotation.

```bash
python scripts/draw_diagram.py candidate.json results/diagram.svg --parent recipient.json --parent donor.json
```

| Visual element | Meaning |
|---|---|
| Column | One recorded map, including an explicit identity |
| Parallel blocks | Coordinate calculations split by their input dependencies |
| Wire label | Variables carried by a field tuple |
| Shared trunk and black dot | A tuple reused by several consumers |
| Green text above a column | Parameter bindings |
| Terminal bar | A field branch that ends without entering another block |
| Output marker | The collected terminal outputs |
| Green box | Retained coordinate law when ancestry is supplied |
| Pale yellow box | Transferred donor law |
| Yellow box | Added or changed law |

With no parents or provenance, all boxes are green. Braces in labels enumerate indices or suffixes. Block subscripts identify the map and its local block number. The JSON export records which map each block represents, its input dependencies, and the model's domains and evolution laws.

Parallel blocks show calculations that use separate groups of input variables. The object's full domain constraints still apply across those blocks. Separate coordinate formulas do not prove a product decomposition of a constrained domain. A product interpretation requires an explicit domain factorization.
