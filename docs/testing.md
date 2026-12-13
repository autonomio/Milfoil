# Test an accepted model

<img alt="Simulation of the worked example: light bends the tip, a side force bends the stem, and the wall fibers switch" width="80%" src="../figures/simulation.gif">

The animation shows the whole-member CalculiX run of the worked example. Light bends the gold tip, at true scale. A side force of 100 N then bends the stem, and the wall fibers switch from 53° to 0°. The deflection under the force is magnified 30 times, and its color runs from 0 to 6 mm. Each key state is a solved step, and the frames between two key states are blends.

`simulation.test` plans and runs one simulation test of an accepted composition. `simulation.loop` composes, tests, and returns the result to the loop.

```python
from pathlib import Path
from solvergen.research import simulation

report = simulation.test(client, candidate, Path("results/test"), point=point, question=None, suggestions=None, ccx="ccx")
```

`point` gives the parameter and input values. `question` and `suggestions` are optional text from the user. The agent can use CalculiX when `ccx` is on the path and JAX when it is installed.

| File | Content |
|---|---|
| `plan.json` | The question, the simulator, the meshes, the readouts, and the tolerances |
| `expected.json` | The predicted values, saved before any solve |
| `attempt_NN/` | The script `test.py`, its output `run.log`, and the readouts on each mesh in `results.json` |
| `report.json` | The status and the comparisons |

| Status | Meaning |
|---|---|
| `passed` | Every readout is within its tolerance, and the change between the last two meshes is within the mesh tolerance |
| `numerical_mismatch` | A completed solve misses a tolerance. The result goes back to composition and is not repaired |
| `test_failed` | No script ran to the end within the attempt limit |
| `unsupported` | No installed simulator fits the test |

`max_attempts` and `timeout_s` set the limits, with defaults of 3 attempts and 3,600 s for each script. A second call on the same folder continues the saved test with its plan and its earlier attempts. `testing.workflow` replays the saved test of the worked example, as in the [Test notebook](../Test.ipynb).
