# Check a spring with five solvers

Run from the checkout root with [the solver dependencies](../../docs/install.md) and Lean 4.12 on PATH.

```sh
python -m pip install '.[solvers]'
solvergen examples/solvergen/spring.json
```

The [plan](spring.json) poses two questions. Each has a separate evidence profile.

| Claim | What to look for |
| --- | --- |
| `spring-static-force` | At 4 N/m stiffness, extensions of 80–120 mm give 320–480 mN. Z3 checks the upper limit and interval arithmetic bounds the continuous range. If Z3 supports the claim, Lean audits [the integer-millimetre theorem](spring_bound.lean). |
| `spring-displacement` | With a 1 kg mass starting at 0.1 m and zero velocity, SciPy compares displacement at 0.25 s with the reference of about 0.08776 m. PyMC samples initial displacement with a standard deviation of 0.001 m and checks the predictive interval. |

Inspect `profiles.mathematical_possibility` and `profiles.physical_feasibility`. All five checks can report support while the behavior of a real spring remains unmeasured. An absent native tool leaves its evidence unavailable. [Read the plan and status reference](../../docs/plans.md).

## Additional reference cases

The [pressure plan](../calculix/pressure.json) adapts Martin Kraska's Nodal Forces example to two solid meshes. With `ccx` on PATH, compare top-face force and support reaction with the 100 N pressure resultant.

The [eight-schools plan](posteriordb-eight-schools.json) fits a noncentered model and compares ten parameters with the means and central 90% intervals from 10,000 pinned PosteriorDB draws. Inspect chain diagnostics and the source revision alongside the comparison.

```sh
solvergen examples/calculix/pressure.json
solvergen examples/solvergen/posteriordb-eight-schools.json
```

Only run trusted local Lean certificates, projects and CalculiX inputs. The caller is responsible for matching each encoding to its scientific claim.
