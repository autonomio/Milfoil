# Check a spring with five solvers

Run from the checkout root with [the solver dependencies](../../docs/install.md) and Lean 4.12 on PATH.

```sh
python -m pip install '.[solvers]'
milfoil examples/milfoil/spring.json
```

The [plan](spring.json) poses two questions. Each has a separate evidence profile.

| Claim | What to look for |
| --- | --- |
| `spring-static-force` | At 4 N/m stiffness, extensions of 80–120 mm give 320–480 mN. Z3 checks the upper limit and interval arithmetic bounds the continuous range. If Z3 supports the claim, Lean audits [the integer-millimetre theorem](spring_bound.lean). |
| `spring-displacement` | With a 1 kg mass starting at 0.1 m and zero velocity, SciPy compares displacement at 0.25 s with the reference of about 0.08776 m. PyMC samples initial displacement with a standard deviation of 0.001 m and checks the predictive interval. |

Inspect `profiles.mathematical_possibility` and `profiles.physical_feasibility`. All five checks can report support while the behavior of a real spring remains unmeasured. An absent native tool leaves its evidence unavailable. [Read the plan and status reference](../../docs/plans.md).

## Ask five solvers one question

The [shift plan](shift.json) starts from 8 of 10 early shifts and 7 of 10 split shifts that ended on time, and asks if early is better. SymPy, Z3, SciPy, PyMC and SimPy read the [same model](../../docs/plans.md#share-one-model). PyMC puts the chance at 68% and SimPy finds it so in 702 of 1,000 runs. SymPy, Z3 and SciPy show where that answer turns around.

```sh
milfoil examples/milfoil/shift.json
```

## Add code where a formula falls short

The [fuller plan](fuller.json) puts two questions that one formula cannot hold. Will a pond have more than 500 fish after six years? Its formula repeats the first year six times and says yes in over 99% of cases. The SimPy code lets every year start from the last and finds it so in 565 of 1,000 runs. The two disagree, so the answer counts as undecided until one of them is corrected. Will next month's sales top 115 thousand euros? The PyMC code learns the trend from twelve months of sales and puts the chance at 70%. The formula, with a guessed trend, gives 58%. [Read how to add code](../../docs/plans.md#add-code-to-the-model).

```sh
milfoil examples/milfoil/fuller.json
```

## Ask what caused it

The [smoking plan](smoking.json) counts 1,314 women in Whickham, England, by age, by whether they smoked and by whether they died within 20 years. Just comparing, 24% of smokers against 31% of non-smokers died. pyAgrum holds age equal and finds 30% against 26%: 4.4 points higher for smokers, from 0.8 to 7.8 in 95% of 1,000 redraws of the counts. To explain that away, a cause the drawing leaves out would have to be 1.6 times as common among smokers and make dying 1.6 times as likely. The drawing is a belief, so the answer returns it for a reader to correct.

```sh
milfoil examples/milfoil/smoking.json
```

## Additional reference cases

The [pressure plan](../calculix/pressure.json) adapts Martin Kraska's Nodal Forces example to two solid meshes. With `ccx` on PATH, compare top-face force and support reaction with the 100 N pressure resultant.

The [eight-schools plan](posteriordb-eight-schools.json) fits a noncentered model and compares ten parameters with the means and central 90% intervals from 10,000 pinned PosteriorDB draws. Inspect chain diagnostics and the source revision alongside the comparison.

```sh
milfoil examples/calculix/pressure.json
milfoil examples/milfoil/posteriordb-eight-schools.json
```

Only run trusted local Lean certificates, projects and CalculiX inputs. The caller is responsible for matching each encoding to its scientific claim.
