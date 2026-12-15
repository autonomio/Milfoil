# Equation catalog

Milfoil packages 120 SRSD-Feynman equations, eight Modelica Standard Library component relations, and one fixed-convection relation from the LBNL Modelica Buildings Library. The records include pinned source locations and ship with their upstream licenses. SRSD-Feynman includes published sampling settings. The Modelica relations include variable units and are usable as algebraic equations, with any derivatives supplied as inputs.

```sh
milfoil equations
milfoil equations srsd-feynman/feynman-i.12.1 --check examples/equations/feynman-friction.json
milfoil equations modelica-standard-library/thermal-conductor-heat-flow --check examples/equations/modelica-heat-flow.json
milfoil equations modelica-buildings/interior-fixed-convection-heat-flow --check examples/equations/buildings-convection.json
```

Provide a closed interval for each variable and a target range. Where SRSD-Feynman declares an integer input, the check uses only integers inside that interval. The report includes the equation and exact-solver evidence. Interval arithmetic checks supported rational operations. Z3 independently checks both bounds when the expression is affine on the supplied box. Source conditions and physical applicability require their own checks.

Regenerate the catalog with `scripts/import_srsd_feynman.py` using the pinned source file listed in its metadata.

The [behavior change catalog](behavior.md#equation-catalog) covers conditional action, entry and exit, log odds, discounting, matching and separate updates for reward and repetition.

## Units and proofs

The dimension index covers 2,945 QUDT unit entries. Milfoil checks seven SI base dimensions and reports whether the declared output matches the expression. Inputs for numerical checks still use the units declared in the equation. The index was adapted from QUDT 3.5.4 by [QUDT.org](https://qudt.org/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The generator `scripts/import_qudt_units.py` reads the pinned Turtle files with RDFLib and extracts the unit-to-vector links and exponents.

```sh
milfoil units N
milfoil equations modelica-standard-library/thermal-conductor-heat-flow --dimensions
```

The Mathlib examples use the repository's existing Lean 4.12 pin to prove nonnegative heat flow and resistor dissipation under declared assumptions.

```sh
(cd lean && lake exe cache get Mathlib/Data/Real/Basic.lean)
milfoil examples/equations/mathlib-modelica.json
```

The Wikidata catalog includes eight normalized formulas with pinned item revisions and exact P2534 statement IDs. `scripts/extract_wikidata_formulas.py` lists additional candidate statements from local Wikidata entity JSON snapshots. Confirm the variables, applicability, and units when admitting another formula.

```sh
milfoil equations wikidata/ideal-gas-pressure --dimensions --check examples/equations/wikidata-ideal-gas.json
```

## Thermophysical properties

The `solvers` extra installs CoolProp 8.1.0, whose HEOS backend supplies equations of state and transport properties for 137 pure and pseudo-pure fluids. Use the `coolprop` solver with a canonical fluid name, two state properties in SI units, an output property code, and a target interval in that property's SI units. Evidence records the result, unit, and CoolProp revision. The water example checks three published IAPWS-95 verification points.

```sh
milfoil fluids
milfoil examples/equations/coolprop-water.json
```

## Information theory

The `information` catalog contains 45 definitions, identities, bounds and optimization problems.
Look up a record to see the domain, assumptions, source, related entries and example.

| Record field | Capability | Example |
|---|---|---|
| `inputs` | Calculate from a finite law, code lengths or channel | `conditional-entropy`, `kl-divergence`, `channel-capacity` |
| `binding` | Check a symbolic implication with Z3 | `compression-bound`, `data-processing` |
| `lean_claim` | Audit the linked theorem under its stated hypotheses | `chain-rule`, `gibbs-inequality`, `data-processing` |
| Text example only | Consult a reference | `fano`, `differential-entropy`, `information-bottleneck` |

```sh
milfoil equations information/entropy
milfoil equations information/conditional-mutual-information --example
milfoil equations information/compression-bound --example
milfoil equations information/rate-distortion --example
milfoil examples/milfoil/information.json
```

For your own calculation, use `milfoil equations information/cross-entropy --check law.json`
with `{"p":[0.5,0.5],"q":[0.75,0.25],"unit":"bits"}`. The cost of predicting a fair bit with
these probabilities is about 1.208 bits per symbol. The excess over one bit is KL divergence.
The ML catalog's `mean-loss` averages observed log loss in nats. Divide by ln 2 for bits per
target. A sample average describes the supplied data.

Use `bits` or `nats` as indicated by the record. Joint tables use axis order X,Y or X,Y,Z.
Use nonnegative probabilities summing to one within 1e-12, per input row for channels.
Zero-mass terms contribute zero. Impossible predictions with positive target mass give
`"infinity"`. The Kraft calculation uses exact binary lengths. Capacity and rate–distortion
use [Blahut–Arimoto iterations](https://doi.org/10.1109/TIT.1972.1054855) and report floating-point
lower and upper estimates, gap and iteration count. For rate–distortion the upper estimate
uses a feasible channel and the lower estimate uses the [dual constraint](https://arxiv.org/pdf/1102.3944#page=21).
Check `converged` before using a point estimate. These calculations are numerical evidence.

The [symbolic plan](../examples/milfoil/information.json) checks that at least five bits of
uncertainty remain when the source has eight bits of entropy and the only message has at most
three. Use one to six distinct capital letters for finite discrete variables. Write terms
such as `H(XY)`, `H(X|Y)`, `I(X;Y)` and `I(X;Y|Z)` with rational coefficients and comparisons
`<=`, `==` or `>=`. Encode independence as zero mutual information and deterministic
dependence as zero conditional entropy. Only the structured assumptions enter the check.
The backend expands each term into joint entropies and checks the implication under the
[elemental Shannon inequalities](https://www.nerini.org/infotheorylib/docs/InfoTheoryLib/Books/Yeung/Chapter14.html).
They are [incomplete](https://arxiv.org/pdf/1104.3602#page=4). A counterexample requires a
concrete law. The current witness search tries copies of a fair bit and constants in bit units.
Unresolved claims return `inconclusive`.

Run `milfoil examples/equations/information-proofs.json` with the pinned Lean project and
Mathlib cache to audit the [finite proofs](../examples/equations/information.lean).
The entropy chain rule permits zero entries. KL nonnegativity and data processing use
strictly positive probabilities.
