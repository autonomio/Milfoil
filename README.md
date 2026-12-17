# Milfoil

A programmable laboratory for scientific discovery. Explore a question on a live canvas, run experiments and inspect the evidence behind each result.

[Key features](#key-features) · [Examples](#examples) · [Install](#install) · [Documentation](docs/README.md) · [Agents](docs/agents.md) · [Support](#how-to-get-support) · [Cite](#citations) · [License](#license) · [Download](https://github.com/autonomio/Milfoil/archive/refs/heads/main.zip)

[![CI](https://github.com/autonomio/Milfoil/actions/workflows/milfoil.yml/badge.svg?branch=main)](https://github.com/autonomio/Milfoil/actions/workflows/milfoil.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

A simulation can predict how much water a tank will hold. Can you guarantee it will stay within capacity if the inflow varies? Which measurement would most reduce the uncertainty?

Milfoil lets you ask these questions separately. Start with a model, define the range of inputs and test a claim. Each solver reports what it checked, which assumptions it used and where the result stops applying. If a bound fails, you can often inspect the exact inputs that break it.

Use [Python or the command line](docs/reference.md) for individual calculations, a [JSON plan](docs/plans.md) for repeatable checks, or the [agent interface](docs/agents.md) from another program.

## Workbench

Portal members can [open Milfoil](https://milfoil.autonom.io/) and connect their own GPT or Claude account under **Settings**. Every new answer includes a figure. [Explore an answer](docs/workbench.md#visual-answers) by changing a parameter, choosing a point or stepping through a process.

After [installation](#install), run `milfoil workbench` and open [the local canvas](http://127.0.0.1:8766/). Ask a question. Choose lenses and solvers under one rubric, or let the model selected in **Settings** propose a setup. The local workbench and `milfoil chat` share the same accounts and research preferences. Follow a suggestion, add your own observations or change direction. **Canvas** shows the current answer. **Thread** traces how you reached it. **Journal** collects technical remarks on the principles and assumptions behind each answer. Inquiries are saved locally. You can [download, verify, reopen and fork an inquiry](docs/workbench.md#save-reopen-and-branch). See [the shared API and what goes to Codex](docs/workbench.md).

## Key features

- **[Compile experiments](docs/experiments.md)** across all 64 families. Sweep controls, compare hypotheses, locate threshold crossings, select the next measurement and replay a saved run.
- **[Study behavior change](docs/behavior.md)** through 14 studies and 153 runnable source IDs. Try `milfoil behavior R04 --example` for a pause before action or `milfoil behavior B02 --example` to separate onset of wanting from persistence. Use [`milfoil behavior next_move --example`](docs/behavior.md#forecasts-from-observations) to predict the next adjustment after a surprise.
- **Predict** with [64 executable models](docs/phenomena.md), from diffusion and feedback to queues and learning. Each specifies its units, domain and limits of transfer, and reports [how it did against simpler guesses](docs/phenomena.md#what-each-lens-has-passed) on measurements it had not seen. For 28 of them that also puts [a range](docs/phenomena.md#the-range-around-a-forecast) around their forecasts.
- **Check equations** against input ranges and [trace them to their sources](docs/equations.md). Inspect dimensions, numerical examples and symbolic deductions.
- **Test claims** with Lean, Z3, exact intervals, Shannon inequalities, SciPy, CalculiX, PyMC and CoolProp. Keep proofs, simulations and measured observations distinct.
- **Generate hypotheses** with [I Ching and BaZi](docs/symbolic.md). Map a change and its relationships, consult the source passages and design a test against a rival explanation.
- **Choose the next observation** by comparing [expected information per unit cost](docs/investigation.md).
- **Build from papers** with a [research workflow](docs/research.md) for composing, verifying and testing mathematical models.

## Examples

A 20 L tank starts with 12 L. Water flows in at 3 L/s and out at 2 L/s. After four seconds it contains 16 L.

```python
from milfoil import predict

tank = {"initial": 12, "inflow": 3, "outflow": 2, "duration": 4, "capacity": 20}
print(predict("balance", tank))
# {'volume': 16, 'change': 4}
```

Now let the constant inflow be anywhere between 3 and 4 L/s. The [tank plan](examples/milfoil/tank.json) uses exact interval arithmetic to bound the final volume.

```sh
milfoil examples/milfoil/tank.json
```

The solver returns `supported` with an enclosure of **16–20 L**. Tighten the upper limit to 19 L and it returns a counterexample at 4 L/s. [Reproduce both results](docs/quickstart.md).

| Try this next | What to inspect |
| --- | --- |
| [Check a spring](examples/milfoil/README.md) | Which parts of the model are proved, simulated or sampled? |
| [Calculate information loss](docs/equations.md#information-theory) | Which bounds follow from the supplied assumptions? |
| [Compare experiments](docs/investigation.md) | When is a shorter, less informative test worth running first? |
| [Ask an agent](docs/agents.md) | Can it reproduce the prediction and report the limits without saving chat state? |

## Install

Use Python 3.11 or later. Python 3.13 is used in CI. From a terminal with Git installed, run

```sh
git clone https://github.com/autonomio/Milfoil.git
cd Milfoil
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[solvers]'
milfoil --version
```

The tank example also works with `python -m pip install .`. Both examples run locally without model credentials. Lean and CalculiX use separate native tools. See [installation and upgrades](docs/install.md) for optional dependencies and checkout-based workflows.

For direct use in Codex, run `milfoil --install-skill` from a persistent environment on your PATH. Ask `$milfoil` to check a claim. Each research thread has its own [local world model](docs/world-model.md). The separate codex-world skill adds opt-in preference learning.

## How to get support

[Open an issue](https://github.com/autonomio/Milfoil/issues) with the smallest reproducible input, the expected result, the command you ran, `milfoil --version`, Python version and relevant solver versions. Redact private data, credentials and chat journals.

## Citations

Cite Milfoil with the Git commit used for the run and the sources of any equations or measurements. See [citation and provenance](docs/provenance.md).

## License

[Apache License 2.0](LICENSE). Bundled datasets and catalogs retain their source notices.[^origin]

[^origin]: The composition workflow builds on [FormalGen](docs/provenance.md#acknowledgments) by Lee Marom and Markus J. Buehler.
