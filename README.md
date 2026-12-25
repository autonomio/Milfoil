# Milfoil turns questions into experiments.

Ask in plain language, test competing explanations, and trace each finding back to its assumptions, calculations and evidence.

[Milfoil at Autonomio](https://autonom.io/milfoil/) · [Workbench](#workbench) · [Key features](#key-features) · [Examples](#examples) · [Install](#install) · [Documentation](docs/README.md) · [Agents](docs/agents.md) · [Support](#how-to-get-support) · [Cite](#citations) · [License](#license) · [Download](https://github.com/autonomio/Milfoil/archive/refs/heads/main.zip)

[![CI](https://github.com/autonomio/Milfoil/actions/workflows/milfoil.yml/badge.svg?branch=main)](https://github.com/autonomio/Milfoil/actions/workflows/milfoil.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

Milfoil gives agents a formal framework for investigating any phenomenon. If you can name it, Milfoil can study it. If you can’t, Milfoil can help uncover it and name it.

At its foundation is **information theory**, which gives agents a way to measure uncertainty, determine how much can be learned from an experiment and decide what to investigate next. The agents work within a structured system of scientific models, mathematical relationships and formal methods that makes their ideas independently testable.

Milfoil runs the calculations using scientific and mathematical tools, presents the results on an interactive canvas and keeps a record of the evidence so you can inspect, reproduce and build on each finding.

## What makes a minority powerful enough to overturn a social convention?

Suppose you’ve observed that a group tends to abandon an established convention once roughly a quarter of its members adopt an alternative. Is there something fundamental about that proportion, or does it matter who those people are?

### Which four people count?

Milfoil’s agent simulated 17 people seated in a circle. When two or three people sitting together adopted the new convention, nobody followed. When four did, everyone switched.

The agent formalized two competing explanations using Milfoil’s [network cascade model](formalgen/phenomena/cascade.py).

- **Collective influence.** A person switches when any four others have adopted.
- **Local influence.** A person switches when four of their eight nearest neighbours have adopted.

Both models reproduced all three final counts exactly. With equal initial probabilities, **one full bit of uncertainty** remained about which rule was at work.

For each of 17 follow-up experiments, Milfoil asked how much it could learn from a single observation. *Did a majority switch?* Thirteen experiments offered zero information about the two rules, including every test that changed only the size of the minority.

Two experiments tied for first, each offering **0.952 bits of expected information gain** after allowing for counting error. Both kept the same four adopters and changed where they sat.

A second agent tested both arrangements against the original simulation. The table shows how many of the 17 people ultimately adopted the new convention.

| Starting seats | Collective prediction | Local prediction | Simulation result |
| --- | ---: | ---: | ---: |
| 1, 4, 7, 10 | 17 | 4 | **17** |
| 1, 5, 9, 13 | 17 | 4 | **4** |

Either experiment alone would have made one explanation look convincing. Together, they showed that each rule missed one outcome.

Keeping the requirement of four adopters fixed, the second agent tested seven possible neighbourhood sizes. Only **five neighbours on either side** reproduced both outcomes, precisely the rule used to generate the original observations. In this simulation, the apparent tipping point concealed a measurable property of the network itself.

### Behind the scenes

The conversational agent completed eight checks in seven minutes and four seconds. Milfoil evaluated the models 237 times across those checks. The second agent used 16 further evaluations to test the two arrangements and compare the seven neighbourhood sizes.

**Formulation.** The agent specified who could influence whom, how adoption spread from one round to the next and what counted as overturning the convention. The new convention needed a majority of at least nine people.

**Computation.** Milfoil [compiled the experiment](docs/experiments.md) and ran both rules across all 20 combinations of one to five initial adopters and seating intervals of one to four places. The agent passed the three original counts into the comparison by [referencing the saved results](docs/workbench.md#dependent-checks) directly.

**Information theory.** For each remaining setting, Milfoil calculated the probability of recording a majority under each rule, assuming Gaussian counting error with a standard deviation of two people. It used Bayesian inference to update the odds for each possible outcome. The expected reduction in Shannon entropy gave each experiment its [score in bits](docs/investigation.md). The same two placements ranked first when the agent doubled the counting error or gave collective influence an 80% prior probability.

**Discovery.** The second agent varied the reach of influence from two to eight seats in each direction. At a reach of five, the people in seats 5 and 6 could see all four initial adopters in the first arrangement. They switched in the first round and everyone had switched by the third. In the second arrangement, nobody else could see all four.

**Verification.** Milfoil recorded the inputs, assumptions and results of each check. It [replayed all eight checks](docs/workbench.md#what-actually-ran), confirmed that the results matched and linked each finding to its computational evidence.

## Workbench

Portal members can [open Milfoil](https://milfoil.autonom.io/) and connect their own GPT or Claude account under **Settings**. Every new answer includes a figure. [Explore an answer](docs/workbench.md) by changing a parameter, choosing a point or stepping through a process.

After [installation](#install), run `milfoil workbench` and open [the local canvas](http://127.0.0.1:8766/). Ask a question. Choose up to six lenses and any solvers under one rubric, or let the model selected in **Settings** propose a setup. Every answer looks at your topic [through each lens](docs/workbench.md#through-the-lenses), one at a time and then all together. The local workbench and `milfoil chat` share the same accounts and research preferences. Follow a suggestion, add your own observations or change direction. **Canvas** shows the current answer. **Thread** traces how you reached it. **Journal** collects technical remarks on the principles and assumptions behind each answer. Inquiries are saved locally. You can [download, verify, reopen and fork an inquiry](docs/workbench.md#save-reopen-and-branch). See [the shared API and what goes to Codex](docs/workbench.md).

## Key features

- **[Compile experiments](docs/experiments.md)** across all 64 families. Sweep controls, compare hypotheses, locate threshold crossings, select the next measurement and replay a saved run.
- **[Study behavior change](docs/behavior.md)** through 14 studies and 153 runnable source IDs. Try `milfoil behavior R04 --example` for a pause before action or `milfoil behavior B02 --example` to separate onset of wanting from persistence. Use [`milfoil behavior next_move --example`](docs/behavior.md#forecasts-from-observations) to predict the next adjustment after a surprise.
- **Predict** with [64 executable models](docs/phenomena.md), from diffusion and feedback to queues and learning. Each specifies its units, domain and limits of transfer, and reports [how it did against simpler guesses](docs/phenomena.md#what-each-lens-has-passed) on measurements it had not seen. For 28 of them that also puts [a range](docs/phenomena.md#the-range-around-a-forecast) around their forecasts.
- **Check equations** against input ranges and [trace them to their sources](docs/equations.md). Inspect dimensions, numerical examples and symbolic deductions.
- **Test claims** with Lean, Z3, exact intervals, Shannon inequalities, SymPy, SciPy, SimPy, CalculiX, PyMC, CoolProp, clingo, pyAgrum, OpenSpiel and AEON. Keep proofs, simulations and measured observations distinct.
- **Generate hypotheses** with [I Ching and BaZi](docs/symbolic.md). Map a change and its relationships, consult the source passages and design a test against a rival explanation.
- **Choose the next observation** by comparing [expected information per unit cost](docs/investigation.md).
- **Build from papers** with a [research workflow](docs/research.md) for composing, verifying and testing mathematical models.

## Examples

Use [Python or the command line](docs/reference.md) for individual calculations, a [JSON plan](docs/plans.md) for repeatable checks, or the [agent interface](docs/agents.md) from another program.

A 20 L tank starts with 12 L. Water flows in at 3 L/s and out at 2 L/s. After four seconds it contains 16 L.

```python
from milfoil import predict

tank = {"initial": 12, "inflow": 3, "outflow": 2, "duration": 4, "capacity": 20}
print(predict("balance", tank))
# {'volume': 16, 'change': 4, 'lost': 0}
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
