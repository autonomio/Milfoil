# SolverGen

SolverGen evaluates scientific and engineering claims across Lean, Z3, exact intervals, SciPy, CalculiX, and PyMC. [Run the spring evidence example](examples/solvergen/README.md).

This README was modified for SolverGen. The repository derives from [FormalGen](https://github.com/lamm-mit/FormalGen/tree/84c9d2a565a9c4be022d13d3ca33522b044030e4) by Lee Marom and Markus J. Buehler and retains its [Apache 2.0 license](LICENSE).

<img alt="The original FormalGen pipeline" width="80%" src="figures/pipeline.png">

## FormalGen workflow

FormalGen is a Python toolkit that turns the physical mechanisms in papers into compositions of mathematical maps, checks them with Lean, mutates them, and tests their predictions by simulation.

* **Paper** <https://arxiv.org/abs/2611.41809>
* **Documentation** [workflow](docs/workflow.md), [verification](docs/verification.md), [discovery](docs/discovery.md), [testing](docs/testing.md), [diagrams](docs/diagrams.md)
* **Worked example** [sunflower and bamboo](examples/sunflower_bamboo/README.md)

## Features

* **Corpus.** Two paper lists, [bioinspired](corpus/bioinspired.csv) and [stimulus-responsive materials and mechanics](corpus/physics.csv), with their [search queries](corpus/search_queries.txt). You supply the PDFs of your own corpus for a run.
* **Compose.** `composition.run` reconstructs the laws of a mechanism from its papers, derives a reference model, proposes a composition of maps, reviews it against the sources, and checks it in Lean 4 with mathlib. A proof-repair agent revises a failed proof while the statements stay fixed.
* **Discover.** A mutation request with the parent compositions runs through the same loop. `discovery` checks which parent laws and domains a candidate keeps or changes.
* **Test.** `simulation.test` plans a numerical test, saves its pass criteria, writes a Python script for CalculiX or JAX, and runs it. `simulation.loop` returns the result to the loop. A model that passes can join the registry, and a model that misses goes back to the agent that the supervisor selects.
* **Supervise.** `supervisor.supervise` restarts a stopped run, repairs workflow code or a prompt, or corrects a model record. It cannot change the verifier or a test result.
* **Draw.** [draw_diagram.py](scripts/draw_diagram.py) renders a composition or a mutation as a string diagram from its maps and connections.

## Quickstart

Use Python 3.11 or later and install [elan](https://lean-lang.org/install/manual/) for the pinned Lean toolchain. Run from the checkout root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
cd lean
lake exe cache get
lake build
cd ..
python -m jupyter lab Composition.ipynb
```

The three notebooks take one saved case through the cycle. Run them in order. They need no API key.

| Notebook | Stage |
|---|---|
| [Composition](Composition.ipynb) | Load a composition and its parents, compile its Lean proofs, compare its maps with the reference equations, and draw its diagram |
| [Discovery](Discovery.ipynb) | Show which laws a mutation keeps, replaces, or adds, and compare the outputs before and after |
| [Test](Test.ipynb) | Compare the predictions with simulation results and report the next step |

Each notebook reads the folder named by `CASE` in its first cells. Run a worked example before you set up your own corpus.

| Worked example | Parents | Mutation | Test |
|---|---|---|---|
| [Sunflower and bamboo](examples/sunflower_bamboo/README.md) | Sunflower phototropism and bamboo radial grading | Light-driven bending slides fibers that reorient the wall reinforcement, in an 11-map composition with 246 theorems | Flexural rigidity of the graded wall at two fiber angles, with a predicted ratio of 2.46 and a simulated ratio of 2.45 |

## Multi-solver evidence

[Run the SolverGen example](examples/solvergen/README.md) to check one model with independent solvers and inspect their evidence under explicit assumptions.

### Solver reference fixtures

The CalculiX fixture adapts Martin Kraska's Nodal Forces example to two self-contained solid meshes. It compares the top-face force and the support reaction with the 100 N pressure resultant. With `ccx` on `PATH`, run the pressure plan. Plans can use `calculix_deck_files` for trusted input decks stored alongside the plan.

The PyMC fixture fits the noncentered eight-schools model and compares all ten parameters with the means and central 90% intervals derived from 10,000 pinned PosteriorDB draws. SolverGen records chain diagnostics and the source revision alongside the comparison.

```sh
solvergen examples/calculix/pressure.json
solvergen examples/solvergen/posteriordb-eight-schools.json
```

## Phenomena

Explore 56 families by stable number or model name. Each has one executable example, twelve descriptors and a test for distinguishing it from nearby explanations. Use the SolverGen extra for the reference checks. For your own prediction supply all inputs in the units shown by that model.

```sh
solvergen phenomena
solvergen phenomena --canon
solvergen phenomena 03 --check
solvergen phenomena heat --check
solvergen phenomena growth --discriminate 2
solvergen phenomena heat --discriminate 10
echo '{"initial_K":320,"bath_K":300,"G":2,"C":20,"power_W":0,"time_s":10}' > body.json
solvergen phenomena heat --input body.json
solvergen phenomena --check
```

A report separates the prediction for your inputs, fixed reference cases and any empirical comparisons. Failed reference checks return exit code 1. Each transfer records the proposed mapping and where it stops applying. [Model scope and experiments](docs/phenomena.md).

## Compose from local papers

Pass one or more local PDF or UTF-8 `.txt` files, a corpus directory, or a mixture. Directories are searched recursively in path order. Select individual files to use only part of a corpus. PDF text extraction requires `pdftotext` from Poppler.

```sh
python -m pip install -e .
solvergen compose ./papers --goal 'Model the reported mechanism' --output ./study
solvergen compose ./papers --backend api --goal 'Model the reported mechanism' --output ./study-api
```

The default is the signed-in Codex CLI with `gpt-6.1-sol`. The CLI sends extracted paper text to the model. Select `--backend api` to use `OPENAI_API_KEY` and upload PDFs with their local quotation index. Pass `--model MODEL_ID` to select another model supported by the backend and your account. The quotation check and Lean acceptance criteria apply to both backends.

## Standalone Codex chat

Run `python3 codex_world.py` from this checkout with Python 3.11+ and a
signed-in Codex CLI. To install both commands and the optional desktop skill,
run the following in a persistent Python environment on your PATH.

```sh
python -m pip install '.[solvergen]'
codex-world --install-skill
```

The second command links the packaged skill into `$CODEX_HOME/skills`
(default `~/.codex/skills`). It can be repeated and leaves existing local
copies untouched. Keep the environment available while using the skill.
Each chat name selects a separate local database. Use the same name to resume.

```sh
codex-world cedar "We chose Juniper. Omar owns the release. Next, draft the report."
codex-world cedar "Correction, Nika owns this release."
codex-world cedar "Who owns the release and what's next?"
codex-world cedar --state
codex-world cedar --events --after 0
codex-world cedar
```

With no message, enter one turn per line until EOF. Each message starts a fresh
ephemeral Codex process. It receives the request and up to 1 KiB of selected
memory. It returns an answer and proposed changes. The runtime applies them
automatically. Check `--state` for missed or mistaken decisions. Use `--model`
to change the default `gpt-6.1-sol`.

By default, the process runs in a temporary directory with shell tools off.
Use `-C path/to/project` for read-only project work or add `--write` for workspace
edits. Project tools can access local files. Use trusted projects and a separate
chat name for each conversation. This command runs independently of desktop
threads and the solver pilot below.

Active state is capped at 8 KiB per chat. Standing rules always travel with the
turn and share a 512-byte budget. Within the selected entities, explicit keys
come first. The selector favors new terms, exact fields and rare matches per
byte. Recurring demand breaks relevance ties before recency. At capacity,
facts go first, then tasks and decisions. Within a tier, eviction favors
keeping frequently requested versions and their dependencies per byte.
If an update targets a
record outside the view, stderr names the skipped key. Include that exact key
in a memory-only correction, for example `Set cedar.owner to Omar`. Never rerun
a project edit to repair memory.

Run `python -m benchmark.chat_memory` from the checkout to reproduce the CI
memory benchmark. It uses fixed worker replies across 12 scenarios, including
similar project names and eviction pressure. It measures the selected records
and committed state independently of the model's extraction accuracy.

The journal reports repeated and omitted query terms under `read.coverage`.
Each `finish.memory` predicts which live key a user might name from explicit
requests in the preceding 64 completed turns, with one pseudocount per
current version. It scores those predictions in bits against uniform and counts
hits in the previous view. `omitted_mass` estimates the share of that demand
outside the current view. `lost_key_bits` measures residual uncertainty about
key identity when every omitted key yields the same miss. These are retrieval
proxies. Merely showing a record
earns no credit. Replacement, deletion and stale evidence retire a version.

The SQLite journal grows separately in `~/.codex-world` (override with
`CODEX_WORLD_HOME`). It records the versions read, admissions, replacements,
deletions, evictions, rejections and turn outcomes. It retains past values even
after a correction or deletion. It is never replayed into the prompt. Keep
secrets out of chat and protect the database. A failed or stale turn cannot
commit memory changes. File edits made by project tools can still persist.

### Link a fact to solver evidence

Use a trusted SolverGen plan. This runs the selected claim's backends locally
without a model call. It stores the claim with its bindings, the plan hash and
the full solver responses in the chat journal. Keep sensitive data out of plans.

```sh
codex-world lab --verify examples/solvergen/spring.json --claim spring-static-force --key spring.force
codex-world lab --receipt 2   # use the returned receipt ID for this chat
```

Only the claim ID, individual statuses and receipt ID travel as a verified fact.
The receipt keeps the local plan path, claim, evidence and hashes of direct
Lean certificates and CalculiX decks. Use a distinct file or claim ID for each
alternative. Editing a shared claim changes the input for every key bound to it.

On access the runtime checks the selected claim against its source. Unrelated
claims and JSON formatting do not invalidate it. `--state` marks changed or
missing inputs stale without running solvers. A turn retrieving that key or a
comparison using `--checks` repeats only stale claims with unchanged numerical
solver stages. An old decision cannot be reused after its evidence changes.
Run `--verify` explicitly for changed stages, Lean or CalculiX inputs, or
receipts from versions without source tracking. Toolchains and transitive
imports are outside this check. Historical receipts remain inspectable.

The worker lists the input keys for each derived record in `depends_on`.
The runtime binds these to exact versions. Replacing, removing, invalidating
or evicting an input drops its dependent conclusions recursively and logs
`invalidate` events. Unrelated records remain intact. Only declared links
are tracked. A change to a chat fact does not rewrite a solver plan.

### Learn which alternatives to use

The desktop skill compares recurring choices before invoking a worker. For a
new or ambiguous tradeoff it presents a question card. A confident choice
includes a short reason so the user can correct it in chat. Direct CLI callers
receive the card as JSON. Both use the same local policy.

```sh
codex-world cedar --choose engineering.fix local-patch shared-helper
# After a real answer, replace ID with the decision ID returned above.
codex-world cedar --feedback ID local-patch --source card
codex-world cedar --use ID -- "Explain the selected approach"
codex-world cedar --preferences engineering.fix
```

The trusted desktop maps explicit user statements to stable identifiers. Use
`chat` for a clear choice, `card` for an answer, `rule` for an explicit standing
instruction, `correction` to restart with a new choice and `once` for an exception.
When a rule is active, a clarification card applies only to this decision.
Use `--feedback ID - --source defer` for an unresolved answer or `reset` for an
explicit retraction. Only one response is accepted per decision. Never label
silence or the worker's own output. A prediction can receive later feedback
using its original ID, even after use. A consumed ID cannot start another worker.
Feedback and preferences cannot grant permission.

In opted-in chats the desktop checks each new user message for a clear choice,
correction, rule or exception. When the user has already answered a pending
decision, record feedback against that ID. For a new signal, `--capture`
scores the prior model and records the answer in one transaction. It starts
no worker. Never use both paths for the same statement.

```sh
codex-world cedar --capture engineering.fix local-patch shared-helper --signal chat local-patch
printf '%s\n' 'I prefer local patch over shared helper.' | codex-world standalone --capture engineering.fix local-patch shared-helper --turn-id msg-7
```

The desktop interprets free-form language and passes only identifiers.
The stdin fallback accepts a single explicit statement with literal option
names, such as “Use local patch”, “Actually, use local patch”, “Always use
local patch” or “Use local patch this time”. Unrecognized text supplies no
vote. The preference store never retains the statement. Capture deduplicates
each scoped comparison per chat between successful worker turns. Standalone
callers without worker turns should supply a stable, distinct `--turn-id` for
each user event and reuse that ID on retries.

Run `--contexts` to see the last 100 labeled comparisons in this chat or
profile without revealing their winners. The desktop agent matches meanings.
When the same tradeoff is rephrased, it can supply the original context and
the equivalent of each option in **current order**, even if reversed.

```sh
codex-world cedar --choose engineering.bugfix reusable-helper minimal-fix \
  --match engineering.fix shared-helper local-patch --preview
```

The match applies to this decision. Use the displayed name for feedback.
Before transferring a learned preference automatically, the same mapping
must have a correct forecast in the active history. The first conflicting
answer applies once and sets `match_conflict`, leaving the original votes
intact. Reconsider the mapping before reuse. Direct history prevents
remapping. If the meaning is ambiguous, omit the match and use `--uncertain`.
The alternatives show each option's eligibility and estimated preference
separately. Explicit rules have no estimated score. A preview creates no
decision ID, question, vote or solver reward. It rejects stale evidence
without running any solver. Repeat without `--preview` before acting.

Use `--when multiple-callers` to learn a specific exception. When a condition
is known but omitted, a clarification card asks which situation applies.
Compare again with that condition or `--when default` for the general case.
Each condition learns independently. An explicit default rule remains in
force until the user sets a more specific rule. Reset a conditional rule in
its own scope to restore the default rule.

Each context, condition and unordered pair has its own Beta(1,1) estimate.
Before an answer arrives, the policy records the current majority as a private
forecast, abstaining on ties and empty histories. A real answer scores that
forecast before training. Standing rules, one-offs, deferrals and solver
results earn no credit. Old votes remain usable without fabricating past scores.

Automatic selection requires a posterior mean of at least 0.8, three matching
recent votes and at least 80% agreement on the last eight scored forecasts
with a minimum of two judgments. These initial thresholds use at most 16
recent labels. Corrections restart learning and count any miss. Explicit
rules take effect immediately. Use `--uncertain` whenever meaning is unclear.

`--preferences` separates unsolicited captures, shadow forecasts during
capture or questioning, and automatic predictions. `confirmed_per_100`
counts automatic predictions later confirmed by real feedback per 100
preference decisions, including unanswered decisions in the denominator.
Unjudged predictions never count as wins. Run
`python -m benchmark.preference_learning` for the synthetic replay.

Learning is chat-local by default. Pass the same `--profile NAME` to each
preference command to share learning across explicitly opted-in chats. The
separate SQLite files in `$CODEX_WORLD_HOME/preferences` retain identifiers,
outcomes and revisions after reset. Use non-sensitive identifiers. The worker
receives only the selected context, option and any condition within the existing
memory budget.

For objective learning, `--test-first CONTEXT A B` uses UCB1 to prioritize
which alternative to check. Add `--trial CONTEXT OPTION` to a trusted
`--verify` command to record a result. Full support scores 1, any counterexample
scores 0 and inconclusive or incomplete evidence earns no observation.
Repeated bindings count once per context and option. Use `--checks KEY_A KEY_B`
with `--choose` to require current receipts for both alternatives. Verify that
the bindings match the intended choices. Only fully supported options qualify.
A conflicting rule or no eligible option blocks use. Historical yield only
affects test order. Objective results never count as user judgments.

## Choosing the next observation

Rank experiments by the expected information about a named hypothesis per unit cost.
The [experiment plan](examples/solvergen/investigation.json) models two possible rates.
The long test is more informative on its own. The short test yields more bits per minute.

```sh
solvergen investigate examples/solvergen/investigation.json
solvergen investigate examples/solvergen/adaptive-investigation.json
solvergen phenomena growth --generalize 2
solvergen phenomena heat --generalize 10
solvergen examples/solvergen/information-routing.json
codex-world lab --test-first engineering.fix direct alternative --costs 2 5
python -m benchmark.information_decisions
```

Declare a finite prior and a positive cost and outcome distribution per test and
hypothesis. Use one cost unit. Supply `observations` in order, e.g.
`[{"test":"short","outcome":"high"}]`. Each test can be consumed once. Use distinct
IDs for independent repeats. Test outcomes must be independent given each hypothesis.
A missing outcome (`null`) leaves the posterior unchanged. A zero-probability
observation stops inference and leaves the posterior undefined.

The [expected gain](https://arxiv.org/pdf/1606.06758#page=17) averages the
KL divergence from prior to posterior, with the posterior in the numerator.
The history records the forecast before observing each outcome, surprise in bits,
posterior KL and signed reduction in entropy. A surprising outcome can increase
uncertainty. These quantities depend on the supplied probability model.

For [solver plans](examples/solvergen/information-routing.json), include
`parameters.investigation` to order the checks within each stage sequentially.
Model the status conditional on a decisive result. Only `supported` and
`counterexample` update the probabilities. Use this option for comparable
checks with the stated conditional independence. All required checks still run
and return evidence in declaration order. The standard parallel schedule,
prerequisites and proof requirements remain available. The chat receipt keeps
the calculation separate from solver evidence.

For simulations, pass `design` to `simulation.test` or `simulation.loop`.
Use the experiment plan plus a `points` object mapping each test ID to an
admissible `parameters` and `inputs` pair. The highest-ranked informative point
is fixed before simulation. A restart keeps the saved selection.

For competing models use `discovery.composition_design(candidates, points, prior,
readout="y", sigma=1, costs=costs, cost_unit="minutes")` with trusted static
compositions sharing an interface. Pass the result as `design`. The binary
measurement tests whether the common readout reaches the midpoint of the
extreme active predictions, assuming additive Gaussian noise of standard
deviation `sigma`. Only a mesh-stable readout with matching units updates the
comparison. This leaves the numerical verdict and proof obligations unchanged.
Rebuild the design when revising a candidate or point.

`phenomena --discriminate` replays one such decision on paired forecasts with
equal priors and costs. Noise in the examples is illustrative, in percentage
points for growth and W/m² for heat. Ranking uses predictions alone. The
selected measurement is then revealed for a retrospective update.

`--generalize SIGMA` selects a fixed forecast using
[two-part minimum description length](https://homepages.cwi.nl/~pdg/presentations/MDLtutorial.PDF#page=14).
It adds the model code length to calibration log loss. The two predefined
forecasts each cost one bit. It then scores the frozen choice against the
baseline on 2014–15 for growth or all 140 °C and 160 °C groups for heat.
The result measures threshold prediction under the stated assumptions.
For mutations and transfers, use [custom codes and splits](docs/discovery.md).

The [adaptive example](examples/solvergen/adaptive-investigation.json) compares
three ways to pick a first test. Each earlier episode must be an independent
repeat with the same prior, menu, likelihoods and costs. Record every outcome
and a separate later validation measurement, conditionally independent given
the hypothesis. Use a unique episode ID and positive validation probabilities.
Use `null` for missing results. Incomplete episodes earn no credit.

For each strategy the runtime compares validation log loss before and after
only its chosen probe. It divides bits saved by probe cost, excluding the common
cost of validation. Two complete episodes are required to depart from the
default of expected bits per cost. A positive leader over the last `window`
complete episodes can change the next choice. The report scores each decision
using only earlier episodes and retains the original information ranking.
Past trials never update the new subject's posterior. The simulation supervisor
checks the selected point against its frozen decision before accepting a result.
This replay needs matched trials. Selectively collected single-probe histories
cannot support that comparison.

The learning phenomenon scores the Bernoulli interpretation of each reward.
Preference feedback records log loss from the saved forecast before applying
the answer. `--preferences` reports cumulative bits saved against a fair coin.
Rules, one-offs, deferrals and solver outcomes do not count as judgments.
For `--test-first`, specifying two costs selects the highest expected information
per cost about the corresponding support rate under independent Beta(1,1) priors
and exchangeable decisive trials. Omitting costs retains UCB1.

## World model pilot

Use the same database and scope across requests. A `turn` runs a fresh ephemeral Codex invocation with up to 1 KiB of scoped state. The state across all scopes is capped at 8 KiB. Use `note` for explicit project decisions and corrections. An empty note value removes the note. Add `--paper` to a turn to attach a local paper or corpus directory.

```sh
solvergen world --db ./world.sqlite3 --scope project note next 'Verify the spring model'
solvergen world --db ./world.sqlite3 --scope project verify examples/solvergen/spring.json
solvergen world --db ./world.sqlite3 --scope project turn 'What did the last verification establish?'
solvergen world --db ./world.sqlite3 --scope project events
```

The routing pilot runs interval arithmetic and Z3 serially when a mathematical claim's first stage contains exactly those two backends. It runs both checks and preserves all evidence and later stage prerequisites. A unique support result against an inconclusive peer contributes routing evidence. A Z3 win opens a trial. Admission requires at least five Z3 wins on the next six distinct comparable cases, which clears the four-bit rule cost for the pilot's fixed forecasts. Ties and backend failures stay in the journal. Both backends remain available after admission and their routing weights react to subsequent results. This pilot measures routing with both checks present, so the first release provides evidence on the policy before using it to save solver work.

The journal records the scope, read IDs, result digests and evidence behind admission or rejection. Read `events --after SEQUENCE` to follow later decisions. Full solver receipts are returned by `verify`. Save its JSON output alongside the plan when you need to preserve the detailed evidence.

Run `python -m benchmark.solver_routing` to compare parallel, fixed interval-first
and adaptive execution on 36 synthetic cases. Three passes rotate the execution
order. The benchmark checks complete evidence equality, including witnesses, and
requires both adaptive preferences to run. Wall and process CPU timings cover the
paired evaluation only, excluding journal access. CI checks evidence equality.

## Equation catalog

SolverGen packages 120 SRSD-Feynman equations, eight Modelica Standard Library component relations, and one fixed-convection relation from the LBNL Modelica Buildings Library. The records include pinned source locations and ship with their upstream licenses. SRSD-Feynman includes published sampling settings. The Modelica relations include variable units and are usable as algebraic equations, with any derivatives supplied as inputs.

```sh
solvergen equations
solvergen equations srsd-feynman/feynman-i.12.1 --check examples/equations/feynman-friction.json
solvergen equations modelica-standard-library/thermal-conductor-heat-flow --check examples/equations/modelica-heat-flow.json
solvergen equations modelica-buildings/interior-fixed-convection-heat-flow --check examples/equations/buildings-convection.json
```

Provide a closed interval for each variable and a target range. Where SRSD-Feynman declares an integer input, the check uses only integers inside that interval. The report includes the equation and exact-solver evidence. Interval arithmetic checks supported rational operations. Z3 independently checks both bounds when the expression is affine on the supplied box. Source conditions and physical applicability require their own checks.

Regenerate the catalog with `scripts/import_srsd_feynman.py` using the pinned source file listed in its metadata.

### Information theory

The `information` catalog contains 45 definitions, identities, bounds and optimization problems.
Look up a record to see the domain, assumptions, source, related entries and example.

| Record field | Capability | Example |
|---|---|---|
| `inputs` | Calculate from a finite law, code lengths or channel | `conditional-entropy`, `kl-divergence`, `channel-capacity` |
| `binding` | Check a symbolic implication with Z3 | `compression-bound`, `data-processing` |
| `lean_claim` | Audit the linked theorem under its stated hypotheses | `chain-rule`, `gibbs-inequality`, `data-processing` |
| Text example only | Consult a reference | `fano`, `differential-entropy`, `information-bottleneck` |

```sh
solvergen equations information/entropy
solvergen equations information/conditional-mutual-information --example
solvergen equations information/compression-bound --example
solvergen equations information/rate-distortion --example
solvergen examples/solvergen/information.json
```

For your own calculation, use `solvergen equations information/cross-entropy --check law.json`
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

The [symbolic plan](examples/solvergen/information.json) checks that at least five bits of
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

Run `solvergen examples/equations/information-proofs.json` with the pinned Lean project and
Mathlib cache to audit the [finite proofs](examples/equations/information.lean).
The entropy chain rule permits zero entries. KL nonnegativity and data processing use
strictly positive probabilities.

### ML training

The `ml-training` catalog covers transformer matrix work, training FLOPs, energy, elapsed time, token throughput, mean loss, accuracy and a fitted loss scaling law. Each record gives the source, units and assumptions.

```sh
solvergen equations ml-training/training-energy --dimensions --check examples/equations/ml-training-energy.json
solvergen equations ml-training/block-attention-macs --check examples/equations/ml-block-attention.json
solvergen equations ml-training/scaling-loss --check examples/equations/ml-scaling-loss.json
```

Compare `causal-attention-macs` and `block-attention-macs` at the same context length. Add `shared-macs` to each before comparing total matrix work. Energy requires average power and elapsed time over the same measurement boundary. Compare loss and accuracy on identical targets. The scaling example checks the arithmetic of [Hoffmann et al., equation (10)](https://arxiv.org/pdf/2203.15556v1#page=25) using bounded inverse powers. Its interval excludes uncertainty in the fit and transfer to another architecture.

### CPU and GPU training observations

```sh
solvergen training --device cpu --check
solvergen training --device gpu --check
```

Omit `--device` for both. The packaged M1 Max measurements pair dense causal attention with local attention plus one summary per 128-token block in the second layer. Each device covers three widths (64, 128, 256) and three seeds. Each pair uses the same initial weights, 192 updates of 2,048 characters and 110,592 held-out next-character targets. Divide `nll_micronats` by one million and the target count for mean loss, and `correct` by the target count for accuracy.

`--check` asks Z3 whether the sparse model strictly improves each metric for every weighting of the paired seeds at each device and width. Energy sums system-wide CPU, GPU and DRAM counters during training, including concurrent activity. The two-second background samples are shown separately. Timing and energy exclude warm-up and scoring. These observations cannot establish isolated job energy or predict larger models.

The GPU output also includes [EfficientLLM, Table 3](https://arxiv.org/pdf/2505.13840v1#page=41), with NVIDIA GH200 measurements from 0.5B to 3B parameters. This table reports power, step time and perplexity for different attention variants. It lacks matching controls for the four checks.

To collect fresh pairs on Apple silicon, install `torch` and `zeus-apple-silicon` separately. Use the original [Tiny Shakespeare input](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). The script checks its digest.

```sh
OMP_WAIT_POLICY=PASSIVE VECLIB_MAXIMUM_THREADS=6 PYTORCH_ENABLE_MPS_FALLBACK=0 python scripts/measure_ml_training.py input.txt > pairs.json
```

### Human relationships

The `relationships` catalog covers expectation updates, conditional cooperation,
turn timing, actor and partner effects, within-couple deviations, friendship
distance and regional neural contrasts. The studies and checks run offline.

```sh
solvergen relationships
solvergen relationships reciprocity --check
solvergen relationships dynamics --plan > dynamics.json
solvergen dynamics.json
solvergen equations relationships/trust-update --dimensions --check examples/equations/relationships-trust.json
solvergen equations relationships/actor-partner --check examples/equations/relationships-conversation.json
```

Select `trust`, `reciprocity`, `responsiveness`, `dynamics` or `neuroscience`.
Omit the topic for all ten summaries. The trust example uses an
illustrative learning rate of 0.2. The conversation example uses the reported
friend slopes and varies partner response time by up to one standard deviation
with all other contributions held at zero.

`--check` asks Z3 whether each comparison holds for every weighting of the
listed differences. Counterexamples are expected. For example, fixed partners
cooperated more often overall, but less often after both players defected.
These checks cover the sampled observations and rounded estimates. They do
not refit models, establish causality or predict an individual's behavior.
The fMRI contrasts use separate observational data. The fNIRS study supplies
protocol details and a reported direction only.

To reproduce the aggregates, put [fix.csv and rand.csv](https://github.com/eladiomontero/PairwiseStrategies/tree/56bdef8518532b5f3602ead19c83a322edced8e6)
and [source_data.csv](https://github.com/lisashen-syx/Neural-Similarity-Predicts-Whether-Strangers-Become-Friends/tree/cc831559826fa7899ca7f81bf41fe9e99c73e11e)
in one directory. Run `python scripts/import_relationships.py DIRECTORY` and
compare its output with [aggregates.json](formalgen/data/relationships/aggregates.json).
The importer verifies all three digests. [Study records](formalgen/data/relationships/studies.json)
give publication and table locations. The [four-week couples study](https://rdc-psychology.org/en/zygar-hoffmann_2020)
provides individual records separately through its scientific-use process.

#### Four-week couples study

`solvergen relationships dynamics` includes the published recall and communal
behavior estimates and a separate descriptive analysis (`sampling`) of the
same archive. The latter uses 63,603 completed scheduled prompts from 557
people. It retains respondents excluded by the published models. The mean
was 7.8565 out of 10 across prompts and 7.8162 when weighting people equally.

On 28,747 matched occasions in 277 couples, partners' scores correlated
at 0.5342 overall and 0.4318 after subtracting each person's matched mean.
Matching uses the same day, prompt index and survey type. It does not imply
simultaneous responses. The behavior ratings come from one respondent.
The weekly means pool different sets of respondents and cannot establish
individual change. The retrospective correlations use 513 completed
post-study questionnaires. All comparisons are descriptive.

Data credit goes to Zygar, C., Hagemeyer, B., Pusch, S. & Schönbrodt, F. D.
(2020), [ZPID couples study](https://doi.org/10.5160/psychdata.zrce18mo99_v20000).
The [study record](formalgen/data/relationships/studies.json) includes the
archive citation and scoring rules. With your own [scientific-use license](https://doi.org/10.23668/psycharchives.4988)
and pandas, run `python scripts/summarize_couples.py /path/to/zygar_0078.zip`
to reproduce [the pooled results](formalgen/data/relationships/sampling.json).
The script checks the archive digest and reads only the needed columns.

#### Local study data

Keep the scientific-use archive outside the checkout. Use the complete ZIP
directly or an extracted table. These commands read local files without
uploading them or extracting the archive to disk.

```sh
solvergen relationships --local ~/Downloads/zygar_0078.zip
solvergen relationships --local ~/Downloads/zygar_0078.zip --column RS3 --target 5 10 --check
solvergen relationships --local ./flags_data.tsv --column flag.sums
```

By default SolverGen reads `zrce18mo99_fd4.tsv` and applies the
[authors' scoring formula](https://osf.io/psqx8/files/osfstorage/5f8807ab37b6bb0178309382)
`(RS1 + RS3 + 10 - RS4) / 3` to complete 0–10 ratings. This is a raw
observation-weighted mean including setup and partial surveys with all three
ratings (64,182 observations). It does not reproduce the study's exclusions,
person-level averaging or fitted models. Use `--member NAME` for another
table in a ZIP and `--column NAME` for one numeric field in a UTF-8 TSV or
CSV. Blank and `NA` values count as missing. With `--target LOW HIGH`,
`--check` checks the mean against inclusive bounds and `--plan` exports
only the measure name, counts, mean and arithmetic check. Review aggregates
for sensitivity before sharing or journaling them.

### Units and proofs

The dimension index covers 2,945 QUDT unit entries. SolverGen checks seven SI base dimensions and reports whether the declared output matches the expression. Inputs for numerical checks still use the units declared in the equation. The index was adapted from QUDT 3.5.4 by [QUDT.org](https://qudt.org/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The generator `scripts/import_qudt_units.py` reads the pinned Turtle files with RDFLib and extracts the unit-to-vector links and exponents.

```sh
solvergen units N
solvergen equations modelica-standard-library/thermal-conductor-heat-flow --dimensions
```

The Mathlib examples use the repository's existing Lean 4.12 pin to prove nonnegative heat flow and resistor dissipation under declared assumptions.

```sh
(cd lean && lake exe cache get Mathlib/Data/Real/Basic.lean)
solvergen examples/equations/mathlib-modelica.json
```

The Wikidata catalog includes eight normalized formulas with pinned item revisions and exact P2534 statement IDs. `scripts/extract_wikidata_formulas.py` lists additional candidate statements from local Wikidata entity JSON snapshots. Confirm the variables, applicability, and units when admitting another formula.

```sh
solvergen equations wikidata/ideal-gas-pressure --dimensions --check examples/equations/wikidata-ideal-gas.json
```

## PDF collection

```python
from pathlib import Path
from openai import OpenAI
from formalgen import simulation

result = simulation.loop(
    OpenAI(),
    ["papers/source.pdf"],
    "State the mechanism, its inputs, and the response to derive.",
    Path("results/study"),
)
```

This call composes the mechanism under the supervisory agent and tests the accepted model by simulation. `composition.run` and `simulation.test` run one stage each. The agents call a language model through the client you pass. The default is `gpt-6-astra` through the OpenAI Python SDK, which reads `OPENAI_API_KEY` from the environment, and `llm_model` selects another model. The test stage runs a script written by a model with your permissions, so use a container or a restricted account.

Two tools outside the package are needed for a run on your own corpus.

* `pdftotext` from [Poppler](https://poppler.freedesktop.org) reads the text of the PDFs. Install it with `brew install poppler` or `apt install poppler-utils`.
* A simulator for the test stage, either [CalculiX](https://www.dhondt.de) with `ccx` on the path, or JAX with `python -m pip install jax`. The agent uses the ones that it finds.

The paper used Python 3.11, Lean 4.12.0 with mathlib, `gpt-6-astra`, CalculiX 2.23, and JAX.

## Layout

| Stage | Code | Notebook | Page |
|---|---|---|---|
| Corpus | [corpus/](corpus) | | |
| Compose | [composition.py](formalgen/composition.py), [prompts.py](formalgen/prompts.py) | [Composition](Composition.ipynb) | [workflow](docs/workflow.md) |
| Verify | [verification.py](formalgen/verification.py), [lean/](lean) | [Composition](Composition.ipynb) | [verification](docs/verification.md) |
| Discover | [discovery.py](formalgen/discovery.py) | [Discovery](Discovery.ipynb) | [discovery](docs/discovery.md) |
| Test | [simulation.py](formalgen/simulation.py), [testing.py](formalgen/testing.py) | [Test](Test.ipynb) | [testing](docs/testing.md) |
| Supervise | [supervisor.py](formalgen/supervisor.py), [supervisor.md](formalgen/supervisor.md) | | [workflow](docs/workflow.md) |
| Draw | [diagram.py](formalgen/diagram.py), [draw_diagram.py](scripts/draw_diagram.py) | | [diagrams](docs/diagrams.md) |
| Registry | [library.py](formalgen/library.py), [registry.json](examples/registry.json) | | |
| Examples | [examples/](examples) | All three | [sunflower and bamboo](examples/sunflower_bamboo/README.md) |
| Benchmarks | [benchmark/](benchmark) | | [case format](benchmark/cases/README.md) |

## Benchmarks

[mutation_benchmark.py](benchmark/mutation_benchmark.py) is a fault-detection benchmark for mutated models. For each case it keeps the original, makes an equivalent rewrite, introduces one fault at a time, and reports which checks detect it. Put your cases in `benchmark/cases/`, whose [note](benchmark/cases/README.md) gives the format. [benchmark/example](benchmark/example) holds one complete case, the mutation of the worked example. Run it with `python benchmark/mutation_benchmark.py benchmark/example results/example`.

[connection_screen.py](benchmark/connection_screen.py) builds a knowledge graph, its typed links, and the compositional graph from recorded interfaces. The records in `benchmark/interfaces/` are the two parents of the worked example. Install it with `python -m pip install -e '.[benchmark]'`.

Both follow the paper's Supplementary Methods, section 4.

## Thermophysical properties

The SolverGen extra installs CoolProp 8.1.0, whose HEOS backend supplies equations of state and transport properties for 137 pure and pseudo-pure fluids. Use the `coolprop` solver with a canonical fluid name, two state properties in SI units, an output property code, and a target interval in that property's SI units. Evidence records the result, unit, and CoolProp revision. The water example checks three published IAPWS-95 verification points.

```sh
solvergen fluids
solvergen examples/equations/coolprop-water.json
```

## Citation

```bibtex
@misc{marom2026formalgen,
  title         = {FormalGen: Agentic formalization and verification of physical mechanisms for compositional design},
  author        = {Marom, Lee and Buehler, Markus J.},
  year          = {2026},
  eprint        = {2611.41809},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.41809}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
