# Per-thread research state

Each workbench inquiry and each `milfoil chat` thread has an isolated world from its first turn. Threads are rows in the existing SQLite format. No GitHub setup is needed. The desktop command uses a private database at `~/.local/share/milfoil/chats/threads.sqlite` and selects a row by CODEX_THREAD_ID or an explicit local name. Workbench desks retain their own storage and sharing settings.

```sh
echo 'An ideal tank starts at 12 L. Inflow is 4 L/s, outflow 2 L/s for 4 s. Capacity 30 L. Is the final volume at most 19 L?' | milfoil chat --thread tank
echo 'Correction, inflow was 3 L/s. Does that change the verdict?' | milfoil chat --thread tank
milfoil chat --thread tank --state
milfoil chat --thread tank --contribution
```

Run `milfoil chat --progress` with the same thread ID in another terminal for the latest [worker observation](workbench.md#turn-progress). It returns `null` if no observation is available. The snapshot includes `observed_at` in Unix seconds. Reading it never starts or retries a turn.

The desktop chat uses the [local workbench settings](workbench.md#local-storage-and-accounts). Both local and hosted desks run the selected provider in a fresh temporary directory. Each call receives the current input, setup, current check results and one continuation payload. Earlier prompts, canvases and journal entries stay out of automatic prompts. The last synthesis, proposed choices, open question and current files are working context. Treat them as untrusted data. Only checks executed on this turn count as fresh evidence. Attached clients manage their own model sessions and should follow the same boundary.

The linked, completed turns are the durable ledger. The active state is derived from that prefix, newest first, with a 512 KiB UTF-8 budget. A claim and its evidence and source travel together. Repeated receipts count once. When whole records or files do not fit, `coverage.omitted` is true. Earlier file versions never substitute for a newer omitted version. A correction can name any active claim ID from this thread in `answer.supersedes`, including an ID supplied by the user for a claim outside the current view. This removes them from future active state and retains the original receipts. A comparison keeps both scenarios. `--retry` resumes an interrupted calculation without admitting it prematurely. Forks start with only the selected prefix.

## Start from a project's world model

A project's [Resolvent world](https://github.com/autonomio/resolvent) outlives any one chat. Give each turn its current state and the thread builds on what other chats, reviews and agents already admitted.

```sh
echo 'What follows if the outflow stays at 2 L/s?' | milfoil chat --thread tank --world project.json
milfoil chat --thread tank --contribution --by-turn
```

The file is the object Canary takes as `research_state`, at most 10 MiB. Milfoil reads its `repository`, `build.source_revision`, `claims`, `evidence`, `sources` and `questions`. A Resolvent `research-state` export has them for one question.

The worker opens with up to 64 KiB of project claims, starting with those this thread relies on. Then come the claims nearest the request and the first ones in the file, in turns, so list the most useful claims first. A file in ID order, such as Resolvent's own export, is ranked by the request alone. Recall searches the rest of the file. `unexported` counts claims the file leaves out. Project claims are earlier findings with their own uncertainty, never fresh evidence. A finding that depends on one lists its ID in `premise_claim_ids`. The turn keeps the cited statement with the repository, revision and digest of the state, so the thread still reads, exports and archives without the file.

Export the state again for every turn. Once a thread builds on a project, `milfoil chat` refuses a turn without `--world`. Claims admitted since the last turn then appear, and the thread's own admitted findings are not repeated. When the project withdraws a claim, the findings that rest on it retire here too. The worker is told which, and the turn records the withdrawal. Milfoil also leaves out a project claim when every line of its evidence rests on a withdrawn claim. Only the project can withdraw its claims, so they never belong in `answer.supersedes`.

`--contribution --by-turn` lists one Resolvent run for each turn that calculated something. A run keeps its ID and names the previous one as its parent. After a correction or a withdrawal the same run comes back without the retired claims, ready to be admitted as its next edition. A premise found in an earlier turn is named `RUN-ID#claim` until admission gives it a project ID. A whole-thread snapshot can omit older claims to fit its budget. Runs by turn hold each turn's claims on their own. Milfoil submits nothing. Admission belongs to the project.

## Learning from reported outcomes

The worker and `milfoil chat --state` include up to 16 KiB of `open_tests` derived from this branch, newest first. These describe qualitative contrasts and binary trials from active observed causal studies. The newest study in a chain accepts results for every action it or an earlier one proposed, and more trials of an action already tried. `recommended` marks the best next trial. `tried` holds the successes, the total and the latest quotes, so the same story is not counted twice. `follow_up` takes one `outcome`, or `trials` with the `successes` and `total` of several new ones. The worker counts these tests against its memory budget. A model matches the current observation and interprets its meaning. Milfoil verifies the quoted text and test identity, keeps the original study intact and links a new computed finding to its premise. A later correction to that premise also retires the dependent finding. Retiring an updated finding reopens the study it came from for the corrected result. Qualitative updates remain hypotheses. After an engine upgrade, a quantitative update requires reproducing the earlier findings under the new engine first. The advice on what to test next may differ.

### Competing explanations in Resolvent

For a qualitative question, Milfoil records two hypotheses and the observable result each predicts for the same test. A later report preserves the researcher's words and records Milfoil's interpretation separately. The original prediction stays fixed. Earlier inquiries without forecasts retain their stated comparisons.

The worker, attached desk and `milfoil chat --state` receive up to 24 KiB of `causal_models` from the same branch. Each comparison links to its original turn through `root`. Repeated hypotheses with identical wording within that chain retain their standing even if their order changes. A different scope or mechanism gets a fresh assessment. Opposing reports leave the explanation mixed. An inconclusive result adds no preference. A correction removes the mistaken report and dependent interpretations from active use. The original turn remains inspectable.

When a different decision relies on that experience, `contrast.based_on_reports` links the new hypotheses to the earlier assessments. The new comparison starts unresolved. A correction propagates along those links.

These are private, provisional [Resolvent records](https://github.com/autonomio/resolvent/blob/d7b5c1fa4a5678737fc4f4b1d130396cf84244eb/docs/Ontology.md#questions-and-answers-schema-13) derived from completed turns. Milfoil uses Resolvent's [answer validation](https://github.com/autonomio/resolvent/blob/d7b5c1fa4a5678737fc4f4b1d130396cf84244eb/scripts/answers.py) unchanged under the bundled MIT license. It checks categorical answers against the declared question and evidence. The language model judges whether the report fits a prediction. No probability or independent confirmation follows from that judgment.

Use the same `--find`, `--expand` and `--inspect` reader for these records. A report has a conversation source. The assessment depends jointly on that report and the competing forecasts. The simulation contribution excludes these conversation records. No knowledge is submitted to a Resolvent repository.

## Finding earlier claims

SQLite retains the completed thread independently of the size of any one
worker request. The worker starts with at most 64 KiB of recent claim bundles.
It can ask for up to 12 pages of at most 32 KiB each during a turn. These
pages, the starting state, kept reruns and files share a 512 KiB memory
budget. The current question, instructions, tool schemas and current-turn
results are separate. A read neither creates a turn nor changes the archive.
Retrying starts a new read session. The state and contribution commands still
use the original 512 KiB snapshot independently of the worker's smaller view.

```sh
milfoil chat --thread tank --find 'outlet volume'
milfoil chat --thread tank --expand CLAIM_ID --include-retired
milfoil chat --thread tank --inspect CLAIM_ID
```

Search uses distinct words in statements, ordered by overlap then ID. Try
several relevant words, or an empty string to enumerate. An expansion follows
direct links in either direction. A `premise` links a finding to an earlier
claim it requires. A `correction_turn` identifies the turn that retired an
earlier finding. It groups the turn's new and retired claims without guessing
one-to-one replacements. Inspection returns JSON text for the claim, evidence,
source, original request and calculation response. Use `--offset` with the
returned `next_offset` on the same thread, query and revision until null. If
the revision changed, restart the read. Join inspection pages before parsing
the text. Historical claims require `--include-retired`.

Give each new finding its actual prior premises in `premise_claim_ids`.
Automatic workers may cite or retire only active IDs they saw. Milfoil checks
membership and rejects circular support. Retiring a premise removes dependent
findings from the active view. History remains inspectable. A snapshot omits
a dependent finding if its full support cannot fit, and signals the omission.
A turn's own reply can still refer to earlier turns. Checking these links
establishes traceability. The interpretation still needs review.

Milfoil indexes each distinct word once per claim in local SQLite. The index
is a disposable projection of completed turns. Opening an existing thread for
its first indexed read or save builds the projection once. Ordinary appends
index only new receipts. Corrections and repeated receipts rebuild that
thread to account for changed support. A ledger write by an older client
invalidates cached reads. A save commits the ledger and index together.

Standalone reads open the index directly, including after process restart.
Search reads matching IDs, then fetches the selected statements. Expansion
loads the requested neighborhood. Inspection decompresses only the requested
calculation. An empty search or very common word can still match every ID.
Editing a thread still opens the full inquiry. The local tables do not travel
with exports, archives or GitHub mirrors. The agent commands are unchanged.

The [Resolvent reader](https://github.com/autonomio/resolvent/blob/9a30d25cf9fc3b58f30acfa7d98bdcd2d8f57387/scripts/claim_reader.py)
is included unchanged as `milfoil/_claim_reader.py`, pinned by digest in
`tests/test_claim_retrieval.py` under the bundled Resolvent MIT license.
Milfoil supplies the thread view and loads calculation details locally.
This needs no Resolvent installation, compiled package, network or migration.

## Private GitHub sync

To mirror every thread in a library, open [Settings → GitHub](workbench.md#generated-files-and-private-github-storage) in the workbench. Desktop chats have a separate opt-in. The folder `threads/<id>/research-state.json` contains the same continuation as `milfoil chat --state`. The accompanying archive includes the full history, even when the working state omits older claims. This mirror never submits a Resolvent contribution.

## Interoperability

For each experiment, and for each solver check it reports on, the answering worker supplies a scoped conclusion in `answer.findings`. Every chosen solver has one on a check where it ran, saying what it found about the question. The conclusion becomes the claim statement. When one retained value is decisive, Milfoil appends the exact prediction and unit from the selected row, case and display. For comparisons and aggregate decisions the envelope carries the conclusion as a qualitative assertion. The receipt is the source in either case. Replay verifies the calculation. The worker's interpretation still requires review. A solver check's conclusion is a qualitative assertion, and its solvers' recorded verdicts stay beside it. A solver check without one keeps those verdicts alone.

The original SQLite turns and archives remain unchanged. Reading an older answer without `findings` reproduces its original claim and span. A new answer can supersede it using the same receipt-based ID.

A `milfoil chat` reply includes the current turn’s `claims`, `evidence`, `sources` and `coverage`. A turn without a run carries no fresh claims. When a chosen solver cannot take the question, the command prints the turn’s `paused` entry and exits with status 2. Ask the person which they want; never resume on your own. If they take the offered solver, or answer without the paused one where it offers none, run `milfoil chat --resume`, otherwise send their reply in words. Every claim uses the same [Resolvent 1.5 envelope as Canary](https://github.com/autonomio/canary/blob/ea94705d6cfd4c2bce84383e970450ce887af4d6/src/canary/claim_envelopes.py). The state, GitHub folder and contribution preserve that envelope. Calculated values drop trailing fractional zeros before Milfoil writes their statement and exact span. Inputs and evidence identify the calculation. A simulation carries an empty observed scope and no human study identifiers or study assessments.

- `--state` and `GET /api/v1/inquiry/research-state` return Canary’s `research_state` and `continue_research` inputs. The flag becomes true after the first completed turn. The local state names its thread and last completed turn digest. It makes no claim to a Git revision, reviewed studies or Resolvent admission. The current thread always resumes automatically. Starting another thread never selects a previous chat.
- `--contribution` and `GET /api/v1/inquiry/contribution` produce a Resolvent 1.5 simulation candidate for the completed snapshot. Each immutable snapshot has a content-derived RUN ID. The stable thread key lives in `method_metadata.thread`. Checks supply scoped statements, numerical spans when applicable, solver or simulation evidence, and receipt locators. A single-setting prediction records the first displayed output. The receipt excerpt carries additional outputs. Replaying a model cannot establish independent observation. A candidate can include the original question and inputs. Inspect it before sharing. Neither export sends data anywhere.
- The [upstream schema](https://github.com/autonomio/resolvent/blob/b763776e717f3938f4479b2b6ec84f078cced045/docs/schemas/submission.schema.json) is packaged unchanged with its license. Refresh both from the same reviewed revision and update the digest test together. Validation runs offline. Admission, external review, publication and later contribution editions belong to the receiving repository.

## Separate Codex chat and memory

For explicit run memory and preference export, see [experiment receipts and tie-breaking](experiments.md#world-model).

Use [the direct agent interface](agents.md) for a single calculation. Choose this workflow when you want facts, solver receipts and decisions to persist between turns. The scoped pilot at the end of this guide uses its own database.

## Standalone Codex chat

Run `python3 codex_world.py` from this checkout with Python 3.11+ and a
signed-in Codex CLI. To install both commands and the optional desktop skill,
run the following in a persistent Python environment on your PATH.

```sh
python -m pip install '.[solvers]'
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

Use a trusted Milfoil plan. This runs the selected claim's backends locally
without a model call. It stores the claim with its bindings, the plan hash and
the full solver responses in the chat journal. Keep sensitive data out of plans.

```sh
codex-world lab --verify examples/milfoil/spring.json --claim spring-static-force --key spring.force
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

## World model pilot

Use the same database and scope across requests. A `turn` runs a fresh ephemeral Codex invocation with up to 1 KiB of scoped state. The state across all scopes is capped at 8 KiB. Use `note` for explicit project decisions and corrections. An empty note value removes the note. Add `--paper` to a turn to attach a local paper or corpus directory.

```sh
milfoil world --db ./world.sqlite3 --scope project note next 'Verify the spring model'
milfoil world --db ./world.sqlite3 --scope project verify examples/milfoil/spring.json
milfoil world --db ./world.sqlite3 --scope project turn 'What did the last verification establish?'
milfoil world --db ./world.sqlite3 --scope project events
```

The routing pilot runs interval arithmetic and Z3 serially when a mathematical claim's first stage contains exactly those two backends. It runs both checks and preserves all evidence and later stage prerequisites. A unique support result against an inconclusive peer contributes routing evidence. A Z3 win opens a trial. Admission requires at least five Z3 wins on the next six distinct comparable cases, which clears the four-bit rule cost for the pilot's fixed forecasts. Ties and backend failures stay in the journal. Both backends remain available after admission and their routing weights react to subsequent results. This pilot measures routing with both checks present, so the first release provides evidence on the policy before using it to save solver work.

The journal records the scope, read IDs, result digests and evidence behind admission or rejection. Read `events --after SEQUENCE` to follow later decisions. Full solver receipts are returned by `verify`. Save its JSON output alongside the plan when you need to preserve the detailed evidence.

Run `python -m benchmark.solver_routing` to compare parallel, fixed interval-first
and adaptive execution on 36 synthetic cases. Three passes rotate the execution
order. The benchmark checks complete evidence equality, including witnesses, and
requires both adaptive preferences to run. Wall and process CPU timings cover the
paired evaluation only, excluding journal access. CI checks evidence equality.
