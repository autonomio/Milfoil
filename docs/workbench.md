# Milfoil workbench

Run `milfoil workbench` and open [the local canvas](http://127.0.0.1:8766/). Ask a question in your own words. For example, “How could I use less water on tomatoes without reducing the harvest?”

1. In **Setup**, select lenses and independent solvers and describe your constraints under **Conditions**. For example, “Minimize irrigation per kilogram while maintaining marketable yield.” **Apply setup** keeps those choices for subsequent turns. A turn looks through [every lens you select](#through-the-lenses), six at most. Leave a selection empty to let the agent choose for the current turn. Lenses and solvers are listed by name, in alphabetical order. Point at one for half a second to read about it: a solver shows the question it answers, what it always does and what it cannot do. A solver that runs only on your computer is offered on a local desk alone. Every turn works at least one solver: leave **Solvers** empty and the agent chooses them by what the question needs to know. A selected solver runs on every turn. A check mark means the lens is great. On [measurements it had not seen](phenomena.md#what-each-lens-has-passed) its forecasts stay within a tighter range than those of every simpler guess. It says nothing about whether the lens suits your question. Any other grade is spelled out. A lens shows the comparison when you point at it.
2. While a turn runs, **Canvas** keeps a notebook of how it is forming: your question, the sources read, the lenses and solvers chosen, each experiment as it runs and replays, then the answer. Times count from the start of the attempt. Select **Open the answer** to read it. **How this formed** reopens the notebook for any answer. When a chosen solver cannot take the question, the agent first writes its claim for the question and sends it. Only after the solver reads it and finds a counterexample or cannot decide does **Solver paused** appear, with what it tried, why the solver cannot take the question and what Milfoil saw of the attempt, with any value the solver computed beside the target it missed. A request the solver refused or could not read is no attempt, so the agent corrects it instead. A solver that is not installed here pauses once it has been sent its claim. Where Milfoil itself fails on what a solver read, the agent sends the question another way, and once Milfoil has failed on two different claims the pause says that Milfoil failed and shows the error it saw. A solver this desk cannot run is paused before the turn ends, with no attempt. **Use … from now on** runs the solver it offers in that one’s place and puts it in your setup for later turns, and the turn goes on with its experiments. Where the agent chose the paused solver itself, the button reads **Use … instead** and changes this question only. Where every solver this desk runs is already chosen, there is none to offer. Run a solver this desk cannot run where it runs, on a local desk or with the command line, and install one that is missing here with Milfoil’s solvers extra, `python -m pip install '.[solvers]'`. Or choose **Answer without …**, which answers this question without the solver and keeps it in your setup. Or reply in your own words. A solver is only ever dropped by your choice.
3. On **Canvas**, scroll through the answer or use the section arrows, progress marks or Page Up and Page Down. Each section fills the available space. Taller content scrolls normally. On every figure, choose an item, node or point by selecting it, or Tab to the figure and use the arrow keys. Pointing alone changes nothing. A figure that moves has one timeline: **Play**, **Pause** and **Replay** run a full pass in four seconds for everyone who has the inquiry open. Select **A**, **B**, **C** or **D** to preview the suggestion in the composer above any notes you’ve typed. Edit it or choose another suggestion before sending. To write your own reply, choose **Write a reply** or scroll to the end. Use **Send** or Enter to submit and Shift-Enter for a line break.
4. A band around a computed curve is the [range](phenomena.md#the-range-around-a-forecast) that goes with the forecast. The text below says what to expect and what the lens was judged on. **Assuming** lists what its experiment held fixed, in your units. Drag a value, use the arrow keys or select it to type, and the engine reruns the experiment at once. The saved curve stays behind the rerun as faint dots, the stamp reads **Computed · Rerun** and the answer’s text steps back, since it was written for the saved givens. **Ask about this** puts the rerun into your reply. **Reset** returns to the saved figure. A rerun changes nothing in the turn, its receipts or its file. It is not a fork. The canvas keeps it until you reset it or move on, and the next turn hears which givens you changed. **Keep** puts the rerun under **Kept**, beside the givens, so one click brings it back after a reset, a reload or another question. Select **Kept** in the bar to take it off again. A figure keeps up to eight reruns. They travel with the file and with forks of that turn, and the Thread page counts them. The next turn hears them too, so you can ask the agent to compare them.
5. When an experiment has several cases, the figure shows one future at a time, framed so all of them fit. Step through them with the arrows, and the futures you have seen stay as faint traces. **Show all** draws every future. **Add what you know** takes a reading you made at one point of the sweep, with a margin. The futures whose engine values miss it by more than the margin turn dashed, a line says which remain, and the figure moves to one of them. A reading works with a rerun, so you can test whether other givens would fit what you saw. The canvas keeps the reading, and the next turn hears which futures it leaves.
6. In **How we know**, each claim asked with a small model has a thread over its solvers' sentences: one scale for each quantity and one for the result. Where a solver returned the claim's rule as an alignment chart, every true case is one straight line. Drag an end, the result included, or use **Assuming**, and the page works the rule out at once, without the engine. **Keep**, **Reset** and **Ask about this** work as for a rerun, the canvas keeps the pull, and the next turn hears it. A solver's living form answers each pull, and the thread shows the mark of the solver whose sentence you are reading. With three or more quantities the thread bends from scale to scale. Without a rule it ends at the last quantity and says so.
7. Open **Thread** to revisit earlier decisions, inputs and findings.
8. Open **Journal** to read the principle behind each new answer, how it applies and what remains uncertain. Select a turn number to see its answer on Canvas. **Download memo** saves the question and remarks as plain text. Earlier turns without remarks stay unchanged.

**Finish** pauses the inquiry until **Resume**. Use **New inquiry** for a separate question and **Inquiries** to reopen a saved one. To delete a saved inquiry, point at it in **Inquiries** and choose the bin. The desk asks first and says what goes with it. Its forks stay, with their own copies of its turns.

## Through the lenses

A lens is a small working model of one thing in the world, such as heat passing between bodies or a queue filling up. Its relation travels. Milfoil is here to look at your topic through it and tell you what shows.

Every answer has a passage for each lens of the turn, right after the headline: what we see when we look at this topic through this lens, beside the figure of the run it rests on. **What stands for what** lists what each quantity of the lens is in your topic. The last line says what the lens cannot see there. With two or more lenses, **All together** follows. It rests on one more run in which the lenses feed each other, and **How one lens feeds the next** says why one becomes the other.

Every lens runs in every turn, whatever the question. Neither a personal topic nor missing data is a reason to leave one out: the agent makes a scale, sweeps the range your topic leaves open and says what holds across it. A turn takes six lenses at most, and as many model calls as that needs, so an answer takes longer than one in an ordinary chat.

A lens is missing only when it is broken. That means it fails on its own worked example, whatever your topic, and Milfoil tries that itself. Its place in the answer then links to the ticket. Tickets are public [issues](https://github.com/autonomio/Milfoil/issues) with [a form](../.github/ISSUE_TEMPLATE/broken-lens.yml) that asks for the fault and the kind of question in general terms. Milfoil refuses one that uses your words, a name, a number or anything personal. A desk on your computer posts it with your GitHub CLI sign-in, unless an open ticket is about that lens already. Where it cannot post, as on the hosted desk, the link opens the filled-in form for you to post.

Answers from before this rule stay as they were. The line below their headline says which lenses ran, which did not and the reason the agent gave.

## What actually ran

Report what happened in the same conversation, for example “We tried the early shift on one comparable delivery. It arrived late.” Milfoil looks for the earlier test, even after other questions. For a matching binary trial it updates and replays the saved study. Try the same action as often as you like and report each new trial, or several at once, for example “Ten more early shifts, seven on time.” Milfoil adds them to the trials it already has and shows the running total in **Evidence**. Report each action in its own message. For a qualitative observation it revisits the explanations with its lenses and solvers and suggests what to look for next. **Evidence** links the report to the earlier turn and shows how Milfoil interpreted it. If the match is unclear, expect a clarification.

For qualitative questions, **Evidence** shows what each explanation predicts before you try anything. If you return to the subject after other questions, Milfoil can draw on the earlier results. Tell it directly if a report was mistaken. Contradictory experiences remain visible in the [world model](world-model.md#competing-explanations-in-resolvent).

Ask what would help or what could explain an outcome in ordinary language. Milfoil considers competing explanations before choosing lenses. With comparable success counts for two to six mutually exclusive actions, it can [compare causal worlds](experiments.md) and check what would overturn the choice. A test may distinguish explanations without improving the decision. **Evidence** shows the assumptions and results. Without suitable data, look there for hypotheses and a way to tell them apart. No counts are required to ask the question. Your explicit setup stays fixed.

The link beneath a finding opens its evidence. Each turn needs one [compiled experiment](experiments.md) per lens and one that joins them. The same rules apply to the hosted, local and attached desks. The agent can propose the inputs, but only the engine can fill the result. Milfoil repeats the requests before accepting a new batch and compares the full receipts. A match establishes repeatability under this runtime. Inspect the assumptions, units, solver bindings and limitations before relying on the interpretation.

Each experiment records its setup, parameter roles, plan, coverage, actual model calls, results and runtime. A single fixed setting is a point calculation. A sampled sweep cannot establish a universal bound. A solver checks only its encoded claim. SymPy, Z3, SciPy, PyMC and SimPy read [one shared model](plans.md#share-one-model) of your question. Its formula, ranges and reported results appear above what each solver found. Check them first, because no solver can tell whether they fit your situation. On every desk the agent can also send SimPy [steps in time](plans.md#add-code-to-the-model): who comes, what they go through and what one run measures. SimPy then plays them out person by person, and the desk replays its runs beside the sentence. On a local desk the agent can also write [SimPy, PyMC, SymPy or Z3 code](plans.md#add-code-to-the-model) for steps that feed each other, for a trend in your results, for the law the field knows, or for what people said and the rules in force. The answer from the steps or the code then comes first, with what the formula alone gives beside it. **Show the code** opens it. If a selected solver did not run, the line below the headline says so and gives the reason. An answer can suggest solvers that would add to the question, each with what it would settle. They wait under **Setup for the next turn**, where **Add …** puts them in your setup.

A turn never answers from studies alone. They give the models their ranges. **No calculation** identifies an earlier answer without a recorded check, or a turn whose every lens is broken. You can continue these inquiries. Opening an existing file runs nothing. Each worker receives this branch’s [research state](world-model.md) and current input. The original history stays in the desk.

## Accounts and research settings

Open [Milfoil](https://milfoil.autonom.io/) through [Autonomio Portal](https://portal.autonom.io/). Sign in with an allowed GitHub account. You can also run `milfoil workbench` on your computer.

In **Settings → Accounts**, connect a ChatGPT or Claude subscription or enter the corresponding API key. Only authorize your own sign-in. Under **Settings → Models**, choose a model and **Reasoning effort**. GPT-6.3 Astra defaults to Ultra. GPT-6.2 Sol, Opus 5.5 and Fable 5.2 default to Max. Lower effort usually answers faster. Save to apply the choice to the next turn or retry. Check the status bar for the requested model and effort. Ultra allows Codex to delegate work and can use a different effort for individual requests. Availability and charges depend on your account. **Research** sets the answer language and standing instructions. **Appearance** controls theme and motion.

The host keeps each member’s credentials, preferences and SQLite library in separate private directories on a persistent server volume. The selected provider receives your research context and instructions. Disconnect in **Accounts** to remove a connection. Local and hosted libraries are independent. Use a private download to move a thread between desks. Local GitHub sync and CLI logins stay on the original machine.

On an automatic local or hosted desk, read `GET /api/v1/settings` for the researcher’s accounts, sign-in state, models, preferences and settings revision. POST JSON with that revision, `action: "save"` and a `changes` object containing any of `provider`, `model`, `instructions`, `language`, `theme` or `motion`. The `models` list for each provider gives the allowed IDs. Each entry in `model_options` gives the model name, default `effort` and allowed `efforts`. Save provider, model ID and effort together. Changing models without specifying effort selects that model’s default. Other settings changes preserve the selection. Unsupported choices fail. Milfoil never retries with a different model or effort. Older settings with a retired model use Astra for Codex or Opus for Claude. For account actions send `provider` (`codex` or `claude`) and `action` (`connect`, `cancel`, `submit`, `key` or `disconnect`). Only `submit` and `key` take a secret `value`. While sign-in is pending, poll settings. Reread on 409. Never include these values in a question or file.

### Turn progress

On hosted and automatic local desks, the notebook shows the latest activity and connection status separately. Every five seconds Milfoil checks the worker process and asks Codex for its ephemeral thread status or Claude for its current settings. A quiet model can keep working indefinitely. A missed probe leaves the connection unconfirmed. Milfoil interrupts a turn if the worker exits without a result, the connection breaks, the provider reports failure or two consecutive Codex status reads confirm that the active turn has disappeared.

If Codex spends three minutes actively writing one interpretation of saved checks without finishing, Milfoil asks a fresh worker for a concise answer using the same results. This uses the normal allowance of two corrections. Reasoning and gaps longer than ten seconds between text fragments do not count. The guard stops when the answer begins generating files.

**Cancel turn** stops the provider and leaves the question available for **Retry turn**. A public read or local calculation already in progress may finish before cancellation completes. Milfoil discards late answers.

Poll `GET /api/v1/inquiry/progress` for the inquiry revision and the active attempt’s status, elapsed seconds, idle seconds and cancellation flag. `steps` lists the attempt’s statuses so far with their elapsed seconds and any check index, count and flags. While a batch runs, `batch` lists the purposes of its experiments. This list stays in memory and never enters the event log. Progress updates leave the revision unchanged. To cancel, post `{"action":"cancel","revision":"…"}` to `/api/v1/inquiry`. Wait for `interrupted` before retrying.

During a provider call, `worker` includes the connection `state`, the supervisor’s `heartbeat_at` and the last reported activity’s `last_activity_at`, both in Unix seconds. A heartbeat never resets `idle`. A stale heartbeat means the observation is out of date. The private event log records the provider, model and effort. Provider errors include a category, HTTP status and exit code when available. Repeated activity is sampled every 30 seconds.

The hosted entry point, `python -m milfoil.hosted`, trusts the Portal edge on a dedicated internal network. Never publish its port directly. Terminate TLS at the edge, authenticate every request, discard client identity headers and set `X-Portal-User-ID` from Portal’s verified GitHub ID. Mount a writable private volume at `/data` for UID 10001.

## Inspect a research turn

In **Thread**, open **Recent events on this desk** to see how a turn progressed. Local, attached and hosted desks keep the latest 1,000 private events in SQLite. Group them by thread, one-based turn and attempt. A retry or a resumed attached turn starts a new attempt. A failed batch may have executed some checks. Only `checks_saved` confirms the batch was accepted. A matching repeat with a missing solver is marked incomplete.

The log records selections and their origin, request and receipt identifiers, execution counts, outcomes, analysis coverage, rejected steps and replay discrepancies. A rejected reply, a rejected check and a failed check keep Milfoil's own message in `message`, cut to 600 characters, so the log says afterwards what went wrong. A reply that is not valid JSON of the right shape keeps only where and why, never what it held. A reply sent again unchanged is marked `unchanged`. Events written before messages were kept have no `message`. It excludes prompts, free-text answers, credentials and raw diagnostics. The log stays on the desk. A fork or import inherits the recorded results without creating new execution events. Sheet calculations, figure reruns and explicit verification use separate routes. [Standalone commands](agents.md#trace-calls) have a separate local log.

Use **Execution record and receipt IDs** or `milfoil verify study.milfoil --evidence` to reconstruct the record from a saved inquiry. This includes the conditions, basis, limitations, analysis results and any reason for skipping a run. A sampled sweep can miss failures. Compression can cover all settings while evaluating fewer distinct inputs. Rounding warnings preserve strict numerical membership. Explicit cutoff scans keep up to 64 distinct boundary examples per case and display.

Add `--replay` to run the recorded checks again in a compatible runtime. The field `recorded_replay` refers to the original run. Fresh matches appear in `replay`. Each row says whether the receipt `matched` byte for byte, whether it was `reproduced` and why, in `reason`. A receipt names the engine that ran it, so one made by another Milfoil cannot match byte for byte. When this engine comes to the same plan and every same result, the row is reproduced with `outcome` `older_engine` and says which Milfoil made it. `older_engine_changed` names the results that differ. `details_changed` means every solver reached its recorded verdict but wrote about it differently, on a receipt made before evaluations named their engine. An evaluation now names its engine in `result.engine`, as an experiment does in its plan. `mismatch` means the same engine gave another answer. `unavailable` means the calculation could not run here. Replay covers check receipts only. Agent-reported methods, arithmetic and conclusions require separate review. Undeclared activity cannot be inferred from a matching receipt.

## Share a thread

On a hosted desk, open a thread and choose **Share**. Select the recipient by GitHub name and confirm **Share privately**. This sends a read-only snapshot of the whole thread, including every completed turn, journal entry, setup, check, figure and file. Selecting an earlier turn on the canvas does not shorten the snapshot. Other threads, account connections, private settings and future turns stay in your workspace.

In **Inquiries → Shared with me**, the recipient can preview a turn and choose **Fork and continue**. The new thread includes the history through that turn and identifies the sender and branch point. The recipient answers with their own model. Use **Share → Revoke** to remove access to a snapshot. Deleting the inquiry withdraws every snapshot of it you sent. Existing copies remain independent. Sharing again after more turns creates another snapshot.

For agents, use the same signed-in Portal session. Read `GET /api/v1/shares` for `me`, eligible `members`, `received` and `sent`. Use the numeric GitHub ID strings returned by this endpoint. Send JSON to `POST /api/v1/shares` with the fields below.

| Action | Required fields in addition to `action` |
| --- | --- |
| `share` | `revision` of the active inquiry, its `thread` ID and the intended `recipient` ID |
| `fork` | Recipient’s current inquiry `revision`, snapshot `id` and one-based `turn` to include |
| `revoke` | Sender’s snapshot `id` |

Only the recipient can read `GET /api/v1/shares/ID`. Fork returns the recipient’s updated inquiry. Share and revoke return the private sharing list. A stale revision returns 409. An unavailable share returns 404.

To enable the sharing directory, provision `/data/members.json` privately with the verified mapping of Portal GitHub IDs to login names, for example `{"123":"alice","456":"bob"}`. Keep it aligned with Portal membership. The service reads it on each sharing request. Portal authentication is always required. The local workbench has no sharing endpoints.

## Local storage and accounts

Milfoil saves turns in SQLite at `~/.local/share/milfoil/desk-8766.sqlite` by default. Use `--port` for a separate session and `--database PATH` to choose the file. The server binds to loopback. All tabs and local processes with access to the port can read and change the workspace.

The local workbench and `milfoil chat` share the selected model, effort, language and instructions in `~/.local/share/milfoil/settings.json`. Changes apply to the next turn or retry. Local accounts stay under `~/.local/share/milfoil/accounts`. If no dedicated Codex account is connected, Milfoil can use the existing desktop sign-in (`codex login status`). Manage that sign-in through Codex.

The selected provider receives the current question and setup, [bounded thread memory](world-model.md#finding-earlier-claims) and any current results. The worker can request earlier findings and follow their evidence within this thread. Click a map node, plot point or illustration frame before asking about it. That selection travels with your next turn. Milfoil runs checks locally and sends the provider the requests and result excerpts for interpretation. Shell tools remain disabled. **Retry turn** continues an interrupted turn with saved sources and checks.

### Public datasets

Automatic replies on local and hosted desks can search the web when asked or when outside evidence would help. For example, choose Z3 and ask “Did Finland’s population exceed 5.5 million in 2023? Check the World Bank data.” You can also give a public HTTPS link directly. The agent can inspect a dataset before requesting calculations with your selected solvers.

Search terms go to the provider’s search service. Milfoil can make anonymous HTTPS reads on port 443 from the machine running the desk. Use public links without keys or private data. For each turn Milfoil accepts up to four URLs and reads the first 32 KiB of uncompressed UTF-8 text per URL, including CSV and JSON. For larger sources prefer a filtered API query. Binary files and sign-in flows are unsupported.

The agent receives these excerpts. The turn’s optional `sources` list records each URL, UTC retrieval time, text, truncation flag and error. Saved excerpts travel with downloads, shares and private repository sync. Opening and replaying an inquiry never fetches them again. Replay checks the calculation using the recorded inputs. It cannot verify the publisher’s original observations.

### A library for each lens

Set `MILFOIL_LIBRARY` to a folder of library files, one `<lens>.sqlite` per lens, and automatic replies stop searching the web. Papers then come from those files alone. Without the setting nothing changes.

- A reply asks a lens's library with `library:<lens>?<question>`, up to eight times a turn. It gets up to eight passages, each with a mark such as `[percolation:12827]`, its paper, DOI, page, and the address and SHA-256 of the stored copy.
- An answer may name only papers and passages read in its thread. Milfoil refuses a mark or DOI that no read returned, and words in quotation marks beside a mark that are not in the passage, a title or the researcher’s own words. Numbers have to match as written: `2-3` is not `23`.
- A library can also list papers it holds no copy of. They tell the reply that work exists and are never cited.
- Paper sites are closed to public reads while a library is set. Public datasets stay open, NCBI’s included.
- A folder without library files is an error when the desk starts and on every turn. Milfoil never goes back to web search by itself.

The library files are not part of Milfoil. They are opened read-only.

Use `milfoil workbench --attached` to leave replies to an agent using the API. This disables automatic provider calls.

## Save, reopen and branch

**Download inquiry** saves one inquiry as a `.milfoil` JSON file. It includes the submitted questions, choices, answers, setups, canvas elements, calculation requests and results, kept reruns, and the selected turn and point or frame. Keep it private. Unsent drafts and other inquiries stay outside the file.

- Use **Open inquiry file** to check the file, then **Open as copy** to continue under a new ID. Earlier JSON downloads also open. Opening makes no Codex call and runs no saved calculations. Use **Retry turn** for an unfinished reply.
- Choose **Fork here** on a completed turn in **Thread** or **Canvas**. The new inquiry inherits the answers, choices, setup, files, receipts and kept reruns through that turn. Later changes stay on their respective branches.
- **Inquiries** groups forks under their parent. **Thread** shows one branch at a time. Follow **Open fork** at the point of departure to see the first new step. Use **Parent thread** to return.
- **Recheck calculations** reruns the recorded requests locally. Only use this on files you trust. Exact matches can depend on the original engine, runtime and installed solvers. The saved answers remain readable even when a calculation differs. A new Codex response can vary.

To check a file without opening a workbench, run `milfoil verify study.milfoil`. This checks the file digest, linked turns and calculation receipts. Earlier JSON files lack the outer digest. These checks detect changes and cannot establish authorship or scientific validity. Add `--replay` to compare calculations. Exit codes are 0 for success, 1 for a replay mismatch or unavailable calculation and 2 for invalid input. A receipt made by another Milfoil that comes out the same counts as reproduced.

To open a copy on a separate desk, run `milfoil workbench study.milfoil --port 8767`.

## See every inquiry on the Board

**Board** shows every saved inquiry on one surface. Each inquiry is a lane and each turn a station. A fork starts its own lane under the turn it left from, joined to it by a line, and draws only its new turns. Lanes follow their family's latest activity, newest first, and the open inquiry is marked **Open**.

- Drag or scroll to move. Pinch, or hold ⌘ or Ctrl and scroll, to zoom.
- **Overview** draws each turn as a dot in the pen of its lead figure: filled for computed, dashed for illustrations, dotted for concepts. **Cards** adds each turn's title and the letter of the choice that led on. **Detail** adds a thumbnail of the lead figure and every choice, with the turn or fork that followed it. A choice nobody followed ends in a short dotted stub.
- Select a turn to open it beside the board, with its lead figure drawn as on the canvas. The way to it stays lit. **Previous turn** and **Next turn** follow the path.
- **Open on canvas** opens the inquiry at that turn. **Rerun on canvas** and **Explore futures** also put you on the figure's givens or its futures.
- On the newest turn of a ready inquiry, **Continue with this** asks for the next turn with that choice. On any other turn, **Fork with this** creates a fork after that turn and asks for its first turn with the choice. Both wait while the open inquiry has a turn in progress.
- Use the arrow keys to move between turns, Enter to open one, Escape to close it, + and − to zoom and 0 to show everything.

The board reads saved inquiries only. Leaving it and coming back keeps its position and the open turn. A file downloaded while the board is showing opens on the canvas.

## Generated files and private GitHub storage

Expand a file in **Canvas** or **Thread** to inspect or download it. Milfoil stores the exact generated text with the answer. It can also recover complete fenced code blocks and consecutive Python definitions from earlier text answers. It never executes generated files. Review code and its dependencies before using it.

Open **Settings → GitHub**. On a local desk, choose **Desktop chats** or **This workbench**. Each library needs its own confirmation. Both can share one private repository. Hosted settings apply only to your own workbench.

Enter `owner/repository` and select **Check repository**. Confirm **Connect and sync** for an existing, initialized private repository with write access. If GitHub cannot find it, check the spelling and your permissions. GitHub can also hide private repositories you cannot access. Only **Create private repository and sync** creates a repository, initialized with a README.

**Connecting uploads all existing and future threads in the selected library.** This includes prompts, answers, solver receipts, generated files, imports and forks. Everyone with repository access can read the entire history. **Disconnect** stops future uploads and leaves existing commits on GitHub. Deleting an inquiry removes its folder in the next commit, including files added to it on GitHub. Earlier commits keep it. A deletion made offline or with sync paused is applied at the next sync.

- Local sync uses the signed-in GitHub CLI. The existing `milfoil workbench --repository OWNER/REPO` command connects that workbench database only. Use `--no-sync` to pause a workbench session. Chat sync has a separate connection that also works with the workbench closed.
- Hosted sync requires a token for the signed-in GitHub user. Grant Contents read and write access. [Creating a repository](https://docs.github.com/en/rest/repos/repos#create-a-repository-for-the-authenticated-user) also requires Administration write access for a fine-grained token. Prefer a token scoped to one existing repository. The server stores it in the member’s private directory with owner-only permissions and removes it on disconnect.

SQLite saves first. Workbench uploads run in the background and retry automatically. A completed `milfoil chat` turn syncs just its own thread before the process exits. If it fails, the answer remains saved. Use **Sync now** in Settings to retry the library. Sync stops on a changed repository ID, public visibility or conflicting remote history. Milfoil never pulls remote edits into an active thread.

Each `threads/<id>/` contains the complete `inquiry.milfoil`, `research-state.json` for the latest completed turn, a README, a checksum manifest and generated files under `turns/0001/files/`, `turns/0002/files/` and so on. Git records successive snapshots. Forks include inherited files and their parent ID. To check a downloaded folder, run `milfoil verify threads/<id>`. Add `--replay` for trusted solver calculations. Open a copy with `milfoil workbench threads/<id> --port 8767`. Generated code can still require external inputs and a compatible runtime.

## Shared API

People and agents use the same endpoints. Read the current state, then POST `application/json` to the same URL with its `revision`. On 409, reread before acting. For polling, send the quoted ETag as `If-None-Match` on a state GET. An unchanged revision returns 304.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/inquiry` | Read `thread`, `library`, `agent`, `layout`, visible plot `drawings`, their rerunnable `givens`, experiment `previews` and `revision`. |
| `GET /api/v1/inquiry/events` | Read private operational events in sequence order. The inquiry state also exposes a per-turn `execution` summary. |
| `GET /api/v1/inquiry/board` | Read every saved inquiry, newest first, with each turn's `answer` title, insight, question and choices, the reply that led to it, its kept rerun count and a `lead` thumbnail. The `open` inquiry's `phase` is live. |
| `GET /api/v1/inquiry/board/turn` | Read the lead figure of a saved turn with `?thread=ID&turn=N`. A plot returns its `drawing` and `receipt`. Add `case` and `index` to draw another case or row. |
| `GET /api/v1/inquiry/catalog` | Discover lens IDs with their `standing` on held-back measurements, solver IDs and what each one can and cannot do. `cards` gives each solver's question, library, place in the catalog and whether it draws a [living form](../milfoil/web/solvers/README.md). |
| `GET /api/v1/schema` | Inspect inquiry actions, replies, layout, sheet changes, views and manifests. |
| `POST /api/v1/inquiry` | Apply an action and return the new state. |
| `GET /api/v1/inquiry/file` | Save the portable file. Append `?revision=REVISION` to reject a changed snapshot. |
| `GET /api/v1/inquiry/export` | Read the original thread JSON without the view or file digest. |
| `POST /api/v1/inquiry/verify` | Validate a portable or older file and return its summary without importing it. |
| `POST /api/v1/inquiry/replay` | Verify and compare local calculations. Each result names the one-based turn and check, whether it matched and why. |
| `POST /api/v1/inquiry/rerun` | Run one plotted experiment of a saved turn again with other fixed givens, without changing state. |
| `POST /api/v1/inquiry/import` | Open a new copy. Supply the latest quoted inquiry ETag in `If-Match`. |
| `GET /api/v1/inquiry/repository` | Read sync status, repository name, commit and URL, or `null` on a local desk. Sync status changes independently of the inquiry revision. |
| `POST /api/v1/inquiry/sync` | Retry the configured destination with `{"revision":"CURRENT_REVISION"}`. Only the host CLI can configure a destination. |

For these three file POSTs, send the original file bytes as `application/json` to preserve numeric precision. The HTTP limit is 128 MiB. Use the CLI for larger files.

For a fresh inquiry, replace the revision in this example with the current value.

```json
{
  "revision": "CURRENT_REVISION",
  "action": "turn",
  "text": "A 20 L tank starts at 12 L. Inflow is 3–4 L/s and outflow is 2 L/s. Test the final volume after four seconds.",
  "design": {"lenses": ["balance"], "solvers": ["z3", "simpy"], "rubric": "At most 19 L"}
}
```

- `turn` accepts `text`, a zero-based `choice` from the last answer, or both. Omit `design` to keep the current setup. Use `configure` with a complete design to change it separately.
- `view` patches `layout`. Set `page` to `current` for Canvas, `path` for Thread, `journal` for Journal or `board` for Board, and `focus` to a zero-based turn or `null` for the latest. Select a map node or plot sample with `inspect`.
- Use `new` or `open` with a `thread` ID from `library` to switch inquiries. Use `finish` and `resume` to pause and continue. Use `retry` if interrupted.
- `delete` removes the saved inquiry named by `thread`, with its event history. Deleting the open inquiry leaves a new, empty one. Forks keep their own copies. A running turn must finish first. A desk bound to one thread refuses it.
- Use `fork` to branch at the current focus or supply `layout.focus` in the same action. Add `thread` to fork another saved inquiry, and a `choice` from the forked turn or `text` to ask for the fork's first turn in the same action. The copy records its source ID and turn count in `origin`. The library exposes each fork's `first_step`. Use `open` with its ID, `layout.page` set to `path` and `layout.focus` set to the first new turn index to jump directly there.

### Attached agent

Read `GET /api/v1/inquiry/research-state` at the current revision for prior knowledge. Supply only this state and the current turn to a fresh worker. A correction can name the active claim IDs it invalidates in `answer.supersedes`. Use an empty list for comparisons. `GET /api/v1/inquiry/contribution` exports a local Resolvent candidate from the last completed revision.

When `thread.phase` is `waiting`, read the last turn’s `input`, `selected`, `design` and `checks`. Set `action` to `respond` and supply a `reply` matching the schema.

The API key for **Conditions** remains `rubric`. Read `turn.formulation` when present, otherwise `turn.design`. The catalog supplies model descriptors, input units, domains and transfer limits. Always use the revision returned by the preceding step.

1. When the lenses or solvers are empty, send `checks: []`, `answer: null` and `prepare` with one to six `lenses`, at least one solver in `solvers`, `rubric` and a short `basis` explaining mappings and assumptions. Keep nonempty selections and conditions unchanged. This step can run once. It applies to this turn alone. Milfoil refuses an empty solver choice, and a research batch before any solver is chosen. Only a `prepare.intervention` of observed counts may come without a solver, since Milfoil builds and runs that study itself. Counts made up for illustration settle nothing about the question, so a turn with them still chooses one.
2. Submit up to 12 checks across the turn with `answer: null`. Each has a `purpose` and `request_json` string encoding a [Milfoil agent request](agents.md). Send one `experiment` per lens with `action: "run"` and an inline manifest without `steps`. Sweep one input in `controls` and put what you compare in `hypotheses`, since the figure beside a reading follows one line. With two or more lenses send one further experiment that joins them all through `steps`, with a [translation](experiments.md#join-lenses-in-different-units) where units differ. Add independent `claims` to a manifest or include supplemental `evaluate` checks. For any selected `sympy`, `z3`, `scipy`, `pymc` and `simpy`, send one `evaluate` claim with a [shared model](plans.md#share-one-model) and all of them in one stage. These always run. Send every other chosen solver a claim of its own written for this question. Limits excuse neither a lens nor a solver, so send `limits: []`. A chosen solver this desk cannot run takes no input here: pause it before the last batch, with an alternative this desk runs, or with `alternative: null` where every solver this desk runs is chosen. An early batch leaves room for one check that holds the claims of the chosen solvers still to run. Inspect the complete receipts before answering. Where an unknown quantity decides the answer and public reference values exist, such as a standard section’s properties or typical service times, look them up and bind the solver to them before sweeping an illustrative range. Data given to a solver must match the question’s exposure and population, one cup where it asks about one cup, or the finding says the claim stays open. Where SciPy and PyMC share the model, SciPy answers the decision: where the choice flips and the worst plausible case, not the posterior again. Milfoil sends back a binding whose answer follows from how it was built, saying what to change: pyAgrum asked an effect with nothing counted and every chance an even split, or with a cause nobody measured that neither the question nor a source read this turn names, unless it has a strength or the same drawing without it goes beside it; AEON arrows without a loop for a question about a loop or feedback; and SimPy with no steps or code to play out. Where the question has no steps to play out, pause SimPy with SymPy or SciPy as its alternative.
3. If a lens fails on its own worked example, send `broken` alone with its `lens` ID and a `topic`: the kind of question it was for, in one general sentence. Milfoil tries the example itself, links or opens the ticket and lets the turn go on without that lens. Any other failure is a matter of numbers. Correct them and run again. If a chosen solver fails or Milfoil refuses what you sent, correct it and send it again: a request it could not read is no attempt. After a solver error send at least one corrected claim before answering without that solver or pausing it. An error whose `details.fault` names an exception is Milfoil itself failing on what the solver read. Put the question to it in a claim that differs, and once Milfoil has failed on two different claims it read, it may be paused. If it reads its claim for this question and finds a counterexample, cannot decide or cannot run here, send `pause` alone with its `solver`, what you `tried`, `why` it cannot take the question, each a plain sentence of six words or more, and one `alternative`: an offered solver this desk runs that is not selected. One that held any claim you sent it has taken the question and is not paused, whatever it found on the others. Milfoil refuses a pause without an attempt on this turn or without a valid alternative. The turn then waits for the researcher, and `respond` is refused until the last entry of `turn.pauses` has `accepted` or a `reply`. Ask the person; never resume on your own. Accepting runs the alternative in that solver’s place, so send it before answering. Where every solver this desk runs is chosen, a solver this desk cannot run, one not installed here or one Milfoil failed on takes `alternative: null`. Accepting that answers this question without the solver and leaves the setup as it is. Each entry’s `attempt` says what the attempt came to: `counterexample`, `inconclusive`, `unavailable` where it is not installed, `error` where Milfoil failed, or null where this desk cannot run it. Its `seen` says in one line what Milfoil saw of the attempt, with any value the solver computed beside the target it missed. A CoolProp reading outside its target stays `inconclusive`, since one point of an equation of state is no counterexample.
4. To finish, send `checks: []` and a complete `answer` using the latest revision. Give one reading per lens in `through` with its `lens`, `check`, `display`, `stands` (what each `quantity` you set, sweep or show, also in the joined figure, `means` in the topic and its `unit` there; a control that only feeds a projection counts, and the joined figure asks only for what the reading's own run states or shows), `sees` and `blind`. Give `together` with the joined `check`, a `display` and `sees`, or null for a single lens. Milfoil draws the figure of each. Write one clear headline, a short insight and one point per subsequent element. End with a specific question and four distinct actions in `choices`, each at most 64 characters. Milfoil adds the letters. The researcher controls whether to adopt the proposed design. `answer.suggestions` may offer solvers that are not selected and run on this desk, each with one plain sentence in `adds` on what it would settle. Plot references use a zero-based check index and a retained display from this turn.
5. Include `answer.journal` with a short `principle` and a plain-text `remark`. Name the theory or method, then explain the key assumption, how it applies and what remains open. For example, “Conservation of volume” and “With constant flows and no leaks, V(t) = V₀ + (inflow − outflow)t. The upper inflow gives the largest final volume. The bound depends on the specified flow range.”
6. Include reusable outputs in `answer.files` as objects with a relative `path` and complete UTF-8 `content`. Keep the same path for a revision. The limits are 1 MiB per file and 4 MiB per answer. Use `files: []` to declare that a turn has no files. Older answers that omit this field may yield derived files in `artifacts` keyed by zero-based turn index.
7. For each previously justified calculation copy its `kind`, `checks` and `method` in order into `answer.derivations` and add the `result`. Include skipped and failed work. Direct readings require `derivations: []`. Older files may lack a declaration or justification.
8. Supply one `answer.findings` entry for each experiment, and at most one for each `evaluate` check. Every chosen solver needs one on a check where it ran, saying what it found about the question, a counterexample or that it could not decide included, never only that it ran. For an `evaluate` check use `reading: null`. Give the zero-based `check`, a standalone `statement` of up to 1024 characters and a `reading`. If one retained prediction decides the question, identify its row index and the exact case and display keys. For comparisons or aggregate findings use `reading: null` and state the outcomes and decisive values in the text. Keep the scope of each conclusion within its check. Put the distinct IDs of earlier active claims it requires in `premise_claim_ids`. Use `[]` for independent results.

```json
{"check": 0, "premise_claim_ids": [], "statement": "At 4 L/s inflow, the tank exceeds the 19 L limit after four seconds.", "reading": {"row": 1, "case": "baseline", "display": "volume"}}
```

Attached agents can read older findings with `POST /api/v1/inquiry/recall`. Send the current desk `revision` with the operation. Use `find` with keywords, or `expand` and `inspect` with a claim ID as the query. Follow `next_offset` using the same parameters and revision. A stale revision returns 409. This is a read-only operation.

```json
{"revision":"CURRENT_REVISION","operation":"find","query":"outlet volume","offset":0,"include_retired":false}
```

### Dependent checks

Batch independent checks together. When later checks depend on a result, set `reply.partial` to true on the intermediate batch. Each batch executes and independently replays only the new checks. A rejected batch leaves earlier checks intact. A reply sent again unchanged is refused for the same reason, and the refusal says so. In an automatic turn, before the last of its three tries, once the turn's checks are all in, the correction offers to answer from the checks already saved instead. Set `partial` to false on the last batch. The full turn must run every lens on its own and all of them together, and every chosen solver, before findings. Supplemental checks can use `evaluate`, `investigate` or `phenomenon` with explicit inputs on a selected lens and no example checks.

In a later `request_json`, replace a numeric input with a reference to a successful check saved on this turn. For example, use the minimum capacity from check zero as the maximum bit rate in a compression sweep.

```json
{"targets":{"bit_rate":{"max":{"$check":0,"path":["result","surfaces","baseline","ranges","capacity","min","value"]}}}}
```

The path starts at `response.result`. Object keys are strings and list indices start at zero. A path that is not there is refused with the step it stopped at and the keys or indices that are there. Add `"decimal":true` beside `path` to supply a numeric value as a string to an exact solver. Scientific notation stays exact for interval and Z3 bindings. A saved interval endpoint such as `["profiles","mathematical_possibility",0,"evidence",0,"details","enclosure",0]` passes as an exact fraction with `decimal` enabled. Omit `decimal` to round that fraction once for a JSON number such as a test probability. For integer results explicitly scaled by a power of ten, add `"places":N` to divide by 10ᴺ (0–64). The template records the conversion.

Bind the boundary predictions into a separate `evaluate` request instead of rerunning the sweep with claims. The saved check retains the template, resolved request and source receipt IDs. Opening a file verifies these links without executing the checks. Explicit replay executes each saved request independently.

### Before calculating outside Milfoil

First check native options such as projections, target regions and solver claims. If they cannot answer the question or require disproportionate work, submit a separate `respond` with a reply like this one. Wait for the saved `justifications` before proceeding.

```json
{"checks":[],"answer":null,"justify":[{"kind":"external","checks":[0],"method":"Use Gaussian tails at 0.3 and 0.7 in transmission units to compute the three bin probabilities for each prediction.","alternative":"Fixed-threshold Gaussian probe","evidence":"The probe scores one binary split. This instrument returns three bins from the same reading.","reason":"Ranking requires the probabilities for all three outcomes."}]}
```

Use `comparison` for calculations on receipts or `external` for a separate calculation or tool. Identify the source checks by distinct zero-based indices from this turn. For input preparation submit `external` with `checks: []` before step 2. For calculations on returned checks submit the justification between steps 2 and 4.

The desk verifies the order and match of the declarations. It cannot observe unreported work or independently establish necessity. The event log contains a justification ID and receipt IDs. The full explanation is available in the inquiry and through `milfoil verify FILE --evidence`.

### Generating a canvas

`previews` gives each saved experiment of the displayed turn, keyed by zero-based check index, a one-line `note` and the `case`, `x` and `y` of its first display. `GET /api/v1/inquiry` returns `sections` for the displayed answer. Each entry has a `kind` and `title`. An `element` index points to the original `answer.elements` array. The lead pairs the headline and insight with the first visual if available. The other elements keep their order, followed by any files, evidence, setup and review. Reading a section does not write to the thread. `turn` accepts `choice` (zero-based), `text` or both. Earlier answers keep all their original choices.

Give each answer a lead figure. Automatic replies have a required visual field. Attached agents put the figure in `answer.elements`. The catalog at `GET /api/v1/inquiry/catalog` describes 36 forms under `visuals`, with item limits, parameter order, ranges and defaults. New answers use the 27 marked `offered`. The other nine remain so that saved answers still open. Use measured or derived quantities only when supported. A derived figure lists in `checks` the zero-based checks of its turn whose results it reads. Milfoil matches each of its values to one of their results, rounded no further than the figure shows, or to a number in the result of a derivation over them, and rejects the answer otherwise. Other figures use `checks: []` or omit it. A reported figure from public data read during the turn lists in `sources` the zero-based reads whose text gives its values, each as its source states it. Milfoil matches every value to their text in the same way and names the source on the figure. A reported figure without `sources`, such as the researcher's own numbers, is marked as not matched. A data chart can carry up to four `references`, each `{axis, value, label}`: a level on y, such as a target or a limit, or a position on x, such as an event. Bars, waterfalls, intervals, boxes and scorecards take x only. Lines, bands, histograms, scatters, pareto fronts, calibrations and regime maps take both, and on a line, band, histogram or regime map an event lies within its positions. Other forms use `references: []` or omit it. A diagram can trace a choice or explain a process when quantities would be misleading. If the agent omits a plot, Milfoil includes the first available retained display. Without a retained display, a text-only answer receives a diagram of its argument: its titled sections in order, or else its finding and the question it leaves. The choices already stand as buttons beneath it. Earlier answers keep their original content.

For example, if the researcher observed that 73 of 100 seeds sprouted, the following element shows the fraction directly.

```json
{"kind":"visual","form":"dots","title":"Germination","description":"Counted seven days after sowing.",
 "basis":"reported","x_label":"","y_label":"","unit":"seeds","labels":[],"parameters":[],
 "items":[{"label":"Sprouted","detail":"One mark per seed","values":[73,100],"links":[]}]}
```

New answers no longer use seven models that redrew, with a built-in equation, what a lens computes: `balance`, `queue` (congestion), `cooling` (heat), `sampling`, `growth`, `bayes` (inference) and `diffusion`. Instead the agent runs an experiment on the lens and plots it, so every value has a receipt and you can rerun it with other givens. The forms `decision` and `allocation` are now `choices` and `budget`, so no form shares its name with a lens. Saved answers keep all nine and still open, and a saved model's stamp names its lens. For a live model use `basis: "illustrative"`. A `threshold` model with `items: []` and `parameters: [12,2,19]` starts at 12 and rises by 2 for each step of x, against a limit of 19. Moving a control redraws immediately. The corresponding `view` action can set `layout.inspect` to `{"element":0,"selected":0,"progress":100,"parameters":[12,3,19]}`. The next turn records the inspected values. Changing the view leaves the original answer intact.

Compose supporting elements from text, relationship maps, illustrations and plots. A `map` connects named nodes with zero-based `related` indices. A `plot` names a retained display and check. If Codex omits a plot after an experiment, Milfoil draws the first requested display with retained data.

Use a `drawing` for a question-specific illustration. Supply a title, description and up to 96 marks on an 800 × 440 frame. Each mark has a pen number from 1 to 6, local SVG path data, plain label text, origin (`x`, `y`) and displacement (`dx`, `dy`). The path or label can be empty. A shared timeline linearly interpolates the marks. For example, `{"action":"view","revision":"CURRENT_REVISION","layout":{"inspect":{"element":0,"progress":50}}}` shows the midpoint of a drawing at element zero. Illustrations explain ideas. Only checks carry calculation receipts.

### Rerunning a figure

`givens` lists, for each plot element of the displayed turn, what its experiment held fixed: `key`, `label`, the saved `value` and lens `unit`, the `shown` axis for the reader's units, a round `step` in engine units, and any `min`, `max` or `whole` limit. Post `{"thread":"THREAD_ID","turn":0,"element":0,"fixed":{"initial":10}}` to `/api/v1/inquiry/rerun`, with an optional `case` and row `index`. The engine runs the saved request with those givens and without its solver claims, since verdicts belong to saved turns. The reply has `ok`, `fixed`, `case`, `ms`, the `receipt` and a `figure`. When the engine refuses the givens, `ok` is false and `message` names the lens, the setting where the sweep left it and the lens's domain. A rerun never changes the revision.

To keep a rerun on the canvas, add `fixed` to the plot's `layout.inspect`, for example `{"element":0,"index":2,"case":"baseline","fixed":{"initial":10}}`. Each read then returns the rerun under `drawings[i].rerun`, or its `error`. The next turn records `inspected.rerun` with the changed givens and the saved ones they replace in `written_for`, and leaves out the saved `value`. The agent reruns those givens as a check before citing values.

### Kept reruns

Send `keep` with `kept` set to `{"turn":0,"element":0,"fixed":{"initial":10}}` to keep a rerun of a completed turn's plot, with a zero-based turn index. Send `unkeep` with the same entry to remove it. Either action can carry `layout`, so the canvas view and the shelf change together. The thread lists the entries in `kept` and omits the field when nothing is kept. Each entry names a plotted experiment and changes only givens from its `givens` list, each to a value other than the saved one. One figure keeps at most eight entries, with no duplicates. Keeping never waits for the agent, since the turns themselves never change. A fork carries the entries for the turns it copies. The next turn's context lists those of the last 12 turns under `kept`, with the `receipt_id` of the run and the saved values in `written_for`. A file whose entries break these rules is refused.

### A claim's thread

To keep a pull of a claim's thread on the canvas, set `layout.inspect` to `{"check":1,"claim":"till","fixed":{"seconds_to_serve":100}}`: the zero-based check of the turn on show that asked the claim, the claim's ID and the values pulled. The names are the quantities of the claim's model and its `result`. The next turn records `inspected` with the claim's `statement`, the values `pulled` and the model's `best` values they replace in `written_for`. To keep a pull, send `keep` with `kept` set to `{"turn":0,"check":1,"claim":"till","fixed":{"seconds_to_serve":100}}`. The rules of kept reruns apply: at most eight for one claim, no duplicates, and the next turn's context lists them under `kept`. A pull is the page's arithmetic on a rule a solver returned, so the agent checks it as a claim before citing it. How a solver returns a rule, and how its living form marks the thread, is in [its README](../milfoil/web/solvers/README.md#the-thread).

### Futures and readings

A plot whose experiment has several cases shows one at a time. Choose the case with `layout.inspect.case`, as for any plot. To place a reading, add `reading` with the row `index`, the observed `value` and a `tolerance` above zero, both in the display's engine unit, for example `{"element":0,"index":0,"case":"reading_mid","reading":{"index":28,"value":288.45,"tolerance":0.2}}`. The next turn records `inspected.reading` with the row's `controls` and, unless a rerun is active, `fits`: the cases whose saved predictions lie within the tolerance. With a rerun, `fits` is left out, since the saved predictions belong to other givens. A file that claims other `controls` or `fits` than the saved receipt gives is refused.

Drawings and visuals with a timeline share one player. Play runs from the current position, Replay from the start, and a full pass takes four seconds. A drawing opens at 0, as drawn, and a model opens at 100, on its whole run. For shared playback, include `started` (Unix seconds) alongside `progress`. Each client advances from that position at 25 percentage points per second and stops at 100. To pause, send the new position without `started`, or with `started: null`. A downloaded file opens paused where the timeline stood.

## Experiment sheets

Run `milfoil workbench study.yaml` to open an [experiment](experiments.md) directly. The process holds one sheet in memory. Scrub the curve, jump to a retained maximum with **Peak**, or edit controls and targets in **Setup**. Check that independent solver bindings still express the claim after an edit. **Ask** records a request for a connected agent. It does not invoke Codex. **Save** downloads the sheet for replay. **Open** replaces it with a JSON manifest, plan, receipt or sheet and verifies saved runs by replay.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1` | Sheet revision, receipt, pending request, view, scene, expanded figure and playback time |
| `GET /api/v1/catalog` | Templates, experiments, solver names and the solvers that need a trusted plan |
| `GET /api/v1/manifest` | Editable source with original numeric types and revision ETag |
| `POST /api/v1` | Change the sheet using its own revision |
| `GET /api/v1/export` | Save these bytes unchanged for replay in the original runtime. Reformatting numbers can change the digest. |

Choose at most one experiment action per change. Use `lens` for a family name or number string, `document` for a complete manifest, plan, receipt or exported sheet, or `replay: true` to verify the current receipt. For an in-place edit, combine `fixed` and `controls` patches with optional replacements for `question` and `targets`. Untouched inputs keep their exact numeric types. The workbench shares the agent limit of 100,000 potential model calls. Lean and CalculiX require the trusted CLI. Retain at least one row. The status bar reports omitted rows.

Send any subset of `view` fields. The selected `index` is zero-based. Playback starts there at `started` (Unix seconds), advances at the lower of 30 rows per second or one pass per eight seconds, and loops over retained rows. Stop on a specific row with `{"view":{"playing":false,"index":0}}`. Set `request` to an empty string to clear an answered question.

### Sheet drawings

A scene replaces the previous drawing instructions. An empty object restores automatic generation. Inspect `figure` to see the expanded marks and the current narrative. A new experiment starts with an automatic scene unless you include one. A custom note is authored text. Revise it when its assumptions change.

Each mark binds to the selected case or its own `case`. Use `at` to select `cursor`, `series`, `low`, `high` or a retained row index. Each coordinate in `points` accepts a number in data units, a frame edge (`min` or `max`), or the row's `x` or `y`. A single control supplies x. For other designs x is the one-based row number. The selected display supplies y. Labels interpolate `{x}` and `{y}`. Use `frame: [xmin, xmax, ymin, ymax]` and `axes: false` for an independent drawing space. Paths join points in declared order. Only evaluated points are predictions.

The [Milfoil style guide](https://autonom.io/style/#milfoil) assigns pens 1–3 to ink strokes, 4 to muted detail, 5 to given inputs and 6 to decisions. Compose paths, points, labels, witnesses and hatched regions for bands, proofs and probabilities. Mark geometry is declarative. The browser never evaluates code from a sheet. The bundled Finlandica typeface is distributed under the [SIL Open Font License](../milfoil/web/OFL.txt).
