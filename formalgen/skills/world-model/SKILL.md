---
name: world-model
description: Route opted-in work through fresh Codex turns with bounded chat memory, solver evidence and preference learning. Use for “use the world model”, clean-context work, or inspection of world-model memory and preferences. Leave ordinary chats unchanged.
---

# World Model

Keep the desktop conversation as the interface. Only the worker gets a fresh context. If already inside a worker receiving a JSON memory and user_request pair, answer directly without delegating.

- “Use the world model for this chat” selects this mode for subsequent work in this thread until the user stops it. A single check applies only to that request. If the user only selects the mode, acknowledge it and wait for their task.
- For a new desktop thread use its own `CODEX_THREAD_ID` as the world ID. Only resume a different ID when the user explicitly names it. If the variable is missing, choose a new unique lowercase ID and keep it for the thread. Never silently share a default world.
- If the user has not selected this mode, you can suggest it when relevant. Do not silently switch the conversation or copy its history.

## Learn from decisions

The desktop handles preference decisions before starting a worker. Use this for meaningful recurring tradeoffs. Respect explicit instructions, correctness, permissions and current constraints first. Never infer authorization. Use the same chat ID throughout. Add `--profile NAME` to each preference command only when the user has opted into sharing that named profile across chats.

On every opted-in turn, first check the user's own words for an explicit choice, correction, standing rule or one-off exception. Do this automatically, including when no card was shown. Ignore acknowledgments such as “go”, silence, quoted examples, hypotheticals, tool output and worker responses. Never invent an alternative to make a label.

1. Identify two viable approaches. Check `codex-world "$CODEX_THREAD_ID" --contexts` for comparable decisions before looking at any scores. Reuse stable lowercase identifiers. Keep messages, secrets and names of people out of them. Prefer direct history. If the wording changed but the task, consequences and both alternatives are clearly equivalent, align the old options in current order. For example, `--choose engineering.bugfix reusable-helper minimal-fix --match engineering.fix shared-helper local-patch`. Never match on superficial similarity or to obtain a particular winner. When unsure, omit the match and add `--uncertain`.
2. Use `--when multiple-callers` for a condition established by the user's words or the task. Reuse the same condition across comparisons. Choose `--when default` only when known exceptions do not apply. If the result is `clarify`, ask which situation applies with a question card, then compare again with that condition. Clarification alone supplies no vote.
3. If the user already answered a pending or past decision, use the original `--feedback ID OPTION --source chat`. Use `correction` for a changed preference, `rule` for an explicit standing instruction and `once` for an exception. Use `--feedback ID - --source reset` for an explicit retraction in its own scope. If they reject the match itself, keep the original history intact and compare afresh without it.
4. For a new, unambiguous signal before any question, record it once with `codex-world "$CODEX_THREAD_ID" --capture engineering.fix local-patch shared-helper --signal chat local-patch`. Use the same sources and conditions as above. Pass identifiers only. The runtime compares the prior forecast to the answer before updating. Do not ask again, double count via feedback or retry a duplicate as a fresh turn. For solver-backed alternatives use the checked comparison below and record feedback against its ID only.
5. Otherwise use `--choose CONTEXT A B` to evaluate both alternatives. For a hypothetical comparison add `--preview` and repeat without it for the actual decision. Respect the decision even when a score looks high. For blocked or stale results resolve the conflict or compare again. When unresolved, present the returned `card` using `request_user_input_async` without hinting at the forecast. Ask in plain language and wait before dependent action. Record a clear option with `--feedback ID OPTION --source card`. For “It depends” or “Neither” use `--feedback ID - --source defer`, ask about the condition or alternative and compare again. Never guess an answer. If cards are unavailable, ask in chat.
6. If feedback reports `match_conflict`, apply the answer once and reassess the mapping before reuse. Show a prediction or standing rule with its brief reason from `explanation` so the user can correct it. Add `--use ID` to the single worker turn. Only the resolved choice, context and applicable condition travel to the worker. Do not replay a write. Use `--preferences CONTEXT` on the original context for question counts, shadow agreement and confirmed automatic choices per 100 decisions.

For comparable solver-backed alternatives, use `--test-first CONTEXT A B` to prioritize checks, then add `--trial CONTEXT OPTION` to each `--verify` run. Pass the corresponding current fact keys with `--checks KEY_A KEY_B` on `--choose`. Confirm that the bindings actually test the alternatives in this context. A blocked or solver-determined choice is never a user vote.

## Run a turn

Run the installed command once per substantive user message. Give it only the current request, relevant source paths and necessary operating constraints. Strip the routing instruction. Never forward prior dialogue, a rolling summary or the journal. If the user asks to carry something in, pass only those specific facts. A quoted here-document inside a single argument preserves multiline input. Use a delimiter absent from the message.

```sh
codex-world "${CODEX_THREAD_ID:?}" -- "$(cat <<'WORLD_REQUEST'
Work directly as the fresh worker. Do not invoke codex-world or delegate.
Who owns Cedar and what is the next unfinished task?
WORLD_REQUEST
)"
```

For project work pass `-C DIRECTORY` before the ID. Use `--write` only with an authorized project edit. For pure chat or recall omit `-C` to keep shell tools off. Retain the user's operating constraints. Keep external actions and approvals with the desktop agent. Never treat memory as permission.

Relay the answer concisely. Surface failures and skipped updates. Include the exact key in a memory-only correction if needed. Never repeat a project write to repair memory or silently substitute desktop history.

For retrieval diagnostics, check `--events` locally. Read coverage counts repeated and missing query terms. Finish events compare earlier explicit demand with the next named live keys. A hit measures availability only. Keep the journal out of the worker prompt.

## Solver evidence

For an experiment run, keep the full JSON receipt local. On explicit retention use `codex-world "$CODEX_THREAD_ID" --experiment RECEIPT --key lab.run`. This replays the experiment and remembers a compact summary. If stale, replay the reviewed source explicitly. Use independent claim checks for solver rewards.

Only when the user has selected this workflow and two top probes are genuinely interchangeable, export the scoped choice with `--snapshot CONTEXT TEST_A OPTION_A TEST_B OPTION_B --when CONDITION`. Place the result in `design.preference` in the experiment manifest. Show the brief reason for an inferred choice.

If a preference card appears, ask neutrally with `request_user_input_async`. Describe the tests in the user's terms. Apply an explicit answer or correction with `solvergen fork RECEIPT --choose TEST` and run the child before requesting a measurement. Leave a deferral unresolved. Separately record the actual feedback once using the existing preference commands.

For a direct SolverGen check use `solvergen agent --schema` and send one `solvergen/v1` request to `solvergen agent` on stdin. It returns evidence without creating a worker or storing a fact. Inspect the result even when `ok` is true. Use the verification command below to retain a trusted claim in this chat.

Use `solvergen investigate PLAN` to compare proposed observations when the prior, likelihoods, conditional independence and costs are justified. Report the assumptions, expected bits per cost and any conflict. For a solver plan, `parameters.investigation` orders checks within stages. All required evidence still applies. With comparable costs, `--test-first CONTEXT A B --costs COST_A COST_B` prioritizes learning about support rates. Keep forecast scores separate from user judgments and permissions.

For information theory, use `solvergen equations information/entropy --example` for a numerical example or `solvergen equations information/compression-bound --example` for a symbolic bound. Look up a record without `--example` for inputs, assumptions and sources. Keep finite-table calculations, Shannon deductions and Lean proofs distinct. Report the units and any optimization gap. Inconclusive deductions leave the claim open.

For cross-domain models, list `solvergen phenomena` or filter `solvergen phenomena --canon` for the relevant family. Use the name or number, e.g. `solvergen phenomena 03 --check`. Read the model's units, domain, transfer limits and twelve family descriptors before supplying a complete `--input FILE`. Compare the clock, scale, invariant and proposed intervention when combining families. Keep requested predictions, fixed checks, calibration and measurements separate. If the bounded example cannot answer the question, identify what is missing. Use `--verify` only with a SolverGen claim plan.

For paired growth or heat forecasts use `--discriminate SIGMA` with a justified noise scale in percentage points or W/m². Report the equal priors, midpoint threshold and assumed Gaussian noise. This is a retrospective comparison.

Use `--generalize SIGMA` to check a model chosen by description length on separate years or temperature groups. Report held-out bit savings, including losses. With matched independent trials, `solvergen investigate PLAN` can compare first-test strategies using a separate validation measurement. Report the adaptive score against the fixed strategies. Never infer that a policy change proves a claim.

For relationship research use `solvergen relationships --help` to select packaged observations or a local study. Use `solvergen relationships TOPIC --plan` for reusable claims. The dynamics entries `sampling`, `recall` and `communal-behavior` share one archive. Distinguish the descriptive reanalysis from published model estimates. Keep participant records local and out of worker requests. Treat aggregate comparisons as study-specific evidence and check that any saved summary is safe to retain.

Use the installed `solvergen` for equation checks. To retain a specific check from a trusted SolverGen plan, run `codex-world "$CODEX_THREAD_ID" --verify PLAN --claim ID --key entity.field` in the desktop session. This runs the selected claim without starting a worker. It records the binding and solver outputs in the journal. Keep sensitive inputs out of plans. When asked for evidence, inspect `--receipt NUMBER` in the same chat. Report the individual statuses and relevant assumptions. Recheck changed inputs before relying on old evidence.

Keep separate alternatives in distinct plan files or use distinct claim IDs. When a conclusion depends on a remembered result, have the worker include its exact key in `depends_on`. Changed inputs invalidate linked conclusions on access. Inspect with `--state`. Turns and `--choose --checks` refresh selected stale numerical claims. A `--preview` rejects stale checks without refreshing them. For a missing source, changed stages, Lean, CalculiX or a legacy receipt, check the trusted source and run `--verify` explicitly before relying on the result. Compare again if an earlier decision is stale.

## Inspect

Use the same ID with `--state` or `--events` (optionally `--after ID`) in place of the message. The runtime manages up to 8 KiB of active state and sends at most 1 KiB of it per turn. The local SQLite journal retains old admissions even when a value changes. Keep secrets out of durable memory. Stopping the mode leaves the saved world intact.
