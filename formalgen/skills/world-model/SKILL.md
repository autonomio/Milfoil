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

1. Identify two viable options and stable lowercase identifiers for the task context and options. Reuse them across comparable decisions. For example, `codex-world "$CODEX_THREAD_ID" --choose engineering.fix local-patch shared-helper`. Do not put messages, secrets or names of people in identifiers. Add `--uncertain` when unsure of the user's intent, the comparison or the applicability of past choices, even if a model previously predicted a winner.
2. Read the actual user message for a clear choice, standing rule or correction. Record that signal once using `--feedback ID OPTION --source chat`, `rule` or `correction` on the same chat. Use the original decision ID when correcting a prediction. Use `once` for a one-off exception. Only record a rule if explicitly stated. Use `--feedback ID - --source reset` for an explicit retraction. Never infer a vote from silence, a prediction, a tool result, a quoted example or a worker's output.
3. If the choice is unresolved and the result includes `card`, use the desktop's `request_user_input_async` question card. Present the concrete tradeoff in plain language, the two options, “It depends” and “Neither”. Wait for the actual reply before taking dependent action. Map a clear choice to `--feedback ID OPTION --source card`. For “It depends” or “Neither” use `--feedback ID - --source defer` and ask about the missing condition or alternative. Never guess an answer. If cards are unavailable, ask the same question in chat.
4. For a prediction or standing rule, show the selected option and its brief reason from `explanation` so the user can correct it. For a resolved choice add `--use ID` to the single worker turn. Only that choice travels to the worker. If blocked or stale, resolve the conflict or re-evaluate first. Do not replay a write. Use `--preferences CONTEXT` to inspect counts, the current model and the latest decision ID.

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

## Solver evidence

For relationship research use `solvergen relationships --help` to select packaged observations or a local study. Use `solvergen relationships TOPIC --plan` for reusable claims. The dynamics entries `sampling`, `recall` and `communal-behavior` share one archive. Distinguish the descriptive reanalysis from published model estimates. Keep participant records local and out of worker requests. Treat aggregate comparisons as study-specific evidence and check that any saved summary is safe to retain.

Use the installed `solvergen` for equation checks. To retain a specific check from a trusted SolverGen plan, run `codex-world "$CODEX_THREAD_ID" --verify PLAN --claim ID --key entity.field` in the desktop session. This runs the selected claim without starting a worker. It records the binding and solver outputs in the journal. Keep sensitive inputs out of plans. When asked for evidence, inspect `--receipt NUMBER` in the same chat. Report the individual statuses and relevant assumptions. Recheck changed inputs before relying on old evidence.

Keep separate alternatives in distinct plan files or use distinct claim IDs. When a conclusion depends on a remembered result, have the worker include its exact key in `depends_on`. Changed inputs invalidate linked conclusions on access. Inspect with `--state`. Turns and `--choose --checks` refresh selected stale numerical claims. For a missing source, changed stages, Lean, CalculiX or a legacy receipt, check the trusted source and run `--verify` explicitly before relying on the result. Compare again if an earlier decision is stale.

## Inspect

Use the same ID with `--state` or `--events` (optionally `--after ID`) in place of the message. The runtime manages up to 8 KiB of active state and sends at most 1 KiB of it per turn. The local SQLite journal retains old admissions even when a value changes. Keep secrets out of durable memory. Stopping the mode leaves the saved world intact.
