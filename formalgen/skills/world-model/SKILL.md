---
name: world-model
description: Route a request or an opted-in chat through fresh Codex turns with bounded per-chat memory, a read and admission journal, and optional SolverGen checks. Use for “use the world model”, clean-context work, or inspection of chat memory. Consider suggesting it when conflicting history, recurring corrections or a long solver study make a fresh start useful. Leave ordinary chats unchanged.
---

# World Model

Keep the desktop conversation as the interface. Only the worker gets a fresh context. If already inside a worker receiving a JSON memory and user_request pair, answer directly without delegating.

- “Use the world model for this chat” selects this mode for subsequent work in this thread until the user stops it. A single check applies only to that request. If the user only selects the mode, acknowledge it and wait for their task.
- For a new desktop thread use its own `CODEX_THREAD_ID` as the world ID. Only resume a different ID when the user explicitly names it. If the variable is missing, choose a new unique lowercase ID and keep it for the thread. Never silently share a default world.
- If the user has not selected this mode, you can suggest it when relevant. Do not silently switch the conversation or copy its history.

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

Use the installed `solvergen` for equation checks. To retain a specific check from a trusted SolverGen plan, run `codex-world "$CODEX_THREAD_ID" --verify PLAN --claim ID --key entity.field` in the desktop session. This runs the selected claim without starting a worker. It records the binding and solver outputs in the journal. Keep sensitive inputs out of plans. When asked for evidence, inspect `--receipt NUMBER` in the same chat. Report the individual statuses and relevant assumptions. Recheck changed inputs before relying on old evidence.

## Inspect

Use the same ID with `--state` or `--events` (optionally `--after ID`) in place of the message. The runtime manages up to 8 KiB of active state and sends at most 1 KiB of it per turn. The local SQLite journal retains old admissions even when a value changes. Keep secrets out of durable memory. Stopping the mode leaves the saved world intact.
