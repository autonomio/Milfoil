# Direct agent interface

Use `milfoil agent` for one calculation. It reads a JSON object from standard input and writes a JSON response to standard output. It does not start a language model, create a chat, request credentials or write a memory journal. An agent can also call `milfoil.agent.run` in the same Python process.

## First call

```sh
milfoil agent < examples/milfoil/agent.json
```

The [request](../examples/milfoil/agent.json) predicts a tank volume from five quantities. Inspect `result.prediction.outputs.volume` for **16** and `result.outputs.volume` for **L**. The `reference_checks` array separately describes fixed cases run by the model.

## Discover the contract

```sh
milfoil agent --schema
echo '{"version":"milfoil/v1","operation":"catalog"}' | milfoil agent
```

Use the `request` and `response` values printed by `--schema` as separate JSON Schema documents. Each resolves its own local references. Register the request schema as the input to one tool and pass the resulting object to `run`. Alternatively, start the fixed command `["milfoil", "agent"]` with JSON on stdin. Keep tool arguments out of shell syntax.

Every request requires `"version": "milfoil/v1"` and an `operation`. The protocol version is independent of the installed package version. Unknown operations, unknown top-level fields, nonfinite numbers and invalid request shapes produce errors. The CLI also rejects duplicate JSON keys. Model domains, stage dependencies and solver parameters have additional runtime checks.

| Operation | Request fields | Result |
| --- | --- | --- |
| `catalog` | No other fields | Package version, equation IDs grouped by catalog, phenomenon names with their grade under `standing`, backends, questions and evidence statuses. Registry entries can require optional dependencies. |
| `behavior` | Omit other fields for the index. Use `source` alone for provenance or `study` with optional `data` or `example`. | [Behavior studies](behavior.md#analyze-observations) with typed inputs, estimates, source IDs and limits. A study ID alone returns its schema and synthetic data. |
| `experiment` | `action` and an inline `document` or model `name`, as described in [compiled experiments](experiments.md#agent-and-python). | Manifest, compiled plan, cost profile, run receipt or comparison. The agent accepts plans with at most 100,000 potential model calls for execution. |
| `equation` | `reference` as `catalog/id`. Optional `dimensions`, `check` object or `example` flag. | Source record, [range checks](equations.md) or an information calculation. Read the record first to determine the accepted inputs. |
| `phenomenon` | `name` as an ID or number string. Optional `inputs` and boolean `check`. | Model specification, [prediction](phenomena.md), limits, [standing](phenomena.md#what-each-lens-has-passed) and optional reference checks. Without inputs the prediction uses the packaged example. `prediction.give_or_take` holds the [range](phenomena.md#the-range-around-a-forecast) of every output that has one. |
| `symbolic` | A `subject` and either or both of `iching`, `bazi`. Optional `excerpts` reads installed texts. | [Changes and relationships](symbolic.md), source references and hypotheses to test independently. |
| `evaluate` | A `claims` array of 1 to 32 claims at the top level, using the [plan format](plans.md). More are refused before anything runs. | Profiles by question with each solver's status, limitations and any witness. |
| `investigate` | `prior`, `tests`, `cost_unit` and optional `observations` or `policy` from an [investigation](investigation.md). | Ranked tests, expected information, posterior history and any conflict or policy comparison. |

## Trace calls

For a waiting local desk, use `milfoil agent --inquiry PORT/REVISION --purpose "Find the capacity ceiling" --partial` with the request on stdin. Read the current revision from `GET /api/v1/inquiry` before each submission. This uses the [same selection, replay and receipt rules](workbench.md#dependent-checks) as a desk reply. It returns the agent response. A stale revision fails without a standalone retry.

Standalone calls stay separate from desk evidence. Use `milfoil agent --events` to read the latest 1,000 local events in `~/.local/share/milfoil/calls.sqlite`. This includes the agent, experiment and calculation commands, public Python calculations exported by `milfoil`, and explicit file replays. A call has its own `call_id`. Two successful agent calls with identical requests and responses share a `receipt_id`. The log stores metadata and digests only. Non-JSON Python arguments can lack a request digest. A storage failure warns on stderr and leaves the calculation available.

One event covers a public call including nested operations. Internal functions, individual sweep points and computations in other tools have no separate events. The local log is diagnostic history. Keep the actual receipts for verification.

## Use an existing plan

```python
import json
from pathlib import Path
from milfoil.agent import run

plan = json.loads(Path("examples/milfoil/tank.json").read_text())
response = run({"version": "milfoil/v1", "operation": "evaluate", "claims": plan["claims"]})
if not response["ok"]:
    raise ValueError(response["message"])
for group in response["result"]["profiles"].values():
    for profile in group:
        for row in profile["evidence"]:
            print(row["claim_id"], row["solver"], row["status"], row["details"])
```

A host can explicitly enable Lean and CalculiX for a reviewed plan by passing `trusted_base=plan_path.parent` to `run` or `--trusted-base DIRECTORY` to the CLI. This permits native execution and sets the base for relative paths. It offers no filesystem isolation. Keep this option under host control and never enable it for arbitrary generated inputs. For other workflows involving files, credentials, workers or persistent state use the [named commands](reference.md#command-line) with the appropriate permissions.

## Results and errors

| Exit | Response | Host action |
| --- | --- | --- |
| 0 | `{"version":"milfoil/v1","ok":true,"result":{...}}` | Read the operation's evidence. A counterexample or an unavailable solver can appear in a successful response. |
| 2 | `ok: false`, `error: "invalid_request"`, `message` | Correct the input using the schema and model constraints. |
| 1 | `ok: false`, `error: "execution_error"`, `message` | Check the environment or dependency named in the message. |

These codes apply to requests. Invalid CLI flags are handled by the argument parser. Treat a missing or malformed response as a failed invocation. Preserve the request and response for replay. Report which inputs were supplied and which were examples. Keep a prediction, a proof and a measured observation separate.

## Codex

Run `milfoil --install-skill` once from a persistent installation. This links the [bundled skill](../formalgen/skills/milfoil/SKILL.md) into `$CODEX_HOME/skills/milfoil` or `~/.codex/skills/milfoil`. Repeating the command for the same environment is safe. An existing different skill is preserved. Refresh skill discovery or open a new chat after linking.

> Use $milfoil to check whether a tank starting at 12 L can exceed 19 L in four seconds with a constant inflow from 3 to 4 L/s and outflow of 2 L/s. Give a counterexample if one exists.

The expected witness is 4 L/s with final volume 20 L. Use [milfoil chat](world-model.md) for a fresh research worker on every message with automatic thread continuity.
