# Milfoil workbench

Run `milfoil workbench` and open [the local canvas](http://127.0.0.1:8766/). To begin with your own [experiment](experiments.md), use `milfoil workbench study.yaml`. The process holds one sheet in memory. All tabs and local agents on that port share it. Use `--port` for a separate session.

Select a curve or scrub through the evaluated settings. **Peak** jumps to a retained maximum. The values along the foot of the drawing are editable. **Setup** exposes the remaining inputs, targets, control levels and full manifest, including solver bindings. Independent claims have their own parameters. Check that they still express the question after editing a model.

**Ask** saves a follow-up for an agent reading this workspace. The server runs calculations locally. It does not start a language model or send the question anywhere. An agent can replace the experiment, narrative and drawing in a single update. **Save** downloads the receipt, scene, view and request. **Open** accepts a JSON manifest, plan, receipt or sheet and verifies saved runs by replay. Keep the original runtime for replay. Switching experiments replaces the current sheet.

## Shared API

The browser uses these endpoints directly. The server binds to loopback. Any local process with access to the port can read and modify this session. Keep it local.

| Method and path | Result |
| --- | --- |
| `GET /api/v1` | Sheet with revision, receipt, pending request, view, scene, generated figure and playback start time. Use the ETag with `If-None-Match` to check for changes. |
| `GET /api/v1/catalog` | Lenses, runnable templates, examples and solver names |
| `GET /api/v1/manifest` | Editable source with original numeric types and a revision ETag |
| `GET /api/v1/schema` | JSON Schemas for changes, view fields, drawing primitives and manifests |
| `POST /api/v1` | Send `application/json` with the current revision. A stale change returns 409. Invalid changes leave the previous result intact. |
| `GET /api/v1/export` | Save these bytes unchanged for replay. Reformatting numbers can change the digest. |

For example, the following agent action changes the open sheet and draws a path with a moving label.

```python
import json
from urllib.request import Request, urlopen

api = "http://127.0.0.1:8766/api/v1"
state = json.load(urlopen(api))
update = {
    "revision": state["revision"],
    "lens": "heat",
    "view": {"display": "outflow_W", "playing": True},
    "scene": {
        "note": "Compare heat flow at the two heat capacities.",
        "marks": [
            {"kind": "path", "at": "series", "pen": 5, "points": [["x", "y"]]},
            {"kind": "label", "points": [["x", "y"]], "text": "{y} W"},
        ],
    },
}
response = urlopen(Request(api, json.dumps(update).encode(), {"Content-Type": "application/json"}))
print(json.load(response)["receipt"]["run_id"])
```

Choose at most one experiment action per change. Use `lens` for a family name or number string, `document` for a complete manifest, plan, receipt or exported sheet, or `replay: true` to verify the current receipt. For an in-place edit, combine `fixed` and `controls` patches with optional replacements for `question` and `targets`. Untouched inputs keep their exact numeric types. The workbench shares the agent limit of 100,000 potential model calls. Lean and CalculiX require the trusted CLI. Retain at least one row. The status bar reports omitted rows.

Send any subset of `view` fields. The selected `index` is zero-based. Playback starts there at `started` (Unix seconds), advances at the lower of 30 rows per second or one pass per eight seconds, and loops over retained rows. Stop on a specific row with `{"view":{"playing":false,"index":0}}`. Set `request` to an empty string to clear an answered question.

## Drawing contract

A scene replaces the previous drawing instructions. An empty object restores automatic generation. Inspect `figure` to see the expanded marks and the current narrative. A new experiment starts with an automatic scene unless you include one. A custom note is authored text. Revise it when its assumptions change.

Each mark binds to the selected case or its own `case`. Use `at` to select `cursor`, `series`, `low`, `high` or a retained row index. Each coordinate in `points` accepts a number in data units, a frame edge (`min` or `max`), or the row's `x` or `y`. A single control supplies x. For other designs x is the one-based row number. The selected display supplies y. Labels interpolate `{x}` and `{y}`. Use `frame: [xmin, xmax, ymin, ymax]` and `axes: false` for an independent drawing space. Paths join points in declared order. Only evaluated points are predictions.

The [Milfoil style guide](https://autonom.io/style/#milfoil) assigns pens 1–3 to ink strokes, 4 to muted detail, 5 to given inputs and 6 to decisions. Compose paths, points, labels, witnesses and hatched regions for bands, proofs and probabilities. Mark geometry is declarative. The browser never evaluates code from a sheet. The bundled Finlandica typeface is distributed under the [SIL Open Font License](../milfoil/web/OFL.txt).
