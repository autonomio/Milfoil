// Drives the desk's notebook, rerun and futures controls in a small DOM stand-in and fails on what
// a reader would be told wrongly. Run by tests/test_desk_controls.py.
import {Element} from "./dom.mjs";

globalThis.matchMedia = () => ({matches: true});
const {notebook} = await import("../milfoil/web/notebook.js");
const {rerun} = await import("../milfoil/web/rerun.js");
const {futures} = await import("../milfoil/web/futures.js");

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
const flush = () => new Promise(resolve => setTimeout(resolve));
function add(parent, tag, cls = "", text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
function button(parent, text, run, cls = "") {
  const b = add(parent, "button", cls, text);
  b.onclick = run;
  return b;
}
const icon = () => document.createElement("span");
function stage() {
  const own = {nodes: [], hooks: null, commits: []};
  return Object.assign(own, {
    add(nodes, hooks) { own.nodes.push(...nodes); own.hooks = hooks; },
    paint() { own.hooks.after?.(own.nodes[0]); },
    later() {},
    commit(change) { own.commits.push(change); },
  });
}
const find = (root, text) => root.querySelectorAll("button").find(b => b.textContent.trim() === text);

// A turn saved before replays were recorded never claims its checks reproduced.
for (const [replayed, says, never] of [[true, "reproduced exactly", null], [false, "skipped or unavailable", null],
                                      [undefined, null, "reproduced exactly"]]) {
  const page = new Element("div");
  const surface = {scrollHeight: 0, scrollTop: 0, clientHeight: 0, scrollTo() {}};
  const log = notebook(page, {surface, add, button, icon, lensName: String, solverName: String, stages: {},
                              onOpen() {}, onRetry() {}, onEdit() {}});
  const check = {purpose: "Run the sweep", response: {ok: true}, receipt_id: "sha256:0123456789abcdef"};
  log.update({turn: {input: "Which?", checks: [check], replayed, answer: {title: "T", insight: "I"}}, phase: "ready"});
  const text = page.textContent;
  if (says) expect(text.includes(says), `replayed=${replayed}: the notebook should say "${says}"`);
  if (never) expect(!text.includes(never), `replayed=${replayed}: the notebook claims "${never}" without a replay`);
}

// Reset while a rerun is in flight: its late answer must not come back over the saved figure.
{
  const scene = stage();
  let release;
  const post = () => new Promise(resolve => { release = resolve; });
  const axis = {scale: 1, offset: 0, unit: ""};
  rerun({key: "reset", stage: scene, givens: [{key: "k", label: "K", value: 1, step: 1, shown: axis}],
         drawing: {case: "a", index: 0, figure: {marks: []}}, saved: {result: {rows: [], surfaces: {}}},
         purpose: "P", title: "T", add, button, icon, post, ask: null});
  const [sentence, bar] = scene.nodes;
  sentence.querySelector('[data-figure-control="given-k"]').onkeydown({key: "ArrowUp", preventDefault() {}});
  scene.paint();
  find(bar, "Reset").click();
  release({ok: true, receipt: {result: {rows: [], surfaces: {}}}, figure: {marks: [], note: "Late."}, case: "a", ms: 3});
  await flush();
  expect(scene.hooks.look({}).rerun !== true, "a rerun that answers after Reset still replaces the saved figure");
  expect(!scene.hooks.busy(), "the rerun stays busy after Reset");
}

// A half-typed reading leaves the saved one in place. A complete one replaces it.
{
  const scene = stage();
  const unit = {scale: 1, offset: 0, unit: ""};
  const rows = [{controls: {t: 0}, predictions: {a: {y: 1}, b: {y: 5}}},
                {controls: {t: 1}, predictions: {a: {y: 2}, b: {y: 9}}}];
  const reading = {index: 1, value: 2, tolerance: .5};
  futures({key: "reading", stage: scene, reading, ask: null, add, button, icon,
           saved: {plan: {manifest: {}}, result: {rows, surfaces: {a: {}, b: {}}}},
           drawing: {case: "a", index: 1, figure: {x: "t", y: "y", display: {x: unit, y: unit}, cases: {}, marks: []}}});
  const [line, know] = scene.nodes;
  line.querySelector('[data-figure-control="know-open"]').click();
  const value = know.querySelector('[data-figure-control="reading-value"]');
  for (const typed of ["", "-", "2.", "3"]) {
    value.value = typed;
    value.oninput();
    const kept = scene.hooks.kept().reading;
    const want = typed === "2." ? 2 : typed === "3" ? 3 : reading.value;
    expect(kept?.value === want, `typing "${typed}" keeps reading ${kept?.value}, not ${want}`);
  }
}

for (const message of failures) console.log(message);
console.log(failures.length + " problems");
process.exitCode = failures.length ? 1 : 0;
