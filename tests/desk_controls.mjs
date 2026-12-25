// Drives the desk's notebook, readings, rerun and futures controls in a small DOM stand-in and fails on what
// a reader would be told wrongly. Run by tests/test_desk_controls.py.
import {Element} from "./dom.mjs";

globalThis.matchMedia = () => ({matches: true});
globalThis.addEventListener = () => {};
const {notebook} = await import("../milfoil/web/notebook.js");
const {rerun} = await import("../milfoil/web/rerun.js");
const {futures} = await import("../milfoil/web/futures.js");
const {reading} = await import("../milfoil/web/reading.js");
const {used, tally, counts, account} = await import("../milfoil/web/used.js");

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

// A selected lens or solver counts as used only when a saved check of the turn ran it.
{
  const manifest = {model: "heat", steps: [{model: "delay"}]};
  const evidence = [{solver: "z3", status: "supported"}, {solver: "scipy", status: "unavailable"}];
  const turn = {
    design: {lenses: ["heat", "delay", "phase", "tides"], solvers: ["z3", "scipy"]},
    limits: [{item: "tides", reason: "No data."}], answer: {findings: [{check: 0, statement: "It warms."}]},
    checks: [{purpose: "Join them", request: {operation: "experiment", document: manifest},
              response: {ok: true, result: {plan: {manifest}, result: {evidence: {profiles: {p: [{evidence}]}}}}}},
             {purpose: "Try", request: {operation: "experiment", document: {model: "phase"}}, response: {ok: false}}]};
  const all = used(turn), says = rows => rows.map(row => row.id + (row.ran ? " ran" : " " + row.why)).join(", ");
  expect(says(all.lenses) === "heat ran, delay ran, phase It was tried and did not finish., tides No data.", "lenses: " + says(all.lenses));
  expect(all.solvers.map(row => row.ran).join() === "true,false", "a solver that was not available counts as run");
  expect(counts(all) === "2 of 4 lenses · 1 of 2 solvers", "counts: " + counts(all));
  const rows = ran => ran.map(ok => ({kind: "lens", ran: ok}));
  for (const [ran, yours, line] of [[[true], true, "Your lens ran"], [[false], false, "The lens Milfoil chose did not run"],
      [[true, true], true, "Both of your lenses ran"], [[false, false], true, "Neither of your lenses ran"],
      [[true, false, false], true, "1 of your 3 lenses ran"], [[false, false, false], false, "None of the 3 lenses Milfoil chose ran"]]) {
    expect(tally(rows(ran), yours) === line, `"${tally(rows(ran), yours)}" should say "${line}"`);
  }
  const page = new Element("div"), nameOf = ({id}) => id.toUpperCase();
  account(page, turn, {add, icon, nameOf});
  expect(page.textContent.includes("PHASE did not run"), "the account hides a lens that did not run");
  expect(account(page, {design: {lenses: [], solvers: []}, checks: []}, {add, icon, nameOf}) === null, "a turn without a setup has an account");
}

// The answer opens with what each lens shows. A broken one stands in its place with the link to its ticket.
{
  const page = new Element("div"), drawn = [];
  const issues = "https://github.com/autonomio/Milfoil/issues/";
  const answer = {title: "It closes", insight: "Slowly.", question: "Which?", choices: ["A"], findings: [], through: [{}],
                  elements: [{kind: "text", title: "What to do", text: "Wait."}, {kind: "plot", title: "Heat", check: 0, display: "y"}]};
  const sections = [
    {kind: "lead", title: "It closes", element: null},
    {kind: "broken", title: "Queues", element: null, fault: "boom", url: issues + "7", number: 7},
    {kind: "broken", title: "Tides", element: null, fault: "crash", url: issues + "new?title=x", number: null},
    {kind: "lens", title: "Heat", element: 1, sees: "What we see is a gap that closes.", blind: "It cannot see why.",
     stands: [{quantity: "bath", means: "the room", unit: "of 100"}, {quantity: "time", means: "patience", unit: ""}]},
    {kind: "together", title: "All together", element: null, sees: "Joined, the gap stays open.",
     joins: [{from: "Heat", to: "Delay", reason: "Warmth comes late."}, {from: "Delay", to: "Phase", reason: ""}]},
    {kind: "text", title: "What to do", element: 0}, {kind: "evidence", title: "Evidence"}];
  const details = (parent, name) => { const box = add(parent, "details"); add(box, "summary", "", name); return box; };
  const built = reading(page, {turn: {input: "Why?", checks: [{}]}, answer, sections, add, button, details, runLabel: () => "1 experiment",
    parts: {used: () => null, figure: (_, i) => drawn.push(i), solvers: [], record() {}, review() {}, setup() {}, files() {}}});
  expect(built.sections.slice(0, 6).map(s => s.kind).join() === "lead,broken,broken,lens,together,text",
         "the readings do not open the answer: " + built.sections.map(s => s.kind).join());
  const [seven, form] = page.querySelectorAll(".r-ticket");
  expect(seven?.href === issues + "7" && seven.textContent === "Ticket 7 on GitHub" && seven.rel === "noopener", "a broken lens has no ticket link");
  expect(form?.href === issues + "new?title=x" && form.textContent.startsWith("Post its ticket"), "an unposted ticket passes for a posted one");
  const text = page.textContent;
  for (const line of ["boom", "What we see is a gap that closes.", "It cannot see why.", "the room (of 100)", "Heat → Delay", "Warmth comes late.",
                      "The same quantity in both", "Joined, the gap stays open."]) expect(text.includes(line), `the answer leaves out "${line}"`);
  expect(!text.includes("patience ("), "a quantity that counts nothing has an empty unit");
  expect(drawn.join() === "1", "the reading's own figure is not drawn once beside it: " + drawn.join());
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

// A figure beside a reading has every case in view from the start, the one on show in ink. Elsewhere the others wait.
for (const [compare, first] of [[true, "a,b faint"], [undefined, "a"]]) {
  const scene = stage(), unit = {scale: 1, offset: 0, unit: ""};
  const marks = ["a", "b"].map(k => ({kind: "path", case: k, pen: 3, points: [["x", "y"]]}));
  futures({key: "compare " + compare, stage: scene, reading: null, compare, ask: null, add, button, icon,
           saved: {plan: {manifest: {}}, result: {rows: [{controls: {t: 0}, predictions: {a: {y: 1}, b: {y: 5}}}], surfaces: {a: {}, b: {}}}},
           drawing: {case: "a", index: 0, figure: {x: "t", y: "y", display: {x: unit, y: unit}, cases: {}, marks}}});
  const drawn = () => scene.hooks.look({}).figure.marks.map(m => m.case + (m.dashed ? " faint" : "")).join();
  const all = scene.nodes[0].querySelector('[data-figure-control="future-all"]');
  const seen = [drawn(), (all.click(), drawn()), (all.click(), drawn())];
  expect(seen.join(" | ") === [first, "a,b", first].join(" | "), `compare=${compare}: the figure shows ${seen.join(" | ")}`);
}

for (const message of failures) console.log(message);
console.log(failures.length + " problems");
process.exitCode = failures.length ? 1 : 0;
