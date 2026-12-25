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
const {suggestions} = await import("../milfoil/web/pause.js");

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
  // A solver taken in a paused one's place counts with the turn's choice, and the paused one says why it gave way.
  const swapped = used({...turn, pauses: [{solver: "scipy", alternative: "pymc", accepted: true, why: "It fits curves, not doses."},
                                          {solver: "z3", alternative: "sympy", accepted: false, reply: "Keep it."}]});
  expect(says(swapped.solvers) === "z3 ran, scipy It fits curves, not doses., pymc ", "solvers after a pause: " + says(swapped.solvers));
  // One answered without, as no solver was left to take its place, says why and brings no other.
  const without = used({...turn, pauses: [{solver: "scipy", alternative: null, accepted: true, why: "It runs elsewhere."}]});
  expect(says(without.solvers) === "z3 ran, scipy It runs elsewhere.", "solvers after a pause without one: " + says(without.solvers));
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

// The desk's writes, against a server in small: its inquiry, its revision, and each POST as it reaches the server. A
// POST that hold() picks waits there until release(), and one that fail() picks is answered with a server error. bump()
// is a write from elsewhere, such as another window's: to the view, or to the inquiry, as a Keep.
const {writes} = await import("../milfoil/web/writes.js");
const {settles} = await import("../milfoil/web/thread.js");
function inquiryServer() {
  const own = {revision: 1, thread: {id: "a", turns: [{input: "First?"}]}, layout: {page: "current", focus: null, left: false,
    right: false, setup: "lenses", inspect: {}}, posts: [], held: [], gets: 0, hold: () => false, fail: () => false};
  const copy = value => JSON.parse(JSON.stringify(value));
  const reply = (status, body) => ({ok: status < 300, status, json: async () => copy(body)});
  own.state = () => copy({revision: own.revision, thread: own.thread, layout: own.layout});
  own.release = () => own.held.shift()?.();
  own.bump = (change, inquiry = {}) => { Object.assign(own.layout, change); Object.assign(own.thread, inquiry); own.revision++; };
  own.request = async (path, options = {}) => {
    if (!options.method) { own.gets++; return reply(200, own.state()); }
    const body = JSON.parse(options.body);
    own.posts.push(body);
    if (own.hold(body)) await new Promise(go => own.held.push(go));
    if (own.fail(body)) return reply(500, {error: "Server error"});
    if (body.revision !== own.revision) return reply(409, {error: "The inquiry changed. Read the latest turn and retry."});
    if (body.action === "view") own.layout = {...own.layout, ...body.layout};
    else if (body.action === "turn") { own.thread.turns.push({input: body.text}); own.layout.inspect = {}; }
    else if (body.action === "open") { own.thread = {id: body.thread, turns: []}; own.layout = {...own.layout, inspect: {}, ...body.layout}; }
    else if (body.action === "fork") { own.thread = {id: own.thread.id + "+", turns: [...own.thread.turns]}; own.layout.inspect = {}; }
    else if (body.action === "keep") (own.thread.kept ??= []).push(body.kept);
    own.revision++;
    return reply(200, own.state());
  };
  return own;
}
// A desk page on that server. It draws an answer as desk.js does: it tells settling what it shows, and an answer that
// moves the page, or is not the page's own pull on show already, draws the page anew, as does any answer while the page
// shows a view the server did not save, or one that changes what is kept.
const shownAt = state => [state.thread.id, state.layout.page, state.layout.focus, state.thread.turns.length].join("\n");
function deskPage(srv) {
  const settling = settles();
  const own = {state: srv.state(), notices: [], sent: [], drawn: 0};
  settling.shows(shownAt(own.state));
  const render = next => {
    const old = own.state;
    own.state = next;
    const changed = old.thread.id !== next.thread.id, moved = shownAt(old) !== shownAt(next);
    settling.shows(shownAt(next));
    const mine = !changed && settling.own(old.layout.inspect, next.layout.inspect);
    if (moved || settling.lost?.() || JSON.stringify(old.layout.inspect) !== JSON.stringify(next.layout.inspect) && !mine
      || JSON.stringify(old.thread.kept) !== JSON.stringify(next.thread.kept)) {
      own.drawn++;
      settling.redrawn();
    }
  };
  own.render = render;
  own.settling = settling;
  own.writer = writes({request: srv.request, api: "/api/v1/inquiry", state: () => own.state, render,
    notice: text => { if (text) own.notices.push(text); }, settling, sent: action => own.sent.push(action)});
  return own;
}
const pull = k => ({check: 0, claim: "c", fixed: {k}});
const sentAs = body => body.action !== "view" ? body.action : "inspect" in body.layout ? "pull " + (body.layout.inspect.fixed?.k ?? "back") : "view";
const posted = srv => srv.posts.map(sentAs).join(", ");
const settled = async () => { for (let n = 0; n < 5; n++) await flush(); };
const waiter = () => {
  const own = {said: 0, taken: 0};
  own.wait = () => { own.said++; return () => { own.taken++; }; };
  return own;
};

// A question asked while a pull's view is out goes once that view is answered, on the revision its answer brought, and
// once however often it is asked for. Where it was asked says it waits until it goes.
{
  const srv = inquiryServer(), desk = deskPage(srv), note = waiter();
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(2), "thread");
  await settled();
  const asked = desk.writer.send("turn", {text: "Why?"}, {wait: note.wait});
  desk.writer.send("turn", {text: "Why?"}, {wait: note.wait});
  await settled();
  expect(note.said === 1 && note.taken === 0, `a question asked while a pull's view is out says it waits ${note.said} times, not once`);
  srv.hold = () => false;
  srv.release();
  await asked;
  await settled();
  expect(posted(srv) === "pull 2, turn", `a question asked while a pull's view is out: the server got "${posted(srv)}", not "pull 2, turn"`);
  expect(srv.posts[1]?.revision === 2, `the question went on revision ${srv.posts[1]?.revision}, not 2, the one the pull's answer brought`);
  expect(note.taken === 1, `the words that say the question waits are taken away ${note.taken} times once it went, not once`);
  expect(srv.thread.turns.at(-1).input === "Why?" && desk.sent.includes("turn"), "a question asked while a pull's view is out never reached the inquiry");
  expect(!desk.notices.length, `a question that waited told the reader "${desk.notices.join(" / ")}"`);
}

// The Setup panel, a kept rerun and a fork asked for while a pull's view is out each wait, and go in the order asked for.
// A fork clicked twice forks once.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view" && "inspect" in body.layout;
  desk.writer.settle(pull(3), "thread");
  await settled();
  desk.writer.send("view", {layout: {setup: "solvers", right: true, left: false}});
  desk.writer.send("keep", {kept: {turn: 0, check: 0, claim: "c", fixed: {k: 3}}});
  const forked = desk.writer.send("fork", {layout: {focus: 0}});
  desk.writer.send("fork", {layout: {focus: 0}});
  srv.release();
  await forked;
  await settled();
  expect(posted(srv) === "pull 3, view, keep, fork", `writes asked for while a pull's view is out: the server got "${posted(srv)}", not "pull 3, view, keep, fork"`);
  expect(srv.layout.right && srv.layout.setup === "solvers", "the Setup panel asked for while a pull's view is out never opened");
  expect(srv.thread.id === "a+", "a fork asked for while a pull's view is out never forked");
}

// A view the page settles itself waits behind the writes asked for before it, and takes the place of one of its own that
// waits, so the newest goes.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.layout?.inspect?.fixed?.k === 1;
  desk.writer.settle(pull(1), "thread");
  await settled();
  desk.writer.send("view", {layout: {right: true}});
  desk.writer.settle(pull(2), "thread");
  desk.writer.settle(pull(3), "thread");
  srv.release();
  await settled();
  expect(posted(srv) === "pull 1, view, pull 3", `pulls around a view: the server got "${posted(srv)}", not "pull 1, view, pull 3"`);
  expect(srv.layout.inspect.fixed?.k === 3 && srv.layout.right, `the view ends as ${JSON.stringify(srv.layout)}, not with pull 3 and the panel`);
}

// A pull asked for while a question waits belongs to the turn it was asked on: once the question has gone as a new turn,
// the pull goes no more.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.layout?.inspect?.fixed?.k === 1;
  desk.writer.settle(pull(1), "thread");
  await settled();
  const asked = desk.writer.send("turn", {text: "Then?"});
  desk.writer.settle(pull(4), "thread");
  srv.release();
  await asked;
  await settled();
  expect(posted(srv) === "pull 1, turn", `a pull asked for behind a question: the server got "${posted(srv)}", not "pull 1, turn"`);
  expect(!desk.notices.length, `a pull taken away by a new turn told the reader "${desk.notices.join(" / ")}"`);
}

// A write that changes an inquiry goes only to the inquiry it was asked on. The reader is told it was not sent.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(1), "thread");
  await settled();
  desk.writer.send("open", {thread: "b", layout: {page: "current"}});
  const forked = desk.writer.send("fork", {layout: {focus: 0}});
  srv.hold = () => false;
  srv.release();
  await forked;
  await settled();
  expect(posted(srv) === "pull 1, open", `a fork asked for on one inquiry behind the opening of another: the server got "${posted(srv)}", not "pull 1, open"`);
  expect(desk.notices.some(text => text.includes("another inquiry opened")), "a fork kept from another inquiry says nothing");
}

// A view of one of an inquiry's turns goes only to the inquiry it was asked on. Behind the opening of another it does not
// go, and says nothing, as nothing the reader made is lost. A view of the page as a whole, such as the Setup panel, goes
// wherever the reader is.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(1), "thread");
  await settled();
  desk.writer.send("open", {thread: "b", layout: {page: "current", focus: null}});
  const turned = desk.writer.send("view", {layout: {page: "current", focus: 0}});
  const panel = desk.writer.send("view", {layout: {setup: "solvers", right: true, left: false}});
  srv.hold = () => false;
  srv.release();
  await Promise.all([turned, panel]);
  await settled();
  expect(posted(srv) === "pull 1, open, view", `a turn asked for on one inquiry behind the opening of another: the server got "${posted(srv)}", not "pull 1, open, view"`);
  const {thread, layout} = srv.state();
  expect(thread.id === "b" && layout.focus === null && layout.right === true,
    `behind the opening of another inquiry, a turn and the Setup panel left ${JSON.stringify({thread: thread.id, focus: layout.focus, right: layout.right})}`);
  expect(!desk.notices.length, `a turn not shown on another inquiry told the reader "${desk.notices.join(" / ")}"`);
}

// A keep carries the view of the page it was asked on. Behind a write that moves the page to another turn it goes
// without that view, which would land there. Behind one that leaves the page where it was, it goes with it.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.thread.turns.push({input: "Then?"});
  desk.render(srv.state());
  srv.hold = body => body.action === "view";
  desk.writer.send("view", {layout: {page: "current", focus: 0}});
  const kept = desk.writer.send("keep", {kept: {turn: 1, check: 0, claim: "c", fixed: {k: 2}}, layout: {inspect: pull(2)}});
  srv.hold = () => false;
  srv.release();
  await kept;
  await settled();
  const keep = srv.posts.find(body => body.action === "keep");
  expect(keep?.kept && !("layout" in keep), `a keep behind a move to another turn went as ${JSON.stringify(keep)}`);
}
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(1), "thread");
  await settled();
  const kept = desk.writer.send("keep", {kept: {turn: 0, check: 0, claim: "c", fixed: {k: 1}}, layout: {inspect: pull(1)}});
  srv.hold = () => false;
  srv.release();
  await kept;
  await settled();
  const keep = srv.posts.find(body => body.action === "keep");
  expect(JSON.stringify(keep?.layout) === JSON.stringify({inspect: pull(1)}), `a keep behind its own pull went as ${JSON.stringify(keep)}`);
}

// A pull's view the server refuses, because a write from elsewhere changed the inquiry since the page read it, reads the
// inquiry again and goes again, so the pull is saved, the page stays as it is, and the reader is told nothing.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(4), "thread");
  await settled();
  srv.bump({left: true});
  srv.hold = () => false;
  srv.release();
  await settled();
  expect(srv.layout.inspect.fixed?.k === 4, `a pull refused for a conflict is not saved: the server holds ${JSON.stringify(srv.layout.inspect)}`);
  expect(posted(srv) === "pull 4, pull 4" && srv.gets === 1, `a pull refused for a conflict: the server got "${posted(srv)}" and ${srv.gets} reads`);
  expect(desk.state.revision === srv.revision && desk.state.layout.inspect.fixed?.k === 4, "the page does not hold the pull as saved");
  expect(desk.drawn === 0 && !desk.notices.length, `a pull that went again drew the page ${desk.drawn} times and said "${desk.notices.join(" / ")}"`);
}

// A refused pull after which the page is drawn anew, for a pull from elsewhere, goes no more. The page shows what the
// server holds, and the reader is told nothing.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(5), "thread");
  await settled();
  srv.bump({inspect: {check: 0, claim: "d", fixed: {k: 9}}});
  srv.hold = () => false;
  srv.release();
  await settled();
  expect(posted(srv) === "pull 5" && srv.layout.inspect.claim === "d", `a refused pull the page no longer shows: the server got "${posted(srv)}"`);
  expect(desk.state.revision === srv.revision && desk.state.layout.inspect.claim === "d", "the page does not show the inquiry as the server holds it");
  expect(!desk.notices.length, `a refused pull the page no longer shows told the reader "${desk.notices.join(" / ")}"`);
}

// The reader's own view, such as the Setup panel, refused for a conflict goes again too.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  const opened = desk.writer.send("view", {layout: {right: true, setup: "rubric"}});
  await settled();
  srv.bump({status: false});
  srv.hold = () => false;
  srv.release();
  await opened;
  await settled();
  expect(srv.layout.right && srv.layout.setup === "rubric" && !desk.notices.length, `the Setup panel refused for a conflict: ${JSON.stringify(srv.layout)}, "${desk.notices.join(" / ")}"`);
}

// An import holds the line while it runs, and a view asked for during it goes as soon as it is done. One asked for while
// a write is out waits for it, and says so.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  let finish;
  const imported = desk.writer.run(() => new Promise(done => { finish = done; }));
  desk.writer.settle(pull(6), "thread");
  await settled();
  expect(!srv.posts.length && desk.writer.busy(), "a pull asked for during an import went before the import was done");
  finish();
  await imported;
  await settled();
  expect(posted(srv) === "pull 6" && !desk.writer.busy(), `a pull asked for during an import: once it was done the server got "${posted(srv)}", not "pull 6"`);
}
{
  const srv = inquiryServer(), desk = deskPage(srv), note = waiter();
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(7), "thread");
  await settled();
  let ran = false;
  const imported = desk.writer.run(async () => { ran = true; }, {wait: note.wait});
  await settled();
  expect(!ran && note.said === 1, `an import asked for while a write is out ran ${ran ? "at once" : "not at all"}, and said it waits ${note.said} times`);
  srv.hold = () => false;
  srv.release();
  await imported;
  expect(ran && note.taken === 1, "an import that waited never ran once the write before it was done");
}

// A refused import leaves no pull waiting behind it. A pull asked for during it goes as soon as it is done, and a later
// pull goes after that one, so the server ends at the later pull.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  let refused;
  const imported = desk.writer.run(() => new Promise(done => { refused = done; }));
  desk.writer.settle(pull(1), "thread");
  await settled();
  refused();
  await imported;
  await settled();
  await desk.writer.settle(pull(2), "thread");
  await settled();
  expect(posted(srv) === "pull 1, pull 2" && JSON.stringify(srv.state().layout.inspect) === JSON.stringify(pull(2)),
    `a refused import, then a pull: the server got "${posted(srv)}" and holds ${JSON.stringify(srv.state().layout.inspect)}`);
}

// A figure's view that waits, taken over by a newer pull as the newest goes, goes no more. The pull's answer is not the
// page's own, so the page is drawn again and the figure shows the canvas view, as the server holds it.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(1), "thread");
  await settled();
  desk.writer.settle({element: 5, index: 2, case: "a"});
  desk.writer.settle(pull(2), "thread");
  srv.hold = () => false;
  srv.release();
  await settled();
  expect(posted(srv) === "pull 1, pull 2", `a figure's view taken over by a newer pull: the server got "${posted(srv)}", not "pull 1, pull 2"`);
  expect(desk.drawn === 1, `a figure's view taken over by a newer pull: the page was drawn again ${desk.drawn} times, not once`);
}

// Two tabs. This one's pull is held while the other tab's reaches the server first, and the reader pulls again. The first
// is refused for the conflict and goes no more, as a newer one waits. The newer one goes on the revision read again, so it
// is saved, and the reader is told nothing.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(1), "thread");
  await settled();
  srv.bump({inspect: {check: 1, claim: "d", fixed: {k: 9}}});
  desk.writer.settle(pull(2), "thread");
  srv.hold = () => false;
  srv.release();
  await settled();
  expect(posted(srv) === "pull 1, pull 2" && JSON.stringify(srv.state().layout.inspect) === JSON.stringify(pull(2)),
    `two tabs: the server got "${posted(srv)}" and holds ${JSON.stringify(srv.state().layout.inspect)}, not the newer pull`);
  expect(!desk.notices.length, `two tabs: the reader was told "${desk.notices.join(" / ")}"`);
}

// A Keep from another window lands while a pull's view is out. The view is refused for the conflict, and the page, read
// again, is drawn anew for the Keep. The canvas view is as it was when the pull went, on the same inquiry, page and turn,
// so the pull is still the reader's newest: it goes again on the revision read again, and is saved, with nothing said.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.hold = body => body.action === "view";
  desk.writer.settle(pull(1), "thread");
  await settled();
  srv.bump({}, {kept: [{turn: 0, check: 0, claim: "d", fixed: {k: 5}}]});
  srv.hold = () => false;
  srv.release();
  await settled();
  expect(posted(srv) === "pull 1, pull 1" && JSON.stringify(srv.state().layout.inspect) === JSON.stringify(pull(1)),
    `a Keep from elsewhere during a pull: the server got "${posted(srv)}" and holds ${JSON.stringify(srv.state().layout.inspect)}`);
  expect(!desk.notices.length, `a Keep from elsewhere during a pull told the reader "${desk.notices.join(" / ")}"`);
}

// A view the server fails, as with a server error, is not saved. The page reads the inquiry again and is drawn from what
// it holds, and the reader is told what went wrong, so the page shows no pull the server lost.
{
  const srv = inquiryServer(), desk = deskPage(srv);
  srv.fail = body => body.action === "view";
  await desk.writer.settle(pull(1), "thread");
  await settled();
  expect(srv.gets === 1 && desk.drawn === 1, `a pull the server failed: read again ${srv.gets} times and drawn again ${desk.drawn} times, not once each`);
  expect(desk.notices.includes("Server error"), `a pull the server failed told the reader ${JSON.stringify(desk.notices)}`);
}

// A write asked for while none is out goes at once, and says nothing of waiting.
{
  const srv = inquiryServer(), desk = deskPage(srv), note = waiter();
  await desk.writer.send("view", {layout: {right: true}}, {wait: note.wait});
  expect(posted(srv) === "view" && note.said === 0, `a write asked for while none is out: "${posted(srv)}", said it waits ${note.said} times`);
}

// Any name the data gives is a name like any other. A case, a control or a quantity named as every object's own members
// are, such as toString, is read off the data, never off what every object inherits.
{
  const {figure, stamp} = await import("../milfoil/web/figures.js");
  const {axis, draw, setting} = await import("../milfoil/web/plot.js");
  const {stage} = await import("../milfoil/web/explore.js");
  const inherited = /function|native code|\[object/;
  const range = (lo, hi) => ({constructor: {min: {value: lo, index: 0}, max: {value: hi, index: 1}}});
  const rows = [{index: 0, controls: {toString: 1}, predictions: {valueOf: {constructor: 5}, hasOwnProperty: {constructor: 6}}},
                {index: 1, controls: {toString: 2}, predictions: {valueOf: {constructor: 7}, hasOwnProperty: {constructor: 8}}}];
  const receipt = {plan: {inputs: {}, displays: {}, profile: {coverage: "exact", logical_points: 2}, manifest: {targets: {}, question: "Q"}},
                   result: {rows, covered_points: 2, surfaces: {valueOf: {ranges: range(5, 7), near_target: {}}, hasOwnProperty: {ranges: range(6, 8)}}}};
  const plotted = {kind: "plot", title: "T", check: 0, index: 0, case: "valueOf", figure: {x: "toString", y: "constructor", cases: {}, marks: [], note: ""}};
  const node = figure(plotted, {checks: [{response: {result: receipt}}]});
  const cases = node.querySelector("select").options.map(option => String(option.text)).join(", ");
  expect(cases === "valueOf, hasOwnProperty", `a plot's cases named valueOf and hasOwnProperty are listed as "${cases}"`);
  const readout = node.querySelector(".mf-readout").textContent;
  expect(!inherited.test(readout), `a plot along toString, of constructor, reads "${readout}"`);
  // Where a reading says what some quantities stand for in the topic, a quantity it does not name is read by its own name.
  const termed = figure({...plotted, figure: {...plotted.figure, terms: {}}}, {checks: [{response: {result: receipt}}]});
  const place = termed.querySelector(".mf-readout").querySelector("span").textContent.trim();
  expect(place === "toString 1", `a plot along toString, whose reading names none of its quantities, reads "${place}"`);
  expect(!node.querySelector(".mf-warn"), "a case with no target near it says rounding may affect the target count");
  const chart = Object.assign(document.createElementNS("http://www.w3.org/2000/svg", "svg"), {clientWidth: 600, clientHeight: 300});
  draw(chart, {receipt, figure: {...plotted.figure, axes: true}, view: {case: "valueOf"}});
  const lettered = chart.querySelectorAll("text").map(text => text.textContent).join(" | ");
  expect(!inherited.test(lettered), `a chart along toString, of constructor, letters "${lettered}"`);
  expect(axis({index: 0, controls: {a: 1}, inputs: {constructor: 3}}, "constructor") === 3, "a figure along an input named constructor reads it off every object");
  const named = setting(rows[0], ["toString"], receipt.plan);
  expect(named === "toString 1", `a setting named by a control toString reads "${named}"`);
  let threw = null;
  const root = document.createElement("div");
  try { stamp(root, "toString"); } catch (error) { threw = error; }
  expect(!threw && !root.childElementCount, `a figure whose basis is named toString ${threw ? "throws " + threw.message : "is stamped"}`);
  // explore.js keeps a rerun's givens off their own names already: the givens a reader keeps are the ones they moved.
  const frame = Object.assign(document.createElement("div"), {connected: true}), kept = [];
  const given = {toString: 2, ["__proto__"]: 5};
  const scene = stage(frame, () => {
    const drawn = document.createElement("div");
    drawn.append(Object.assign(document.createElement("p"), {className: "mf-stamp"}));
    return drawn;
  }, {saved: {fixed: {toString: 2, ["__proto__"]: 4}}, keep: view => kept.push(view)});
  scene.add([], {kept: () => ({fixed: given})});
  scene.paint();
  scene.later(0);
  await new Promise(resolve => setTimeout(resolve, 5));
  expect(kept.length === 1 && Object.hasOwn(kept[0].fixed, "__proto__") && kept[0].fixed["__proto__"] === 5,
    `givens named toString and __proto__ that moved are kept as ${JSON.stringify(kept)}`);
}

// A paused turn says what was tried and offers the solver in its place, and never that it waits for the agent.
{
  const page = new Element("div");
  const surface = {scrollHeight: 0, scrollTop: 0, clientHeight: 0, scrollTo() {}};
  let taken = 0;
  const log = notebook(page, {surface, add, button, icon, lensName: String, solverName: id => id.toUpperCase(), stages: {},
                              onOpen() {}, onRetry() {}, onEdit() {}, onAccept() { taken++; }});
  const pause = {solver: "a", tried: "Sent it the density of water.", why: "It reads fluids.", alternative: "b",
                 seen: "A held the claim.", check: 0, accepted: false, reply: ""};
  const check = {purpose: "Run the sweep", response: {ok: true}, receipt_id: "sha256:0123456789abcdef"};
  const turn = {input: "Which?", design: {lenses: [], solvers: ["a"], rubric: ""}, checks: [check], replayed: true,
                pauses: [pause], answer: null};
  log.update({turn, phase: "waiting"});
  const text = page.textContent;
  for (const says of ["Solver paused", "A can’t take this question. It reads fluids.", "Sent it the density of water.",
                      "A held the claim."])
    expect(text.includes(says), `a pause should say "${says}"`);
  expect(!text.includes("Waiting for your agent"), "a paused turn says it waits for the agent");
  // It came before the last batch, so it stands before the replay that verified the experiments.
  const order = page.querySelectorAll("li").map(row => row.dataset.entry).join();
  expect(order === "question,experiments,pause,verified", `the notebook reads ${order}`);
  // Taking B replaces A in the setup the next turns start from, and the action says so.
  find(page, "Use B from now on")?.click();
  expect(taken === 1, "Use B from now on does not take the offered solver");
  log.update({turn: {...turn, pauses: [{...pause, accepted: true}]}, phase: "thinking"});
  for (const says of ["Solver replaced", "B took A’s place on this question and in your setup."])
    expect(page.textContent.includes(says), `a taken alternative should say "${says}"`);
  expect(!page.textContent.includes("Solver paused"), "a pause already answered still says the solver is paused");
  expect(!find(page, "Use B from now on"), "a pause already answered still offers its solver");
  // A solver the agent chose itself gives way on this question only.
  const own = {...turn, design: {lenses: [], solvers: [], rubric: ""}, formulation: {lenses: ["l"], solvers: ["a"], rubric: ""}};
  log.update({turn: own, phase: "waiting"});
  expect(find(page, "Use B instead"), "an alternative to the agent's own choice should change this question only");
  log.update({turn: {...own, pauses: [{...pause, reply: "Keep A."}]}, phase: "thinking"});
  for (const says of ["Pause answered", "A could not take this question. You replied: Keep A."])
    expect(page.textContent.includes(says), `a pause answered in words should say "${says}"`);
  // With no solver left to take its place, the person runs the question where A runs or answers without it, and the
  // setup keeps A.
  const away = {...pause, alternative: null, seen: "A runs only on a local desk or the command line, not on this one.",
                check: null};
  log.update({turn: {...turn, pauses: [away]}, phase: "waiting"});
  for (const says of ["Solver paused", "No solver this desk runs is left to take its place. Run this question where A runs, " +
                      "on a local desk or with the command line, or answer without it."])
    expect(page.textContent.includes(says), `a pause with nothing to offer should say "${says}"`);
  find(page, "Answer without A")?.click();
  expect(taken === 2, "Answer without A does not answer the pause");
  log.update({turn: {...turn, pauses: [{...away, accepted: true}]}, phase: "thinking"});
  for (const says of ["Solver set aside", "A was left out of this question, and stays in your setup."])
    expect(page.textContent.includes(says), `a pause answered without its solver should say "${says}"`);
  expect(!page.textContent.includes("null"), "a pause without an alternative names one");
  // One not installed here says so and how to install it, or to answer without it, and never sends A elsewhere.
  const missing = {...pause, alternative: null, seen: "A could not run: No module named 'a'", check: 0,
                   attempt: "unavailable"};
  log.update({turn: {...turn, pauses: [missing]}, phase: "waiting"});
  for (const says of ["A could not run: No module named 'a'", "A isn’t installed on this desk, and no solver this desk " +
                      "runs is left to take its place. Install it with Milfoil’s solvers extra, python -m pip install " +
                      "'.[solvers]', or answer without it.", "Answer without A"])
    expect(page.textContent.includes(says), `a pause for a solver not installed here should say "${says}"`);
  expect(!page.textContent.includes("local desk"), "a solver not installed here is sent to a local desk");
  // Where Milfoil itself failed, the card says so, with the error Milfoil saw in its own words.
  const failed = {...pause, seen: "A failed on 2 different claims it read: AttributeError: no attribute 'x'", check: null,
                  attempt: "error"};
  log.update({turn: {...turn, pauses: [failed]}, phase: "waiting"});
  for (const says of ["Milfoil itself failed running A on this question. It reads fluids.",
                      "A failed on 2 different claims it read: AttributeError: no attribute 'x'", "Use B from now on"])
    expect(page.textContent.includes(says), `a pause Milfoil failed on should say "${says}"`);
  expect(!page.textContent.includes("A can’t take"), "a pause Milfoil failed on blames A");
  log.update({turn: {...turn, pauses: [{...failed, alternative: null}]}, phase: "waiting"});
  for (const says of ["No solver this desk runs is left to take its place. Answer without A, or reply in your own words.",
                      "Answer without A"])
    expect(page.textContent.includes(says), `a pause Milfoil failed on, with nothing to offer, should say "${says}"`);
  expect(!page.textContent.includes("local desk"), "a solver Milfoil failed on is sent to a local desk");
}

// An answer's suggestions join the solvers its turn worked with, for the next turn, until the setup holds them.
{
  const section = new Element("div");
  let sent = null;
  const label = (row, text) => add(row, "span", "caption", text);
  const turn = {design: {lenses: [], solvers: [], rubric: ""}, formulation: {lenses: ["l"], solvers: ["a", "c"], rubric: ""},
                pauses: [{solver: "c", alternative: "d", accepted: true, reply: ""}],
                answer: {suggestions: [{solver: "b", adds: "It would bound the rise."}]}};
  const tools = {add, button, icon, label, solverName: String, configure: design => { sent = design; }, ready: true, quiet: false};
  suggestions(section, turn, {design: {lenses: [], solvers: [], rubric: "R"}}, tools);
  expect(section.textContent.includes("b: It would bound the rise."), "a suggestion should say what it would add");
  find(section, "Add b")?.click();
  expect(JSON.stringify(sent) === JSON.stringify({lenses: [], solvers: ["a", "d", "b"], rubric: "R"}),
         `Add sends ${JSON.stringify(sent)}`);
  const held = new Element("div");
  suggestions(held, turn, {design: {lenses: [], solvers: ["a", "b"], rubric: ""}}, tools);
  expect(!find(held, "Add b"), "a suggestion the setup holds is offered again");
}

for (const message of failures) console.log(message);
console.log(failures.length + " problems");
process.exitCode = failures.length ? 1 : 0;
