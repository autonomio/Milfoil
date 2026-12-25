// Drives the claim's thread in a small DOM stand-in, with rules a solver really returned, and fails on anything that
// would tell the reader something untrue: a line that is not a true case, a pull that does not reach the forms, a mark
// inked while another solver's sentence is read. Run by tests/test_thread.py: node tests/thread.mjs [rules.json], by
// default with tests/fixtures/thread_rules.json.
import {readFileSync} from "node:fs";
import {Element} from "./dom.mjs";

globalThis.matchMedia = () => ({matches: true});
globalThis.innerHeight = 800;
const windowListeners = {};
globalThis.addEventListener = (type, fn) => (windowListeners[type] ??= []).push(fn);
globalThis.removeEventListener = (type, fn) => { windowListeners[type] = (windowListeners[type] ?? []).filter(f => f !== fn); };
let frames = [];
globalThis.requestAnimationFrame = fn => frames.push(fn);
globalThis.cancelAnimationFrame = () => {};
const runFrames = () => { const now = frames; frames = []; for (const fn of now) fn(); };
Element.prototype.setPointerCapture = function (id) { this.captured = id; };
Element.prototype.hasPointerCapture = function (id) { return this.captured === id; };
// A browser finds the nearest element, itself or above it, that matches: the figure a status belongs to.
Element.prototype.closest = function (selector) {
  for (let node = this; node; node = node.parentNode) if (node.matches?.(selector)) return node;
  return null;
};
// The window hears where the reader works: a key, the focus or a pointer pressed, and a pointer let go.
const fire = (type, target) => { for (const fn of windowListeners[type] ?? []) fn({type, target, key:"Tab"}); };
// What a live region reads out: its words at each change made while it is not off. A status with no politeness of its
// own is polite.
function listen(region) {
  const heard = [], replace = region.replaceChildren, append = region.append;
  const live = () => (region.getAttribute("aria-live") ?? "polite") !== "off";
  let inside = false;
  region.replaceChildren = function (...nodes) {
    inside = true;
    try { replace.apply(this, nodes); } finally { inside = false; }
    if (live()) heard.push(this.textContent);
  };
  region.append = function (...nodes) {
    append.apply(this, nodes);
    if (!inside && live()) heard.push(this.textContent);
  };
  return heard;
}

const {drawThread, ruleOf, cuts, shown, settledHere, settles} = await import("../milfoil/web/thread.js");
const {work, isTree, compare} = await import("../milfoil/web/rule.js");
const cases = JSON.parse(readFileSync(process.argv[2] ?? new URL("./fixtures/thread_rules.json", import.meta.url), "utf8"));

// Worlds inside each claim's ranges, the same on every computer, with the result the claim's rule gives where it applies:
// the true cases the thread must draw. That the rule gives the small model's result is checked in
// tests/test_solver_sympy.py.
function points({claim, checks}, count = 40) {
  const rule = checks[0].details.shows?.rule ?? null, domain = claim.domain;
  const names = rule ? rule.names : Object.keys(domain).filter(k => domain[k].high > domain[k].low);
  let seed = 7;
  const next = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const worlds = [Object.fromEntries(names.map(n => [n, domain[n].best]))];
  for (let i = 0; i < count; i++) worlds.push(Object.fromEntries(names.map(n => [n, domain[n].low + (domain[n].high - domain[n].low) * next()])));
  if (!rule) return worlds;
  return worlds.flatMap(w => {
    const all = {...(rule.fixed ?? {}), ...w};
    const applies = (rule.while ?? []).every(([left, op, right]) => compare(work(left, all), op, work(right, all)));
    const r = applies ? work(rule.gives[rule.result][0], all) : NaN;
    return Number.isFinite(r) ? [{...w, [rule.result]:r}] : [];
  });
}

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
// A wait ends a turn of the timers after its own. Node runs every expired timer of one length before those of the next,
// so on a busy machine a bare 950 ms wait that came due after a 900 ms settle could still run first.
const wait = ms => new Promise(resolve => setTimeout(resolve, ms)).then(() => new Promise(resolve => setTimeout(resolve, 0)));
const flush = () => wait(5);
// Long enough for a key press to settle into the canvas view.
const pause = () => wait(950);
const near = (a, b, width = 1) => Number.isFinite(a) && Math.abs(a - b) <= 1e-9 * (Math.abs(width) + Math.abs(b));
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
const label_ = name => name.replaceAll("_", " ");
const find = (root, text) => root.querySelectorAll("button").find(b => b.textContent.trim() === text);
const given = (root, name) => root.querySelector(`[data-figure-control="given-${name}"]`);
const press = (b, key, times = 1) => { for (let i = 0; i < times; i++) b.onkeydown({key, shiftKey:false, preventDefault() {}}); };

// ---------------------------------------------------------------- The rule's own arithmetic

expect(work(["+", 1, ["*", 2, "x"]], {x:3}) === 7, "1 + 2x at x = 3 is not 7");
expect(work(["e", 15, -1], {}) === 1.5, "15 times ten to the -1 is not 1.5");
expect(work(["-", ["/", 1, 4]], {}) === -0.25, "minus a quarter is wrong");
expect(work(["max", 2, 7, ["min", 9, 4]], {}) === 7, "max and min take several trees");
for (const [tree, why] of [[["/", 1, 0], "dividing by zero"], [["^", -8, ["/", 1, 3]], "a fractional power of a negative number"],
                           [["sqrt", -1], "the root of a negative number"], [["log", 0], "the log of zero"],
                           ["missing", "a name not given"], ["constructor", "a name only an object's prototype has"]]) {
  expect(Number.isNaN(work(tree, {})), `${why} has a value`);
}
expect(work(["^", -8, 3], {}) === -512, "a whole power of a negative number has no value");
// A name every object has is no step and no comparison: a tree with one is refused, works out to nothing, and a condition
// that compares by one does not hold. None of them throws.
for (const name of ["__proto__", "constructor", "toString", "valueOf", "hasOwnProperty", "__defineGetter__"]) {
  const tried = run => { try { return run(); } catch (e) { return "threw " + e.message; } };
  expect(!isTree([name, 1]), `["${name}", 1] passes as a tree`);
  const worked = tried(() => work([name, 1], {})), held = tried(() => compare(1, name, 2));
  expect(Number.isNaN(worked), `["${name}", 1] works out to ${worked}`);
  expect(held === false, `1 ${name} 2 holds: ${held}`);
}
for (const [tree, why] of [[["eval", "x"], "an unknown step"], [["+", 1], "a sum of one tree"], [2 ** 60, "an unsafe number"],
                           ["n".repeat(61), "a long name"], [["e", 1, 400], "a huge power of ten"], [1.5, "a fraction"],
                           [[], "an empty list"], [{x:1}, "an object"]]) {
  expect(!isTree(tree), `${why} passes as a tree`);
}
let deep = "x";
for (let i = 0; i < 70; i++) deep = ["-", deep];
expect(!isTree(deep), "a tree seventy steps deep passes");
expect(isTree(["+", 1, ["*", ["/", 1, 3], "x"], ["log", ["pi"]]]), "a plain tree is refused");
expect(!compare(1, "<", 1 + 1e-12) && compare(1, "<=", 1 + 1e-12), "a gap below a billionth is not counted as none");
expect(cuts({x:0, y:0}, {x:10, y:10}, {x0:4, x1:6, y0:4, y1:6}) && !cuts({x:0, y:0}, {x:10, y:0}, {x0:4, x1:6, y0:2, y1:6}),
  "a segment's crossing of a label is misjudged");
expect(shown(2.1, 0.1) === "2.1" && shown(3, 1) === "3" && shown(-0.5, 0.5) === "−0.5" && shown(12345, 5) === "12,345",
  `labels read ${[shown(2.1, 0.1), shown(3, 1), shown(-0.5, 0.5), shown(12345, 5)]}`);

// ---------------------------------------------------------------- Only a rule in the right form is drawn

{
  const {claim, checks} = cases.till, rule = checks[0].details.shows.rule;
  const with_ = changes => [{solver:"x", details:{shows:{rule:{...rule, ...changes}}}}];
  expect(ruleOf(checks, claim.domain)?.result === rule.result, "a good rule is refused");
  expect(ruleOf(with_({gives:{...rule.gives, [rule.result]:[["eval", "alert(1)"]]}}), claim.domain) === null, "code passes as a rule");
  expect(ruleOf(with_({gives:{...rule.gives, [rule.result]:["(1+1)"]}}), claim.domain)?.gives[rule.result][0] === "(1+1)" ?
    Number.isNaN(work("(1+1)", {})) : true, "a string is worked out as code");
  expect(ruleOf(with_({names:["nope", ...rule.names]}), claim.domain) === null, "a rule over a quantity the claim lacks passes");
  expect(ruleOf(with_({reach:[rule.reach[1], rule.reach[0]]}), claim.domain) === null, "a reach upside down passes");
  expect(ruleOf(with_({order:undefined}), claim.domain)?.scales === null, "scales without their order are drawn");
  for (const op of ["constructor", "__proto__", "toString", "<>", 3]) {
    expect(ruleOf(with_({while:[[rule.names[0], op, 1]]}), claim.domain) === null, `a condition that compares by ${op} passes`);
  }
  const inherited = with_({gives:{...rule.gives, [rule.result]:[["__proto__", rule.names[0]]]}});
  expect(ruleOf(inherited, claim.domain) === null, "a rule with a step every object has passes");
  let threw = null;
  try { drawThread({holder:new Element("div"), context:{claim, checks:inherited, model:cases.till.model}, add, button, icon})?.dispose(); }
  catch (e) { threw = e.message; }
  expect(threw === null, `a rule with a step every object has throws while the thread is drawn: ${threw}`);
  // A scale a solver placed nowhere draws no thread, and leaves no figure in the claim's item.
  const nowhere = with_({scales:{...rule.scales, [rule.order[0]]:[["/", 1, 0], ["/", 1, 0]]}}), item = new Element("div");
  const none = drawThread({holder:item, context:{claim, checks:nowhere, model:cases.till.model}, add, button, icon});
  expect(none === null && !item.querySelector("figure"), "a thread with a scale it cannot place left a figure in the claim's item");
  expect(ruleOf([{solver:"x", details:{says:"no rule"}}], claim.domain) === null, "a check without a rule gives one");
}

// ---------------------------------------------------------------- Each claim's thread

function forms() {
  const pulls = [], seen = [];
  const entry = solver => {
    const sentence = new Element("p"), place = new Element("div");
    return {solver, sentence, place, mark(layer, chart) {
      seen.push({solver, before:layer.childNodes.length, chart});
      layer.append(document.createElementNS("http://www.w3.org/2000/svg", "circle"));
    }};
  };
  const entries = [entry("a"), entry("b")];
  // A third solver's sentence, with no form and so no mark.
  const quiet = {solver:"c", sentence:new Element("p"), place:null};
  // Like the loader, it answers only for the claim it was drawn for: the claim itself, not another with its id.
  let own = null;
  return {pulls, seen, entries, quiet, own:claim => { own = claim; },
    pull(claim, world) { if (claim === own) pulls.push({claim, world}); else pulls.push({stray:claim, world}); },
    marks(claim) { return claim === own ? entries : []; },
    sentences(claim) {
      return claim === own ? [...entries.map(({solver, sentence, place}) => ({solver, sentence, place, marks:true})), {...quiet, marks:false}] : [];
    }};
}

function draw(name, extra = {}) {
  const {claim, checks, model} = cases[name];
  const holder = new Element("div");
  holder.connected = true;
  const loader = forms(), told = {asked:[], kept:[], settled:[]};
  loader.own(claim);
  const handle = drawThread({holder, context:{claim, checks, model}, forms:loader, add, button, icon,
    ask:text => told.asked.push(text), kept:[], keep:async fixed => told.kept.push(fixed), unkeep:async () => {},
    saved:null, settle:fixed => told.settled.push(fixed), key:"claim-" + name, ...extra});
  return {handle, holder, loader, told, claim, rule:checks[0].details.shows?.rule ?? null, model};
}

for (const name of Object.keys(cases)) {
  const {handle, holder, loader, told, claim, rule, model} = draw(name);
  const label = `${name}:`;
  if (!handle) { failures.push(`${label} no thread was drawn`); continue; }
  const figure = holder.querySelector("figure");
  expect(figure?.classes().includes("thread"), `${label} the thread is not a figure`);
  const chart = loader.seen.at(-1)?.chart;
  if (!chart) { failures.push(`${label} no form was given a chart to mark`); continue; }
  const result = rule?.result;
  const quantities = rule ? rule.names : Object.keys(claim.domain).filter(k => claim.domain[k].high > claim.domain[k].low);
  expect(loader.seen.every(s => s.before === 0), `${label} a mark was handed a layer that was not empty`);

  // Every true case is one straight line, and the thread's result is the rule's, its held values and conditions with it.
  if (rule) {
    for (const point of points(cases[name])) {
      expect(near(chart.work(point), point[result], rule.reach[1] - rule.reach[0]),
        `${label} the page works out ${chart.work(point)} where the rule gives ${point[result]}`);
      for (const q of quantities) {
        const back = chart.turn(q, point);
        if (rule.gives[q] && back !== null) expect(Math.abs(back - point[q]) <= 1e-9 * (claim.domain[q].high - claim.domain[q].low),
          `${label} turning the rule for ${q} gives ${back}, not ${point[q]}`);
      }
      if (!chart.straight) continue;
      const at = chart.order.map(n => chart.at(n, point[n]));
      if (at.some(p => !p)) { failures.push(`${label} a true case has no place on a scale`); continue; }
      if (at.length === 2) expect(Math.abs(at[0].y - at[1].y) < 1e-6, `${label} a true case is not level`);
      else {
        const [p, q, r] = at, cross = (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
        expect(Math.abs(cross) / (Math.hypot(q.x - p.x, q.y - p.y) * Math.hypot(r.x - p.x, r.y - p.y)) < 1e-9,
          `${label} a true case is not one straight line`);
      }
    }
    expect(chart.straight === !!rule.scales, `${label} straight is ${chart.straight} with scales ${!!rule.scales}`);
  } else {
    expect(Number.isNaN(chart.work({})), `${label} the page works out a result without a rule`);
    expect(figure.querySelector(".thread-note")?.textContent.startsWith("No solver worked out a rule"), `${label} the thread does not say it has no rule`);
    expect(!given(holder, "average_wait"), `${label} the result can be pulled without a rule`);
  }
  // A bent thread says so, in words true whether or not the solver looked for a chart: past a bound it does not look.
  const note = figure.querySelector(".thread-note")?.textContent ?? "";
  if (rule && !rule.scales && rule.names.length > 1) {
    expect(note.startsWith("This rule came without a straight-line chart, so the thread bends from scale to scale."),
      `${label} a bent thread says ${JSON.stringify(note)}`);
  }
  // Where the rule gives no quantity back, the result's knob stays still, and the page says why in one line.
  if (rule) {
    const back = rule.names.some(q => rule.gives[q]);
    const still = holder.querySelector(`.thread-knob[data-name="${result}"]`)?.classes().includes("still");
    expect(still === !back, `${label} the result's knob is ${still ? "still" : "pullable"} with ways back for ${rule.names.filter(q => rule.gives[q])}`);
    expect(note.includes(`so the ${label_(result)} knob stays still`) === !back, `${label} the note says ${JSON.stringify(note)}`);
  }

  // Pulling a quantity: every form hears the same world, and the result is the rule's.
  const first = quantities[0], step = given(holder, first);
  press(step, "ArrowUp");
  await flush();
  const world = loader.pulls.at(-1)?.world;
  expect(world && first in world && world[first] > claim.domain[first].best, `${label} pulling ${first} reached no form`);
  expect(loader.pulls.every(p => !("stray" in p)), `${label} a pull was passed by the claim's id, not the claim itself`);
  if (world && rule) {
    const full = {...chart.saved, ...world};
    expect(near(world[result], work(rule.gives[result][0], {...(rule.fixed ?? {}), ...full}), rule.reach[1] - rule.reach[0]),
      `${label} the result after a pull is ${world[result]}`);
  }
  if (world && !rule) expect(Object.keys(world).every(k => quantities.includes(k)), `${label} a world without a rule names a result`);
  expect(loader.seen.at(-1).before === 0 && loader.seen.length > 2, `${label} the marks were not drawn again for the pull`);
  // The bar under the thread lists what was pulled, not the result, which the Assuming line shows. So it stays short
  // enough for Keep, Reset and Ask.
  if (rule) {
    const listed = ["rerun-what", "rerun-was"].map(cls => (holder.querySelector("." + cls)?.textContent ?? "").replace(/^was /, ""));
    const names = (text, name) => text.split(" · ").some(entry => entry.startsWith(label_(name) + " "));
    expect(names(listed[0], first) && listed.every(text => !names(text, result)), `${label} the bar lists ${JSON.stringify(listed)}`);
  }
  // A finger on a knob drags it without scrolling the page: each knob that can be pulled stops the touch's scrolling
  // itself, as the frame no longer does.
  for (const knob of holder.querySelectorAll(".thread-knob").filter(k => !k.classes().includes("still"))) {
    const at = (knob.listeners.touchstart ?? []).findIndex((_, i) => knob.listenerOptions.touchstart[i]?.passive === false);
    let stopped = false;
    if (at >= 0) knob.listeners.touchstart[at]({preventDefault() { stopped = true; }});
    expect(stopped, `${label} a finger on the ${knob.dataset.name} knob would scroll the page`);
  }

  // Pulling the result holds the far end and moves the one next to it.
  if (rule && given(holder, result)) {
    find(holder, "Reset").click();
    await flush();
    expect(loader.pulls.at(-1).world === null, `${label} Reset does not tell the forms`);
    const before = chart.world;
    press(given(holder, result), "ArrowDown", 2);
    await flush();
    const after = loader.pulls.at(-1).world ?? {};
    const order = chart.order, movers = order.filter(n => n !== result && rule.gives[n]).reverse();
    if (order[0] !== result && movers.length > 1) movers.push(movers.splice(movers.indexOf(order[0]), 1)[0]);
    const moved = Object.keys(after).filter(k => k !== result);
    expect(moved.length === 1 && moved[0] === movers[0], `${label} pulling the result moved ${moved}, not ${movers[0]}`);
    for (const n of quantities) if (n !== movers[0]) expect(chart.world[n] === before[n], `${label} pulling the result moved ${n} too`);
    expect(after[result] < before[result], `${label} the result did not follow the pull`);
    // Keep and Ask are the rerun's own.
    find(holder, "Keep")?.click();
    await flush();
    expect(told.kept.length === 1 && result in told.kept[0], `${label} Keep kept ${JSON.stringify(told.kept)}`);
    find(holder, "Ask about this")?.click();
    expect(told.asked.length === 1 && told.asked[0].includes(claim.statement.replace(/[\s.]+$/, "")) &&
      told.asked[0].endsWith("What does this change?"), `${label} Ask drafted ${JSON.stringify(told.asked[0])}`);
  }
  await flush();

  // Only the mark of the solver being read is inked. Pointing at another's sentence inks that one instead.
  const [a, b] = loader.entries;
  a.sentence.getBoundingClientRect = () => ({top:330, bottom:356});
  b.sentence.getBoundingClientRect = () => ({top:620, bottom:646});
  for (const fn of windowListeners.scroll ?? []) fn();
  runFrames();
  const shownMarks = () => figure.querySelectorAll(".thread-mark").filter(g => g.style.display !== "none").map(g => g.dataset.solver);
  expect(JSON.stringify(shownMarks()) === '["a"]', `${label} marks inked while a is read: ${shownMarks()}`);
  for (const fn of holder.listeners.pointerover ?? []) fn({type:"pointerover", target:b.place});
  runFrames();
  expect(JSON.stringify(shownMarks()) === '["b"]', `${label} marks inked while pointing at b: ${shownMarks()}`);
  // Pointing at a sentence whose solver has no mark inks none: not the mark nearest the eye line, as if that were read.
  for (const fn of holder.listeners.pointerover ?? []) fn({type:"pointerover", target:loader.quiet.sentence});
  runFrames();
  expect(JSON.stringify(shownMarks()) === "[]", `${label} marks inked while pointing at a sentence with no mark: ${shownMarks()}`);
  for (const fn of holder.listeners.pointerleave ?? []) fn({type:"pointerleave", target:holder});
  runFrames();
  expect(JSON.stringify(shownMarks()) === '["a"]', `${label} marks inked after pointing away: ${shownMarks()}`);
  // The keyboard on b's sentence inks b. Once the focus leaves the claim's item, the sentence being read is inked again.
  for (const fn of holder.listeners.focusin ?? []) fn({type:"focusin", target:b.sentence});
  runFrames();
  expect(JSON.stringify(shownMarks()) === '["b"]', `${label} marks inked with the focus on b: ${shownMarks()}`);
  for (const fn of holder.listeners.focusout ?? []) fn({type:"focusout", target:b.sentence, relatedTarget:null});
  runFrames();
  expect(JSON.stringify(shownMarks()) === '["a"]', `${label} marks inked after the focus left the claim's item: ${shownMarks()}`);
  handle.dispose();
}

// A claim asked without the shared small model has no thread, whatever its domain.
{
  const {claim, checks} = cases.till, holder = new Element("div");
  expect(drawThread({holder, context:{claim, checks, model:null}, add, button, icon}) === null && !holder.children.length,
    "a claim without a small model got a thread");
}

// ---------------------------------------------------------------- A pull the page settled itself

// The page is not drawn again for a pull its own thread settled into the canvas view: the thread and the claim's forms
// show it already. A view from elsewhere, or one a figure draws its choice from, still draws the page again.
{
  const pulled = {check:0, claim:"answer", fixed:{x:1}}, other = {check:1, claim:"other", fixed:{y:2}};
  expect(settledHere({}, pulled, pulled), "the page's own pull draws the page again");
  expect(settledHere(pulled, {}, {}), "the page's own Reset draws the page again");
  expect(settledHere(other, pulled, pulled), "the page's own pull, in place of another claim's, draws the page again");
  expect(settledHere({}, {fixed:{x:1}, claim:"answer", check:0}, pulled), "the same pull with its keys in another order draws the page again");
  expect(!settledHere({}, pulled, null), "a pull the page did not settle itself leaves the page as it was");
  expect(!settledHere({}, other, pulled), "a pull other than the one the page settled leaves the page as it was");
  expect(!settledHere({}, {...pulled, fixed:{x:2}}, pulled), "a pull moved on from the one the page settled leaves the page as it was");
  expect(!settledHere({element:2, index:0}, pulled, pulled), "a figure's choice, taken away by a pull, leaves the figure as it was");
  expect(!settledHere({}, {element:2}, {element:2}), "a figure's choice leaves the figure as it was");
}

// Another claim's pull takes this one's place in the canvas view: the thread goes back to the claim's own world and tells
// its forms, as Reset does, but settles nothing and leaves the focus where it is.
{
  const {handle, holder, loader, told, rule} = draw("till");
  const knob = given(holder, rule.names[0]);
  press(knob, "ArrowUp");
  await pause();
  const away = new Element("button");
  holder.append(away);
  away.focus();
  const settled = told.settled.length, pulls = loader.pulls.length;
  expect(settled === 1, `a key press settled ${JSON.stringify(told.settled)}`);
  handle.reset();
  await pause();
  expect(loader.pulls.length === pulls + 1 && loader.pulls.at(-1).world === null, "a thread put back does not tell its forms");
  expect(!knob.classes().includes("moved") && loader.seen.at(-1).chart.world[rule.names[0]] === cases.till.claim.domain[rule.names[0]].best,
    "a thread put back is still pulled");
  expect(told.settled.length === settled, `a thread put back settled ${JSON.stringify(told.settled.slice(settled))} into the canvas view`);
  expect(document.activeElement === away, "a thread put back took the focus");
  handle.reset();
  await flush();
  expect(loader.pulls.length === pulls + 1, "a thread on its own world, put back, tells its forms again");
  handle.dispose();
}

// A thread the reader has moved since it last settled is newer than the pull that took its place. Put back, it keeps its
// world, and settles it once the reader lets go. So does one held by a knob.
{
  const {handle, holder, loader, told, rule} = draw("till");
  press(given(holder, rule.names[0]), "ArrowUp");
  await flush();
  const world = loader.pulls.at(-1)?.world;
  handle.reset();
  await pause();
  expect(world && JSON.stringify(loader.pulls.at(-1)?.world) === JSON.stringify(world), "a thread moved a moment ago, put back, lost its world");
  expect(told.settled.length === 1 && told.settled[0]?.[rule.names[0]] === world?.[rule.names[0]],
    `a thread moved a moment ago, put back, settled ${JSON.stringify(told.settled)}`);
  // Settled again, the same pull is taken over by another claim's: now it goes back.
  handle.reset();
  await flush();
  expect(loader.pulls.at(-1)?.world === null, "a thread that settled its pull, put back, keeps it");
  handle.dispose();
}

// ---------------------------------------------------------------- What the canvas view saves, in the order asked

// A server that sends a view back as the desk does, with its names in an order of its own: here, the other way round.
const reordered = v => v && typeof v === "object" && !Array.isArray(v) ?
  Object.fromEntries(Object.entries(v).reverse().map(([k, x]) => [k, reordered(x)])) : v;

// A page as the desk draws one. Each claim's thread is drawn from the canvas view, and settles its pull as the desk's
// settle does. The writes go as the desk sends them: one at a time, with a view the page settles itself waiting for the
// write in flight, the newest only. The canvas answers a write when the test lets it, and the page draws the answer as
// the desk draws it. A figure's rerun settles into the same view. With order, the canvas keeps each view with its names
// in its own order, as the desk does.
function desk(names, view = {}, {auto = false, order = false} = {}) {
  const settling = settles(), queued = [], flying = [];
  const server = {view, at:"the answer to turn 1"};
  let writing = false, shown = view, at = server.at, threads = [], redraws = 0, figure = null, sent = 0, failing = false;
  const mine = name => k => k.check === 0 && k.claim === cases[name].claim.id;
  // The canvas answers a write when the test lets it, or at once, as at normal speed, where auto. inspect is the view a
  // view write asks for, or undefined for another write, as the setup panel's, which leaves the view as it is. where is
  // the page or turn a write moves the page to: there the desk clears what is inspected, as it does on another page,
  // another turn or another inquiry.
  // A write that fails, as with a server error, leaves the canvas as it was: the page reads it again and draws what it
  // holds, as the desk's writes do.
  function send(inspect, asked, where) {
    writing = true;
    sent++;
    flying.push(() => {
      const failed = failing;
      failing = false;
      if (failed) settling.fail?.(asked);
      else {
        if (where !== undefined && where !== server.at) { server.at = where; server.view = {}; }
        if (inspect !== undefined) server.view = order ? reordered(inspect) : inspect;
        settling.answer(asked);
      }
      render(server.view, server.at);
      settling.done(asked);
      writing = false;
      queued.shift()?.();
    });
    if (auto) queueMicrotask(() => flying.shift()?.());
  }
  function settleView(inspect, thread = null) {
    const asked = settling.ask(inspect, thread, writing);
    if (!writing) return send(inspect, asked);
    const older = queued.findIndex(run => run.settle);
    if (older >= 0) queued.splice(older, 1);
    queued.push(Object.assign(() => settling.next() === asked ? send(inspect, asked) : queued.shift()?.(), {settle:true}));
  }
  function drawPage() {
    for (const {drawn} of threads) { drawn.holder.connected = false; drawn.handle.dispose(); }
    settling.redrawn();
    threads = names.map(name => {
      const ours = mine(name), entry = {name, ours};
      entry.drawn = draw(name, {saved:ours(shown) ? shown.fixed : null, settle:fixed => {
        if (!fixed && !ours(settling.will(shown))) return null;
        return settleView(fixed ? {check:0, claim:cases[name].claim.id, fixed} : {}, entry.thread);
      }});
      entry.thread = entry.drawn.handle;
      return entry;
    });
    figure = shown.element === 0 ? shown.fixed : null;
  }
  function render(now, where) {
    const old = shown, moved = where !== at;
    shown = now;
    at = where;
    settling.shows(where);
    const own = settling.own(old, now), lost = settling.lost?.() ?? false;
    if ((moved || JSON.stringify(old) !== JSON.stringify(now)) && !own || lost) {
      // As the desk does: a thread with a change not yet settled settles it first, unless the page moves elsewhere.
      if (!moved) for (const {thread} of threads) thread.flush?.();
      redraws++;
      return drawPage();
    }
    if (own) settling.others(threads, now);
  }
  settling.shows(at);
  drawPage();
  return {
    server, get threads() { return threads; }, get redraws() { return redraws; }, get figure() { return figure; },
    // How many writes the page has sent.
    get sent() { return sent; },
    // The canvas answers the write in flight.
    async answer() { flying.shift()?.(); await flush(); },
    // The write in flight fails, as with a server error.
    async fail() { failing = true; flying.shift()?.(); await flush(); },
    // Another tab's write saved this view, and the page reads it, as the desk's watch does.
    async elsewhere(inspect) { server.view = inspect; render(server.view, server.at); await flush(); },
    // A figure's rerun on the page settles into the canvas view.
    explore(fixed) { figure = fixed; settleView({element:0, fixed}); },
    // Another write, as the setup panel's, goes while nothing else is in flight.
    write() { if (!writing) send(undefined, null); },
    // The reader moves the page to another page or turn, while nothing else is in flight.
    move(where) { if (!writing) send(undefined, null, where); },
    dispose() { for (const {drawn} of threads) { drawn.holder.connected = false; drawn.handle.dispose(); } },
  };
}
// The world each claim's thread shows, as its forms were told: null for the claim's own.
const shows = entry => entry.drawn.loader.pulls.at(-1)?.world ?? null;
// The world the page's thread for the nth claim shows now. A page drawn again has threads of its own.
const showing = (page, n) => shows(page.threads[n]);
// The page drawn again from the canvas view it saved shows what the page shows: each thread's world, and the figure's rerun.
function agrees(page, label) {
  const view = page.server.view, again = page.threads.map(({name, ours}) => {
    const drawn = draw(name, {saved:ours(view) ? view.fixed : null, settle:null}), world = drawn.loader.pulls.at(-1)?.world ?? null;
    drawn.holder.connected = false;
    drawn.handle.dispose();
    return world;
  });
  const live = page.threads.map(shows);
  expect(JSON.stringify(again) === JSON.stringify(live),
    `${label}: the canvas view saved ${JSON.stringify(view)}, drawn as ${JSON.stringify(again)}, but the page shows ${JSON.stringify(live)}`);
  expect(JSON.stringify(view.element === 0 ? view.fixed : null) === JSON.stringify(page.figure),
    `${label}: the canvas view saved ${JSON.stringify(view)}, but the figure shows the rerun ${JSON.stringify(page.figure)}`);
  // A thread offers Reset while it shows a pull, and only then: the way back is there wherever the view keeps a pull.
  const offered = page.threads.map(entry => !!find(entry.drawn.holder, "Reset"));
  expect(JSON.stringify(offered) === JSON.stringify(live.map(world => world !== null)),
    `${label}: the threads offer Reset as ${JSON.stringify(offered)}, but show ${JSON.stringify(live)}`);
}
const knobOf = (entry, n = 0) => given(entry.drawn.holder, cases[entry.name].checks[0].details.shows.rule.names[n]);
const same_ = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const views = n => n === 1 ? "1 view" : `${n} views`;

// Each sequence runs on a page of its own, side by side.
await Promise.all([
  // One pull, answered, then another claim's: the first thread goes back once the second's pull takes its place.
  async () => {
    const page = desk(["till", "bill"]), [a, b] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    await page.answer();
    press(knobOf(b), "ArrowUp");
    await pause();
    const want = shows(b);
    await page.answer();
    agrees(page, "a pull after another's answer");
    expect(showing(page, 0) === null && same_(showing(page, 1), want),
      `a pull after another's answer left ${JSON.stringify([showing(page, 0), showing(page, 1)])}`);
    expect(page.redraws === 0, "a pull after another's answer drew the page again");
    page.dispose();
  },
  // A pull, then Reset before the pull is answered: the canvas view ends empty, as the thread shows.
  async () => {
    const page = desk(["till", "bill"]), [a] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    find(a.drawn.holder, "Reset").click();
    await flush();
    await page.answer();
    await page.answer();
    agrees(page, "a pull reset before it was answered");
    expect(showing(page, 0) === null, "a pull reset before it was answered came back");
    expect(page.redraws === 0, "a pull reset before it was answered drew the page again");
    page.dispose();
  },
  // A pull asked for while the page moves to another turn belongs to the turn it was asked on. The desk clears what is
  // inspected on the turn the page moves to, and the pull never goes out there.
  async () => {
    const page = desk(["till", "bill"]), [a] = page.threads;
    page.move("the answer to turn 2");
    press(knobOf(a), "ArrowUp");
    await pause();
    await page.answer();
    await page.answer();
    expect(same_(page.server.view, {}),
      `a pull asked for while the page moved to another turn went out there: ${JSON.stringify(page.server.view)}`);
    page.dispose();
  },
  // Reset of a saved pull, then a new pull before Reset is answered: the canvas view ends at the new pull.
  async () => {
    const {names} = cases.till.checks[0].details.shows.rule;
    const pulled = {check:0, claim:cases.till.claim.id, fixed:{[names[0]]:cases.till.claim.domain[names[0]].high}};
    const page = desk(["till", "bill"], pulled), [a] = page.threads;
    find(a.drawn.holder, "Reset").click();
    await flush();
    press(knobOf(a, 1), "ArrowUp");
    await pause();
    const want = shows(a);
    await page.answer();
    await page.answer();
    agrees(page, "a pull made before Reset was answered");
    expect(want && same_(showing(page, 0), want),
      `a pull made before Reset was answered shows ${JSON.stringify(showing(page, 0))}, not ${JSON.stringify(want)}`);
    expect(page.redraws === 0, "a pull made before Reset was answered drew the page again");
    page.dispose();
  },
  // Two pulls of one thread before the first is answered: the canvas view ends at the second, and the page stays.
  async () => {
    const page = desk(["till", "bill"]), [a] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    press(knobOf(a), "ArrowUp");
    await pause();
    const want = shows(a);
    await page.answer();
    await page.answer();
    agrees(page, "a second pull before the first was answered");
    expect(same_(showing(page, 0), want),
      `a second pull before the first was answered shows ${JSON.stringify(showing(page, 0))}, not ${JSON.stringify(want)}`);
    expect(page.redraws === 0, "a second pull before the first was answered drew the page again, and every form lost what the reader did");
    page.dispose();
  },
  // A pull begun on another claim while the first claim's pull is in flight: the answer leaves it be, and it settles.
  async () => {
    const page = desk(["till", "bill"]), [a, b] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    press(knobOf(b), "ArrowUp");
    await flush();
    const want = shows(b);
    await page.answer();
    expect(same_(showing(page, 1), want),
      `a pull begun on another claim while a pull was in flight was put back to ${JSON.stringify(showing(page, 1))}`);
    await pause();
    await page.answer();
    agrees(page, "a pull begun on another claim while a pull was in flight");
    expect(showing(page, 0) === null && same_(showing(page, 1), want),
      `a pull begun on another claim while a pull was in flight left ${JSON.stringify([showing(page, 0), showing(page, 1)])}`);
    expect(page.redraws === 0, "a pull begun on another claim while a pull was in flight drew the page again");
    page.dispose();
  },
  // Another claim's pull, settled while the first claim's pull is in flight: it waits, and goes next.
  async () => {
    const page = desk(["till", "bill"]), [a, b] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    press(knobOf(b), "ArrowUp");
    await pause();
    const want = shows(b);
    await page.answer();
    await page.answer();
    agrees(page, "another claim's pull settled while a pull was in flight");
    expect(showing(page, 0) === null && same_(showing(page, 1), want),
      `another claim's pull settled while a pull was in flight left ${JSON.stringify([showing(page, 0), showing(page, 1)])}`);
    expect(page.redraws === 0, "another claim's pull settled while a pull was in flight drew the page again");
    page.dispose();
  },
  // A pull settled while another write is in flight, as the setup panel's: it waits, and goes once that one is answered.
  async () => {
    const page = desk(["till", "bill"]), [a] = page.threads;
    page.write();
    press(knobOf(a), "ArrowUp");
    await pause();
    const want = shows(a);
    await page.answer();
    await page.answer();
    agrees(page, "a pull settled while another write was in flight");
    expect(want && same_(showing(page, 0), want) && page.server.view.claim === cases.till.claim.id,
      `a pull settled while another write was in flight left the view ${JSON.stringify(page.server.view)}`);
    expect(page.redraws === 0, "a pull settled while another write was in flight drew the page again");
    page.dispose();
  },
  // Two claims pulled 57 ms apart, each answered at once: the first's answer leaves the second's pull be, and both settle.
  async () => {
    const page = desk(["till", "bill"], {}, {auto:true}), [a, b] = page.threads;
    press(knobOf(a), "ArrowUp");
    await new Promise(resolve => setTimeout(resolve, 57));
    press(knobOf(b), "ArrowUp");
    await flush();
    const want = shows(b);
    await pause();
    await pause();
    agrees(page, "two claims pulled 57 ms apart");
    expect(want && showing(page, 0) === null && same_(showing(page, 1), want) && page.server.view.claim === cases.bill.claim.id,
      `two claims pulled 57 ms apart left ${JSON.stringify([showing(page, 0), showing(page, 1)])}, and the view ${JSON.stringify(page.server.view)}`);
    expect(page.redraws === 0, "two claims pulled 57 ms apart drew the page again");
    page.dispose();
  },
  // Reset of a saved pull, slowed, and two keys 0.8 s on, before its answer and before the new pull settles: the answer
  // leaves the new pull be, and it settles.
  async () => {
    const {names} = cases.till.checks[0].details.shows.rule;
    const pulled = {check:0, claim:cases.till.claim.id, fixed:{[names[0]]:cases.till.claim.domain[names[0]].high}};
    const page = desk(["till", "bill"], pulled), [a] = page.threads;
    find(a.drawn.holder, "Reset").click();
    await flush();
    await new Promise(resolve => setTimeout(resolve, 800));
    press(knobOf(a, 1), "ArrowUp", 2);
    await flush();
    const want = shows(a);
    await page.answer();
    expect(want && same_(showing(page, 0), want), `a pull made after a slowed Reset was put back by its answer to ${JSON.stringify(showing(page, 0))}`);
    await pause();
    await page.answer();
    agrees(page, "a pull made after a slowed Reset");
    expect(want && same_(showing(page, 0), want), `a pull made after a slowed Reset shows ${JSON.stringify(showing(page, 0))}, not ${JSON.stringify(want)}`);
    expect(page.redraws === 0, "a pull made after a slowed Reset drew the page again");
    page.dispose();
  },
  // A figure's rerun settled while a claim's pull is in flight: it waits, goes next, and the figure is drawn from it.
  async () => {
    const page = desk(["till", "bill"]), [a] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    page.explore({x:2});
    await page.answer();
    await page.answer();
    agrees(page, "a figure's rerun settled while a claim's pull was in flight");
    expect(same_(page.figure, {x:2}), `a figure's rerun settled while a claim's pull was in flight was lost: ${JSON.stringify(page.figure)}`);
    page.dispose();
  },
  // A pull made while an earlier write is out, as a figure's rerun, whose answer draws the page again before the pull has
  // settled: the pull settles first and goes next, so it is not lost with the thread drawn anew.
  async () => {
    const page = desk(["till", "bill"]), [a] = page.threads;
    page.explore({x:1});
    press(knobOf(a), "ArrowUp");
    await flush();
    const want = shows(a);
    await page.answer();
    await pause();
    await page.answer();
    agrees(page, "a pull made while a figure's rerun was out, drawn again before it settled");
    expect(want && same_(showing(page, 0), want), "a pull made while a figure's rerun was out, drawn again before it settled, " +
      `shows ${JSON.stringify(showing(page, 0))}, not ${JSON.stringify(want)}`);
    page.dispose();
  },
  // A figure's rerun that waits, taken over by a newer pull as the newest goes, goes no more. Once the pull is answered
  // the page draws the figure again from the canvas view, so it shows no rerun the view never saved.
  async () => {
    const page = desk(["till", "bill"]), [a] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    page.explore({x:3});
    press(knobOf(a), "ArrowUp");
    await pause();
    await page.answer();
    await page.answer();
    agrees(page, "a figure's rerun taken over by a newer pull");
    page.dispose();
  },
  // B1. The desk sends a pull back with its names in an order of its own. A page drawn from it takes it for the pull on
  // show, however its names come: drawn again for a view another tab saved, it writes nothing.
  async () => {
    const first = desk(["till", "bill"], {}, {order:true});
    press(knobOf(first.threads[0]), "ArrowUp");
    await pause();
    await first.answer();
    first.dispose();
    const page = desk(["till", "bill"], first.server.view, {order:true}), other = desk(["till", "bill"], first.server.view, {order:true});
    press(knobOf(other.threads[0]), "ArrowUp");
    await pause();
    await other.answer();
    other.dispose();
    await page.elsewhere(other.server.view);
    for (let k = 0; k < 4; k++) await page.answer();
    expect(page.sent === 0, `two tabs: a page drawn from a saved pull wrote ${views(page.sent)} when another tab's was read`);
    agrees(page, "two tabs: a page drawn from a saved pull, drawn again for another tab's");
    page.dispose();
  },
  // B1. The same page, drawn from the saved pull, where the reader picks a figure's case: that view goes, alone, and stays.
  async () => {
    const first = desk(["till", "bill"], {}, {order:true});
    press(knobOf(first.threads[0]), "ArrowUp");
    await pause();
    await first.answer();
    first.dispose();
    const page = desk(["till", "bill"], first.server.view, {order:true});
    page.explore({x:1});
    for (let k = 0; k < 4; k++) await page.answer();
    expect(page.sent === 1 && page.server.view.element === 0 && same_(page.server.view.fixed, {x:1}),
      `a figure's case picked on a page drawn from a saved pull wrote ${views(page.sent)}, and the view ends as ${JSON.stringify(page.server.view)}`);
    agrees(page, "a figure's case picked on a page drawn from a saved pull");
    page.dispose();
  },
  // B1. A pull the server fails, with a newer one waiting: the page is drawn from the pull it holds, and the newer pull goes
  // next. Drawn again for its answer, the page writes nothing more.
  async () => {
    const page = desk(["till", "bill"], {}, {order:true}), [a] = page.threads;
    press(knobOf(a), "ArrowUp");
    await pause();
    await page.answer();
    press(knobOf(a), "ArrowUp");
    await pause();
    press(knobOf(page.threads[0]), "ArrowUp");
    await pause();
    const want = showing(page, 0);
    await page.fail();
    for (let k = 0; k < 4; k++) await page.answer();
    expect(page.sent === 3, `a failed pull with a newer one waiting: the page wrote ${views(page.sent)}, not 3`);
    agrees(page, "a failed pull with a newer one waiting");
    expect(want && same_(showing(page, 0), want), `a failed pull with a newer one waiting ends at ${JSON.stringify(showing(page, 0))}, not ${JSON.stringify(want)}`);
    page.dispose();
  },
  // B1. A thread drawn from the saved pull, moved and moved back to it before it settles, writes nothing: that pull is
  // the one saved, however its names come.
  async () => {
    const first = desk(["till", "bill"], {}, {order:true});
    press(knobOf(first.threads[0]), "ArrowUp");
    await pause();
    await first.answer();
    first.dispose();
    const page = desk(["till", "bill"], first.server.view, {order:true}), [a] = page.threads, was = showing(page, 0);
    press(knobOf(a), "ArrowUp");
    press(knobOf(a), "ArrowDown");
    await pause();
    await page.answer();
    expect(page.sent === 0, `a thread drawn from a saved pull, moved back to it, wrote ${views(page.sent)}`);
    expect(!same_(was, null) && same_(showing(page, 0), was),
      `a thread drawn from a saved pull, moved back to it, shows ${JSON.stringify(showing(page, 0))}, not ${JSON.stringify(was)}`);
    agrees(page, "a thread drawn from a saved pull, moved back to it");
    page.dispose();
  },
  // B1. A thread drawn from the saved pull goes back to its claim's world once another claim's pull takes its place.
  async () => {
    const first = desk(["till", "bill"], {}, {order:true});
    press(knobOf(first.threads[0]), "ArrowUp");
    await pause();
    await first.answer();
    first.dispose();
    const page = desk(["till", "bill"], first.server.view, {order:true});
    press(knobOf(page.threads[1]), "ArrowUp");
    await pause();
    await page.answer();
    agrees(page, "a thread drawn from a saved pull, put back for another claim's");
    expect(showing(page, 0) === null, `a thread drawn from a saved pull, put back for another claim's, still shows ${JSON.stringify(showing(page, 0))}`);
    page.dispose();
  },
].map(sequence => sequence()));

// A pull settles before the pause that waits for it ends, even where the timers run late: an earlier pause comes due
// first, and the page is busy past them all.
{
  const page = desk(["till", "bill"]), [a] = page.threads, earlier = pause();
  await new Promise(resolve => setTimeout(resolve, 100));
  press(knobOf(a), "ArrowUp");
  const settled = pause();
  for (const end = Date.now() + 1100; Date.now() < end;);
  await settled;
  await page.answer();
  agrees(page, "a pull while the timers ran late");
  expect(page.server.view.claim === cases.till.claim.id, `a pull while the timers ran late left the view ${JSON.stringify(page.server.view)}`);
  await earlier;
  page.dispose();
}

// A view asked for before the page was drawn again is not on show, and one waiting when the page shows another inquiry,
// page or turn never goes. One waiting while the page stays where it was asked goes next.
{
  const views = settles(), pull = {check:0, claim:"till", fixed:{x:1}};
  const asked = views.ask(pull, null, false);
  views.redrawn();
  views.answer(asked);
  expect(!views.own({}, pull), "a pull asked for before the page was drawn again is taken as on show");
  views.done(asked);
  views.shows("turn 1");
  const first = views.ask(pull, null, false);
  views.ask({}, null, true);
  views.shows("turn 2");
  views.done(first);
  expect(views.next() === null, "a view asked for on another turn goes once the write in flight is done");
  expect(views.will(pull) === pull, "a view dropped with its turn is taken as what the canvas view will hold");
  const kept = views.ask(pull, null, true);
  views.shows("turn 2");
  expect(views.next() === kept, "a view asked for on the turn the page still shows was dropped");
  // A write that waits for the one in flight, as a Keep, carries the view of the page it was asked on. Once the page shows
  // another turn it goes without that view, which would land on that turn or be refused there, and still keeps its rerun.
  const rerun = {turn:0, check:0, claim:"till", fixed:{x:1}};
  const moved = views.later({kept:rerun, layout:{inspect:pull}});
  views.shows("turn 3");
  expect(same_(moved(), {kept:rerun}), `a Keep that waited while the page moved to another turn sent ${JSON.stringify(moved())}`);
  const stayed = views.later({kept:rerun, layout:{inspect:pull}});
  views.shows("turn 3");
  expect(same_(stayed(), {kept:rerun, layout:{inspect:pull}}),
    `a Keep that waited while the page stayed on its turn sent ${JSON.stringify(stayed())}`);
}

// A view that goes at once takes the place of one still waiting, which never goes after it: a write that ended without
// sending what waited, as a refused import did, leaves nothing to go out of turn.
{
  const views = settles(), pull = x => ({check:0, claim:"till", fixed:{x}});
  views.ask(pull(1), null, true);
  views.ask(pull(2), null, false);
  expect(views.next() === null, "a view still waiting goes after a newer one that went at once");
}

// ---------------------------------------------------------------- What the page reads out

// What a thread's status says is read out where the reader works, when it changes. A claim the page puts back, for
// another claim's pull, changes its words quietly.
{
  fire("pointerup", null);
  await flush();
  const page = desk(["till", "bill"]), [a, b] = page.threads;
  const status = entry => entry.drawn.holder.querySelector(".rerun-status");
  const heardA = listen(status(a)), heardB = listen(status(b));
  fire("keydown", knobOf(a));
  press(knobOf(a), "ArrowUp");
  await pause();
  await page.answer();
  expect(heardA.length === 1 && !heardB.length, `a pull read out ${JSON.stringify(heardA)}, and the other claim's status ${JSON.stringify(heardB)}`);
  fire("keydown", knobOf(b));
  press(knobOf(b), "ArrowUp");
  await pause();
  await page.answer();
  expect(showing(page, 0) === null && status(a).textContent.includes("Drag a value"), "another claim's pull left the first claim pulled");
  expect(heardA.length === 1, `the claim put back for another claim's pull read out ${JSON.stringify(heardA.slice(1))}`);
  expect(heardB.length === 1, `the claim pulled by the keyboard read out ${JSON.stringify(heardB)}`);
  page.dispose();
}

// A drag is read out once, when it lets go, as its words stand then.
{
  const {handle, holder, loader, rule} = draw("till");
  const chart = loader.seen.at(-1).chart, result = rule.result, status = holder.querySelector(".rerun-status"), heard = listen(status);
  const knob = holder.querySelector(`.thread-knob[data-name="${result}"]`);
  fire("pointerdown", knob);
  knob.listeners.pointerdown[0]({button:0, pointerId:9, preventDefault() {}});
  for (const target of [1.5, 2, 2.5]) {
    const p = chart.at(result, target);
    knob.listeners.pointermove[0]({pointerId:9, clientX:p.x, clientY:p.y});
    await flush();
  }
  expect(!heard.length, `a drag was read out at its steps: ${JSON.stringify(heard)}`);
  knob.listeners.pointerup[0]({pointerId:9});
  fire("pointerup", knob);
  await flush();
  expect(heard.length === 1 && heard[0] === status.textContent && status.textContent.includes("Pulled"),
    `a drag let go read out ${JSON.stringify(heard)}, with the status at ${JSON.stringify(status.textContent)}`);
  handle.dispose();
}

// ---------------------------------------------------------------- Names every object has

// A quantity may be named as every object's own members are, such as toString. With no units, the thread says what it
// says for any other name, a pull of one quantity moves that one alone, and a rule that cannot be turned for one does
// not turn for it.
for (const swap of [{seconds_to_serve:"toString", minutes_between_customers:"valueOf", average_wait:"constructor"},
                    {seconds_to_serve:"hasOwnProperty", minutes_between_customers:"constructor", average_wait:"toString"}]) {
  const rename = value => typeof value === "string" ? (Object.hasOwn(swap, value) ? swap[value] : value) :
    Array.isArray(value) ? value.map(rename) : value && typeof value === "object" ?
      Object.fromEntries(Object.entries(value).map(([k, v]) => [Object.hasOwn(swap, k) ? swap[k] : k, rename(v)])) : value;
  const named = Object.values(swap).join(" "), label = `named ${named}:`;
  const said = holder => holder.textContent + " " + [...holder.descendants()].map(node =>
    [node.getAttribute("aria-label"), node.getAttribute("aria-valuetext"), node.ariaLabel, node.title].filter(Boolean).join(" ")).join(" ");
  const odd = /function|native code/;
  for (const turned of [true, false]) {
    const name = `${named}${turned ? "" : " unturned"}`, renamed = rename(cases.till), rule = renamed.checks[0].details.shows.rule;
    const [first, second] = rule.names;
    if (!turned) delete rule.gives[second];
    cases[name] = {...renamed, claim:{...renamed.claim, id:name, units:{}}};
    const {handle, holder, loader} = draw(name);
    if (!handle) { failures.push(`${label} no thread was drawn`); delete cases[name]; continue; }
    expect(!odd.test(said(holder)), `${label} the thread shows a function: ${said(holder).match(/.{0,40}(function|native code).{0,30}/)?.[0]}`);
    expect(!holder.querySelectorAll(".moved").length, `${label} a value not moved is marked moved`);
    const chart = loader.seen.at(-1).chart;
    if (turned) press(given(holder, second), "ArrowUp");
    else {
      // The result dragged: the rule cannot be turned for the second, so the first moves.
      const knob = holder.querySelector(`.thread-knob[data-name="${rule.result}"]`), p = chart.at(rule.result, 2);
      knob.listeners.pointerdown[0]({button:0, pointerId:11, preventDefault() {}});
      knob.listeners.pointermove[0]({pointerId:11, clientX:p.x, clientY:p.y});
      await flush();
      knob.listeners.pointerup[0]({pointerId:11});
    }
    await flush();
    const world = chart.world, moved = turned ? second : first, kept = turned ? first : second;
    expect(Object.values(world).length === 3 && Object.values(world).every(Number.isFinite), `${label} a pull gives the world ${JSON.stringify(world)}`);
    expect(world[kept] === cases[name].claim.domain[kept].best && world[moved] !== cases[name].claim.domain[moved].best,
      `${label} a pull ${turned ? "of " + second : "of the result"} moved ${JSON.stringify(loader.pulls.at(-1)?.world)}`);
    expect(![given(holder, kept), holder.querySelector(`.thread-knob[data-name="${kept}"]`)].some(node => node?.classes().includes("moved")),
      `${label} ${kept}, not moved, is marked moved`);
    expect(!odd.test(said(holder)), `${label} the pulled thread shows a function: ${said(holder).match(/.{0,40}(function|native code).{0,30}/)?.[0]}`);
    handle.dispose();
    delete cases[name];
  }
}

// ---------------------------------------------------------------- What the keyboard reaches under the figure

// Where the figure stays at the top of the page, a control the keyboard reaches under it is scrolled out below it.
{
  const notes = () => (windowListeners.pointerdown ?? []).length + (windowListeners.keydown ?? []).length, before = notes();
  const {handle, holder} = draw("till");
  const page = new Element("div"), figure = holder.querySelector("figure"), scrolled = [];
  page.append(holder);
  page.scrollHeight = 3000;
  page.clientHeight = 900;
  page.scrollBy = ({top}) => scrolled.push(top);
  globalThis.getComputedStyle = node => ({overflowY:node === page ? "auto" : "visible"});
  figure.getBoundingClientRect = () => ({top:0, bottom:410, left:0, right:640});
  const control = (top, inside = false) => {
    const node = new Element("button");
    (inside ? figure : holder).append(node);
    node.getBoundingClientRect = () => ({top, bottom:top + 30, left:20, right:120});
    return node;
  };
  const reach = node => {
    node.focus();
    for (const fn of holder.listeners.focusin ?? []) fn({type:"focusin", target:node});
    runFrames();
  };
  reach(control(200));
  expect(JSON.stringify(scrolled) === "[-222]", `a control under the figure was scrolled by ${JSON.stringify(scrolled)}`);
  const once = scrolled.length;
  reach(control(500));
  reach(control(100, true));
  expect(scrolled.length === once, `a control in sight, or in the figure, was scrolled: ${JSON.stringify(scrolled.slice(once))}`);
  // A pointer press focuses a control where the pointer is, so the page leaves it there: a scroll would take it from under
  // the pointer. Tab to the same control scrolls it clear, as before. A press during the frame the scroll waits for holds
  // that scroll back too.
  const note = (type, target) => { for (const fn of windowListeners[type] ?? []) fn({type, target, key:"Tab"}); };
  const pressedOn = control(200), at = scrolled.length;
  note("pointerdown", pressedOn);
  reach(pressedOn);
  expect(scrolled.length === at, `a control a pointer press focused under the figure was scrolled by ${JSON.stringify(scrolled.slice(at))}`);
  note("keydown", pressedOn);
  reach(pressedOn);
  expect(JSON.stringify(scrolled.slice(at)) === "[-222]", `Tab to a control under the figure scrolled it by ${JSON.stringify(scrolled.slice(at))}`);
  const tabbed = control(200), then = scrolled.length;
  tabbed.focus();
  for (const fn of holder.listeners.focusin ?? []) fn({type:"focusin", target:tabbed});
  note("pointerdown", tabbed);
  runFrames();
  expect(scrolled.length === then, `a press in the frame before the scroll was followed by a scroll of ${JSON.stringify(scrolled.slice(then))}`);
  note("keydown", tabbed);
  delete globalThis.getComputedStyle;
  handle.dispose();
  expect(notes() === before, `the thread left ${notes() - before} of its listeners for presses and keys after it was disposed`);
}

// ---------------------------------------------------------------- Names over the scales

// Each scale's name stands over its upper end and meets no other name, no value's label and no scale, at every width from
// a phone's to a wide page's. In the cafe's rule, as a solver returned it on the desk, the scales end at heights of their
// own, so one name's second row is another's first.
{
  const titled = {...cases, ...JSON.parse(readFileSync(new URL("./fixtures/thread_titles.json", import.meta.url), "utf8"))};
  let wide = 640;
  Object.defineProperty(Element.prototype, "clientWidth", {configurable:true,
    get() { return this.classes?.().includes("thread-frame") ? wide : undefined; }});
  const words = node => node.childNodes.filter(n => n.nodeType === 3).map(n => n.textContent).join("");
  const box = (node, each, rise, drop) => {
    const x = +node.getAttribute("x"), y = +node.getAttribute("y"), anchor = node.getAttribute("text-anchor") ?? "start";
    const w = words(node).length * each + 2, x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
    return {x0, x1:x0 + w, y0:y - rise, y1:y + drop};
  };
  const meet = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  for (const [name, {claim, checks, model}] of Object.entries(titled)) {
    for (wide of [300, 343, 375, 440, 519, 520, 600, 655, 720]) {
      const holder = new Element("div");
      holder.connected = true;
      const handle = drawThread({holder, context:{claim, checks, model}, forms:null, add, button, icon, key:"titles-" + name});
      if (!handle) continue;
      const small = wide < 520, texts = holder.querySelectorAll("text");
      const names = texts.filter(n => n.classes().includes("thread-name"))
        .map(n => ({text:words(n), whole:n.querySelector("title")?.textContent, box:box(n, small ? 6.4 : 7, 11, 3)}));
      const ticks = texts.filter(n => n.classes().includes("thread-tick")).map(n => ({text:words(n), box:box(n, small ? 6.2 : 6.8, 10, 2)}));
      const lines = (holder.querySelector("path.thread-scale")?.getAttribute("d") ?? "").split("M").filter(Boolean)
        .map(part => part.split("L").map(at => { const [x, y] = at.trim().split(/\s+/).map(Number); return {x, y}; }));
      const met = [];
      names.forEach((one, i) => {
        for (const two of names.slice(i + 1)) if (meet(one.box, two.box)) met.push(`"${one.text}" on "${two.text}"`);
        for (const tick of ticks) if (meet(one.box, tick.box)) met.push(`"${one.text}" on the label "${tick.text}"`);
        if (lines.some(line => line.some((p, k) => k && cuts(line[k - 1], p, one.box)))) met.push(`"${one.text}" on a scale`);
      });
      expect(!met.length, `${name} at ${wide} px: ${met.join("; ")}`);
      // A name with no room gives up its unit, then letters from its end, keeping a part of its own. Its whole name is its
      // title.
      const own = n => n.text === n.whole || n.whole.startsWith(n.text + ", ") ||
        n.text.endsWith("…") && n.text.length >= 4 && n.whole.startsWith(n.text.slice(0, -1));
      expect(names.every(n => n.whole && own(n)),
        `${name} at ${wide} px: a scale's name is not its own: ${names.map(n => `${n.text} (${n.whole})`)}`);
      handle.dispose();
    }
  }
  delete Element.prototype.clientWidth;
}

// ---------------------------------------------------------------- A range very narrow for its size

// Ten in a range near ten thousand million million: past 2 to the 53rd, a count of steps no longer moves. The ticks are
// counted, so the page draws the thread and goes on. Drawn in a process of its own, so that a page that freezes fails.
{
  const {spawnSync} = await import("node:child_process");
  const here = new URL(".", import.meta.url).href;
  const script = `
    const {Element} = await import(${JSON.stringify(here + "dom.mjs")});
    globalThis.matchMedia = () => ({matches:true}); globalThis.innerHeight = 800;
    globalThis.addEventListener = () => {}; globalThis.removeEventListener = () => {}; globalThis.requestAnimationFrame = () => 0;
    const {drawThread} = await import(${JSON.stringify(here + "../milfoil/web/thread.js")});
    const add = (parent, tag, cls = "", text = "") => {
      const node = document.createElement(tag); node.className = cls; node.textContent = text; parent.append(node); return node;
    };
    const domain = {x:{low:1e16, high:1e16 + 10, best:1e16 + 5}, y:{low:0, high:1, best:0.5}};
    const holder = new Element("div");
    const drawn = drawThread({holder, context:{claim:{id:"narrow", statement:"R is small", domain, units:{}}, checks:[],
      model:{formula:"x + y", quantities:domain, result:"r", claim:["<", 1]}}, add, button:(parent, text) => add(parent, "button", "", text),
      icon:() => document.createElement("span"), key:"narrow"});
    console.log(drawn ? "drawn " + holder.querySelectorAll("text").length + " labels" : "no thread");`;
  const run = spawnSync(process.execPath, ["--input-type=module", "-e", script], {timeout:30000, encoding:"utf8"});
  expect(run.status === 0 && /^drawn/.test(run.stdout),
         `a range very narrow for its size froze or broke the page: ${run.error?.code ?? ""} ${run.stdout} ${run.stderr?.slice(0, 300)}`);
}

// ---------------------------------------------------------------- Dragging an end, a kept pull and a saved one

{
  // Pulled to where the quantity next to the result cannot take it inside its range, the next one that can moves instead.
  const {handle, holder, loader, rule, claim} = draw("till");
  const chart = loader.seen.at(-1).chart, result = rule.result, at = chart.order.indexOf(result);
  const [near_, far] = chart.order.filter(n => n !== result).sort((a, b) => Math.abs(chart.order.indexOf(a) - at) - Math.abs(chart.order.indexOf(b) - at));
  const knob = holder.querySelector(`.thread-knob[data-name="${result}"]`), p = chart.at(result, 5.1);
  knob.listeners.pointerdown[0]({button:0, pointerId:3, preventDefault() {}});
  knob.listeners.pointermove[0]({pointerId:3, clientX:p.x, clientY:p.y});
  await flush();
  knob.listeners.pointerup[0]({pointerId:3});
  const world = loader.pulls.at(-1)?.world ?? {};
  expect(far in world && !(near_ in world) && chart.world[near_] === claim.domain[near_].best && Math.abs(world[result] - 5.1) < 0.1,
    `pulling the result past what ${near_} can give moved ${JSON.stringify(world)}`);
  handle.dispose();
}

{
  const {handle, holder, loader, told, rule, claim} = draw("till");
  const chart = loader.seen.at(-1).chart, result = rule.result;
  const knob = holder.querySelector(`.thread-knob[data-name="${result}"]`);
  const target = 1.5, p = chart.at(result, target);
  knob.listeners.pointerdown[0]({button:0, pointerId:7, preventDefault() {}});
  knob.listeners.pointermove[0]({pointerId:7, clientX:p.x, clientY:p.y});
  await flush();
  knob.listeners.pointerup[0]({pointerId:7});
  const world = loader.pulls.at(-1)?.world;
  expect(world && Math.abs(world[result] - target) < 0.05 * target, `dragging the result to ${target} gives ${world?.[result]}`);
  // Letting go settles the pull into the canvas view at once. Keys settle a moment after the last one.
  await flush();
  expect(told.settled.length === 1 && told.settled[0][result] === world[result], `letting go settled ${JSON.stringify(told.settled)}`);
  press(given(holder, result), "ArrowUp");
  await pause();
  expect(told.settled.length === 2 && told.settled[1][result] > world[result], "a key press never settled into the canvas view");
  handle.dispose();

  const kept = {[rule.names[0]]:claim.domain[rule.names[0]].high};
  const again = draw("till", {kept:[kept]});
  const chip = again.holder.querySelector('[data-figure-control="kept-0"]');
  expect(chip, "a kept pull has no chip");
  chip?.click();
  await flush();
  expect(again.loader.pulls.at(-1)?.world?.[rule.names[0]] === kept[rule.names[0]], "a kept pull does not come back");
  again.handle.dispose();

  const saved = draw("till", {saved:kept});
  expect(given(saved.holder, rule.names[0]).classes().includes("moved"), "a saved pull is not drawn as moved");
  expect(saved.loader.seen.at(-1).chart.world[rule.names[0]] === kept[rule.names[0]], "a saved pull is not the world on show");
  saved.handle.dispose();
}

for (const message of failures) console.log(message);
console.log(failures.length + " problems");
process.exitCode = failures.length ? 1 : 0;
