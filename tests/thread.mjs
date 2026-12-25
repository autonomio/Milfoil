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

const {drawThread, ruleOf, cuts, shown, settledHere} = await import("../milfoil/web/thread.js");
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
const flush = () => new Promise(resolve => setTimeout(resolve, 5));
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
  await flush();
  const away = new Element("button");
  holder.append(away);
  away.focus();
  const settled = told.settled.length, pulls = loader.pulls.length;
  handle.reset();
  await new Promise(resolve => setTimeout(resolve, 950));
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
  await new Promise(resolve => setTimeout(resolve, 950));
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
