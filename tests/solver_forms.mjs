// Drives the living-form loader with a tiny form in a small DOM stand-in. The page may only add a solver's glyph and form
// beside its sentence, never change the sentence, and must draw the sentence alone whenever a form is missing or fails.
// Run by tests/test_solvers.py.
import {Element} from "./dom.mjs";

// The sentence counts as read once it is in view. The stand-in shows it when told to.
const watchers = [];
globalThis.IntersectionObserver = class {
  constructor(seen) { this.seen = seen; this.targets = new Set(); watchers.push(this); }
  observe(target) { this.targets.add(target); }
  unobserve(target) { this.targets.delete(target); }
  read(target) { if (this.targets.has(target)) this.seen([{target, isIntersecting: true}]); }
};
document.head = new Element("head");
// Browsers place a node right after another with after(). The stand-in has no such method, so it gets one here.
Element.prototype.after ??= function (...nodes) {
  const parent = this.parentNode;
  let at = parent.childNodes.indexOf(this) + 1;
  for (const node of nodes) {
    node.remove?.();
    node.parentNode = parent;
    parent.childNodes.splice(at++, 0, node);
  }
};
// The window hears where the reader works: a key, the focus or a pointer pressed, and a pointer let go.
const windowListeners = {};
globalThis.addEventListener = (type, fn) => (windowListeners[type] ??= []).push(fn);
const fire = (type, target) => { for (const fn of windowListeners[type] ?? []) fn({type, target}); };
const {SHOWS, fits, solverForms, keepFocus, voice, working} = await import("../milfoil/web/solver-forms.js");
const form = await import("./solver_form.mjs");

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
function add(parent, tag, cls = "", text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
function page() {
  const root = new Element("div");
  root.connected = true;
  return root;
}

const cards = {
  sympy: {asks: "What does it come down to?", library: "SymPy", form: true, style: true},
  z3: {asks: "Can all of this be true at once?", library: "Z3", form: false, style: false},
};
const loads = [];
const forms = solverForms(cards, {load: name => { loads.push(name); return form; }});
const check = {solver: "sympy", status: "supported", details: {says: "It holds.", shows: {runs: 3, runs_held: [1, 0, 1]}}};
const context = {claim: {id: "answer", statement: "It holds"}, checks: [check]};

// A solver with a form: its glyph goes into the sentence, its form right after it, and the words stay.
const first = page();
const sentence = add(first, "p", "", "SymPy · It holds.");
add(first, "p", "", "The next line.");
const made = await forms.attach(sentence, check, context);
expect(sentence.textContent === "SymPy · It holds.", "the glyph changed the words of the sentence");
expect(form.seen.glyphs.length === 1 && form.seen.glyphs[0].sentence === sentence && form.seen.glyphs[0].check === check,
  "glyph is given the sentence and the check");
expect(sentence.querySelector(".glyph")?.dataset.runs === "3", "the glyph reads only what the solver returned");
const place = first.children[1];
expect(place?.className === "solver-form" && place.dataset.solver === "sympy", "the form does not stand after its sentence");
expect(first.children[2]?.textContent === "The next line.", "the form pushed past the line after its sentence");
const given = form.seen.shows[0]?.context;
expect(form.seen.shows.length === 1 && form.seen.shows[0].place === place && given?.claim === context.claim && given?.checks === context.checks,
  "show is given its place, the check and the claim with its checks");
expect(given?.voice === voice, "show is not given the page's voice, for words that speak only where the reader works");
expect(place.querySelectorAll("li").length === 3, "the form drew what the solver returned");
expect(document.head.children.filter(link => link.href === "/solvers/sympy.css").length === 1, "the form's style is not linked once");

// It moves once, when its sentence is read, and answers every pull of its claim's thread while it is on the page.
expect(form.seen.moves === 0, "the form moved before its sentence was read");
for (const watcher of watchers) watcher.read(sentence);
for (const watcher of watchers) watcher.read(sentence);
expect(form.seen.moves === 1, "the form did not move exactly once when its sentence was read");
forms.pull("answer", {wait: 2.5});
expect(form.seen.pulls.length === 1 && form.seen.pulls[0].wait === 2.5, "a pull did not reach the form");
forms.pull("another", {wait: 9});
expect(form.seen.pulls.length === 1, "a pull of another claim's thread reached the form");
forms.pull("answer", undefined);
expect(form.seen.pulls.length === 2 && form.seen.pulls[1] === null, "going back does not reach the form as null");
first.connected = false;
forms.pull("answer", {wait: 3});
expect(form.seen.pulls.length === 2, "a form no longer on the page was pulled");
expect(typeof made?.pull === "function", "attach does not give back what the form returned");

// The same solver again loads nothing new.
const again = page();
await forms.attach(add(again, "p", "", "SymPy · Again."), check, context);
expect(loads.length === 1 && loads[0] === "sympy", "a form was loaded more than once");
expect(document.head.children.length === 1, "a form's style was linked twice");

// Without a form, or with too much in details.shows, the sentence stands alone and nothing is asked for.
for (const [what, other] of [
  ["a solver without a form", {solver: "z3", status: "supported", details: {says: "No exception exists."}}],
  ["a solver the catalog does not know", {solver: "constructor", status: "supported", details: {says: "x"}}],
  ["details.shows over 256 KB", {solver: "sympy", status: "supported", details: {says: "x", shows: {runs: "x".repeat(SHOWS)}}}],
  ["details.shows that is a list", {solver: "sympy", status: "supported", details: {says: "x", shows: [1]}}],
]) {
  const alone = page();
  const line = add(alone, "p", "", "A line.");
  const result = await forms.attach(line, other, context);
  expect(result === null && alone.children.length === 1 && line.children.length === 0, what + " got a form");
}
expect(loads.length === 1, "a form was asked for where the catalog has none");
expect(fits({details: {}}) && fits({details: {shows: {}}}) && !fits({details: {shows: null}}) && !fits({details: {shows: "x"}}),
  "fits misjudges details.shows");
expect(SHOWS === 256 * 1024, "the size limit is not 256 KB");

// A form that cannot load, or fails while it draws, leaves the sentence as it was.
for (const [what, load] of [
  ["a form that cannot load", () => Promise.reject(new Error("gone"))],
  ["a form whose show fails", async () => ({show() { throw new Error("broken"); }})],
  ["a form with a glyph only", async () => ({glyph() {}})],
]) {
  const broken = solverForms({sympy: {form: true}}, {load});
  const alone = page();
  const line = add(alone, "p", "", "SymPy · It holds.");
  const result = await broken.attach(line, check, context);
  expect(result === null && alone.children.length === 1 && line.textContent === "SymPy · It holds.", what + " left more than its sentence");
}

// A form that left the page is let go of once it had a second to be placed. One not placed yet stays.
const realNow = Date.now;
let now = 1000;
Date.now = () => now;
const pulled = [];
const counting = solverForms({sympy: {form: true}}, {load: async () => ({show(place) { return {pull() { pulled.push(place); }}; }})});
const early = page();
early.connected = false;
await counting.attach(add(early, "p", "", "SymPy · Early."), check, context);
now = 1500;
const steady = page();
await counting.attach(add(steady, "p", "", "SymPy · Steady."), check, context);
early.connected = true;
counting.pull("answer", {});
expect(pulled.length === 2, "a form not placed yet was let go of");
early.connected = false;
now = 3000;
await counting.attach(add(steady, "p", "", "SymPy · Later."), check, context);
early.connected = true;
pulled.length = 0;
counting.pull("answer", {});
expect(pulled.length === 2 && !pulled.includes(early.children[1]), "a form that left the page was kept");
Date.now = realNow;

// The thread finds each form's mark for its own claim. Two claims with the same id are told apart by the claim itself.
{
  const marking = solverForms({sympy: {form: true}, z3: {form: true}}, {load: async name => ({show() {
    return name === "z3" ? {pull() {}} : {pull() {}, mark(layer, chart) { layer.push([name, chart]); }};
  }})});
  const claim = {id: "answer"}, twin = {id: "answer"};
  const room = page();
  const own = add(room, "p", "", "SymPy · Own.");
  await marking.attach(own, check, {claim, checks: [check]});
  await marking.attach(add(room, "p", "", "Z3 · Own."), {...check, solver: "z3"}, {claim, checks: [check]});
  await marking.attach(add(room, "p", "", "SymPy · Twin."), check, {claim: twin, checks: [check]});
  const found = marking.marks(claim);
  expect(found.length === 1 && found[0].solver === "sympy" && found[0].sentence === own && found[0].place === room.children[room.children.indexOf(own) + 1],
    "the marks of a claim are not each form's own, with its sentence and place");
  const layer = [];
  found[0].mark(layer, {names: []});
  expect(layer.length === 1 && layer[0][0] === "sympy", "a mark is not drawn by its own form");
  expect(marking.marks("answer").length === 2, "a claim's id does not find the marks of every claim with that id");
  expect(marking.marks({id: "answer"}).length === 0, "another claim object finds this claim's marks");
  room.connected = false;
  expect(marking.marks(claim).length === 0, "a form that left the page still marks the thread");
}

// The thread is told every solver's sentence on its claim, with a form or without, so that a sentence with no mark is
// still a solver's being read.
{
  const listing = solverForms({sympy: {form: true}}, {load: async () => ({show() { return {pull() {}, mark() {}}; }})});
  const claim = {id: "answer"}, room = page();
  const drawn = add(room, "p", "", "SymPy · Drawn."), plain = add(room, "p", "", "Z3 · Plain.");
  await listing.attach(drawn, check, {claim, checks: [check]});
  await listing.attach(plain, {...check, solver: "z3"}, {claim, checks: [check]});
  const said = listing.sentences(claim);
  const formOf = sentence => room.children[room.children.indexOf(sentence) + 1];
  expect(said.length === 2 && said.some(s => s.solver === "sympy" && s.sentence === drawn && s.marks && s.place === formOf(drawn)) &&
    said.some(s => s.solver === "z3" && s.sentence === plain && !s.marks && s.place === null),
    `a claim's sentences are not each solver's, with its form where it has one: ${JSON.stringify(said.map(s => [s.solver, s.marks]))}`);
  expect(listing.marks(claim).length === 1, "a sentence with no form marks the thread");
  expect(listing.sentences({id: "answer"}).length === 0, "another claim object finds this claim's sentences");
  room.connected = false;
  expect(listing.sentences(claim).length === 0, "a sentence that left the page is still listed");
}

// The page is drawn again for a new turn, or for a view that came from elsewhere, and its forms with it. A form's
// control that had the focus gets it back in the same form drawn again, found among two forms of the same solver; where
// that control cannot take it, the form's first named control does. Nothing is taken from where the reader put the
// focus, and a control with no name is left as the page leaves it.
{
  const frames = [], raf = globalThis.requestAnimationFrame;
  globalThis.requestAnimationFrame = fn => frames.push(fn);
  const run = () => frames.splice(0).forEach(fn => fn());
  const room = page(), elsewhere = add(room, "button", "", "Elsewhere");
  const draw = (names, can = () => true) => {
    room.replaceChildren(elsewhere);
    for (const solver of ["sympy", "z3", "sympy"]) {
      const place = add(room, "div", "solver-form");
      place.dataset.solver = solver;
      for (const name of names) {
        const node = add(place, "button", "", name);
        if (name) node.dataset.figureControl = name;
        if (!can(name)) node.focus = () => {};
      }
    }
  };
  const control = (form, name) => room.querySelectorAll(".solver-form")[form].children.find(node => node.textContent === name);
  // The same control, in the second of the two SymPy forms.
  draw(["ring", "now"]);
  control(2, "now").focus();
  let back = keepFocus(room);
  draw(["ring", "now"]);
  back();
  run();
  expect(document.activeElement === control(2, "now"), "a form's control did not get the focus back when its form was drawn again");
  // That control cannot take the focus now: the form's first named control gets it.
  back = keepFocus(room);
  draw(["ring", "now"], name => name !== "now");
  back();
  run();
  expect(document.activeElement === control(2, "ring"), "where its control cannot take the focus, the form's first named control did not get it");
  // The reader put the focus somewhere else before the next frame: it stays there.
  control(2, "ring").focus();
  back = keepFocus(room);
  draw(["ring", "now"]);
  elsewhere.focus();
  back();
  run();
  expect(document.activeElement === elsewhere, "the focus was taken from where the reader put it");
  // A control with no name is not looked for, and the focus does not go to another control in its place.
  draw(["", "ring"]);
  control(0, "").focus();
  const lost = document.activeElement;
  back = keepFocus(room);
  draw(["", "ring"]);
  back();
  run();
  expect(document.activeElement === lost, "a control with no name was looked for in the form drawn again");
  globalThis.requestAnimationFrame = raf;
}

// Live words speak only where the reader works, and only when they change. Elsewhere they change quietly. A press
// elsewhere leaves the focus where it was, but the reader works where they pressed. A drag is read out once, at its end.
{
  const page = new Element("div"), item = add(page, "li"), other = add(page, "li");
  const region = add(item, "p"), knob = add(item, "button"), away = add(other, "button"), copy = add(other, "div"), ring = add(copy, "select");
  const copied = add(copy, "p");
  page.connected = true;
  const heard = [];
  for (const node of [region, copied]) {
    const replace = node.replaceChildren, append = node.append;
    let inside = false;
    node.replaceChildren = function (...nodes) {
      inside = true;
      try { replace.apply(this, nodes); } finally { inside = false; }
      if (this.getAttribute("aria-live") !== "off") heard.push([this === region ? "item" : "copy", this.textContent]);
    };
    node.append = function (...nodes) {
      append.apply(this, nodes);
      if (!inside && this.getAttribute("aria-live") !== "off") heard.push([this === region ? "item" : "copy", this.textContent]);
    };
  }
  const say = voice(region, () => item), sayCopy = voice(copied, () => copy);
  const told = () => JSON.stringify(heard.splice(0));
  fire("focusin", knob);
  expect(working(item) && !working(other), "the focus in an item is not where the reader works");
  // A scope may be a list, as a copy and the sentence before it: the reader works there when in any of them.
  expect(working([other, item]) && !working([other, copy]) && !working([]), "a list of elements is not where the reader works when in one of them");
  say("One");
  expect(told() === '[["item","One"]]' && region.getAttribute("aria-live") === "polite", "words where the reader works were not read out");
  say("One");
  expect(told() === "[]", "words that did not change were read out again");
  fire("focusin", away);
  say("Two");
  expect(region.textContent === "Two" && told() === "[]" && region.getAttribute("aria-live") === "off",
    "words changed where the reader does not work were read out");
  // The focus in the copy, and a press elsewhere, as on the reading's thread: the copy is quiet, and the item's words
  // wait for the press to let go.
  fire("focusin", ring);
  sayCopy("Copied");
  expect(told() === '[["copy","Copied"]]', "the copy the reader works in was not read out");
  fire("pointerdown", knob);
  for (const step of ["Three", "Four", "Five"]) { say(step); sayCopy(step + " copied"); }
  expect(told() === "[]", "a drag was read out at its steps");
  fire("pointerup", knob);
  await new Promise(resolve => setTimeout(resolve, 5));
  expect(told() === '[["item","Five"]]', "a drag was not read out once, as it stands when it lets go, where the reader pressed");
  // A key in the copy, where the focus stayed: the reader works there again.
  fire("keydown", ring);
  sayCopy("Six copied");
  say("Six");
  expect(told() === '[["copy","Six copied"]]', "a key where the focus stayed did not bring the words back there");
}

console.log(failures.length + " problems");
for (const failure of failures) console.log(" - " + failure);
process.exitCode = failures.length ? 1 : 0;
