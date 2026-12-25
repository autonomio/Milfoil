// Drives OpenSpiel's living form with real evidence in a small DOM stand-in. The form may only turn, look up, count, weigh
// and replay what the solver returned: every number it shows must be one the solver returned, your move must bring back the
// answers worked out in advance, and a pull to a number the game was not solved at must draw nothing new.
// Run by tests/test_openspiel.py, with the evidence as JSON on standard input.
import {Element, Text} from "./dom.mjs";

// What the stand-in lacks and the form uses.
Object.defineProperty(Element.prototype, "firstChild", {get() { return this.childNodes[0] ?? null; }});
Object.defineProperty(Element.prototype, "nextElementSibling", {get() {
  const siblings = this.parentNode?.childNodes ?? [];
  return siblings.slice(siblings.indexOf(this) + 1).find(node => node.nodeType === 1) ?? null;
}});
Element.prototype.after = function (...nodes) {
  const parent = this.parentNode;
  let at = parent.childNodes.indexOf(this) + 1;
  for (const node of nodes) {
    node.parentNode?.childNodes.splice(node.parentNode.childNodes.indexOf(node), 1);
    node.parentNode = parent;
    parent.childNodes.splice(at++, 0, node);
  }
};
Element.prototype.dispatchEvent = function (event) {
  for (const listen of this.listeners[event.type] ?? []) listen(event);
  return true;
};
Object.defineProperty(Text.prototype, "data", {get() { return this.textContent; }});
Text.prototype.splitText = function (at) {
  const rest = new Text(this.textContent.slice(at));
  this.textContent = this.textContent.slice(0, at);
  const siblings = this.parentNode.childNodes;
  siblings.splice(siblings.indexOf(this) + 1, 0, rest);
  rest.parentNode = this.parentNode;
  return rest;
};
Text.prototype.before = function (...nodes) {
  const siblings = this.parentNode.childNodes;
  for (const node of nodes) {
    node.parentNode?.childNodes.splice(node.parentNode.childNodes.indexOf(node), 1);
    node.parentNode = this.parentNode;
    siblings.splice(siblings.indexOf(this), 0, node);
  }
};
globalThis.NodeFilter = {SHOW_TEXT: 4};
document.createTreeWalker = root => {
  const texts = [];
  (function walk(node) { for (const child of node.childNodes) child.nodeType === 3 ? texts.push(child) : walk(child); })(root);
  let at = -1;
  return {nextNode: () => texts[++at] ?? null};
};
globalThis.CustomEvent = class { constructor(type) { this.type = type; } };
globalThis.matchMedia = () => ({matches: false});
// Time is the stand-in's to turn: the form's replay waits on these, and so does the page's voice, for a pointer let go.
// A timer cleared is that one alone, as in a browser.
const waiting = [];
let timers = 0;
globalThis.setTimeout = fn => {
  const run = () => fn();
  run.id = ++timers;
  waiting.push(run);
  return run.id;
};
globalThis.clearTimeout = id => {
  const at = waiting.findIndex(run => run.id === id);
  if (at >= 0) waiting.splice(at, 1);
};
const flush = () => { let turns = 0; while (waiting.length && turns++ < 500) waiting.shift()(); return turns; };

// The page's voice listens to the window for where the reader works, and keeps a form's words to the claim's item the
// form stands in. tellWindow says where the reader works now.
const windowListeners = {};
globalThis.addEventListener = (type, fn) => (windowListeners[type] ??= []).push(fn);
globalThis.removeEventListener = (type, fn) => { windowListeners[type] = (windowListeners[type] ?? []).filter(f => f !== fn); };
const tellWindow = (type, target) => { for (const fn of windowListeners[type] ?? []) fn({type, target}); };
Element.prototype.closest = function (selector) {
  for (let node = this; node; node = node.parentNode) if (node.matches?.(selector)) return node;
  return null;
};
// What the page reads out: each write into a live region, named for where it stands, while the region is not kept quiet.
function listen(regions) {
  const heard = [], {replaceChildren, append} = Element.prototype;
  let depth = 0;
  const wrap = write => function (...nodes) {
    depth++;
    try { write.apply(this, nodes); } finally { depth--; }
    if (depth) return;
    for (let node = this; node; node = node.parentNode) {
      if (!regions.has(node)) continue;
      if (node.getAttribute("aria-live") !== "off") heard.push(regions.get(node));
      return;
    }
  };
  Element.prototype.replaceChildren = wrap(replaceChildren);
  Element.prototype.append = wrap(append);
  return {told: () => heard.splice(0).join(", "), done: () => Object.assign(Element.prototype, {replaceChildren, append})};
}
// A page with a claim's item for the reading, another claim's item, and the record, where the page draws a copy.
function room() {
  const page = new Element("div"), item = new Element("li"), elsewhere = new Element("li"), record = new Element("div");
  page.connected = true;
  page.append(item, elsewhere, record);
  const reading = new Element("div"), knob = new Element("button"), away = new Element("button"), copied = new Element("div");
  item.append(reading, knob);
  elsewhere.append(away);
  record.append(copied);
  return {item, record, reading, knob, away, copied};
}
const {voice} = await import("../milfoil/web/solver-forms.js");

const {glyph, show, number, percent} = await import("../milfoil/web/solvers/openspiel.js");
const evidence = JSON.parse(await new Promise(done => {
  let text = "";
  process.stdin.on("data", part => text += part).on("end", () => done(text));
}));

const numbers = text => (text.match(/-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?/g) ?? []);
// Every piece of text on the form, one text at a time, as a reader sees them apart.
const texts = node => node.childNodes.flatMap(child => child.nodeType === 3 ? [child.textContent] : texts(child));
const failures = [];
const expect = (ok, message) => ok || failures.push(message);
// Numbers as the form writes them, from every number the solver returned: as the sentence writes them, which
// tests/test_openspiel.py holds to the desk's own writer, and shares as the sentence writes them too.
const written = number;
function returned(value, found = new Set()) {
  if (typeof value === "number") {
    for (const n of numbers(written(value))) found.add(n);
    if (value >= 0 && value <= 1) for (const n of numbers(percent(value))) found.add(n);
  } else if (typeof value === "string") for (const n of numbers(value)) found.add(n);
  else if (value && typeof value === "object") for (const item of Object.values(value)) returned(item, found);
  return found;
}
const bars = root => root.querySelectorAll(".os-bar").map(bar => bar.parentNode.dataset.side + ":" +
  bar.children.map(part => part.hidden ? 0 : Number(part.style.flexGrow).toFixed(4)).join("/"));
// How a way to settle is drawn: where play never comes there is nothing to draw, unless the way rests on a threat made there.
const drawn = place => place.play.map((p, s) => place.reach?.[s] < 1e-4 && !(place.threats ?? []).some(t => t.set === s) ? null : p);
// A cell of plans, one per side, as shares at every place.
function cell(shows, chosen) {
  const play = shows.sets.map(set => set.moves.map(() => 0));
  chosen.forEach((k, side) => { for (const [s, m] of Object.entries(shows.plans[side][k])) play[+s][m] = 1; });
  return play.map(row => row.some(Boolean) ? row : null);
}
const ordered = shows => shows.sets.map((set, s) => ({...set, s})).filter(set => set.moves.length > 1)
  .sort((a, b) => (a.side !== shows.me) - (b.side !== shows.me) || a.side - b.side || a.s - b.s);
const lanesOf = (shows, play) => ordered(shows)
  .map(set => set.side + ":" + set.moves.map((_, m) => (play[set.s] ? play[set.s][m] : 0) < .005 ? 0 : Number(play[set.s][m]).toFixed(4)).join("/"));
// Never only where play comes to a place with a chance of 0, which the solver writes as 0 and nothing above 0 as; rarely where
// it comes less than once in 10,000 times. A place a threat is made at is drawn, however rarely play comes to it.
function nevers(root, shows, place, name) {
  const labels = root.querySelectorAll(".os-bar").map(bar => bar.getAttribute("aria-label"));
  ordered(shows).forEach((set, i) => {
    const reach = place.play[set.s] == null ? 0 : place.reach[set.s];
    if (reach >= 1e-4 || (place.threats ?? []).some(t => t.set === set.s)) return;
    expect((reach === 0 ? /: never comes to this$/ : /: comes to this rarely$/).test(labels[i]),
           name + ": a place play comes to " + (reach === 0 ? "never" : "rarely") + " is labelled " + labels[i]);
  });
}

for (const [name, check] of Object.entries(evidence)) {
  const shows = check.details.shows, page = new Element("div");
  page.connected = true;
  const sentence = new Element("p");
  sentence.textContent = "OpenSpiel · " + check.details.says;
  page.append(sentence);
  const place = new Element("div");
  place.className = "solver-form";
  place.dataset.solver = "openspiel";
  sentence.after(place);
  const said = sentence.textContent;
  glyph(sentence, check);
  expect(sentence.textContent === said, name + ": the glyph changed the words of the sentence");
  expect(sentence.querySelectorAll(".openspiel-glyph").length === 1, name + ": no glyph in the sentence");
  const made = show(place, check, {claim: {id: name}, checks: [check]});
  const root = place.querySelector(".os");
  expect(made && root, name + ": no form");
  if (!made || !root) continue;
  // Counting is allowed too: which of how many ways is shown.
  const allowed = returned(shows), most = Math.max(shows.places.length, ...shows.answers.map(row => row.places.length),
    ...(shows.room ?? []).map(row => row.gets.length)) + 1;
  for (let k = 0; k <= most; k++) allowed.add(String(k));
  const looked = () => {
    for (const n of texts(root).flatMap(numbers)) expect(allowed.has(n), name + ": the form shows " + n + ", which the solver did not return");
    // Always only where the shares drawn leave nothing else, and almost always where a share too small to show is left.
    for (const words of root.querySelectorAll(".os-words")) {
      const shown = words.parentNode.querySelectorAll(".os-part").map(part => Number(part.style.flexGrow) || 0);
      if (/^always /.test(words.textContent)) expect(shown.filter(x => x > 0).length === 1, name + ": the form says " + words.textContent +
                                                     " where another move has a share");
      if (shown.some(x => x > 0 && x < .005)) expect(/^almost always /.test(words.textContent) || shown.filter(x => x >= .005).length > 1,
                                                    name + ": the form says " + words.textContent + " where a move has a share too small to show");
    }
  };
  // Where it settles: the bars are the first way the sentence names, the one in which you get most.
  const groups = new Map();
  for (const place of shows.places) if (!groups.has(place.group)) groups.set(place.group, place);
  const first = [...groups.values()].sort((a, b) => b.gets[shows.me] - a.gets[shows.me])[0];
  expect(JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(first))),
         name + ": the bars are not where it settles");
  nevers(root, shows, first, name);
  // What you get where it settles is what the sentence says: over ways alike but for rare moves, from the least to the most.
  const unit = shows.unit ? " " + shows.unit : "", boxed = root.querySelector(".os-gets").textContent;
  const plain = text => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  expect(boxed.startsWith("You get " + first.you + unit + ";") || boxed === "You get " + first.you + unit + ".",
         name + ": where it settles the form says " + boxed + ", not that you get " + first.you + unit);
  expect(new RegExp("[Yy]ou get " + plain(first.you + unit) + "[.;,]").test(check.details.says),
         name + ": the sentence does not say you get " + first.you + unit + " where it settles");
  // Ways alike but for moves nobody gets to make, only where play never comes to where they differ.
  const opening = root.querySelector(".os-say").textContent;
  if (/more like it/.test(opening)) expect(/only in moves (nobody gets to make|made rarely)\./.test(opening) &&
                                           /nobody gets to make/.test(opening) === (first.apart == null),
                                           name + ": the ways like it are said to differ as they do not: " + opening);
  looked();
  // Your move: each plan of yours brings back what the others answer, worked out in advance. A few plans are buttons, many a list.
  const radios = root.querySelectorAll(".os-move"), list = root.querySelector(".os-list");
  expect((list ? list.childNodes.length : radios.length) === 1 + shows.answers.length, name + ": not one choice for each plan of yours");
  shows.answers.forEach((row, i) => {
    if (list) {
      list.value = String(i + 1);
      list.listeners.change[0]();
    } else radios[i + 1].listeners.click[0]();
    const reply = row.places[0];
    expect(list ? list.value === String(i + 1) : radios[i + 1].getAttribute("aria-checked") === "true", name + ": the plan picked is not marked");
    // The sentence the desk writes for this plan alone, word for word, but for "about once in N", which the form leaves to it;
    // after it only how many answers there are, which the form alone says.
    const told = root.querySelector(".os-say").textContent, clause = check.clauses?.[row.plan];
    if (clause != null) expect(told.startsWith(clause) &&
                               /^(?: \d+ answers pay .+ the same\.| After it they can settle in \d+ ways\.)?$/.test(told.slice(clause.length)),
                               name + ": plan " + row.plan + " reads\n  " + told + "\nwhere the sentence reads\n  " + clause);
    if (!reply) { looked(); return; }
    expect(JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(reply))),
           name + ": plan " + row.plan + " does not draw the answer worked out for it");
    nevers(root, shows, reply, name);
    // Where play comes to no place of theirs often enough to name it, the others never move, or move rarely, as the solver
    // counted it.
    const unnamed = place => ordered(shows).every(set => set.side === shows.me || place.play[set.s] == null || place.reach[set.s] < 1e-4);
    expect(/never gets? to move/.test(told) === row.places.some(place => unnamed(place) && place.chooses === null),
           name + ": plan " + row.plan + " says the others never move where they do, or not where they never do: " + told);
    expect(/only rarely/.test(told) === row.places.some(place => unnamed(place) && place.chooses !== null && place.chooses < -4),
           name + ": plan " + row.plan + " says the others move rarely where they do not, or not where they do: " + told);
    // A side play comes to rarely is left out where another is named, as the sentence leaves it out: never "c nothing".
    for (const k of shows.sides.keys()) if (k !== shows.me)
      expect(!told.includes(" " + shows.sides[k] + " nothing"), name + ": plan " + row.plan + " says " + shows.sides[k] + " does nothing: " + told);
    // What you get is said over every answer, from the least to the most, as the sentence says it.
    const got = row.places.map(place => place.gets[shows.me]), low = Math.min(...got), high = Math.max(...got);
    const span = (high - low <= 1e-9 * (1 + Math.abs(high)) ? written(low) : written(low) + " to " + written(high)) + unit;
    expect(told.includes(", and you get " + span + "."), name + ": plan " + row.plan + " does not say you get " + span + ": " + told);
    looked();
  });
  // Keys move through your plans.
  if (!list) {
    document.activeElement = radios[0];
    root.querySelector(".os-moves").listeners.keydown[0]({key: "ArrowRight", preventDefault() {}});
    expect(radios[1].getAttribute("aria-checked") === "true" && document.activeElement === radios[1], name + ": the arrow key does not pick");
  }
  // Its own move: the turns replay one at a time and end where the solver said they end. Without a move named in the
  // question, the plan replayed is the one you are likeliest to play where it settles.
  const lane = shows.sets.findIndex(set => set.side === shows.me && set.moves.length > 1);
  const likeliest = first.play[lane].indexOf(Math.max(...first.play[lane]));
  const plan = shows.move ?? shows.answers.map(row => row.plan).find(k => shows.plans[shows.me][k][lane] === likeliest);
  const turns = shows.turns.find(row => row.plan === plan);
  made.move();
  let seen = 0;
  const shown = new Set();
  while (waiting.length && seen < 200) {
    const marked = root.querySelectorAll(".os-step").findIndex(step => step.getAttribute("aria-current") === "step");
    if (marked >= 0) {
      shown.add(marked);
      expect(marked < turns.steps.length && root.querySelectorAll(".os-step").length === turns.steps.length + 1,
             name + ": the replay marks a turn that the solver did not return");
      const step = turns.steps[marked];
      expect(JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, cell(shows, step.cell))),
             name + ": turn " + marked + " does not draw the moves the solver returned for it");
      // Each turn starts its line with a capital, as a sentence does: "Rival changes to 2.4.", never "rival changes to 2.4.";
      // and so does each turn in the list.
      const line = root.querySelector(".os-say").textContent, side = shows.sides[step.side];
      const who = step.side === shows.me ? "You change" : side[0].toUpperCase() + side.slice(1) + " changes";
      expect(line.startsWith(who + " to "), name + ": turn " + marked + " does not start with " + who + ": " + line);
      const lower = root.querySelectorAll(".os-step").map(item => item.textContent).filter(text => text[0] !== text[0].toUpperCase());
      expect(!lower.length, name + ": the list of turns starts a turn in lower case: " + lower[0]);
      looked();
    }
    waiting.shift()();
    seen++;
  }
  expect(seen > 0 || !turns.steps.length, name + ": the form made no move of its own");
  expect(shown.size === turns.steps.length, name + ": the replay showed " + shown.size + " of " + turns.steps.length + " turns");
  const ending = root.querySelector(".os-end")?.textContent ?? "";
  expect(turns.settles === false ? /never comes to rest/.test(ending) : turns.settles ? /it comes to rest/.test(ending) : /Stopped/.test(ending),
         name + ": the replay does not end as the turns do");
  expect(JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(first))),
         name + ": after its move the form is not back where it settles");
  // The thread: a number moved alone to an end it was solved at is looked up; any other world draws nothing new and says
  // so; null and a world with nothing moved go back to what was returned.
  const saying = () => root.querySelector(".os-say").textContent;
  const back = what => {
    expect(!root.classList.contains("os-stale"), name + ": " + what + " is still marked as another world");
    expect(JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(first))), name + ": " + what + " is not where it settles");
  };
  const unworked = (what, words) => {
    expect(words.test(saying()), name + ": " + what + " does not say it was not worked out: " + saying());
    expect(root.classList.contains("os-stale"), name + ": " + what + " is not marked");
    expect(JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(first))), name + ": " + what + " drew something new");
  };
  for (const r of (shows.numbers ?? []).filter(r => r.low < r.high)) {
    const end = shows.room.find(row => row.name === r.name && row.end === "low");
    made.pull({[r.name]: r.low});
    expect(JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(end.ways[0]))),
           name + ": a pull to " + r.name + " " + r.low + " does not draw what was solved there");
    looked();
    made.pull({[r.name]: (r.low + r.value) / 2});
    unworked("a pull between ends", /^Worked out only at /);
    made.pull({[r.name]: r.value});
    back("a pull back to the value");
    made.pull({[r.name]: r.low});
    made.pull(null);
    back("a pull to null");
  }
  for (const r of (shows.numbers ?? []).filter(r => r.low === r.high)) {
    made.pull({[r.name]: r.value + 1});
    unworked("a number without a range moved", /^Worked out only at /);
    made.pull({[r.name]: r.value});
    back("a number moved back");
  }
  made.pull({nobody: "x"});
  unworked("a world the binding does not name", /^Not worked out with nobody at x/);
  if ((shows.numbers ?? []).length > 1) {
    const [a, b] = shows.numbers;
    made.pull({[a.name]: a.low - 1, [b.name]: b.low - 1});
    unworked("two numbers moved at once", /^Not worked out with /);
  }
  made.pull({});
  back("a world with nothing moved");
  // A pick of the reader's own is theirs: it never makes another world's answer look current, and a world going back
  // brings it back.
  const choose = i => {
    if (list) {
      list.value = String(i);
      list.listeners.change[0]();
    } else radios[i].listeners.click[0]();
  };
  if (shows.answers.length) {
    const reply = shows.answers[0].places[0];
    choose(1);
    made.pull({nobody: "x"});
    unworked("a world pulled over a pick", /^Not worked out with nobody at x/);
    choose(1);
    expect(root.classList.contains("os-stale") && /^Not worked out/.test(saying()), name + ": a pick made another world's answer look current");
    made.pull(null);
    expect(!root.classList.contains("os-stale") && JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(reply))),
           name + ": null does not bring the reader's pick back");
    expect(list ? list.value === "1" : radios[1].getAttribute("aria-checked") === "true", name + ": the pick brought back is not marked");
    const end = (shows.room ?? []).find(row => row.ways?.length);
    if (end) {
      made.pull({[end.name]: end.value});
      expect(!root.classList.contains("os-stale") && JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(end.ways[0]))),
             name + ": a pull to an end over a pick does not draw the end");
      choose(1);
      expect(/^What the others do back to your moves was worked out only at /.test(saying()) && root.classList.contains("os-stale"),
             name + ": a pick at an end does not say its answer was worked out elsewhere: " + saying());
      choose(0);
      expect(!root.classList.contains("os-stale") && JSON.stringify(bars(root)) === JSON.stringify(lanesOf(shows, drawn(end.ways[0]))),
             name + ": where it settles at an end is not the end");
      made.pull(null);
    }
    choose(0);
    back("the pick taken back");
  }
  flush();

  // The line speaks only where the reader works: in the reading while the reader works in the claim's item, and in the
  // copy while the reader works in that copy, and only when it changes. A claim the page puts back for another claim's
  // pull says nothing. A drag on the thread is read out once, when it lets go. A replay's turns go by quietly, and where
  // it ends is read out once, where the reader works then.
  {
    const {reading, knob, away, copied} = room();
    const near = show(reading, check, {claim: {id: name}, checks: [check], voice});
    const twin = structuredClone(check), far = show(copied, twin, {claim: {id: name}, checks: [twin], copy: true, voice});
    const line = at => at.querySelector("p.os-say");
    const ears = listen(new Map([[line(reading), "reading"], [line(copied), "copy"]]));
    const both = world => { near.pull(world); far.pull(world); };
    tellWindow("keydown", away);
    both({nobody: "x"});
    both(null);
    const put = ears.told();
    tellWindow("keydown", knob);
    both({nobody: "x"});
    both({nobody: "x"});
    const keyed = ears.told();
    tellWindow("focusin", copied.querySelector("button"));
    both(null);
    const inCopy = ears.told();
    // A drag on the thread, with the focus left in the copy.
    tellWindow("pointerdown", knob);
    for (const at of ["x", "y", "x"]) both({nobody: at});
    const dragged = ears.told();
    tellWindow("pointerup", knob);
    flush();
    const letGo = ears.told();
    tellWindow("keydown", knob);
    both(null);
    ears.told();
    // Replay pressed in the reading: once watched to its end, and once left for another claim as soon as the pointer lets
    // go. What waits first is the pointer let go, then the turns.
    const replay = reading.querySelector(".os-replay"), turned = [];
    let left = null;
    if (shows.turns.length && !replay.hidden) {
      const press = () => {
        for (const type of ["pointerdown", "pointerup", "click"]) tellWindow(type, replay);
        replay.listeners.click[0]();
      };
      press();
      while (waiting.length && turned.length < 500) {
        waiting.shift()();
        turned.push(ears.told());
      }
      press();
      waiting.shift()();
      tellWindow("keydown", away);
      flush();
      left = ears.told();
    }
    ears.done();
    expect(put === "", name + ": a claim pulled and put back while the reader works on another claim read out: " + put);
    expect(keyed === "reading", name + ": a key on the claim's thread read out \"" + keyed + "\", not the reading's line once");
    expect(inCopy === "copy", name + ": a pull while the reader works in the copy read out \"" + inCopy + "\", not the copy's line once");
    expect(dragged === "", name + ": a drag on the thread was read out at its steps: " + dragged);
    expect(letGo === "reading", name + ": a drag on the thread read out \"" + letGo + "\" when it let go, not the reading's line once");
    if (turned.length) expect(turned.slice(0, -1).every(told => told === "") && turned.at(-1) === "reading",
                              name + ": a replay read out " + JSON.stringify(turned.filter(Boolean)) + ", not where it ends, once, at its end");
    if (left !== null) expect(left === "", name + ": a replay the reader left for another claim read out where it ends: " + left);
  }
}
// A check without what the form needs draws no form, so the sentence stands alone.
expect(show(new Element("div"), {details: {says: "x"}}, {}) === null, "a check without shows drew a form");
expect(show(new Element("div"), {details: {shows: {sides: ["me", "rival"], me: 0, risk: "r", large: true}}}, {}) === null,
       "a check whose shows were too large drew a form");
if (failures.length) {
  console.log(failures.join("\n"));
  process.exit(1);
}
console.log("ok " + Object.keys(evidence).length);
