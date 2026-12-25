// Drives AEON's living form in a small DOM stand-in, on checks the solver has just returned, and fails on anything the
// reader would be told that the run did not show. Run by tests/test_solver_aeon_form.py with the checks' JSON files.
import {readFileSync} from "node:fs";
import {Element} from "./dom.mjs";

const {show, glyph, shows} = await import("../milfoil/web/solvers/aeon.js");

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

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
// The page's two ways of counting: "in 12 of 16 ways" after a change, "12 of the 16 ways" for how things stand.
const big = n => n.toLocaleString("en");
const ways = (k, n) => k === n ? (n === 2 ? "both ways" : `all ${big(n)} ways`)
  : k === 0 ? (n === 2 ? "neither way" : `none of the ${big(n)} ways`) : `${big(k)} of ${big(n)} ways`;
const ofThe = (k, n) => k === n || k === 0 ? ways(k, n) : `${big(k)} of the ${big(n)} ways`;
function words(node) {
  const own = [node.getAttribute?.("aria-label"), node.textContent].filter(Boolean).join(" ");
  return [own, ...(node.children ?? []).map(words)].join(" ");
}
const things = root => root.querySelectorAll("g").filter(g => g.getAttribute("data-thing") !== null);
const arrows = root => root.querySelectorAll("g").filter(g => g.getAttribute("data-arrow") !== null);
const press = (node, key) => node.listeners.keydown.forEach(fn => fn({key, preventDefault() {}}));
const click = node => node.listeners.click.forEach(fn => fn({}));

for (const file of process.argv.slice(2)) {
  const check = JSON.parse(readFileSync(file, "utf8"));
  const s = shows(check), name = check.details.binding.trouble.called;
  const host = new Element("div");
  const form = show(host, check);
  const root = host.children[0], line = root.querySelector("p.aeon-line");
  expect(things(root).length === s.things.length, `${name}: one drawn thing for each thing`);
  expect(arrows(root).length === s.arrows.length, `${name}: one drawn arrow for each arrow`);
  expect(line.textContent.includes(s.ways === 1 ? "one way only" : `keep going in ${ofThe(s.now.keeps, s.ways)}`),
         `${name}: the first sentence says in how many ways it keeps going: ${line.textContent}`);

  // Every hold reads its own counts, and the squares agree with them.
  for (const node of things(root)) {
    const thing = node.getAttribute("data-thing");
    for (const on of [false, true]) {
      click(node);
      const row = s.holds.find(h => h.thing === thing && h.on === on);
      expect(node.getAttribute("data-held") === (on ? "on" : "off"), `${name}: pressing ${thing} holds it ${on ? "on" : "off"}`);
      if (row.by_definition) expect(line.textContent.includes("by definition"), `${name}: ${thing} ${on} is said to end it by definition`);
      else if (row.as_given) expect(line.textContent.includes("changes nothing"), `${name}: ${thing} ${on} as told is said to change nothing`);
      else if (row.ends) expect(line.textContent.includes(` in ${ways(row.ends, s.ways)}`) || s.ways === 1,
                                `${name}: holding ${thing} ${on} says ${row.ends} of ${s.ways}: ${line.textContent}`);
      else expect(line.textContent.includes("does not end"), `${name}: holding ${thing} ${on} says it does not end it`);
      // The loops line never claims more than the list holds: s.complete says every loop through the trouble is listed.
      if (!row.by_definition && !row.as_given) {
        const text = line.textContent, through = s.loops.filter(l => l.feeds || l.returns);
        if (!through.length) {
          expect(text.includes(s.complete ? `No loop runs through ${s.called.trouble}.`
                                          : `The search for loops stopped before it found one through ${s.called.trouble}.`),
                 `${name}: with no loop through it listed, the line says why: ${text}`);
        } else {
          expect(text.includes(` through ${s.called.trouble} `) && text.includes("Of the loops listed") === !s.complete,
                 `${name}: the loops line says whether every loop through it is listed: ${text}`);
        }
      }
      const cut = arrows(root).filter(a => a.classList.contains("aeon-cut")).map(a => +a.getAttribute("data-arrow"));
      const into = s.arrows.map((a, i) => a.target === thing ? i : -1).filter(i => i >= 0);
      expect(JSON.stringify(cut) === JSON.stringify(into), `${name}: holding ${thing} greys exactly the arrows into it`);
      const grid = root.querySelector("div.aeon-ways");
      if (grid) {
        const filled = grid.children.filter(c => c.classList.contains("aeon-filled")).length;
        expect(filled === row.ends && grid.children.length === s.ways, `${name}: the squares for ${thing} ${on} show ${row.ends} ways`);
      }
    }
    click(node);
    expect(node.getAttribute("data-held") === null && line.textContent.startsWith(s.ways === 1 ? "These" : "Nothing held"),
           `${name}: a third press lets ${thing} go`);
  }

  // The keyboard reaches every thing and does what a press does.
  const first = things(root)[0];
  expect(first.getAttribute("tabindex") === "0" && first.getAttribute("role") === "button", `${name}: things are reachable by keyboard`);
  press(first, "Enter");
  expect(first.getAttribute("data-held") === "off", `${name}: Enter holds a thing off`);
  press(first, "Escape");
  expect(first.getAttribute("data-held") === null, `${name}: Escape lets go`);

  // Pairs are only those AEON returned, with its counts.
  for (const [i, button] of root.querySelectorAll("button").filter(b => b.classList.contains("aeon-pair")).entries()) {
    click(button);
    expect(button.getAttribute("aria-pressed") === "true" && line.textContent.includes(` in ${ways(s.pairs[i].ends, s.ways)}`),
           `${name}: a pair reads its own count: ${line.textContent}`);
    click(button);
  }

  // Its move lights exactly the main loop; a pull holds what it names and nothing else.
  const moved = form.move();
  expect(moved === (s.main !== null), `${name}: it moves only when there is a main loop`);
  if (moved) {
    const lit = arrows(root).filter(a => a.classList.contains("aeon-lit")).map(a => +a.getAttribute("data-arrow")).sort();
    expect(JSON.stringify(lit) === JSON.stringify([...s.loops[s.main].arrows].sort()), `${name}: the move lights the main loop`);
    expect(root.querySelector("circle.aeon-pulse") !== null, `${name}: a mark goes round`);
  }

  // A pull of the claim's thread is a world: what the reader moved, each thing held so. AEON has counts for one thing held
  // alone and for the pairs it returned. For any other world the form says it has nothing and shows no other world's counts.
  const [one, two, three] = s.things.map(t => t.name);
  const at = thing => things(root)[s.things.findIndex(t => t.name === thing)];
  const grid = root.querySelector("div.aeon-ways"), note = root.querySelector("p.aeon-note");
  const blank = () => !/ in (\d|all|both|none|neither)/.test(line.textContent) && (!grid || grid.hidden) && note.textContent === "" &&
    !root.querySelector("ul.aeon-arrow-list").textContent.includes("ends it from anywhere");
  const row = s.holds.find(h => h.thing === one && h.on === true);
  const reads = row.by_definition ? "by definition" : row.as_given ? "changes nothing"
    : row.ends ? (s.ways === 1 ? "ends" : ` in ${ways(row.ends, s.ways)}`) : "does not end";
  expect(form.pull({[one]: true}) === true && at(one).getAttribute("data-held") === "on" && line.textContent.includes(reads),
         `${name}: a pull of one thing reads its hold: ${line.textContent}`);
  expect(form.pull({[one]: "off"}) === true && at(one).getAttribute("data-held") === "off", `${name}: on and off are read as words too`);
  expect(form.pull({nothing_like_it: true}) === false && line.textContent.includes("no nothing_like_it") && blank() &&
         things(root).every(t => t.getAttribute("data-held") === null), `${name}: a world with a thing not drawn shows no counts`);
  form.pull({[one]: true});
  expect(form.pull({[one]: 3}) === false && line.textContent.includes("only on or off") && blank(),
         `${name}: a value that is not on or off shows no counts: ${line.textContent}`);
  const pairs = root.querySelectorAll("button").filter(b => b.classList.contains("aeon-pair"));
  for (const [i, p] of (s.pairs ?? []).entries()) {
    expect(form.pull({[p.things[1]]: p.on[1], [p.things[0]]: p.on[0]}) === true && pairs[i].getAttribute("aria-pressed") === "true" &&
           line.textContent.includes(` in ${ways(p.ends, s.ways)}`), `${name}: a pull of a pair AEON returned reads its count`);
  }
  const other = two && [[false, false], [false, true], [true, false], [true, true]].find(([a, b]) =>
    !(s.pairs ?? []).some(p => p.things.every((t, i) => ({[one]: a, [two]: b})[t] === p.on[i])));
  if (other) {
    expect(form.pull({[one]: other[0], [two]: other[1]}) === false && line.textContent.startsWith("AEON did not work out") && blank() &&
           at(one).getAttribute("data-held") === (other[0] ? "on" : "off") && at(two).getAttribute("data-held") === (other[1] ? "on" : "off"),
           `${name}: two held together that AEON did not work out show no counts: ${line.textContent}`);
  }
  if (three) {
    expect(form.pull({[one]: false, [two]: false, [three]: false}) === false && blank() && line.textContent.includes(", "),
           `${name}: three held together show no counts: ${line.textContent}`);
  }
  expect(form.pull(null) === true && things(root).every(t => t.getAttribute("data-held") === null) &&
         line.textContent.startsWith(s.ways === 1 ? "These" : "Nothing held"), `${name}: null goes back to what AEON returned`);
  expect(form.pull({}) === true && line.textContent.startsWith(s.ways === 1 ? "These" : "Nothing held"), `${name}: so does an empty world`);

  // Never a chance: counts of ways only, and the main risk is always there.
  const said = words(root);
  expect(!/chance|probab|odds|%|percent/i.test(said), `${name}: the page never speaks of chance`);
  expect(said.replaceAll(s.risk, "").search(/likel/i) < 0, `${name}: "likely" appears only in the main risk`);
  expect(said.includes(s.risk), `${name}: the main risk is shown`);
  const mark = glyph(new Element("span"), check);
  expect(mark.children.filter(c => c.classList.contains("aeon-glyph-bead")).length === (s.main === null ? 0 : s.loops[s.main].things.length),
         `${name}: the glyph has a bead for each thing on the main loop`);
  const narrow = new Element("div");
  show(narrow, check, {width: 340});
  expect(narrow.querySelector("svg").getAttribute("viewBox") === "0 0 360 370", `${name}: a narrow screen gets the narrow drawing`);

  // The line speaks only where the reader works: in the reading while the reader works in the claim's item, and in the
  // copy while the reader works in that copy. A claim the page puts back for another claim's pull says nothing.
  {
    const {reading, knob, away, copied} = room();
    const near = show(reading, check, {voice}), far = show(copied, structuredClone(check), {copy: true, voice});
    const ears = listen(new Map([[reading.querySelector("p.aeon-line"), "reading"], [copied.querySelector("p.aeon-line"), "copy"]]));
    const both = world => { near.pull(world); far.pull(world); };
    tellWindow("keydown", away);
    both({[one]: true});
    both(null);
    const put = ears.told();
    tellWindow("keydown", knob);
    both({[one]: true});
    const keyed = ears.told();
    tellWindow("focusin", copied.querySelector("button"));
    both(null);
    const inCopy = ears.told();
    ears.done();
    expect(put === "", `${name}: a claim pulled and put back while the reader works on another claim read out: ${put}`);
    expect(keyed === "reading", `${name}: a key on the claim's thread read out "${keyed}", not the reading's line once`);
    expect(inCopy === "copy", `${name}: a pull while the reader works in the copy read out "${inCopy}", not the copy's line once`);
  }
}

const empty = new Element("div");
const none = show(empty, {details: {shows: null}});
expect(none.move() === false && none.pull({x: true}) === false && empty.textContent.includes("too big"),
       "a run without shows says so, and neither moves nor answers a pull");

console.log(failures.length ? failures.join("\n") : "");
console.log(`${failures.length} problems`);
process.exit(failures.length ? 1 : 0);
