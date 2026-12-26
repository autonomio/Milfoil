// Drives clingo's living form through Milfoil's own loader in a small DOM stand-in, against what the engine itself read
// in every combination of the unknowns. Run by tests/test_solver_clingo.py with a file of results: {name: {check, expected}}.
import {readFileSync} from "node:fs";
import {Element} from "./dom.mjs";

let calm = false;
globalThis.matchMedia = () => ({matches: calm});
const queue = [];
globalThis.setTimeout = run => (queue.push(run), queue.length);
globalThis.clearTimeout = () => { queue.length = 0; };
// The sentence counts as read once it is in view. The stand-in shows it when told to.
const watchers = [];
globalThis.IntersectionObserver = class {
  constructor(seen) { this.seen = seen; this.targets = new Set(); watchers.push(this); }
  observe(target) { this.targets.add(target); }
  unobserve(target) { this.targets.delete(target); }
  read(target) { if (this.targets.has(target)) this.seen([{target, isIntersecting: true}]); }
};
document.head = new Element("head");
Element.prototype.after ??= function (...nodes) {
  const parent = this.parentNode;
  let at = parent.childNodes.indexOf(this) + 1;
  for (const node of nodes) {
    node.remove?.();
    node.parentNode = parent;
    parent.childNodes.splice(at++, 0, node);
  }
};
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
const {solverForms} = await import("../milfoil/web/solver-forms.js");
const clingo = await import("../milfoil/web/solvers/clingo.js");

const results = JSON.parse(readFileSync(process.argv[2], "utf8"));
const problems = [];
const expect = (ok, message) => ok || problems.push(message);
const press = node => (node.listeners.click ?? []).forEach(run => run({target: node, preventDefault() {}}));
const text = (root, selector) => root.querySelector(selector)?.textContent ?? "";
const current = root => root.querySelector(".clingo-current") ? Number(root.querySelector(".clingo-current").dataset.mask) : null;
const upper = words => words ? words[0].toUpperCase() + words.slice(1) : words;
const NOTHING = "Nothing was worked out for this world.";

const loads = [];
const forms = solverForms({clingo: {asks: "What follows from the rules?", library: "clingo", order: 60, form: true, style: true}},
  {load: name => { loads.push(name); return clingo; }});

for (const [name, {check, expected}] of Object.entries(results)) {
  const shows = check.details.shows, masks = Object.keys(expected).map(Number), n = shows.unknowns.length;
  const atoms = shows.unknowns.map(row => row.atom), reference = shows.reference;
  const world = mask => Object.fromEntries(atoms.map((atom, k) => [atom, !!(mask >> k & 1)]));
  const told = new Set(shows.answers.flatMap(found => [found.told, found.claimed]).filter(Boolean).map(words => upper(words) + "."));

  // The loader places the form right after the sentence, and the glyph under the count in the sentence's own words.
  const page = new Element("div");
  page.connected = true;
  const words = "clingo · " + check.details.says, sentence = document.createElement("p");
  sentence.textContent = words;
  page.append(sentence);
  page.append("The next line.");
  const made = await forms.attach(sentence, check, {claim: {id: name}, checks: [check]});
  expect(made && typeof made.move === "function" && typeof made.pull === "function", `${name}: the form gave no move and pull`);
  expect(sentence.textContent === words, `${name}: the glyph changed the words of the sentence`);
  const counted = sentence.querySelector(".clingo-counted"), drawn = sentence.querySelector(".clingo-glyph");
  expect(counted && /(cases|combinations|one case|No case fits|cannot all hold)$/.test(counted.textContent) && words.includes(counted.textContent),
    `${name}: the glyph is not under the count of cases, but under "${counted?.textContent}"`);
  expect(drawn && (masks.length > 24 || drawn.querySelectorAll("rect").length === masks.length),
    `${name}: the glyph drew ${drawn?.querySelectorAll("rect").length} squares for ${masks.length}`);
  const place = page.children[1];
  expect(place?.className === "solver-form" && place.dataset.solver === "clingo", `${name}: the form does not stand after its sentence`);
  expect(page.childNodes.at(-1).textContent === "The next line.", `${name}: the form pushed past the line after its sentence`);
  const root = place.querySelector(".clingo-form");
  const switches = root.querySelectorAll(".clingo-switch"), cells = root.querySelectorAll(".clingo-case");
  expect(cells.length === masks.length, `${name}: ${cells.length} squares for ${masks.length} combinations`);
  expect(switches.length === n, `${name}: ${switches.length} switches for ${n} unknowns`);
  expect(current(root) === reference, `${name}: it opens on ${current(root)}, not on the answer given, ${reference}`);

  const pull = state => forms.pull(name, state);
  function holds(mask, label) {
    const want = expected[mask], headline = text(root, ".clingo-answer"), count = text(root, ".clingo-count");
    expect(current(root) === mask, `${name} ${label}: the ringed square is ${current(root)}, not ${mask}`);
    if (want.headline === null) {
      expect(/^(No case fits|These rules cannot all hold)/.test(headline), `${name} ${label}: "${headline}" where the rules rule it out`);
      if (want.detail) expect(text(root, ".clingo-detail") === want.detail, `${name} ${label}: "${text(root, ".clingo-detail")}", where the engine said "${want.detail}"`);
    } else {
      expect(headline === want.headline, `${name} ${label}: "${headline}", where the engine read "${want.headline}"`);
      const counts = want.open === 1 ? "The rules leave this one case open." :
        `As in ${want.alike.toLocaleString("en-GB")} of the ${want.open.toLocaleString("en-GB")} cases the rules leave open.`;
      expect(count === counts, `${name} ${label}: "${count}", where the engine counts "${counts}"`);
      if (want.besides) expect(text(root, ".clingo-detail") === want.besides, `${name} ${label}: "${text(root, ".clingo-detail")}" beside the claim`);
    }
    switches.forEach((button, k) => expect(button.getAttribute("aria-checked") === String(!!(mask >> k & 1)),
      `${name} ${label}: switch ${k} shows ${button.getAttribute("aria-checked")}`));
    expect(root.classList.contains("clingo-moved") === (mask !== reference), `${name} ${label}: moved is marked wrongly`);
    for (const word of ["chance", "probab", "likely", "%"]) expect(!root.textContent.includes(word), `${name} ${label}: it says "${word}"`);
  }
  function nothing(label, why) {
    const headline = text(root, ".clingo-answer"), detail = text(root, ".clingo-detail");
    expect(headline === NOTHING && root.dataset.state === "nothing", `${name} ${label}: "${headline}" where nothing was worked out`);
    expect(why.test(detail), `${name} ${label}: "${detail}" does not say why`);
    expect(current(root) === null, `${name} ${label}: square ${current(root)} stands for a world that was not worked out`);
    expect(!told.has(headline) && !told.has(detail) && !text(root, ".clingo-count"), `${name} ${label}: another world's answer is showing`);
    expect(root.classList.contains("clingo-moved"), `${name} ${label}: a world nobody worked out is not marked as moved`);
  }

  // Every combination, by a world that names every unknown, against the engine's own reading of it.
  for (const mask of masks) {
    pull(world(mask));
    holds(mask, `world ${JSON.stringify(world(mask))}`);
  }
  // Only what the reader moved: everything else stays as the answer given has it.
  pull({});
  holds(reference, "the empty world");
  atoms.forEach((atom, k) => {
    const same = !!(reference >> k & 1), target = reference ^ (1 << k);
    pull({[atom]: same});
    holds(reference, `${atom} left as it is`);
    pull({[" " + atom.replace(",", ", ") + " "]: !same});
    if (target in expected) holds(target, `${atom} turned`);
    else nothing(`${atom} turned`, /^(Under these rules it can never be so that |No case under these rules has the unknowns set like this together\.)/);
  });
  // A combination that cannot arise is never stood in for by the nearest one that can.
  let tried = 0;
  for (let mask = 0; mask < 2 ** n && tried < 64; mask++) {
    if (mask in expected) continue;
    tried++;
    pull(world(mask));
    nothing(`impossible world ${mask}`, /^(Under these rules it can never be so that |No case under these rules has the unknowns set like this together\.)/);
    switches.forEach((button, k) => expect(button.getAttribute("aria-checked") === String(!!(mask >> k & 1)),
      `${name} impossible world ${mask}: switch ${k} does not show the world asked for`));
  }
  // What the binding does not name, or names with a value an unknown cannot take, gets no answer.
  pull({"no_such_atom(x)": true});
  nothing("a name the binding does not give", /^Only the unknowns below were tried both ways.* no_such_atom\(x\) was not\.$/);
  if (n) {
    pull({[atoms[0]]: "yes"});
    nothing("a word for an unknown", new RegExp(`^${atoms[0].replace(/[()]/g, "\\$&")} is either so or not, true or false, and was given "yes"\\.$`));
    pull({[atoms[0]]: 1});
    nothing("a number for an unknown", /and was given 1\.$/);
  }
  pull(null);
  holds(reference, "going back");

  // A fact nobody stated, pulled as so: the answer the engine found with it, in each combination it was tried in, and
  // nothing in one it was not tried in.
  const triedAt = (row, m) => row.at ? row.at[String(m)] : (m === shows.doubted_at ? row.answer : undefined);
  const base = new Map(shows.combos.map(([m, , index]) => [m, index >= 0 ? shows.answers[index].same : -1]));
  const saying = (row, index) => {
    const found = index >= 0 ? shows.answers[index] : null;
    return `If it were so that ${row.says}: ${found ? (shows.claim ? found.claimed : found.told) : "no case would fit the rules"}.`;
  };
  const changing = (row, m) => ((triedAt(row, m) >= 0 ? shows.answers[triedAt(row, m)].same : -1) !== base.get(m) ?
    "That changes the answer here." : "That leaves the answer here as it is.");
  for (const row of shows.silent) {
    expect(triedAt(row, shows.doubted_at) !== undefined, `${name}: ${row.atom} was not tried where the answer is read`);
    for (const mask of masks) {
      pull({...world(mask), [row.atom]: true});
      const index = triedAt(row, mask);
      if (index === undefined) {
        nothing(`${row.atom} in ${mask}`, /^That fact nobody stated was tried as so with the unknowns set in other ways, and not this one\.$/);
        continue;
      }
      expect(text(root, ".clingo-answer") === saying(row, index), `${name}: "${text(root, ".clingo-answer")}" for ${row.atom} in ${mask}`);
      expect(text(root, ".clingo-count").startsWith(changing(row, mask)), `${name}: "${text(root, ".clingo-count")}" for ${row.atom} in ${mask}`);
      expect(current(root) === mask, `${name}: ${row.atom} in ${mask} showed ${current(root)}`);
    }
    pull({[row.atom]: false});
    holds(reference, `${row.atom} as the run read it`);
  }
  if (shows.silent.length > 1) {
    pull({[shows.silent[0].atom]: true, [shows.silent[1].atom]: true});
    nothing("two facts nobody stated at once", /^The facts nobody stated were tried as so one at a time, never together\.$/);
  }
  // The form's own controls stay inside it: a fact nobody stated, pressed, gives the answer the engine found with it,
  // and stays pressed while a switch moves to another combination it was tried in.
  pull(null);
  for (const row of shows.silent) {
    const button = root.querySelectorAll(".clingo-doubt").find(node => node.textContent.startsWith(row.says));
    press(button);
    expect(text(root, ".clingo-answer") === saying(row, triedAt(row, reference)), `${name}: "${text(root, ".clingo-answer")}" pressing ${row.atom}`);
    const k = [...switches].findIndex(node => !node.disabled);
    if (k >= 0) {
      press(switches[k]);
      const there = current(root);
      if (triedAt(row, there) !== undefined) {
        expect(text(root, ".clingo-answer") === saying(row, triedAt(row, there)), `${name}: ${row.atom} did not stay pressed in ${there}`);
      } else {
        expect(!text(root, ".clingo-answer").startsWith("If it were so"), `${name}: ${row.atom} stayed pressed in ${there}, where it was not tried`);
      }
      pull(null);
      press(button);
    }
    press(button);
    holds(reference, `${row.atom} pressed again`);
  }

  // A switch turns its own unknown, and only the others it needs.
  switches.forEach((button, k) => {
    pull(null);
    if (button.disabled) return;
    press(button);
    expect(!!(current(root) >> k & 1) !== !!(reference >> k & 1), `${name}: switch ${k} did not turn its unknown`);
    expect(masks.includes(current(root)), `${name}: switch ${k} reached ${current(root)}, which cannot arise`);
  });
  // From a world nobody worked out, a switch still reaches one that was.
  if (n) {
    pull({"no_such_atom(x)": true});
    const button = [...switches].find(node => !node.disabled);
    if (button) {
      press(button);
      expect(masks.includes(current(root)) && root.dataset.state !== "nothing", `${name}: a switch did not leave the world nobody worked out`);
    }
  }

  // Its own move, once, when its sentence is read: through every combination and back to the answer given. Asked for
  // less motion, it stays.
  pull(null);
  calm = true;
  made.move();
  expect(queue.length === 0, `${name}: it moved when asked for less motion`);
  calm = false;
  for (const watcher of watchers) watcher.read(sentence);
  for (const watcher of watchers) watcher.read(sentence);
  const walk = () => { const seen = []; while (queue.length) { queue.shift()(); seen.push(current(root)); } return seen; };
  const seen = walk();
  if (masks.length > 1) {
    expect(new Set(seen).size === masks.length, `${name}: the walk saw ${new Set(seen).size} of ${masks.length} combinations`);
    expect(seen.at(-1) === reference, `${name}: the walk ended on ${seen.at(-1)}, not on the answer given`);
    // Pressing the drawing under the sentence replays it, even with less motion, as the reader asked.
    calm = true;
    press(drawn);
    const again = walk();
    calm = false;
    expect(new Set(again).size === masks.length && again.at(-1) === reference, `${name}: pressing the glyph did not replay the walk`);
    // A pull stops a walk in its tracks.
    press(drawn);
    queue.shift()();
    pull(null);
    expect(queue.length === 0 && current(root) === reference, `${name}: a pull did not stop the walk`);
  } else {
    expect(seen.length === 0 && !drawn.listeners.click?.length, `${name}: one case has nothing to walk through`);
  }

  // The words speak only where the reader works: in the reading while the reader works in the claim's item, and in the
  // copy while the reader works in that copy. A claim the page puts back for another claim's pull says nothing.
  {
    const {item, record, reading, knob, away, copied} = room(), voiced = name + " spoken";
    reading.textContent = copied.textContent = words;
    await forms.attach(reading, check, {claim: {id: voiced}, checks: [check]});
    await forms.attach(copied, check, {claim: {id: voiced}, checks: [check], copy: true});
    const start = text(item, ".clingo-here");
    const other = masks.find(mask => { forms.pull(voiced, world(mask)); return text(item, ".clingo-here") !== start; });
    forms.pull(voiced, null);
    if (other !== undefined) {
      const ears = listen(new Map([[item.querySelector(".clingo-here"), "reading"], [record.querySelector(".clingo-here"), "copy"]]));
      tellWindow("keydown", away);
      forms.pull(voiced, world(other));
      forms.pull(voiced, null);
      const put = ears.told();
      tellWindow("keydown", knob);
      forms.pull(voiced, world(other));
      const keyed = ears.told();
      tellWindow("focusin", record.querySelector(".clingo-switch"));
      forms.pull(voiced, null);
      const inCopy = ears.told();
      ears.done();
      expect(put === "", `${name}: a claim pulled and put back while the reader works on another claim read out: ${put}`);
      expect(keyed === "reading", `${name}: a key on the claim's thread read out "${keyed}", not the reading's words once`);
      expect(inCopy === "copy", `${name}: a pull while the reader works in the copy read out "${inCopy}", not the copy's words once`);
      expect(text(item, ".clingo-here") === start && text(record, ".clingo-here") === start,
        `${name}: the words spoken through the page's voice are not the form's own: ${text(item, ".clingo-here")}`);
    }
  }
}
expect(loads.length === 1, `the form loaded ${loads.length} times`);
expect(document.head.children.filter(link => link.href === "/solvers/clingo.css").length === 1, "the form's style is not linked once");
console.log(problems.length ? problems.join("\n") + `\n${problems.length} problems` : "0 problems");
process.exitCode = problems.length ? 1 : 0;
