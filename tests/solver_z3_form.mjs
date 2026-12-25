// Drives Z3's living form in a small DOM stand-in, on checks the solver has just returned, and fails on anything the reader
// would be told that the run did not show. Run by tests/test_solver_z3_form.py with the checks' JSON files.
import {readFileSync} from "node:fs";
import {Element} from "./dom.mjs";

let reduced = false;
globalThis.matchMedia = query => ({matches: reduced && query.includes("reduce")});
const queue = [];
globalThis.setTimeout = fn => queue.push(fn);
globalThis.clearTimeout = () => { queue.length = 0; };
const drain = () => { while (queue.length) queue.shift()(); };

const {show, glyph} = await import("../milfoil/web/solvers/z3.js");

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
const click = node => node.listeners.click.forEach(fn => fn({}));
const input = (node, value) => { node.value = String(value); node.listeners.input.forEach(fn => fn({})); };
const quote = words => `“${words}”`;
const EPS = 1e-9;
// A start's box and case list their values in the order of the ranges.
const named = (shows, values) => Array.isArray(values) ? Object.fromEntries(Object.keys(shows.ranges).map((name, k) => [name, values[k]])) : values;
const boxOf = (shows, start) => start.box ? named(shows, start.box) : null;
const caseOf = (shows, start) => start.case ? {at: named(shows, start.case.at), value: start.case.value} : null;

function around(rows, center, share) {
  return Object.fromEntries(rows.map(([name, [low, , high]]) => {
    const c = center[name], lo = c - share * (c - low), hi = c + share * (high - c);
    return [name, [low >= 0 ? Math.max(lo, 0) : lo, hi]];
  }));
}
const within = (inner, outer) => Object.entries(inner).every(([name, [lo, hi]]) => !outer[name] ||
  (lo >= outer[name][0] - 1e-6 * Math.max(1, Math.abs(lo)) && hi <= outer[name][1] + 1e-6 * Math.max(1, Math.abs(hi))));

// Every number the line gives for a case must be one Z3 handed over: the quantities of one case it found, and the result there.
function namesACase(text, shows) {
  const found = [...(shows.starts ?? []).map(start => caseOf(shows, start)), shows.beyond?.at ? shows.beyond : null].filter(Boolean);
  const match = /(?:is|here:) (.+?), where /.exec(text);
  if (!match) return true;
  return found.some(item => Object.entries(item.at).every(([name, value]) => match[1].includes(`${name.replaceAll("_", " ")} ${Number(Number(value).toPrecision(6)).toLocaleString("en-GB", {maximumFractionDigits: 12})}`)));
}

for (const file of process.argv.slice(2)) {
  const {check, claim, name} = JSON.parse(readFileSync(file, "utf8"));
  const shows = check.details.shows, rows = Object.entries(shows.ranges ?? {});
  const best = Object.fromEntries(rows.map(([key, [, b]]) => [key, b]));
  const sentence = new Element("p");
  sentence.textContent = "Z3 · " + check.details.says;
  const mark = glyph(sentence, check);
  expect(mark && mark.tagName === "svg" && mark.getAttribute("height") === "10", `${name}: a glyph ten pixels high`);
  expect(sentence.textContent.startsWith("Z3 · " + check.details.says), `${name}: the glyph leaves the words as they are`);
  const host = new Element("div");
  const form = show(host, check, {claim, checks: [check]});
  if (!form) { failures.push(`${name}: no form`); continue; }
  const root = host.children[0], line = root.querySelector("p.z3-line"), says = () => line.textContent;
  const proof = root.getAttribute("data-kind") === "proof";
  const first = says();
  expect(proof === (typeof form.mark === "function"), `${name}: a mark on the thread where, and only where, Z3 proved a box or found a case`);

  if (proof) {
    const slider = root.querySelector("input.z3-slider");
    const start = shows.starts[0];
    // Z3 found the answer's own case, but no copy of it six digits can hold fails: the evidence leaves it out.
    const unwritten = shows.proved === "some" && !start.case;
    expect(unwritten === (start.unwritten === true), `${name}: the evidence marks a case only the sentence names`);
    // The answer given: what the sentence says, from what Z3 handed over.
    if (shows.proved === "all") {
      const further = shows.beyond?.box ? Math.floor((shows.beyond.share - 1) * 100 + 1e-7) : null;
      expect(further ? first.includes(`inside your ranges, nor ${further}% further out`) : first.includes("anywhere inside your ranges"),
             `${name}: a proof says how far it holds: ${first}`);
      expect(!first.includes("exception it found"), `${name}: no exception inside the ranges of a proof`);
    } else if (start.share > 0) {
      const share = Math.floor(start.share * 100 + 1e-7);
      expect(first.includes(`less than ${share}% of the way`), `${name}: the proved share is the sentence's: ${first}`);
      expect(check.details.says.includes(`less than ${share}%`) || !check.details.says.includes("% of the way"), `${name}: the sentence agrees`);
      expect(namesACase(first, shows), `${name}: the exception is one Z3 found: ${first}`);
    } else {
      expect(first.startsWith("It fails right here"), `${name}: a case at the best guess fails right here: ${first}`);
      expect(namesACase(first, shows), `${name}: the case is one Z3 found: ${first}`);
    }
    // The hatched box never claims more than a box Z3 proved, wherever the jaws and the thread go.
    const boxes = [...shows.starts.filter(s => s.box).map(s => [{...best, ...s.at}, s.share, boxOf(shows, s)]),
                   ...(shows.beyond?.box ? [[best, shows.beyond.share, shows.beyond.box]] : [])];
    const owns = shows.starts.map(s => [{...best, ...s.at}, s.share]);  // A share proved around a start, with its box or not.
    const proved = (center, text) => {
      const m = /less than (\d+)% of the way/.exec(text);
      if (!m) return true;
      const share = Number(m[1]) / 100, jaws = around(rows, center, share);
      return boxes.some(([, , box]) => within(jaws, box)) ||
        owns.some(([at, s]) => rows.every(([key]) => Math.abs(at[key] - center[key]) < EPS) && s >= share - EPS);
    };
    for (let i = 0; i <= 12; i++) {
      const world = Object.fromEntries(rows.map(([key, [low, , high]], k) => [key, low + (high - low) * ((i * (k + 3) * 7) % 13) / 12]));
      form.pull(world);
      const text = says();
      expect(proved(world, text), `${name}: around ${JSON.stringify(world)} it claims no more than was proved: ${text}`);
      const held = boxes.some(([, , box]) => rows.every(([key]) => !box[key] || (world[key] >= box[key][0] - EPS && world[key] <= box[key][1] + EPS)));
      expect(!(held && text.startsWith("It fails right here")), `${name}: at ${JSON.stringify(world)}, inside a box Z3 proved, it fails right here: ${text}`);
      expect(namesACase(text, shows), `${name}: around ${JSON.stringify(world)} the exception is one Z3 found: ${text}`);
      expect(text.includes("Proved") || text.includes("fails right here") || text.includes("proved nothing"), `${name}: a pulled world is answered: ${text}`);
      expect(!(unwritten && text.includes("nor found an exception")), `${name}: an exception only the sentence names is never denied: ${text}`);
      const moved = rows.some(([key]) => Math.abs(world[key] - best[key]) > EPS);
      expect(root.querySelector("button.z3-back").hidden === !moved, `${name}: a world other than the answer given can go back`);
    }
    form.pull(null);
    expect(says() === first, `${name}: null goes back to the answer given`);
    expect(root.querySelector("button.z3-back").hidden === true, `${name}: back is hidden on the answer given`);
    form.pull({...best});
    expect(says() === first && root.querySelector("button.z3-back").hidden, `${name}: the claim's own world, pulled, is the answer given: ${says()}`);
    // Past the ends of the ranges, along one that six digits leave wider than a point.
    const [key, [low, , high]] = rows.find(([, [lo, , hi]]) => hi > lo) ?? rows[0];
    form.pull({[key]: high + (high - low) * 3});
    expect(says().includes("past the ends of your ranges"), `${name}: a world past the ends says so: ${says()}`);
    if (shows.beyond?.at) expect(namesACase(says(), shows), `${name}: past the ends it names the case Z3 found there: ${says()}`);
    // A quantity Z3 held fixed, moved by the thread: it has nothing for that world.
    form.pull({tip: 7});
    expect(says().includes("has nothing for tip 7"), `${name}: a quantity it held fixed, moved, has nothing: ${says()}`);
    form.pull(null);
    // The jaws, by hand.
    input(slider, 0);
    expect(says().startsWith("Proved") || says().startsWith("It fails right here") || says().startsWith("Z3 proved nothing"), `${name}: jaws shut: ${says()}`);
    input(slider, slider.max);
    expect(namesACase(says(), shows), `${name}: jaws open: ${says()}`);
    // Where Z3 found the answer's own case but six digits hold none, the line says so and leaves the naming to the sentence.
    if (unwritten) expect(says().includes("found an exception that six digits cannot hold") || says().includes("nearest exception it found"),
                          `${name}: jaws open, the exception the sentence names: ${says()}`);
    click(root.querySelector("button.z3-back"));
    expect(says() === first, `${name}: back to the answer given`);
  } else {
    // Statements: the clash, each one pressed, and nothing for another world.
    const clash = (shows.clash ?? []).filter(item => item.words).map(item => item.words);
    for (const words of clash) expect(first.includes(quote(words)), `${name}: the clash names ${words}: ${first}`);
    for (const button of root.querySelectorAll("button.z3-statement")) {
      click(button);
      const words = button.children[1].textContent.slice(1, -1), text = says();
      const free = (shows.frees ?? []).find(row => row.give.length === 1 && row.give[0].words === words);
      if (button.getAttribute("data-kind") === "rule") expect(text.includes("rule in force"), `${name}: a rule is never given up: ${text}`);
      else if (free?.new !== undefined) expect(text.includes(`in place of`) && text.includes(quote(words)), `${name}: ${words} changes as Z3 found: ${text}`);
      else if (free) expect(text.startsWith(`Giving up ${quote(words)}`), `${name}: giving up ${words}: ${text}`);
      expect(button.getAttribute("aria-pressed") === "true", `${name}: a pressed statement says so`);
      click(button);
      expect(says() === first, `${name}: pressed again, back to the answer`);
    }
    if (rows.length) {
      form.pull({[rows[0][0]]: rows[0][1][1] + 1});
      expect(says().includes("has nothing for"), `${name}: another world has nothing from the clash: ${says()}`);
    }
    form.pull(null);
    expect(says() === first, `${name}: null goes back`);
  }

  // Its own move, where the thread was pulled before the sentence is read, ends on that world's answer. A world it has
  // nothing for does not move.
  if (proof) {
    form.pull(Object.fromEntries(rows.map(([key, [low, , high]]) => [key, low + (high - low) * 0.3])));
    const pulled = says();
    form.move();
    drain();
    expect(says() === pulled, `${name}: its move after a pull ends on ${says()} instead of ${pulled}`);
    form.pull({tip: 7});
    const nothing = says();
    form.move();
    expect(queue.length === 0 && says() === nothing, `${name}: a world it has nothing for moves`);
    form.pull(null);
  }

  // One move by itself, and none when less motion is asked for.
  reduced = true;
  form.move();
  expect(queue.length === 0 && says() === first, `${name}: with less motion it does not move`);
  reduced = false;
  form.move();
  const steps = queue.length;
  drain();
  expect(says() === first, `${name}: the move ends on the answer given`);
  expect(steps > 0 || !proof && !root.querySelectorAll("button.z3-statement").some(b => b.classList.contains("z3-in-clash")),
         `${name}: it moves when its sentence is read`);
  expect(JSON.stringify(check.details.shows) === JSON.stringify(JSON.parse(readFileSync(file, "utf8")).check.details.shows),
         `${name}: the form never writes into what Z3 returned`);
}

// ---------------------------------------------------------------- Its mark on the claim's thread

// The thread as the desk draws it over the claim's sentences, with Z3's form under its sentence, at a wide and a narrow
// width. The page's own timers wait: only the mark is under test here.
queue.length = 0;
globalThis.innerHeight = 800;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
let wide = 640;
Object.defineProperty(Element.prototype, "clientWidth", {configurable: true,
  get() { return this.classes().includes("thread-frame") ? wide : 0; }});
const {drawThread} = await import("../milfoil/web/thread.js");
function add(parent, tag, cls = "", text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
const button = (parent, text, run, cls = "") => Object.assign(add(parent, "button", cls, text), {onclick: run});
const icon = () => document.createElement("span");
const SVG = "http://www.w3.org/2000/svg";
const six = value => Number(Number(value).toPrecision(6)).toLocaleString("en-GB", {maximumFractionDigits: 12});

function threaded({check, claim, thread}, saved = null) {
  const context = {claim, checks: thread.checks, model: thread.model};
  const holder = new Element("div"), sentence = new Element("p"), place = new Element("div");
  holder.connected = true;
  sentence.textContent = "Z3 · " + check.details.says;
  const form = show(place, check, context), charts = [];
  const forms = {
    pull(own, world) { if (own === claim) form?.pull(world ?? null); },
    marks(own) {
      return own === claim && form?.mark ? [{solver: "z3", sentence, place, mark(layer, chart) { charts.push(chart); form.mark(layer, chart); }}] : [];
    },
  };
  const handle = drawThread({holder, context, forms, add, button, icon, saved, key: "z3"});
  return {handle, form, charts, layer: holder.querySelector('g.thread-mark[data-solver="z3"]'),
          says: () => place.children[0]?.querySelector("p.z3-line")?.textContent ?? "",
          note: () => place.children[0]?.querySelector("p.z3-note")?.textContent ?? ""};
}
// What the layer holds, with the names its hatching gets each time left out.
const shape = layer => [...layer.descendants()].map(n => n.tagName + JSON.stringify([...n.attributes]
  .filter(([key]) => key !== "id").map(([key, value]) => [key, value.replace(/z3-t\d+/, "z3-t")]))).join("|");

for (const file of process.argv.slice(2)) {
  const data = JSON.parse(readFileSync(file, "utf8"));
  const {check, name} = data, shows = check.details.shows;
  if (!data.thread) continue;
  const rows = Object.entries(shows.ranges ?? {}), best = Object.fromEntries(rows.map(([key, [, b]]) => [key, b]));
  const boxes = [...(shows.starts ?? []).map(start => boxOf(shows, start)), shows.beyond?.box].filter(Boolean);
  const cases = (shows.starts ?? []).filter(start => start.case).map(start => ({at: {...best, ...caseOf(shows, start).at}, value: start.case.value}));
  for (const size of [640, 375]) {
    wide = size;
    const own = threaded(data), moving = Object.values(data.claim.domain).some(range => range.high > range.low);
    // Only a claim with a quantity that can move has a thread.
    if (!own.handle) { expect(!moving, `${name}: no thread at ${size}px`); continue; }
    const proof = typeof own.form?.mark === "function";
    if (!proof) {
      expect(!own.layer && own.charts.length === 0, `${name}: statements mark the thread at ${size}px`);
      own.handle.dispose();
      continue;
    }
    const chart = own.charts.at(-1);
    if (!chart || !own.layer) { failures.push(`${name}: the thread never asked for Z3's mark at ${size}px`); continue; }
    expect(chart.small === (size < 520), `${name}: the thread at ${size}px is ${chart.small ? "small" : "wide"}`);
    expect(own.note().includes("The thread above marks the same"), `${name}: the form's note does not point to the thread: ${own.note()}`);
    // The claim's own world, then worlds pulled across the scales.
    const pulls = [0, 1, 2, 3, 4].map(i => Object.fromEntries(chart.names.map((q, k) => {
      const [lo, hi] = chart.ranges[q];
      return [q, lo + (hi - lo) * ((i * (k + 3) * 5 + 2) % 11) / 10];
    })));
    for (const saved of [null, ...pulls]) {
      const drawn = saved ? threaded(data, saved) : own, layer = drawn.layer, chart = drawn.charts.at(-1);
      const label = `${name} at ${size}px${saved ? ` pulled to ${JSON.stringify(saved)}` : ""}:`;
      if (!chart || !layer) { failures.push(`${label} no mark`); continue; }
      const world = chart.world, start = chart.saved, center = {...best};
      for (const q of chart.names) {
        if (Math.abs(world[q] - start[q]) > 1e-9 * (chart.ranges[q][1] - chart.ranges[q][0] + Math.abs(start[q]))) center[q] = world[q];
      }
      const nodes = [...layer.descendants()];
      expect(nodes.every(n => n.namespaceURI === SVG), `${label} the mark is not all SVG`);
      expect(nodes.every(n => !n.hasAttribute("pointer-events") && !n.style.pointerEvents), `${label} the mark takes the pointer`);

      // Hatched: one box Z3 proved that holds the world on show, across each of Z3's scales, and nothing where none does.
      const holding = boxes.filter(box => Object.entries(box).every(([q, [lo, hi]]) => center[q] >= lo - 1e-9 && center[q] <= hi + 1e-9));
      const bands = layer.querySelectorAll("path.z3-thread-proved"), ours = chart.names.filter(q => q in best);
      expect(bands.length === (holding.length ? ours.length : 0), `${label} ${bands.length} hatched bands where ${holding.length} proved boxes hold the world`);
      const clip = (box, q) => [Math.max(box[q]?.[0] ?? -Infinity, chart.ranges[q][0]), Math.min(box[q]?.[1] ?? Infinity, chart.ranges[q][1])];
      expect(!bands.length || holding.some(box => bands.every(band => {
        const q = band.getAttribute("data-name"), [lo, hi] = clip(box, q);
        return Number(band.getAttribute("data-low")) === lo && Number(band.getAttribute("data-high")) === hi;
      })), `${label} the hatched bands are not one box Z3 proved that holds the world`);
      const half = chart.small ? 4 : 5;
      for (const band of bands) {
        const q = band.getAttribute("data-name"), lo = Number(band.getAttribute("data-low")), hi = Number(band.getAttribute("data-high"));
        const scale = Array.from({length: 401}, (_, i) => chart.at(q, lo + (hi - lo) * i / 400)).filter(Boolean);
        const corners = [...band.getAttribute("d").matchAll(/(-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?)/g)].map(m => ({x: Number(m[1]), y: Number(m[2])}));
        expect(corners.length >= 4 && corners.every(c => scale.some(p => Math.hypot(p.x - c.x, p.y - c.y) <= half + 1.2)),
               `${label} the band on ${q} leaves its scale between ${lo} and ${hi}`);
      }

      // Pink: the nearest case Z3 found on the scales, crossing each scale at its value, the result's included.
      const span = q => chart.ranges[q][1] - chart.ranges[q][0];
      const onScales = cases.filter(found => ours.every(q => found.at[q] >= chart.ranges[q][0] - 1e-6 * span(q) && found.at[q] <= chart.ranges[q][1] + 1e-6 * span(q)));
      const strokes = layer.querySelectorAll("line.z3-thread-at");
      expect(strokes.length === (onScales.length ? ours.length + (chart.result ? 1 : 0) : 0),
             `${label} ${strokes.length} pink strokes where Z3 found ${onScales.length} cases on the scales`);
      if (!strokes.length) { if (saved) drawn.handle.dispose(); continue; }
      const value = stroke => Number(stroke.getAttribute("data-value"));
      const found = onScales.find(item => strokes.every(stroke => {
        const q = stroke.getAttribute("data-name");
        return q === chart.result ? value(stroke) === item.value : value(stroke) === item.at[q];
      }));
      expect(found, `${label} the pink strokes are not one case Z3 found`);
      for (const stroke of strokes) {
        const q = stroke.getAttribute("data-name"), p = chart.at(q, value(stroke));
        const middle = {x: (Number(stroke.getAttribute("x1")) + Number(stroke.getAttribute("x2"))) / 2,
                        y: (Number(stroke.getAttribute("y1")) + Number(stroke.getAttribute("y2"))) / 2};
        expect(p && Math.hypot(middle.x - p.x, middle.y - p.y) <= 0.2, `${label} the pink stroke on ${q} is not at its value`);
      }
      const values = Object.fromEntries(strokes.map(stroke => [stroke.getAttribute("data-name"), value(stroke)]));
      // On one scale without a rule the page has no thread through a single value, and neither does the mark.
      expect((layer.querySelector("path.z3-thread-case")?.getAttribute("d") ?? "") === chart.line(values),
             `${label} the case's thread is not the page's thread through its values`);
      // The form answers the same pull: where its line names a case, it is the one on the thread.
      const text = drawn.says(), named = /(?:is|here:) (.+?), where /.exec(text);
      if (named && found) {
        expect(rows.slice(0, 4).every(([q, row]) => named[1].includes(`${q.replaceAll("_", " ")} ${six(found.at[q])}`)),
               `${label} the line names another case than the thread: ${text}`);
      }
      // Drawn again, it draws the same and keeps nothing from before.
      const before = shape(layer);
      drawn.handle.refresh();
      expect(shape(layer) === before, `${label} drawn again, the mark changed`);
      // A world moved on a quantity Z3 did not work with gets no mark.
      const stranger = new Element("g", SVG);
      drawn.form.mark(stranger, {...chart, names: [...chart.names, "stranger"], ranges: {...chart.ranges, stranger: [0, 1]},
                                 world: {...chart.world, stranger: 1}, saved: {...chart.saved, stranger: 0}});
      expect(stranger.childNodes.length === 0, `${label} a world Z3 did not work with is marked`);
      if (saved) drawn.handle.dispose();
    }
    own.handle.dispose();
  }
  expect(JSON.stringify(check.details.shows) === JSON.stringify(JSON.parse(readFileSync(file, "utf8")).check.details.shows),
         `${name}: the mark never writes into what Z3 returned`);
}

for (const message of failures) console.log("problem:", message);
console.log(`${failures.length} problems`);
process.exit(failures.length ? 1 : 0);
