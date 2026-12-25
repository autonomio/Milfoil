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
  const found = [...(shows.starts ?? []).map(start => start.case), shows.beyond?.at ? shows.beyond : null].filter(Boolean);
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

  if (proof) {
    const slider = root.querySelector("input.z3-slider");
    const start = shows.starts[0];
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
    const boxes = [...shows.starts.filter(s => s.box).map(s => [{...best, ...s.at}, s.share, s.box]),
                   ...(shows.beyond?.box ? [[best, shows.beyond.share, shows.beyond.box]] : [])];
    const proved = (center, text) => {
      const m = /less than (\d+)% of the way/.exec(text);
      if (!m) return true;
      const share = Number(m[1]) / 100, jaws = around(rows, center, share);
      return boxes.some(([at, s, box]) => within(jaws, box) || (rows.every(([key]) => Math.abs(at[key] - center[key]) < EPS) && s >= share - EPS));
    };
    for (let i = 0; i <= 12; i++) {
      const world = Object.fromEntries(rows.map(([key, [low, , high]], k) => [key, low + (high - low) * ((i * (k + 3) * 7) % 13) / 12]));
      form.pull(world);
      const text = says();
      expect(proved(world, text), `${name}: around ${JSON.stringify(world)} it claims no more than was proved: ${text}`);
      expect(namesACase(text, shows), `${name}: around ${JSON.stringify(world)} the exception is one Z3 found: ${text}`);
      expect(text.includes("Proved") || text.includes("fails right here") || text.includes("proved nothing"), `${name}: a pulled world is answered: ${text}`);
      const moved = rows.some(([key]) => Math.abs(world[key] - best[key]) > EPS);
      expect(root.querySelector("button.z3-back").hidden === !moved, `${name}: a world other than the answer given can go back`);
    }
    form.pull(null);
    expect(says() === first, `${name}: null goes back to the answer given`);
    expect(root.querySelector("button.z3-back").hidden === true, `${name}: back is hidden on the answer given`);
    form.pull({...best});
    expect(says() === first && root.querySelector("button.z3-back").hidden, `${name}: the claim's own world, pulled, is the answer given: ${says()}`);
    // Past the ends of the ranges.
    const [key, [low, , high]] = rows[0];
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

for (const message of failures) console.log("problem:", message);
console.log(`${failures.length} problems`);
process.exit(failures.length ? 1 : 0);
