// Drives SciPy's living form in a small DOM stand-in, on checks the solver has just returned, and fails on anything the
// reader would be told that the run did not show. Run by tests/test_solver_scipy_form.py with the checks' JSON files; a
// file that holds a thread is drawn as the claim's real thread, with SciPy's real form beside it.
import {readFileSync} from "node:fs";
import {Element} from "./dom.mjs";

document.documentElement.dataset.motion = "reduced";  // The move then ends at once, so each step can be read.
// What the claim's thread needs of a window, as tests/thread.mjs gives it.
globalThis.matchMedia = () => ({matches: true});
globalThis.innerHeight = 800;
// The page's voice listens to the window for where the reader works.
const windowListeners = {};
globalThis.addEventListener = (type, fn) => (windowListeners[type] ??= []).push(fn);
globalThis.removeEventListener = (type, fn) => { windowListeners[type] = (windowListeners[type] ?? []).filter(f => f !== fn); };
const tellWindow = (type, target) => { for (const fn of windowListeners[type] ?? []) fn({type, target}); };
globalThis.requestAnimationFrame = fn => setTimeout(fn, 0);
globalThis.cancelAnimationFrame = () => {};
Element.prototype.setPointerCapture = function (id) { this.captured = id; };
Element.prototype.hasPointerCapture = function (id) { return this.captured === id; };
const {show, glyph, num, snap, stretchSaid} = await import("../milfoil/web/solvers/scipy.js");
const {drawThread} = await import("../milfoil/web/thread.js");
const {keepFocus, voice} = await import("../milfoil/web/solver-forms.js");

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
const label = name => String(name).replaceAll("_", " ");
function words(node) {
  const own = [node.getAttribute?.("aria-label"), node.textContent].filter(Boolean).join(" ");
  return [own, ...(node.children ?? []).map(words)].join(" ");
}
const press = (node, key) => node.listeners.keydown.forEach(fn => fn({key, preventDefault() {}}));
const click = node => node.listeners.click.forEach(fn => fn({}));
const bars = root => root.querySelectorAll("g").filter(g => g.classes().includes("bar"));
const marked = root => bars(root).filter(g => g.classes().includes("at")).map(g => Number(g.getAttribute("data-i")));
const cap = text => text[0].toUpperCase() + text.slice(1);
// The page as the test reads it, every setting and result a number. A setting the page's six digits would move comes as
// text, as does a result they would carry across the limit, and each end of a stretch, in holds_at; the form itself is
// handed the page as it is.
function asNumbers(shows) {
  const out = structuredClone(shows), options = name => !!shows.decide?.[name]?.options;
  const settle = (row, keys) => keys.forEach(key => { if (typeof row?.[key] === "string") row[key] = Number(row[key]); });
  Object.values(out.quantities || {}).forEach(row => settle(row, ["low", "high", "best"]));
  Object.values(out.decide || {}).forEach(row => { if (!row.options) settle(row, ["low", "high", "best", "anyway"]); });
  for (const rows of [out.reach, out.anyway_reach])
    for (const [name, cells] of Object.entries(rows || {})) cells.forEach(cell => {
      if (!options(name)) cell[0] = Number(cell[0]);
      // A result that six digits would carry across the limit comes as text, with the digits that keep it on its side.
      for (const k of [1, 2]) if (typeof cell[k] === "string") cell[k] = Number(cell[k]);
    });
  if (out.plan) settle(out.plan, ["value", "mine"]);
  out.holds = {...out.holds, ...Object.fromEntries(Object.entries(out.holds_at || {}).map(([name, pairs]) => [name, pairs.map(pair => pair.map(Number))]))};
  if (typeof out.result?.claim?.[1] === "string") out.result.claim[1] = Number(out.result.claim[1]);
  return out;
}
// A pulled setting written as a bar either side of it is, as "No bar stands at 0. The bars either side: 0, …": the
// words, or null.
function twin(text) {
  const found = /No bar stands at (.+?)\. The bars either side: (.+?), worst found [^;]*; (.+?), worst found/.exec(text);
  return found && (found[1] === found[2] || found[1] === found[3]) ? found[0] : null;
}
// The numbers a stretch's words write, as they write them.
const numbers = text => text.match(/(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:e[-+]\d+)?/g) || [];
// A stretch written backwards, as "from 0.83 to 0.82", or one number twice: the first such, or null.
const NUMBER = String.raw`(-?[\d,]+(?:\.\d+)?(?:e[-+]\d+)?)`;
// Whether a result keeps the claim, as the sentence counts it: within a billionth of the limit it is the limit.
const keepsClaim = (op, limit, value) => Math.abs(value - limit) <= 1e-9 * Math.max(1, Math.abs(limit)) ? op.endsWith("=")
  : {"<": value < limit, "<=": value <= limit, ">": value > limit, ">=": value >= limit}[op];
// A result set beside the limit, as the sentence reads one out (small_model's reading): four significant digits, or
// every whole digit from a thousand as the form's numbers keep them, and more until it falls on the side of the limit
// its value falls on. Below a thousandth, with a power of ten.
function besideWords(op, limit, value) {
  if (value === 0) return "0";
  let n = Math.abs(value) >= 1000 ? Math.floor(Math.log10(Math.abs(value))) + 1 : 4;
  while (n < 12 && keepsClaim(op, limit, Number(value.toPrecision(n))) !== keepsClaim(op, limit, value)) n++;
  const shown = Number(value.toPrecision(n)) + 0;
  if (Math.abs(shown) >= 1e-3) return shown.toLocaleString("en-US", {maximumSignificantDigits: n});
  const [mantissa, power] = shown.toExponential(n - 1).split("e");
  return `${mantissa.replace(/\.?0+$/, "")}e${power.startsWith("-") ? "-" : "+"}${power.replace(/^[-+]/, "").padStart(2, "0")}`;
}
// The claim's words as the form writes them.
const OPS = {"<": "under", "<=": "at most", ">": "over", ">=": "at least"};
// A result written against the claim, as "worst found 1.884: at most 1.88417038536", where the words put it on the side
// its number is not, or a claim whose limit is not written as the claim gives it: the first such, or null.
function misplaced(text, op, limit, given) {
  for (const [said, value, words] of text.matchAll(new RegExp(`${NUMBER}: (just over|just under|not at most|not at least|not under|not over|at most|at least|under|over) `, "g")))
    if (keepsClaim(op, limit, Number(value.replaceAll(",", ""))) === /^(just|not) /.test(words)) return said;
  for (const [said, written] of text.matchAll(new RegExp(`\\b(?:at most|at least|under|over) ${NUMBER}`, "g")))
    if (given !== null && written !== given) return said;
  return null;
}
function backwards(text) {
  for (const [said, a, b] of text.matchAll(new RegExp(`from ${NUMBER}(?: [^,.;:]*?)? to ${NUMBER}`, "g")))
    if (!(Number(a.replaceAll(",", "")) < Number(b.replaceAll(",", "")))) return said;
  return null;
}

// A number is never written -0, and one below a thousandth keeps three significant digits with a power of ten.
for (const [value, written] of [[2.07e-11, "2.07e-11"], [1.6e-7, "1.6e-07"], [-1.4e-15, "-1.4e-15"], [-0, "0"], [0.000999, "9.99e-04"],
                                [0.001, "0.001"], [0.004616, "0.00462"], [9500, "9,500"]])
  expect(num(value) === written, `${value} is written ${num(value)}, not ${written}`);
// So is a setting or a tick on a quantity's scale, rounded first to its range and towards the side that holds.
for (const [value, width, toward, written] of [[2.07e-11, 4e-11, 0, "2.07e-11"], [4.99e-7, 1e-6, -1, "4.9e-07"], [2.04e-11, 4e-11, 1, "2.04e-11"],
                                               [-3e-4, 1e-3, 0, "-3e-04"], [-1e-9, 1, 0, "0"], [0.5, 1, 0, "0.5"]])
  expect(snap(value, width, toward) === written, `the setting ${value} is written ${snap(value, width, toward)}, not ${written}`);

// The claim's real thread with SciPy's real form: a key press on the thread moves one quantity, and the form follows it.
async function thread({claim, checks, model}) {
  const scipy = checks.find(one => one.solver === "scipy"), name = `${claim.id}'s thread`, shows = asNumbers(scipy.details.shows);
  const place = new Element("div"), made = show(place, scipy, {claim, checks, model}), worlds = [];
  // As the page's loader does: each pull of this claim goes to SciPy's form, and the form gives its mark.
  const loader = {pull(one, world) { if (one === claim) { worlds.push(world); made.pull(world); } },
                  marks: one => one === claim ? [{solver: "scipy", sentence: new Element("p"), place, mark: made.mark}] : []};
  const holder = new Element("div");
  holder.connected = true;
  const add = (parent, tag, cls = "", text = "") => { const node = document.createElement(tag); node.className = cls; node.textContent = text; parent.append(node); return node; };
  const button = (parent, text, run, cls = "") => { const node = add(parent, "button", cls, text); node.onclick = run; return node; };
  drawThread({holder, context: {claim, checks, model}, forms: loader, add, button, icon: () => document.createElement("span"),
              ask: () => {}, kept: [], keep: async () => {}, unkeep: async () => {}, saved: null, settle: () => {}, key: "claim-" + claim.id});
  const rule = checks.find(one => one.details?.shows?.rule).details.shows.rule;
  for (const moved of rule.names.filter(one => shows.reach[one])) {
    const control = holder.querySelector(`[data-figure-control="given-${moved}"]`);
    expect(control, `${name}: the thread gives ${moved} a control`);
    if (!control) continue;
    control.onkeydown({key: "ArrowUp", shiftKey: false, preventDefault() {}});
    await new Promise(resolve => setTimeout(resolve, 20));
    const world = worlds.at(-1), reading = place.querySelector("p.scipy-reading").textContent;
    expect(world && rule.result in world && moved in world, `${name}: the thread tells the form ${moved} and the result: ${JSON.stringify(world)}`);
    expect(!place.classes().includes("nothing"), `${name}: the form dims instead of following ${moved}: ${reading}`);
    expect(reading.startsWith(`${cap(label(moved))} `) || reading.includes(`${cap(label(moved))} `), `${name}: the form reads ${moved} as the thread moved it: ${reading}`);
    const reach = shows.reach[moved], value = world?.[moved];
    const nearest = reach.reduce((b, cells, i) => Math.abs(cells[0] - value) < Math.abs(reach[b][0] - value) ? i : b, 0);
    expect(marked(place).includes(nearest), `${name}: the form marks the bar nearest ${moved} ${value}: ${marked(place)}`);
    control.onkeydown({key: "ArrowDown", shiftKey: false, preventDefault() {}});
    await new Promise(resolve => setTimeout(resolve, 20));
  }
}

for (const file of process.argv.slice(2)) {
  const loaded = JSON.parse(readFileSync(file, "utf8"));
  if (loaded.thread) { await thread(loaded.thread); continue; }
  const check = loaded, shows = asNumbers(check.details.shows), name = check.claim;
  const host = new Element("div");
  const made = show(host, check);
  expect(made && typeof made.move === "function" && typeof made.pull === "function", `${name}: the form gives a move and a pull`);
  const rows = (shows.order || Object.keys(shows.reach)).filter(row => shows.reach[row] && (shows.decide?.[row] || shows.quantities?.[row]));
  const tabs = host.querySelectorAll("button").filter(b => b.classes().includes("scipy-tab"));
  expect(rows.length < 2 || tabs.length === rows.length, `${name}: one tab for each quantity held`);
  const reading = host.querySelector("p.scipy-reading"), verdict = host.querySelector("p.scipy-verdict");
  const asRow = row => {
    const given = shows.decide?.[row] || shows.quantities?.[row], holds = shows.holds[row] || [], said = shows.holds_said?.[row];
    return {name: row, low: given.low, high: given.high, unit: given.unit || "", decision: !!shows.decide?.[row], whole: !!shows.decide?.[row]?.whole,
            holds, said: Array.isArray(said) && said.length === holds.length ? said : null};
  };
  const chart = host.querySelector("div.scipy-chart");
  // The claim as the sentence words it, its limit with every digit it has to twelve, where the check comes with it.
  const [op, limit] = shows.result.claim, claimed = check.limit ?? null;
  const wrong = text => misplaced(text, op, limit, claimed);

  rows.forEach((row, t) => {
    if (tabs.length) click(tabs[t]);
    const reach = shows.reach[row], code = !!shows.decide, meets = shows.meets[row];
    expect(tabs.length === 0 || tabs[t].getAttribute("aria-pressed") === "true", `${name}: the tab for ${row} is pressed`);
    // The reading is said aloud, so a new tab reads the quantity it now holds.
    expect(reading.textContent.startsWith(`${cap(label(row))} `), `${name}: the tab for ${row} reads ${row}: ${reading.textContent}`);
    expect(bars(host).length === reach.length, `${name}: one bar for each setting of ${row}: ${bars(host).length} of ${reach.length}`);
    bars(host).forEach((g, i) => expect(g.classes().includes(meets[i] ? "meets" : "misses"), `${name}: bar ${i} of ${row} says whether its worst will do`));
    // The verdict names each stretch's edge as the solver found it.
    const decide = shows.decide?.[row], known = shows.quantities?.[row];
    // Each plan's setting as the words write it, never a tidied number rounded again: that could break a need they keep.
    if (decide && shows.plan?.said?.plan) {
      const unit = decide.unit ? " " + decide.unit : "", said = shows.plan.said;
      expect(verdict.textContent.includes(`${label(row)} ${said.plan[row]}${unit}. What you would do anyway: ${said.anyway[row]}${unit}.`),
             `${name}: the verdict writes ${row} of each plan as the words do, ${said.plan[row]} and ${said.anyway[row]}: ${verdict.textContent.slice(0, 300)}`);
      expect(check.details.says.includes(`${label(row)} ${said.plan[row]}`), `${name}: the words write ${row} of the plan as ${said.plan[row]}`);
    }
    if (!decide?.options) {
      const low = (decide || known).low, high = (decide || known).high, unit = (decide || known).unit ? " " + (decide || known).unit : "";
      // Each stretch in SciPy's words: the shared model's as it hands them over, since the page's numbers are cut to six
      // digits; the code path's by the sentence's own rules on the page's numbers.
      const r = asRow(row);
      (shows.holds[row] || []).forEach((_, k) => {
        const python = JSON.stringify(check.words[row][k]), mine = JSON.stringify(python === "null" ? null : [stretchSaid(r, k), stretchSaid(r, k, true)]);
        expect(mine === python, `${name}: the form gives ${row}'s stretch ${k} as ${mine}, the words as ${python}`);
      });
      // The line names the stretches nearest the reader's setting, as the sentence picks them, at most two and how many more.
      if (check.lines.expected?.[row]) expect(verdict.textContent.includes(check.lines.expected[row]), `${name}: the verdict says ${row}'s stretches as ${check.lines.expected[row]}: ${verdict.textContent}`);
      if (check.lines.read?.[row]) expect(verdict.textContent.includes(check.lines.read[row]), `${name}: the verdict reads ${check.lines.read[row]}: ${verdict.textContent}`);
      expect(!backwards(verdict.textContent), `${name}: the verdict writes a stretch of ${row} backwards: ${backwards(verdict.textContent)}`);
      // The chart's labels of the stretches' ends, left to right, never go back: no stretch's two labels cross.
      const ends = chart.querySelectorAll("text").filter(t => t.getAttribute("class") === "holds-label")
        .map(t => [Number(t.getAttribute("x")), Number(t.textContent.replaceAll(",", ""))]).sort((p, q) => p[0] - q[0]).map(([, v]) => v);
      expect(ends.every((v, i) => i === 0 || v >= ends[i - 1]), `${name}: the labels of ${row}'s stretches cross: ${ends}`);
      // Each label of a stretch's end is a number its words write, so the chart and the words never part.
      const written = new Set((check.words[row] || []).flat().filter(Boolean).flatMap(numbers));
      const labels = chart.querySelectorAll("text").filter(t => t.getAttribute("class") === "holds-label").map(t => t.textContent);
      expect(labels.every(text => written.has(text)), `${name}: a label of ${row}'s stretches is no number its words write: ${labels.filter(text => !written.has(text))}`);
      // The labels along the bottom never touch, each as wide as its digits are drawn, about 7.35 px a character.
      const bottom = chart.querySelectorAll("text").filter(t => t.getAttribute("text-anchor") === "middle" && ["tick", "holds-label"].includes(t.getAttribute("class")))
        .map(t => [Number(t.getAttribute("x")), 7.35 * t.textContent.length, t.textContent]).sort((p, q) => p[0] - q[0]);
      const touching = bottom.findIndex(([x, wide], i) => i > 0 && x - bottom[i - 1][0] < (wide + bottom[i - 1][1]) / 2);
      expect(touching < 0, `${name}: two labels along the bottom of ${row}'s chart touch: ${touching > 0 ? bottom[touching - 1][2] + " and " + bottom[touching][2] : ""}`);
      // A stretch's band covers no bar whose worst fails.
      const bands = chart.querySelectorAll("rect").filter(node => node.getAttribute("class") === "holds")
        .map(node => [Number(node.getAttribute("x")), Number(node.getAttribute("x")) + Number(node.getAttribute("width"))]).filter(([a, b]) => b - a > 2.001);
      bars(host).forEach((g, i) => {
        const hit = g.querySelectorAll("rect").find(node => node.getAttribute("class") === "hit");
        const cx = hit && Number(hit.getAttribute("x")) + Number(hit.getAttribute("width")) / 2;
        if (hit && !meets[i]) expect(!bands.some(([a, b]) => a < cx - 1e-6 && cx + 1e-6 < b), `${name}: a band of ${row}'s stretches covers bar ${i}, whose worst fails`);
      });
      if (!(shows.holds[row] || []).length) expect(verdict.textContent.includes("At no setting SciPy tried"), `${name}: with no stretch for ${row}, it says so`);
      // What holds rests on the settings SciPy tried, said first, and a stretch cut by a point that fails never reads as the whole range.
      const whole = (shows.holds[row] || []).some(([from, to]) => from <= low + 1e-9 && to >= high - 1e-9);
      if ((shows.holds[row] || []).length && !whole) expect(new RegExp(`At (every ${label(row)} SciPy tried |${label(row)} [^,]+, the only ${label(row)} SciPy tried there that holds)`).test(verdict.textContent) && verdict.textContent.includes(", even the worst it found was "), `${name}: ${row}'s stretch rests on the settings SciPy tried, and says so first: ${verdict.textContent}`);
      expect(!verdict.textContent.includes("Anywhere") && verdict.textContent.includes("At every setting SciPy tried") === whole,
             `${name}: ${row} reads as holding at every setting only where its stretch is the whole range: ${verdict.textContent}`);
      const caption = host.querySelector("p.scipy-caption")?.textContent ?? words(host);
      expect(caption.includes("It ran out of searches") === (shows.rough || []).includes(row), `${name}: the caption says whether the searches between ${row}'s bars ran out`);
    }
    // The verdict calls a bar the reader's own setting only where it stands there; between two bars the worst found at
    // the setting itself can differ, as the sentence gives it.
    const ownLine = /At (what you lean to|the best guess|the bar nearest what you lean to|the bar nearest the best guess), /.exec(verdict.textContent);
    if (ownLine && !decide) {
      const on = reach.some(cells => Math.abs(cells[0] - known.best) <= 1e-9 * Math.max(1, Math.abs(known.best)));
      expect(on === !ownLine[1].startsWith("the bar nearest"), `${name}: ${row}'s best guess ${known.best} ${on ? "is" : "is not"} on a bar, and the verdict says: ${verdict.textContent}`);
    }
    // Every bar reads its own numbers, its setting as SciPy held it, and the table agrees.
    press(chart, "Home");
    reach.forEach((cells, i) => {
      const best = cells[1], worst = cells[2], given = decide || known;
      expect(marked(host).length === 1 && marked(host)[0] === i, `${name}: the keys reach bar ${i} of ${row}`);
      if (!decide?.options) {
        const at = `${cap(label(row))} ${decide?.whole ? Math.round(cells[0]).toLocaleString("en-US") : snap(cells[0], given.high - given.low)}${given.unit ? " " + given.unit : ""}: `;
        expect(reading.textContent.startsWith(at), `${name}: bar ${i} of ${row} reads its setting as ${JSON.stringify(at)}: ${reading.textContent}`);
      }
      // Each result beside the limit as the sentence reads one out, on the side of the limit it falls on, and the bar's
      // colour on that side too.
      if (worst !== null) expect(reading.textContent.includes(besideWords(op, limit, worst)), `${name}: bar ${i} of ${row} reads its worst ${besideWords(op, limit, worst)}: ${reading.textContent}`);
      if (worst !== null && !code) expect(keepsClaim(op, limit, worst) === !!meets[i], `${name}: bar ${i} of ${row} holds ${worst}, on the other side of ${limit} from its colour`);
      if (best !== null && worst !== null && Math.abs(best - worst) > 1e-9 * Math.max(1, Math.abs(worst)))
        expect(reading.textContent.includes(besideWords(op, limit, best)), `${name}: bar ${i} of ${row} reads its best ${besideWords(op, limit, best)}: ${reading.textContent}`);
      expect(!wrong(reading.textContent), `${name}: bar ${i} of ${row} reads ${wrong(reading.textContent)}: ${reading.textContent}`);
      press(chart, "ArrowRight");
    });
    const table = host.querySelector("div.scipy-table");
    const lines = table.querySelectorAll("tr").filter(tr => tr.classes().includes("meets") || tr.classes().includes("misses"));
    expect(lines.length === reach.length && lines.every((tr, i) => tr.classes().includes(meets[i] ? "meets" : "misses")),
           `${name}: the table of ${row} has a line for each bar, each saying whether its worst will do`);
    // The key names only marks that are drawn.
    const key = words(host.querySelector("ul.scipy-key"));
    expect(key.includes("your limit") && key.includes("inside your limit"), `${name}: the key names the limit and the colours`);
    // The limit as the claim gives it: in the key, the verdict and on the chart's scale, whose steps each read apart.
    if (claimed !== null) expect(key.includes(`your limit: ${OPS[op]} ${claimed}`) && !/^[\d,.]/.test(key.split(`your limit: ${OPS[op]} ${claimed}`)[1] ?? ""),
                                 `${name}: the key writes the limit as ${OPS[op]} ${claimed}: ${key.slice(0, 200)}`);
    expect(!wrong(verdict.textContent), `${name}: the verdict reads ${wrong(verdict.textContent)}: ${verdict.textContent}`);
    const scale = chart.querySelectorAll("text").filter(t => t.getAttribute("text-anchor") === "end" && ["tick", "limit-tick"].includes(t.getAttribute("class")));
    if (claimed !== null) expect(scale.filter(t => t.getAttribute("class") === "limit-tick").map(t => t.textContent).join() === claimed,
           `${name}: the chart's scale writes the limit as ${claimed}: ${scale.map(t => t.textContent)}`);
    expect(new Set(scale.map(t => t.textContent)).size === scale.length, `${name}: two steps of the chart's scale read the same: ${scale.map(t => t.textContent)}`);
    expect(key.includes("where, at every setting SciPy tried, even the worst it found was") === (shows.holds[row] || []).length > 0,
           `${name}: the key names the strip, and what it rests on, only where there is one`);
    // A plan is the best only where every plan was tried or milp proved it; else it is the best a search found. One that
    // breaks a need is the closest, as the words call it.
    // Pulled 2% in from either end of each stretch, the reading names that stretch first and never puts the pull outside it.
    if (!decide?.options) {
      const r = asRow(row), stretches = shows.holds[row] || [];
      if (!stretches.some((_, k) => stretchSaid(r, k) === null)) stretches.forEach(([lo, hi], k) => {
        for (const value of hi > lo ? [lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo)] : []) {
          if (reach.some(cells => Math.abs(cells[0] - value) <= 1e-9 * Math.max(1, Math.abs(value)))) continue;
          made.pull({[row]: value});
          const text = reading.textContent;
          expect(text.startsWith(cap(stretchSaid(r, k))), `${name}: pulled to ${value}, inside ${lo} to ${hi}, the reading names that stretch first: ${text}`);
          expect(!text.includes(" lies outside ") && !backwards(text) && !twin(text) && !wrong(text), `${name}: pulled to ${value}, inside ${lo} to ${hi}, the reading says: ${text}`);
        }
      });
      made.pull(null);
      if (tabs.length) click(tabs[t]);
    }
    if (shows.plan && shows.decide?.[row] && String(shows.decide[row].best) !== String(shows.decide[row].anyway)) {
      const found = !["every", "proved"].includes(shows.plan.how), plan = (shows.plan.broken || []).length ? "closest plan" : "best plan";
      expect(key.includes(`${plan} found, as you expect`) === found && (found || key.includes(`${plan}, as you expect`)),
             `${name}: the key says the ${plan} was ${found ? "found by a search" : "proved"}: ${key.slice(0, 300)}`);
    }
    if ((shows.plan?.broken || []).length) expect(!key.includes("best plan") && !verdict.textContent.includes("best plan"),
                                                  `${name}: a plan that breaks a need is never called the best: ${verdict.textContent}`);
    // The rest of each plan, named choice by choice with its own value, whatever order the keys of decide came in.
    for (const [other, given] of Object.entries(shows.decide || {})) {
      if (other === row || given.options) continue;
      for (const [whose, value, said] of [["best plan", given.best, "best plan ("], ["best plan", given.best, "best plan found ("],
                                          ["closest plan", given.best, "closest plan ("], ["closest plan", given.best, "closest plan found ("],
                                          ["anyway", given.anyway, "would do anyway ("]])
        if (Number.isInteger(value) && key.includes(said))
          expect(new RegExp(`\\b${label(other)} ${num(value).replace(".", "\\.")}\\b`).test(key), `${name}: on ${row}'s tab the key gives ${label(other)} its ${whose} value ${num(value)}: ${key.slice(0, 400)}`);
    }
  });

  // The move: from the reader's own setting to the nearest bar where even the worst found will do. The page makes it for a
  // reader who has not picked a setting yet, as in a form just drawn; the keys above picked one in this form.
  if (tabs.length) click(tabs[0]);
  const first = rows[0], meets = shows.meets[first], reach = shows.reach[first];
  const own = shows.decide?.[first] ? shows.decide[first].anyway : shows.quantities[first].best;
  const at = shows.decide?.[first]?.options ? reach.findIndex(cells => String(cells[0]) === String(own))
    : reach.reduce((b, cells, i) => Math.abs(cells[0] - own) < Math.abs(reach[b][0] - own) ? i : b, 0);
  const fresh = new Element("div");
  show(fresh, check).move();
  const good = meets.map((ok, i) => ok ? i : -1).filter(i => i >= 0);
  const to = good.length ? good.reduce((a, b) => Math.abs(b - at) < Math.abs(a - at) ? b : a) : at;
  const moved = fresh.querySelector("p.scipy-reading").textContent;
  expect(marked(fresh)[0] === to, `${name}: the move ends at bar ${to}, the nearest that holds, not ${marked(fresh)[0]}`);
  if (!good.length) expect(moved.startsWith("At no setting SciPy tried"), `${name}: with no bar that holds, the move says so`);
  else if (to !== at) expect(/^The nearest setting to (what you would do anyway|what you lean to|the best guess) where even the worst found is/.test(moved), `${name}: the move says why it stops there`);

  // The thread: one quantity moved walks to its bar; between two bars both are marked; anything else has nothing.
  const numeric = !shows.decide?.[first]?.options;
  made.pull({[first]: reach[2][0]});
  expect(marked(host)[0] === 2 && reading.textContent.startsWith(label(first)[0].toUpperCase()), `${name}: a pull to a bar's own setting reads that bar`);
  // The thread gives the result it works out with the world: that is not a quantity the reader moved.
  made.pull(null);
  made.pull({[first]: reach[2][0], [shows.result.name]: 1.5});
  expect(marked(host)[0] === 2 && reading.textContent.startsWith(label(first)[0].toUpperCase()), `${name}: a pull that carries the result follows the quantity moved: ${reading.textContent}`);
  if (numeric) {
    const between = (reach[2][0] + reach[3][0]) / 2;
    made.pull({[first]: between});
    expect(JSON.stringify(marked(host)) === "[2,3]", `${name}: a pull between two bars marks both: ${marked(host)}`);
    expect(reading.textContent.includes("No bar stands at") && reading.textContent.includes("The bars either side") && !twin(reading.textContent),
           `${name}: and says no bar stands there, written apart from the bars either side: ${reading.textContent}`);
    expect(!backwards(reading.textContent), `${name}: a pull writes a stretch backwards: ${backwards(reading.textContent)}`);
    const holds = shows.holds[first] || [];
    const r = asRow(first);
    if (holds.length > 2 && !holds.some((_, k) => stretchSaid(r, k) === null))
      expect(reading.textContent.includes(`, and in ${holds.length - 2} more stretch${holds.length > 3 ? "es" : ""}, `), `${name}: a pull names two stretches and counts the rest: ${reading.textContent}`);
    // Pulled into a stretch, the lead names that stretch first.
    const inner = holds.findIndex(([lo, hi]) => lo < hi && reach.some(cells => cells[0] > lo && cells[0] < hi));
    if (inner >= 0 && stretchSaid(r, inner)) {
      const [lo, hi] = holds[inner], into = reach.find(cells => cells[0] > lo && cells[0] < hi)[0], next = reach.find(cells => cells[0] > into)?.[0];
      const there = next !== undefined && next <= hi ? (into + next) / 2 : into;
      made.pull({[first]: there});
      const lead = stretchSaid(r, inner);
      if (there !== into) expect(reading.textContent.startsWith(cap(lead)), `${name}: pulled to ${there}, inside ${lo} to ${hi}, the lead names that stretch first: ${reading.textContent}`);
    }
    const low = (shows.decide?.[first] || shows.quantities[first]).low;
    made.pull({[first]: low - 1000});
    expect(reading.textContent.includes("It has nothing for"), `${name}: a pull outside the range has nothing: ${reading.textContent}`);
  }
  if (rows.length > 1) {
    const second = rows[1], other = shows.reach[second][1][0];
    made.pull({[first]: reach[1][0], [second]: other});
    expect(reading.textContent.includes("held one quantity at a time"), `${name}: two moved at once have nothing: ${reading.textContent}`);
    expect(marked(host).length === 0, `${name}: and no bar stays marked`);
  }
  // Pulls whose place the reading must say: inside a stretch, outside every one, or at an edge its words round in.
  for (const {row, value, starts, has} of check.pulls || []) {
    made.pull({[row]: value});
    const text = reading.textContent;
    expect((!starts || text.startsWith(starts)) && (!has || text.includes(has)) && !twin(text) && !wrong(text),
           `${name}: pulled ${row} to ${value}, the reading should ${starts ? "start " + JSON.stringify(starts) : ""} ${has ? "say " + JSON.stringify(has) : ""}: ${text}`);
  }
  if (tabs.length) click(tabs[0]);
  made.pull({nothing_like_it: 3});
  expect(reading.textContent.includes("did not hold nothing like it"), `${name}: a quantity SciPy did not hold has nothing`);
  made.pull(null);
  expect(marked(host)[0] === at, `${name}: null goes back to the reader's own setting`);

  // The glyph under the sentence: one mark per bar of the first quantity, and a press replays the move.
  const sentence = new Element("p");
  sentence.textContent = check.details.says;
  new Element("div").append(sentence, host);  // As the page puts them: the form right after its own sentence.
  glyph(sentence, check);
  const mark = sentence.querySelector("button");
  expect(mark && mark.classes().includes("scipy-glyph"), `${name}: the glyph sits with the sentence`);
  const finite = reach.filter(cells => cells[1] !== null && cells[2] !== null).length;
  expect(mark.querySelectorAll("rect").length === finite, `${name}: the glyph draws a mark for each bar`);
  // Each mark coloured as its bar is: grey where the worst found breaks a need, else blue where it will do and pink where not.
  const drawn = reach.filter(cells => cells[1] !== null && cells[2] !== null);
  const colours = mark.querySelectorAll("rect").map(r => r.getAttribute("class"));
  const wanted = reach.map((cells, i) => [cells, i]).filter(([cells]) => drawn.includes(cells))
    .map(([cells, i]) => shows.decide && cells[4] ? "broken" : shows.meets[first][i] ? "inside" : "beyond");
  expect(JSON.stringify(colours) === JSON.stringify(wanted), `${name}: the glyph colours each mark as the form does: ${colours} against ${wanted}`);
  made.pull({[first]: reach[0][0]});
  click(mark);
  expect(marked(host)[0] === to, `${name}: pressing the glyph replays the move`);

  // Its mark on the claim's thread: along each quantity's own scale, each stretch SciPy returned, and nothing else.
  expect(typeof made.mark === "function", `${name}: the form gives a mark for the thread`);
  const given = row => shows.decide?.[row] || shows.quantities?.[row];
  const scales = rows.filter(row => !given(row).options).slice(0, 2), ends = Object.fromEntries(scales.map(row => [row, [given(row).low, given(row).high]]));
  const chartOf = ranges => ({names: scales, result: "the_result", order: [...scales, "the_result"], ranges,
    at: (n, v) => ranges[n] && Number.isFinite(v) ? {x: 100 + 200 * scales.indexOf(n), y: 300 - 250 * (v - ends[n][0]) / (ends[n][1] - ends[n][0] || 1)} : null,
    along: () => ({x: 0, y: -1})});
  const pointsOf = node => node.tagName === "circle" ? [[Number(node.getAttribute("cx")), Number(node.getAttribute("cy"))]]
    : node.getAttribute("d").slice(1).split("L").map(pair => pair.split(" ").map(Number));
  const layer = new Element("g"), whole = chartOf(ends);
  made.mark(layer, whole);
  const runs = layer.children, wantedRuns = scales.flatMap(row => (shows.holds[row] || []).map(stretch => [row, stretch]));
  expect(runs.length === wantedRuns.length, `${name}: one mark on the thread for each stretch where even the worst found will do: ${runs.length} of ${wantedRuns.length}`);
  wantedRuns.forEach(([row, [low, high]], k) => {
    const pts = runs[k] ? pointsOf(runs[k]) : [], a = whole.at(row, low), b = whole.at(row, high), near = (p, q) => p && q && Math.abs(p[0] - q.x) <= .06 && Math.abs(p[1] - q.y) <= .06;
    // A stretch shorter than a pixel on the scale is a dot where it starts.
    const dot = a && b && Math.hypot(a.x - b.x, a.y - b.y) < 1;
    expect(near(pts[0], a) && (dot ? pts.length === 1 : near(pts[pts.length - 1], b)), `${name}: the mark on ${row} runs from ${low} to ${high} on its own scale`);
  });
  // A scale shorter than SciPy's range keeps the mark on the scale, and a thread without SciPy's quantities gets none.
  if (scales.length) {
    const row = scales[0], [lo, hi] = ends[row], half = {...ends, [row]: [(lo + hi) / 2, hi]}, cut = chartOf(half), floor = cut.at(row, (lo + hi) / 2).y;
    const short = new Element("g");
    made.mark(short, cut);
    expect(short.children.flatMap(pointsOf).filter(p => p[0] === 100).every(p => p[1] <= floor + .06), `${name}: the mark stays on a shorter scale of ${row}`);
  }
  const none = new Element("g");
  made.mark(none, {names: ["something_else"], result: "r", order: ["something_else", "r"], ranges: {something_else: [0, 1]}, at: () => ({x: 1, y: 1}), along: () => ({x: 0, y: -1})});
  expect(none.children.length === 0, `${name}: no mark where the thread has none of SciPy's quantities`);

  // Drawn again under a pulled thread: the thread tells the new form the pulled world, and then the page asks for the
  // one move as the sentence is read. The form keeps the pull on show; back on its own world the move plays.
  {
    const again = new Element("div"), redrawn = show(again, check), line = again.querySelector("p.scipy-reading");
    const k = [2, 3, 1].find(i => i < reach.length && String(reach[i][0]) !== String(own));
    redrawn.pull({[first]: reach[k][0], [shows.result.name]: 1.5});
    const there = [line.textContent, JSON.stringify(marked(again))].join("|");
    redrawn.move();
    expect([line.textContent, JSON.stringify(marked(again))].join("|") === there, `${name}: the page's move undid a pull the thread still shows: ${line.textContent}`);
    redrawn.pull(null);
    redrawn.move();
    expect(marked(again)[0] === to, `${name}: back on its own world, the move does not play: ${marked(again)}`);
  }

  // A bar with numbers that the move would leave: the furthest from where the move ends, and not where it starts if it can be.
  const away = reach.map((cells, i) => [cells, i]).filter(([cells, i]) => i !== to && cells[1] !== null && cells[2] !== null).map(([, i]) => i)
    .sort((a, b) => (b !== at) - (a !== at) || Math.abs(b - to) - Math.abs(a - to))[0];

  // Where the page draws the sentence a second time, the copy's reading speaks only while the reader works in it, so that a
  // pull both forms answer is read out once (milfoil/web/solvers/README.md). Moving between its own controls keeps it on.
  {
    const copied = new Element("div");
    show(copied, check, {copy: true});
    const live = node => node.querySelector("p.scipy-reading").getAttribute("aria-live");
    const tell = (type, event = {}) => (copied.listeners[type] ?? []).forEach(listen => listen(event));
    const heard = [live(copied)];
    tell("focusin");
    heard.push(live(copied));
    tell("focusout", {relatedTarget: copied.querySelector("button")});
    heard.push(live(copied));
    tell("focusout", {relatedTarget: null});
    heard.push(live(copied), live(host));
    expect(heard.join() === "off,polite,polite,off,polite",
      `${name}: a copy's reading speaks as ${heard.slice(0, 4).join(", then ")} as the reader comes, moves within and leaves; the reading's as ${heard[4]}`);
  }

  // Every control the keyboard reaches has its own name, so the page gives it back the focus when it draws the claim again:
  // in a form put where the page puts it, the one that had the focus has it again in the form drawn after it.
  {
    const frames = [], raf = globalThis.requestAnimationFrame;
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    const room = new Element("div");
    room.connected = true;
    const drawn = () => {
      const place = new Element("div");
      place.className = "solver-form";
      place.dataset.solver = "scipy";
      room.replaceChildren(place);
      show(place, check);
      return [...place.descendants()].filter(node => node.tagName === "button" || node.tabIndex >= 0);
    };
    const named = drawn().map(node => node.dataset.figureControl);
    expect(named.length && named.every(control => control?.startsWith("scipy-")) && new Set(named).size === named.length,
      `${name}: the form's controls are named ${named}`);
    for (const control of named.filter(Boolean)) {
      room.querySelectorAll("[data-figure-control]").find(node => node.dataset.figureControl === control).focus();
      const back = keepFocus(room);
      drawn();
      back();
      frames.splice(0).forEach(fn => fn());
      const now = document.activeElement;
      expect(now?.isConnected && now.dataset.figureControl === control, `${name}: ${control} has not got the focus back in the form drawn again`);
    }
    globalThis.requestAnimationFrame = raf;
  }

  // The page makes the one move when the sentence is read, and the reader may have picked a setting before that, with the
  // keys or on a bar. The move leaves what they picked, still and in motion, and the focus with it.
  if (away !== undefined) {
    const motion = document.documentElement.dataset.motion, media = globalThis.matchMedia, later = globalThis.setTimeout, cancel = globalThis.clearTimeout;
    const timers = new Map();
    let count = 0;
    globalThis.setTimeout = fn => (timers.set(++count, fn), count);
    globalThis.clearTimeout = key => timers.delete(key);
    const played = () => { for (let n = 0; timers.size && n < 1000; n++) { const [key, fn] = timers.entries().next().value; timers.delete(key); fn(); } };
    for (const calm of [true, false]) {
      document.documentElement.dataset.motion = calm ? "reduced" : "full";
      globalThis.matchMedia = () => ({matches: calm});
      for (const way of ["keys", "bar"]) {
        const again = new Element("div"), drawn = show(again, check), line = again.querySelector("p.scipy-reading");
        const strip = again.querySelector("div.scipy-chart");
        strip.focus();
        if (way === "keys") { press(strip, "Home"); for (let i = 0; i < away; i++) press(strip, "ArrowRight"); }
        else click(bars(again).find(g => g.getAttribute("data-i") === String(away)).querySelectorAll("rect").find(node => node.classes().includes("hit")));
        played();
        const picked = [line.textContent, JSON.stringify(marked(again))].join("|");
        drawn.move();
        played();
        expect([line.textContent, JSON.stringify(marked(again))].join("|") === picked && document.activeElement === strip,
          `${name}: ${calm ? "still" : "in motion"}, the page's move undid the setting the reader picked on a ${way === "keys" ? "key" : "bar"}: bar ${away}, now ${marked(again)}`);
      }
    }
    Object.assign(globalThis, {matchMedia: media, setTimeout: later, clearTimeout: cancel});
    document.documentElement.dataset.motion = motion;
  }

  // A sentence drawn twice, as the full record repeats the reading's, has a form after each. Each glyph plays the move of the
  // form after its own sentence, not of the one drawn last.
  if (away !== undefined) {
    const page = new Element("div");
    const copies = [false, true].map(copy => {
      const sentence = new Element("p"), place = new Element("div");
      sentence.textContent = check.details.says;
      page.append(sentence, place);
      glyph(sentence, check);
      const drawn = show(place, check, {copy});
      drawn.pull({[first]: reach[away][0]});
      return {sentence, place, drawn};
    });
    click(copies[0].sentence.querySelector("button"));
    expect(marked(copies[0].place)[0] === to && marked(copies[1].place)[0] === away,
      `${name}: the reading's glyph played ${marked(copies[0].place)[0] === to ? "its own move" : "the copy's move"}: bars ${marked(copies[0].place)} and ${marked(copies[1].place)}`);
    // A press on the copy's glyph counts as working in the copy: its reading speaks the move it plays, until the focus
    // leaves the glyph or the page pulls a thread.
    const press = copies[1].sentence.querySelector("button"), live = node => node.querySelector("p.scipy-reading").getAttribute("aria-live");
    const heard = [live(copies[1].place)];
    click(press);
    const played = marked(copies[1].place)[0];
    heard.push(live(copies[1].place));
    (press.listeners.focusout ?? []).forEach(listen => listen({relatedTarget: null}));
    heard.push(live(copies[1].place));
    click(press);
    document.activeElement = null;
    copies[1].drawn.pull(null);
    heard.push(live(copies[1].place), live(copies[0].place));
    expect(played === to && heard.join() === "off,polite,off,off,polite",
      `${name}: the copy's glyph played bar ${played} and its reading spoke as ${heard.slice(0, 4).join(", then ")}; the reading's as ${heard[4]}`);
  }

  // With the page's voice, as the desk draws its forms, the reading speaks only where the reader works. A pull of this
  // claim, and putting it back, with the reader on another claim, says nothing. A drag on this claim's thread is read out
  // once, when it lets go, by the reading alone. A press on the copy's glyph, in the sentence before the copy, reads the
  // copy's move out there, and the reading says nothing.
  if (away !== undefined) {
    const page = new Element("div"), item = new Element("li"), elsewhere = new Element("li"), record = new Element("div");
    const knob = new Element("button"), other = new Element("button"), readingPlace = new Element("div");
    const copySentence = new Element("p"), copyPlace = new Element("div");
    page.connected = true;
    page.append(item, elsewhere, record);
    item.append(knob, readingPlace);
    elsewhere.append(other);
    record.append(copySentence, copyPlace);
    readingPlace.closest = selector => selector === "li" ? item : null;
    copySentence.textContent = check.details.says;
    glyph(copySentence, check);
    const near = show(readingPlace, check, {voice}), far = show(copyPlace, check, {copy: true, voice});
    const readingOf = place => place.querySelector("p.scipy-reading"), heard = [];
    for (const [where, node] of [["reading", readingOf(readingPlace)], ["copy", readingOf(copyPlace)]]) {
      const replace = node.replaceChildren, append = node.append;
      let inside = false;
      node.replaceChildren = function (...nodes) {
        inside = true;
        try { replace.apply(this, nodes); } finally { inside = false; }
        if (this.getAttribute("aria-live") !== "off") heard.push([where, this.textContent]);
      };
      node.append = function (...nodes) {
        append.apply(this, nodes);
        if (!inside && this.getAttribute("aria-live") !== "off") heard.push([where, this.textContent]);
      };
    }
    const told = () => JSON.stringify(heard.splice(0)), both = world => { near.pull(world); far.pull(world); };
    const at = i => ({[first]: reach[i][0]});
    tellWindow("keydown", other);
    both(at(away));
    both(null);
    const put = told();
    expect(put === "[]", `${name}: with the reader on another claim, a pull of this one and putting it back read out ${put}`);
    tellWindow("pointerdown", knob);
    for (const i of [away, to, away]) both(at(i));
    const during = told();
    tellWindow("pointerup", knob);
    await new Promise(resolve => setTimeout(resolve, 5));
    const after = JSON.parse(told());
    expect(during === "[]" && after.length === 1 && after[0][0] === "reading" && after[0][1] === readingOf(readingPlace).textContent,
           `${name}: a drag on the claim's thread read out ${during} while held, and ${JSON.stringify(after)} when it let go`);
    tellWindow("keydown", other);
    both(at(away));
    told();
    const press = copySentence.querySelector("button");
    tellWindow("click", press);
    click(press);
    const played = JSON.parse(told());
    expect(played.length && played.every(([where]) => where === "copy") && played.at(-1)[1] === readingOf(copyPlace).textContent,
           `${name}: the copy's glyph, with the page's voice, read out ${JSON.stringify(played)}`);
  }

  const text = words(host) + " " + words(sentence);
  for (const bad of ["NaN", "undefined", "Infinity", "[object"]) expect(!text.includes(bad), `${name}: nothing reads ${bad}`);
}
console.log(failures.length ? failures.join("\n") : "");
console.log(`${failures.length} problems`);
process.exit(failures.length ? 1 : 0);
