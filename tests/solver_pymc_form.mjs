// Drives PyMC's living form in a small DOM stand-in, on checks the solver has just returned, and fails on anything the
// reader would be told that the draws do not show. Run by tests/test_solver_pymc_form.py with the checks' JSON files,
// each holding the check, its claim, and what the same weighing gives in Python.
import {readFileSync} from "node:fs";
import {Element} from "./dom.mjs";

const {show, glyph, read, weigh, odds} = await import("../milfoil/web/solvers/pymc.js");
// The claim's thread draws the form's mark itself. It listens to the window and reads its height. The page's voice
// listens to the window for where the reader works.
globalThis.innerHeight = 800;
const windowListeners = {};
globalThis.addEventListener = (type, fn) => (windowListeners[type] ??= []).push(fn);
globalThis.removeEventListener = (type, fn) => { windowListeners[type] = (windowListeners[type] ?? []).filter(f => f !== fn); };
const tellWindow = (type, target) => { for (const fn of windowListeners[type] ?? []) fn({type, target}); };
// A browser finds the nearest element, itself or above it, that matches: the claim's item a line belongs to.
Element.prototype.closest = function (selector) {
  for (let node = this; node; node = node.parentNode) if (node.matches?.(selector)) return node;
  return null;
};
const {drawThread} = await import("../milfoil/web/thread.js");
const {voice} = await import("../milfoil/web/solver-forms.js");
const SVG = "http://www.w3.org/2000/svg";
const flush = () => new Promise(done => setTimeout(done, 5));
function add(parent, tag, cls = "", text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
const button = (parent, text, run, cls = "") => Object.assign(add(parent, "button", cls, text), {onclick: run});
const icon = () => document.createElement("span");
const tree = node => [node, ...(node.childNodes ?? []).flatMap(tree)];
// The points of a path the mark drew, and the value a share of the draws lies below.
const points = d => d.slice(1).split("L").map(pair => pair.split(" ").map(Number));
const below = (values, p) => Float64Array.from(values).sort()[Math.round(p * (values.length - 1))];

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
const close = (a, b) => a === b || Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
const fire = (node, type) => (node.listeners[type] ?? []).forEach(fn => fn({}));
const beads = root => root.querySelectorAll("circle").filter(node => node.getAttribute("data-bead") !== null);
const threads = root => root.querySelectorAll("polyline");
const places = root => beads(root).map(b => `${b.getAttribute("cx")},${b.getAttribute("cy")}`).join(" ");
const lines = root => threads(root).map(t => t.getAttribute("points")).join(" ");
// The result's scale: its two ends as numbers, and whether these values sit on it and fill most of it: all but its
// margins, or at least 40% where it stretches to take in a limit beside them.
const ends = root => root.querySelector(".pymc-result").querySelectorAll(".pymc-end").map(t => parseFloat(t.textContent.replaceAll(",", "")));
function fits(root, values, limit) {
  const [low, high] = ends(root), least = Math.min(...values), most = Math.max(...values), step = (high - low) / 100;
  const share = least <= limit && limit <= most ? 0.85 : 0.4;
  return least >= low - step && most <= high + step && (most - least) >= share * (high - low);
}
// Frames run when the test says, with the clock far enough on that the move has ended.
const frames = [];
globalThis.requestAnimationFrame = fn => frames.push(fn);
globalThis.cancelAnimationFrame = () => frames.splice(0);
const settle = () => { for (let n = 0; frames.length && n < 1000; n++) frames.shift()(performance.now() + 60_000); };

for (const file of process.argv.slice(2)) {
  const {name, check, claim, checks, model: spec, rings, choice, worded = []} = JSON.parse(readFileSync(file, "utf8"));
  const shows = check.details.shows, model = read(shows);
  // The form words a chance as the solver's sentence does, for every share of the draws, exact halves among them: the
  // line and the sentence give the same number, and the glyph finds it there. The checks below word chances the same way.
  const unlike = worded.filter(([p, words]) => odds(p) !== words);
  expect(worded.length && !unlike.length, `${name}: the form words ${unlike.slice(0, 3).map(([p, words]) => `${p} as ${odds(p)}, not ${words}`).join("; ")}`);

  // What the page unpacks is what the solver sent. Where it sent fewer draws than it drew, they give its odds to half a draw.
  const yes = model.holds.reduce((s, h) => s + h, 0), half = 0.5 / model.count + 1e-12;
  expect(Math.abs(yes / model.count - shows.odds) <= half, `${name}: the holds sent give the odds the solver gave`);
  const plain = weigh(model, []);
  expect(Math.abs(plain.odds - shows.odds) <= half, `${name}: weighing nothing gives the solver's odds`);
  expect(model.drawn === (shows.drawn ?? shows.count) && model.drawn >= model.count, `${name}: the page knows how many worlds PyMC drew`);
  for (const ring of rings) {
    const got = weigh(model, [ring]);
    if (ring.odds === null) expect(got.odds === null, `${name}: ${JSON.stringify(ring)} has too few draws' worth, as in Python`);
    else {
      expect(close(got.odds, ring.odds) && close(got.worth, ring.worth), `${name}: a ring weighs as in Python: ${got.odds} ${ring.odds}`);
      expect(JSON.stringify(got.show) === JSON.stringify(ring.show), `${name}: a ring picks the same 100 draws as in Python`);
    }
  }

  // The form: 100 threads and 100 beads, and words that count the beads.
  const host = new Element("div");
  host.dataset.solver = "pymc";
  const form = show(host, check, {claim, checks: [check]});
  const root = host.children[0], line = root.querySelector("p.pymc-line");
  const filled = shows.show.reduce((s, i) => s + model.holds[i], 0);
  expect(threads(root).length === 100 && beads(root).length === 100, `${name}: 100 threads and 100 beads`);
  expect(beads(root).filter(b => b.classList.contains("pymc-yes")).length === filled, `${name}: filled beads are the worlds where the claim holds`);
  expect(line.textContent.includes(`In ${filled} of 100 worlds`) && line.textContent.includes(odds(shows.odds)),
         `${name}: the words count the beads: ${line.textContent}`);
  // The claim's limit as the claim gives it, to 12 digits, never rounded to the result's range.
  const limit = (Number(spec.claim[1].toPrecision(12)) + 0).toLocaleString("en", {maximumSignificantDigits: 12});
  expect(new RegExp(` ${limit.replaceAll(".", "\\.")}(?![\\d,])`).test(line.textContent), `${name}: the words write the limit as ${limit}: ${line.textContent}`);
  expect(fits(root, shows.show.map(i => model.result[i]), shows.claim[1]), `${name}: the result's scale fits the beads on show: ${ends(root)}`);
  const drawn = [places(root), lines(root)];

  // A pull of the thread on an unknown counts the draws again for that world, and null goes back.
  const first = shows.columns[0];
  form.pull({[first.name]: first.low + 0.3 * (first.high - first.low)});
  expect(line.textContent.startsWith("With ") || line.textContent.startsWith("Too few"), `${name}: a pull is weighed: ${line.textContent}`);
  const pulled = weigh(model, [{column: 0, value: first.low + 0.3 * (first.high - first.low), give: Number(root.querySelector("input.pymc-give").value) || 0}]);
  if (pulled.odds !== null) {
    expect(line.textContent.includes(odds(pulled.odds)), `${name}: the pulled words give the weighed odds: ${line.textContent}`);
    expect(beads(root).filter(b => b.classList.contains("pymc-yes")).length === pulled.show.reduce((s, i) => s + model.holds[i], 0),
           `${name}: the pulled beads are the weighed 100`);
  }
  form.pull(null);
  expect(line.textContent.includes(`In ${filled} of 100 worlds`), `${name}: a pull of null goes back: ${line.textContent}`);
  form.pull({nothing_like_it: 3});
  expect(line.textContent.startsWith("PyMC has no draws of nothing like it"), `${name}: a name it has no draws of is said so: ${line.textContent}`);
  expect(root.querySelector("g.pymc-beads").classList.contains("pymc-lost"), `${name}: and its beads do not pass for that world`);
  form.pull({[first.name]: "high"});
  expect(line.textContent.startsWith(`PyMC drew ${first.name.replaceAll("_", " ")} as numbers`) && !/\d+%/.test(line.textContent),
         `${name}: a word for an unknown PyMC drew is said so: ${line.textContent}`);
  form.pull(null);

  // The reader's own ring, so sharp that too few draws fit: no odds, and PyMC has to draw again.
  const which = root.querySelector("select.pymc-which"), spread = root.querySelector("input.pymc-give");
  which.value = "0";
  fire(which, "change");
  spread.value = String((first.high - first.low) * 1e-7);
  fire(spread, "input");
  expect(line.textContent.includes("PyMC has to draw again") && threads(root).length === 0,
         `${name}: too few draws' worth says PyMC has to draw again and shows no worlds: ${line.textContent}`);
  const counted = `Too few of the ${shows.count.toLocaleString("en")} worlds PyMC ` +
    (shows.drawn > shows.count ? `handed over, of the ${shows.drawn.toLocaleString("en")} it drew, fit` : "drew fit");
  expect(line.textContent.startsWith(counted), `${name}: and says how many worlds it drew: ${line.textContent}`);
  expect(!/\d+%/.test(line.textContent), `${name}: and gives no odds`);
  fire(root.querySelector("button.pymc-clear"), "click");
  expect(line.textContent.includes(`In ${filled} of 100 worlds`), `${name}: Clear goes back`);

  // The form's own controls stay inside the form, and none of them drops a pull the thread still shows. A press on the
  // beads plays no move while the thread is pulled: the move plays the claim's own worlds, and the beads would travel
  // through them while the words stay on the pulled one. Clear takes away the reader's ring and nothing else. Before and
  // Now wait while the thread is pulled, since PyMC kept no worlds from before your results for another world.
  const state = () => [line.textContent, places(root), lines(root)].join("|");
  const clear = root.querySelector("button.pymc-clear"), toggles = root.querySelectorAll("button.pymc-side");
  const note = root.querySelector("p.pymc-note"), noteWas = note.textContent, where = root.querySelector("input.pymc-where");
  const option = c => which.querySelectorAll("option").find(node => node.value === String(c));
  // The page draws the claim again on every pull. Each control has a name of its own there, to get the focus back by.
  const named = [which, where, spread, clear, ...toggles].map(node => node.getAttribute("data-figure-control"));
  expect(named.every(Boolean) && new Set(named).size === named.length, `${name}: the form's controls have no names of their own to get the focus back by: ${named}`);
  // With Now in focus, a pull leaves it there. A browser takes the focus off a button that is disabled.
  toggles.at(-1)?.focus();
  form.pull({[first.name]: first.low + 0.3 * (first.high - first.low)});
  const onPull = state(), saidOnPull = line.textContent, beadsOnPull = places(root);
  if (toggles.length) expect(document.activeElement === toggles.at(-1) && !toggles.at(-1).disabled, `${name}: a pull took the keyboard off Now`);
  // The line is read out each time it is written, so it is written only when its words change: the same pull again writes
  // nothing, and a ring that changes the words writes them once.
  {
    const written = [], own = Object.getOwnPropertyDescriptor(Element.prototype, "textContent");
    Object.defineProperty(line, "textContent", {configurable: true, get() { return own.get.call(this); },
                                                set(value) { written.push(String(value)); own.set.call(this, value); }});
    form.pull({[first.name]: first.low + 0.3 * (first.high - first.low)});
    const again = written.length;
    which.value = "1";
    fire(which, "change");
    const ringed = written.length - again;
    delete line.textContent;
    fire(clear, "click");
    expect(again === 0 && ringed === 1 && state() === onPull,
           `${name}: the line was written ${again} times for the same pull again and ${ringed} times for a ring: ${written.join(" | ")}`);
    toggles.at(-1)?.focus();
  }
  // While the move plays under a pull, the words stay on the pulled world: the line is read out each time it changes.
  const writes = [], text = Object.getOwnPropertyDescriptor(Element.prototype, "textContent");
  Object.defineProperty(line, "textContent", {configurable: true, get() { return text.get.call(this); },
                                              set(value) { writes.push(String(value)); text.set.call(this, value); }});
  fire(host, "pymc-move");
  const during = [line.textContent], travelled = [places(root)];
  frames.shift()?.(performance.now() + 450);
  during.push(line.textContent);
  travelled.push(places(root));
  settle();
  delete line.textContent;
  expect(state() === onPull, `${name}: a press on the beads left the pulled world: ${line.textContent}`);
  expect(travelled.every(at => at === beadsOnPull), `${name}: a press on the beads under a pull played the claim's own worlds`);
  expect(note.textContent.includes("The beads' move waits"), `${name}: the note does not say the beads' move waits: ${note.textContent}`);
  expect([...during, ...writes].every(words => words === saidOnPull),
         `${name}: while the move played under a pull, the words said another world: ${[...during, ...writes].find(words => words !== saidOnPull)}`);
  which.value = "1";
  fire(which, "change");
  expect(line.textContent !== saidOnPull, `${name}: a ring under a pull is weighed with it: ${line.textContent}`);
  fire(clear, "click");
  expect(state() === onPull, `${name}: Clear took the pull away with the ring: ${line.textContent}`);
  // The thread holds what it pulled. The form offers no ring on it, and a press on its scale rings nothing: the words
  // would name two values for it and answer for a third. The note says so, and that Reset brings it back.
  expect(option(0).disabled && !option(1).disabled, `${name}: under a pull the form offers a ring on what the thread holds`);
  which.value = "0";
  fire(which, "change");
  expect(state() === onPull && which.value === "", `${name}: a ring on what the thread holds was weighed: ${line.textContent}`);
  const hit = root.querySelector(`.pymc-scale[data-column="${first.name}"]`)?.querySelector(".pymc-hit");
  if (hit) {
    (hit.listeners.click ?? []).forEach(press => press({clientX: 100}));
    expect(state() === onPull, `${name}: a press on the scale the thread holds rang it: ${line.textContent}`);
  }
  expect(!note.hidden && note.textContent.includes(`The thread holds ${first.name.replaceAll("_", " ")}`) && note.textContent.includes("Reset on the thread"),
         `${name}: the note does not say what the thread holds: ${note.textContent}`);
  if (toggles.length) {
    // Before and Now stay in the keyboard's reach and point to the note, which says why they wait.
    expect(toggles.every(button => !button.disabled && button.getAttribute("aria-disabled") === "true" && button.getAttribute("aria-describedby") === note.id),
           `${name}: under a pull Before and Now are out of the keyboard's reach, or nothing says why they wait`);
    expect(note.textContent.includes("Before your results and Now wait"), `${name}: the note does not say why Before and Now wait: ${note.textContent}`);
    fire(toggles[0], "click");
    settle();
    expect(state() === onPull, `${name}: Before your results left the pulled world: ${line.textContent}`);
    fire(toggles[1], "click");
    settle();
    expect(state() === onPull, `${name}: Now left the pulled world: ${line.textContent}`);
  }
  // A ring already on what a pull then holds goes, and the keyboard goes from its controls, which hide, to the choice of
  // what to ring.
  form.pull(null);
  which.value = "0";
  fire(which, "change");
  where.focus();
  form.pull({[first.name]: first.low + 0.3 * (first.high - first.low)});
  expect(state() === onPull && which.value === "", `${name}: a ring on what the thread now holds stayed: ${line.textContent}`);
  expect(document.activeElement === which, `${name}: the keyboard stayed in the ring's controls, which the pull hid`);
  // A world PyMC has nothing for is said so whatever the reader rings, and Clear does not take that away.
  form.pull({[first.name]: "high"});
  const words = line.textContent;
  which.value = "1";
  fire(which, "change");
  expect(line.textContent === words, `${name}: a ring took away what the form says of a world it has nothing for: ${line.textContent}`);
  fire(clear, "click");
  expect(line.textContent === words, `${name}: and so did Clear: ${line.textContent}`);
  // Back on the claim's own world, the form is as it was, and every control is open again.
  form.pull(null);
  expect(line.textContent.includes(`In ${filled} of 100 worlds`) && places(root) === drawn[0] && note.textContent === noteWas && !option(0).disabled &&
         toggles.every(button => button.getAttribute("aria-disabled") === "false" && !button.hasAttribute("aria-describedby")),
         `${name}: back from the pull the form is not as it was: ${line.textContent} | ${note.textContent}`);

  // Before the results, where there were results.
  const sides = root.querySelectorAll("button.pymc-side");
  if (shows.before) {
    fire(sides[0], "click");
    const before = shows.before.holds.reduce((s, h) => s + h, 0);
    expect(line.textContent.startsWith(`Before your results: in ${before} of 100 worlds`) && threads(root).length === 0,
           `${name}: before the results the beads are the ones from before: ${line.textContent}`);
    expect(sides[0].getAttribute("aria-checked") === "true", `${name}: the button says which odds are shown`);
    expect(fits(root, shows.before.results, shows.claim[1]), `${name}: before the results the scale fits the beads from before: ${ends(root)}`);
    fire(sides[1], "click");
    settle();
    expect(places(root) === drawn[0] && lines(root) === drawn[1] && !root.classList.contains("pymc-moving"),
           `${name}: from before to now the beads and worlds travel to where they are drawn now`);
  } else expect(sides.length === 0, `${name}: no before and after without results`);

  // A choice: the odds PyMC worked out at each step, and nothing in between.
  if (choice) {
    const steps = shows.choices[choice], [value, chance] = steps[0];
    form.pull({[choice]: value});
    expect(line.textContent.includes(`PyMC's draws give ${odds(chance)}`), `${name}: a step of the choice is looked up: ${line.textContent}`);
    form.pull({[choice]: (steps[0][0] + steps[1][0]) / 2});
    expect(line.textContent.includes("only at") && line.textContent.includes("Ask again"), `${name}: between steps it says so: ${line.textContent}`);
    // A step's odds hold everything else as drawn. A world that moves anything else too, an unknown or another choice,
    // gets no step's odds, in whichever order it names them.
    const [last] = steps.at(-1), other = shows.columns[0], at = other.low + 0.2 * (other.high - other.low);
    const result = shows.columns.at(-1).name;
    for (const world of [{[choice]: last, [other.name]: at}, {[other.name]: at, [choice]: last}, {[choice]: last, other_choice: 3}]) {
      form.pull(world);
      expect(line.textContent.startsWith(`PyMC worked out the odds at each ${choice} only with everything else as it drew it`) &&
             !/\d+%/.test(line.textContent) && root.querySelector("g.pymc-beads").classList.contains("pymc-lost"),
             `${name}: ${JSON.stringify(world)} is shown another world's odds: ${line.textContent}`);
    }
    // The thread passes the result it works out along with every pull. Moving the choice and that result is still the
    // choice alone: the step's odds are for the worlds PyMC drew with it there.
    for (const world of [{[choice]: last, [result]: shows.claim[1] * 2}, {[result]: shows.claim[1] * 2, [choice]: last}]) {
      form.pull(world);
      expect(line.textContent.startsWith(`At ${choice.replaceAll("_", " ")} `) && line.textContent.includes(`PyMC's draws give ${odds(steps.at(-1)[1])}`),
             `${name}: ${JSON.stringify(world)} moves the choice alone, but gets: ${line.textContent}`);
    }
    form.pull(null);
  }

  // The one move ends where it started, and the glyph counts the same beads.
  form.move();
  settle();
  expect(line.textContent.includes(`In ${filled} of 100 worlds`), `${name}: the move ends on the odds now: ${line.textContent}`);
  expect(places(root) === drawn[0] && lines(root) === drawn[1], `${name}: and every bead and world where it is drawn`);
  // A pull that comes while the move plays stops it, and the pulled world is on show at once.
  fire(host, "pymc-move");
  frames.shift()?.(performance.now() + 300);
  form.pull({[first.name]: first.low + 0.3 * (first.high - first.low)});
  expect(!frames.length && !root.classList.contains("pymc-moving") && places(root) === beadsOnPull && line.textContent === saidOnPull,
         `${name}: a pull left the move playing: ${line.textContent}`);
  form.pull(null);
  // The page draws a claim again when a pull is let go, and its thread tells the new form that world before the form's
  // sentence is read. The move the page then asks for leaves that world on show, so that the form and the thread agree.
  // Back on the claim's own world, the move plays as before.
  const away = shows.columns.find(column => !column.own);
  form.pull({[away.name]: away.low + 0.2 * (away.high - away.low)});
  const there = [line.textContent, places(root), lines(root)].join("|");
  form.move();
  settle();
  expect([line.textContent, places(root), lines(root)].join("|") === there, `${name}: the page's move undid a pull the thread still shows: ${line.textContent}`);
  form.pull(null);
  form.move();
  settle();
  expect(line.textContent.includes(`In ${filled} of 100 worlds`) && places(root) === drawn[0], `${name}: back on its own world, the move does not play: ${line.textContent}`);
  const sentence = new Element("p");
  sentence.append(check.details.says);
  const mark = glyph(sentence, check);
  expect(mark?.getAttribute("aria-label").startsWith(`${filled} of 100 worlds`), `${name}: the glyph counts the beads`);
  expect(mark.querySelectorAll("circle").filter(c => c.getAttribute("class") === "pymc-glyph-yes").length === filled, `${name}: and draws them`);

  // A ring the reader made before the form's first move is theirs. The move the page asks for when the sentence is read
  // leaves it, with its words, and the focus where the reader put it.
  {
    const place = new Element("div");
    place.dataset.solver = "pymc";
    const early = show(place, check, {claim, checks: [check]});
    const own = place.children[0], ringed = own.querySelector("select.pymc-which"), says = own.querySelector("p.pymc-line");
    ringed.value = "0";
    fire(ringed, "change");
    const words = says.textContent, press = own.querySelector("button.pymc-clear");
    press.focus();
    early.move();
    settle();
    expect(ringed.value === "0" && says.textContent === words && document.activeElement === press && !own.querySelector(".pymc-detail").hidden,
           `${name}: the form's first move took away a ring the reader made before it: ${says.textContent}`);
  }
  // "The full record" draws the sentence again, as a copy. The copy does not read out a pull, which the reading's own form
  // reads out already, unless the reader is working in it.
  {
    const record = new Element("div"), sentence = add(record, "p"), place = add(record, "div");
    place.dataset.solver = "pymc";
    show(place, check, {claim, checks: [check], copy: true});
    const own = place.children[0], says = own.querySelector("p.pymc-line"), inside = own.querySelector("select.pymc-which");
    const live = () => says.getAttribute("aria-live"), send = (type, event) => (own.listeners[type] ?? []).forEach(fn => fn(event));
    expect(line.getAttribute("aria-live") === "polite", `${name}: the reading's form does not read out what it says`);
    expect(live() === "off", `${name}: the record's copy reads out a pull that the reading's form reads out too`);
    send("focusin", {target: inside});
    const working = live();
    send("focusout", {target: inside, relatedTarget: own.querySelector("input.pymc-where")});
    const within = live();
    send("focusout", {target: inside, relatedTarget: null});
    expect(working === "polite" && within === "polite" && live() === "off",
           `${name}: the record's copy does not speak while the reader works in it, or goes on speaking after: ${working}, ${within}, ${live()}`);
    // A press on the copy's glyph, in the sentence before it, plays the copy's move: the copy speaks it until the focus
    // leaves the glyph.
    fire(place, "pymc-move");
    const pressed = live();
    settle();
    (sentence.listeners.focusout ?? []).forEach(fn => fn({relatedTarget: null}));
    expect(pressed === "polite" && live() === "off", `${name}: the copy's glyph plays its move as ${pressed}, then ${live()} once the focus leaves it`);
  }

  // Its mark on the claim's thread, drawn by the thread itself while PyMC's sentence is read: on each scale of a quantity
  // PyMC drew, and on the result's, the band its worlds make, from the 5th to the 95th of each hundred and from the 25th
  // to the 75th, and a tick at the 50th. Nothing for a scale it did not draw, such as a choice.
  const said = new Element("p");
  said.getBoundingClientRect = () => ({top: 330, bottom: 356});
  const holder = new Element("div");
  holder.connected = true;
  let chart = null, calls = 0, sent = null;
  const loader = {pull(own, world) { if (own === claim) { sent = world; form.pull(world); } },
                  marks: own => own === claim ? [{solver: "pymc", sentence: said, place: host,
                                                  mark(layer, given) { chart = given; calls++; form.mark(layer, given); }}] : []};
  const thread = drawThread({holder, context: {claim, checks, model: spec}, forms: loader, add, button, icon, key: `claim-${name}`});
  settle();
  const layer = holder.querySelector('g.thread-mark[data-solver="pymc"]');
  if (!thread || !layer || !chart) { failures.push(`${name}: the thread drew no mark of PyMC's`); continue; }
  expect(layer.style.display !== "none", `${name}: PyMC's mark is not inked while its sentence is read`);
  expect(chart.order.includes(shows.columns.at(-1).name) === !!checks.some(c => c.details?.shows?.rule), `${name}: the result's scale comes with a rule`);
  const marked = () => tree(layer).slice(1).map(node => `${node.getAttribute?.("class")}|${node.getAttribute?.("data-name")}|${node.getAttribute?.("d")}`).join("\n");
  for (const scale of chart.order) {
    const c = shows.columns.findIndex(column => column.name === scale && !column.own), [low, high] = chart.ranges[scale];
    const own = layer.querySelectorAll("path").filter(node => node.getAttribute("data-name") === scale);
    if (c < 0) { expect(!own.length, `${name}: PyMC marked ${scale}, which it did not draw`); continue; }
    const at = v => chart.at(scale, Math.min(high, Math.max(low, v)));
    for (const [kind, from, to] of [["pymc-mark-band", 0.05, 0.95], ["pymc-mark-core", 0.25, 0.75]]) {
      const path = own.find(node => node.getAttribute("class") === kind), line = path && points(path.getAttribute("d"));
      const [a, b] = [at(below(model.values[c], from)), at(below(model.values[c], to))];
      expect(line && Math.hypot(line[0][0] - a.x, line[0][1] - a.y) < 0.06 && Math.hypot(line.at(-1)[0] - b.x, line.at(-1)[1] - b.y) < 0.06,
             `${name}: the ${kind} on ${scale} does not run between the draws' ${from} and ${to}`);
    }
    const tick = own.find(node => node.getAttribute("class") === "pymc-mark-middle"), mid = at(below(model.values[c], 0.5));
    const ends = tick && points(tick.getAttribute("d"));
    expect(ends && Math.hypot((ends[0][0] + ends[1][0]) / 2 - mid.x, (ends[0][1] + ends[1][1]) / 2 - mid.y) < 0.1,
           `${name}: the tick on ${scale} is not where half the draws lie on either side`);
  }
  // SVG alone, in its own layer, and taking no pointer.
  expect(tree(layer).every(node => node.namespaceURI === SVG), `${name}: the mark is not SVG alone`);
  expect(tree(layer).every(node => !Object.keys(node.listeners ?? {}).length && node.getAttribute?.("pointer-events") == null && !node.style?.pointerEvents),
         `${name}: the mark takes the pointer`);
  expect(layer.getAttribute("class") === "thread-mark" && layer.getAttribute("data-solver") === "pymc", `${name}: the mark changed its layer`);
  // Under a pull the band would be the claim's own worlds, beside a form that answers the pulled one, so there is none.
  // Back on the claim's own world, it is back as it was.
  const was = marked(), before = calls, lineWas = line.textContent;
  const step = holder.querySelector(`[data-figure-control="given-${chart.order.find(n => n !== shows.columns.at(-1).name)}"]`);
  step?.onkeydown({key: "ArrowUp", shiftKey: false, preventDefault() {}});
  await flush();
  expect(calls > before && marked() === "", `${name}: under a pull the mark still shows the claim's own band`);
  expect(line.textContent !== lineWas, `${name}: the pull did not reach the form: ${line.textContent}`);
  // What the real thread moved, and the result it passes with it, are what the form offers no ring on.
  const holds = Object.keys(sent ?? {}).map(scale => shows.columns.findIndex(column => column.name === scale)).filter(c => c >= 0);
  expect(holds.length && holds.every(c => option(c).disabled), `${name}: under the thread's pull of ${JSON.stringify(sent)} the form offers a ring on it`);
  step?.onkeydown({key: "ArrowDown", shiftKey: false, preventDefault() {}});
  await flush();
  expect(line.textContent === lineWas && marked() === was, `${name}: back on the claim's world, the band is not back as it was: ${line.textContent}`);
  expect(holds.every(c => !option(c).disabled), `${name}: back on the claim's world, the form still offers no ring on what the thread held`);
  // A choice pulled alone on the real thread, which passes the result along with it: PyMC's odds at that step, or the
  // steps it worked out, and never the words for a world that moves something else too.
  if (choice) {
    const knob = holder.querySelector(`[data-figure-control="given-${choice}"]`), result = shows.columns.at(-1).name;
    const step = () => shows.choices[choice].find(([v]) => Math.abs(v - sent?.[choice]) <= 1e-9 * Math.max(1, Math.abs(v)));
    const press = async key => { knob.onkeydown({key, shiftKey: false, preventDefault() {}}); await flush(); };
    let presses = 0;
    do {
      await press("ArrowUp");
      presses++;
      expect(sent && Object.keys(sent).sort().join() === [choice, result].sort().join(), `${name}: the thread passed ${JSON.stringify(sent)}`);
      expect(!line.textContent.includes("this world moves") && line.textContent.includes(step() ? "PyMC's draws give" : "only at"),
             `${name}: a pull of ${choice} alone on the thread, to ${sent?.[choice]}, gets: ${line.textContent}`);
    } while (!step() && presses < 40);
    expect(step() && line.textContent.includes(`PyMC's draws give ${odds(step()[1])}: the same worlds, with ${choice.replaceAll("_", " ")} there`),
           `${name}: at a step PyMC worked out, the thread's pull gets: ${line.textContent}`);
    for (let n = 0; n < presses; n++) await press("ArrowDown");
  }
  thread.dispose();

  // Names every object has, such as valueOf, are names like any other. One PyMC has no draws of is said so, with choices
  // or without, and a choice so named shows its own unit, or none.
  for (const odd of ["valueOf", "toString", "constructor", "hasOwnProperty"]) {
    let threw = null;
    try { form.pull({[odd]: 1}); } catch (error) { threw = error; }
    expect(!threw && line.textContent.startsWith(`PyMC has no draws of ${odd}`),
           `${name}: a pull of ${odd} ${threw ? "threw " + threw.message : "gets: " + line.textContent}`);
  }
  form.pull(null);
  if (choice) {
    const steps = shows.choices[choice], renamed = structuredClone(check), place = new Element("div");
    renamed.details.shows.choices = {toString: steps};
    const made = show(place, renamed, {claim: {...claim, units: {}}, checks: [renamed]});
    made.pull({toString: steps[0][0]});
    const said = place.children[0].querySelector("p.pymc-line").textContent;
    expect(said.startsWith("At toString ") && !/function|native code/.test(said), `${name}: a choice named toString, with no unit, gets: ${said}`);
  }

  // The line speaks where the reader works: on the reading, in the claim's item, and in a copy, in the copy, and only
  // when it changes. A claim put back for another claim's pull says nothing. A drag on the thread is read out once, at
  // its end, by the reading's line, even with the focus left in the copy.
  {
    const page = new Element("div"), item = add(page, "li"), elsewhere = add(page, "li"), record = add(page, "div");
    page.connected = true;
    const reading = add(item, "div"), knob = add(item, "button"), away = add(elsewhere, "button"), copiedSentence = add(record, "p"), copied = add(record, "div");
    copied.dataset.solver = "pymc";
    const near = show(reading, check, {claim, checks: [check], voice}), far = show(copied, check, {claim, checks: [check], copy: true, voice});
    copiedSentence.append(check.details.says);
    const copiedGlyph = glyph(copiedSentence, check);
    const lineOf = place => place.children[0].querySelector("p.pymc-line"), ring = copied.children[0].querySelector("select.pymc-which");
    const heard = [];
    for (const [where, node] of [["reading", lineOf(reading)], ["copy", lineOf(copied)]]) {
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
    const told = () => JSON.stringify(heard.splice(0));
    const at = share => ({[first.name]: first.low + share * (first.high - first.low)});
    const both = world => { near.pull(world); far.pull(world); };
    tellWindow("keydown", away);
    both(at(0.3));
    both(null);
    const put = told();
    expect(put === "[]", `${name}: a claim pulled and put back while the reader works on another claim read out ${put}`);
    tellWindow("keydown", knob);
    both(at(0.4));
    expect(told() === JSON.stringify([["reading", lineOf(reading).textContent]]), `${name}: a key on the claim's thread did not read out the reading's line once`);
    tellWindow("focusin", ring);
    tellWindow("pointerdown", knob);
    for (const share of [0.5, 0.6, 0.7]) both(at(share));
    expect(told() === "[]", `${name}: a drag on the thread, with the focus in the copy, was read out at its steps`);
    tellWindow("pointerup", knob);
    await flush();
    expect(told() === JSON.stringify([["reading", lineOf(reading).textContent]]),
           `${name}: a drag on the thread, with the focus in the copy, was not read out once, by the reading's line, at its end`);
    tellWindow("keydown", ring);
    both(at(0.2));
    expect(told() === JSON.stringify([["copy", lineOf(copied).textContent]]), `${name}: a key in the copy did not read out the copy's line alone`);
    both(null);
    told();
    // A press on the copy's glyph, which sits in the sentence before the copy, plays the copy's move and counts as working
    // in the copy: what the move changes in the copy's line is read out there, and the reading says nothing.
    if (shows.before) {
      tellWindow("click", copiedGlyph);
      fire(copied, "pymc-move");
      settle();
      const played = JSON.parse(told());
      expect(played.length && played.every(([where]) => where === "copy") && played.at(-1)[1] === lineOf(copied).textContent,
             `${name}: the copy's glyph played the copy's move and read out ${JSON.stringify(played)}`);
    }
  }
}

console.log(failures.join("\n"));
console.log(`${failures.length} problems`);
