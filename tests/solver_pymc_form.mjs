// Drives PyMC's living form in a small DOM stand-in, on checks the solver has just returned, and fails on anything the
// reader would be told that the draws do not show. Run by tests/test_solver_pymc_form.py with the checks' JSON files,
// each holding the check, its claim, and what the same weighing gives in Python.
import {readFileSync} from "node:fs";
import {Element} from "./dom.mjs";

const {show, glyph, read, weigh} = await import("../milfoil/web/solvers/pymc.js");

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
const close = (a, b) => a === b || Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
const fire = (node, type) => (node.listeners[type] ?? []).forEach(fn => fn({}));
const beads = root => root.querySelectorAll("circle").filter(node => node.getAttribute("data-bead") !== null);
const threads = root => root.querySelectorAll("polyline");
const odds = p => p < 0.005 ? "under 1%" : p >= 0.995 ? "over 99%" : `${Math.round(100 * p)}%`;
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
  const {name, check, claim, rings, choice} = JSON.parse(readFileSync(file, "utf8"));
  const shows = check.details.shows, model = read(shows);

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
    // A step's odds hold everything else as drawn. A world that moves anything else too, an unknown, another choice or
    // the result as the thread moves it, gets no step's odds, in whichever order it names them.
    const [last] = steps.at(-1), other = shows.columns[0], at = other.low + 0.2 * (other.high - other.low);
    const result = shows.columns.at(-1).name;
    for (const world of [{[choice]: last, [other.name]: at}, {[other.name]: at, [choice]: last}, {[choice]: last, other_choice: 3},
                         {[choice]: last, [result]: shows.claim[1] * 2}]) {
      form.pull(world);
      expect(line.textContent.startsWith(`PyMC worked out the odds at each ${choice} only with everything else as it drew it`) &&
             !/\d+%/.test(line.textContent) && root.querySelector("g.pymc-beads").classList.contains("pymc-lost"),
             `${name}: ${JSON.stringify(world)} is shown another world's odds: ${line.textContent}`);
    }
    form.pull(null);
  }

  // The one move ends where it started, and the glyph counts the same beads.
  form.move();
  settle();
  expect(line.textContent.includes(`In ${filled} of 100 worlds`), `${name}: the move ends on the odds now: ${line.textContent}`);
  expect(places(root) === drawn[0] && lines(root) === drawn[1], `${name}: and every bead and world where it is drawn`);
  const sentence = new Element("p");
  sentence.append(check.details.says);
  const mark = glyph(sentence, check);
  expect(mark?.getAttribute("aria-label").startsWith(`${filled} of 100 worlds`), `${name}: the glyph counts the beads`);
  expect(mark.querySelectorAll("circle").filter(c => c.getAttribute("class") === "pymc-glyph-yes").length === filled, `${name}: and draws them`);
}

console.log(failures.join("\n"));
console.log(`${failures.length} problems`);
