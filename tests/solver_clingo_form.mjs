// Drives clingo's living form in a small DOM stand-in, against what the engine itself read in every combination of
// the unknowns. Run by tests/test_solver_clingo.py with a file of results: {name: {check, expected}}.
import {readFileSync} from "node:fs";
import "./dom.mjs";

let calm = false;
globalThis.matchMedia = () => ({matches: calm});
const queue = [];
globalThis.setTimeout = run => (queue.push(run), queue.length);
globalThis.clearTimeout = () => { queue.length = 0; };
const {glyph, show} = await import("../milfoil/web/solvers/clingo.js");

const results = JSON.parse(readFileSync(process.argv[2], "utf8"));
const problems = [];
const expect = (ok, message) => ok || problems.push(message);
const press = node => (node.listeners.click ?? []).forEach(run => run({target: node, preventDefault() {}}));
const text = (root, selector) => root.querySelector(selector)?.textContent ?? "";
const current = root => Number(root.querySelector(".clingo-current")?.dataset.mask);

for (const [name, {check, expected}] of Object.entries(results)) {
  const shows = check.details.shows, masks = Object.keys(expected).map(Number);
  const parent = document.createElement("div");
  const form = show(parent, check, {});
  const root = parent.querySelector(".clingo-form");
  const switches = root.querySelectorAll(".clingo-switch"), cells = root.querySelectorAll(".clingo-case");
  expect(cells.length === masks.length, `${name}: ${cells.length} squares for ${masks.length} combinations`);
  expect(switches.length === shows.unknowns.length, `${name}: ${switches.length} switches for ${shows.unknowns.length} unknowns`);
  expect(current(root) === shows.reference, `${name}: it opens on ${current(root)}, not on the answer given, ${shows.reference}`);

  // Every combination, looked up, against the engine's own reading of it.
  for (const mask of masks) {
    form.pull({mask});
    const want = expected[mask], headline = text(root, ".clingo-answer"), count = text(root, ".clingo-count");
    if (want.headline === null) {
      expect(/^(No case fits|These rules cannot all hold)/.test(headline), `${name} ${mask}: "${headline}" where the rules rule it out`);
    } else {
      expect(headline === want.headline, `${name} ${mask}: "${headline}", where the engine read "${want.headline}"`);
      const words = want.open === 1 ? "The rules leave this one case open." :
        `As in ${want.alike.toLocaleString("en-GB")} of the ${want.open.toLocaleString("en-GB")} cases the rules leave open.`;
      expect(count === words, `${name} ${mask}: "${count}", where the engine counts "${words}"`);
      if (want.besides) expect(text(root, ".clingo-detail") === want.besides, `${name} ${mask}: "${text(root, ".clingo-detail")}" beside the claim`);
    }
    switches.forEach((button, k) => expect(button.getAttribute("aria-checked") === String(!!(mask >> k & 1)),
      `${name} ${mask}: switch ${k} shows ${button.getAttribute("aria-checked")}`));
    for (const word of ["chance", "probab", "likely", "%"]) expect(!root.textContent.includes(word), `${name} ${mask}: it says "${word}"`);
  }

  // A switch turns its own unknown, and only the others it needs.
  form.pull(null);
  switches.forEach((button, k) => {
    form.pull(null);
    if (button.disabled) return;
    press(button);
    expect(!!(current(root) >> k & 1) !== !!(shows.reference >> k & 1), `${name}: switch ${k} did not turn its unknown`);
    expect(masks.includes(current(root)), `${name}: switch ${k} reached ${current(root)}, which cannot arise`);
  });

  // Its own move: once through every combination, back to the answer given. Asked for less motion, it stays.
  calm = true;
  form.pull(null);
  form.move();
  expect(queue.length === 0, `${name}: it moved when asked for less motion`);
  calm = false;
  form.move();
  const seen = [];
  while (queue.length) { queue.shift()(); seen.push(current(root)); }
  if (masks.length > 1) {
    expect(new Set(seen).size === masks.length, `${name}: the walk saw ${new Set(seen).size} of ${masks.length} combinations`);
    expect(seen.at(-1) === shows.reference, `${name}: the walk ended on ${seen.at(-1)}, not on the answer given`);
  }

  // A fact nobody stated: its answer is the one the engine found with it.
  for (const row of shows.silent) {
    const button = root.querySelectorAll(".clingo-doubt").find(node => node.textContent.startsWith(row.says));
    press(button);
    const found = row.answer >= 0 ? shows.answers[row.answer] : null;
    const words = found ? (shows.claim ? found.claimed : found.told) : "no case would fit the rules";
    expect(text(root, ".clingo-answer") === `If it were so that ${row.says}: ${words}.`, `${name}: "${text(root, ".clingo-answer")}" for ${row.atom}`);
    press(button);
  }

  // The drawing under the sentence: one square for each combination, up to 24.
  const line = document.createElement("p");
  const drawn = glyph(line, check);
  const squares = drawn.querySelectorAll("rect").length;
  expect(masks.length > 24 || squares === masks.length, `${name}: the glyph drew ${squares} squares for ${masks.length}`);
}
console.log(problems.length ? problems.join("\n") + `\n${problems.length} problems` : "0 problems");
process.exitCode = problems.length ? 1 : 0;
