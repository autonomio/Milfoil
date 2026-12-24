// Drives SimPy's living form in a small DOM stand-in, on checks SimPy has just returned, and fails on anything the reader
// would be told that the kept luck does not give. tests/test_solver_simpy.py runs it with one JSON file per check, each
// holding the check, its claim, and what Python's own replay gives in the worlds it pulls.
import {readFileSync} from "node:fs";
import {Element, Text} from "./dom.mjs";

// A browser lets a text node give way to others. The stand-in has no such method, so it gets one here.
Text.prototype.replaceWith ??= function (...nodes) {
  const parent = this.parentNode, at = parent.childNodes.indexOf(this);
  parent.childNodes.splice(at, 1, ...nodes.map(node => (node instanceof Element || node instanceof Text ? node : new Text(node))));
  for (const node of parent.childNodes) node.parentNode = parent;
};
globalThis.matchMedia = () => ({matches: true});  // Reduced motion: the one move shows the day still.

const {decode, each, glyph, holds, numbersAt, replay, show, taken} = await import("../milfoil/web/solvers/simpy.js");

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
const near = (a, b) => (Number.isNaN(a) && Number.isNaN(b)) || Math.abs(a - b) <= 1e-5 * Math.max(1, Math.abs(b));
const paths = (root, cls) => root.querySelectorAll("path").filter(path => path.classList.contains(cls));

for (const file of process.argv.slice(2)) {
  const {name, check, claim, pulls} = JSON.parse(readFileSync(file, "utf8"));
  const shows = check.details.shows;
  const host = new Element("div");
  const form = show(host, check, {claim, checks: [check]});
  const root = host.children[0], text = cls => root.querySelector(`p.${cls}`)?.textContent ?? "";

  if (shows.kind !== "steps") {
    // Code and the formula alone: the runs as returned, and nothing for a pulled world.
    expect(form && paths(root, "simpy-run").length === 2, `${name}: the runs are drawn`);
    expect(glyph(new Element("p"), check) === null, `${name}: no glyph where no day can be replayed`);
    form.pull({anything: 1});
    expect(/Nothing was played for this world[.]$/.test(text("simpy-note")), `${name}: a pull says nothing was played: ${text("simpy-note")}`);
    form.pull(null);
    expect(text("simpy-note") === "", `${name}: a pull of null goes back`);
    continue;
  }

  // Every kept day, replayed here from its luck, gives the number SimPy gave for it.
  const luck = decode(shows.luck), world = numbersAt(shows.rule, shows.world), total = shows.days.length;
  expect(luck.length === total, `${name}: one record of luck for each ${shows.run}`);
  const values = luck.map(day => taken(shows.measure, each(shows.measure, world, replay(shows.rule, world, day, shows.luck.grain)), shows.whole));
  const off = values.filter((value, d) => !near(value, shows.days[d])).length;
  expect(off === 0, `${name}: the replay differs from SimPy on ${off} ${shows.plural}`);
  const fine = shows.days.filter(value => holds(shows.claim, value)).length;

  // The glyph goes under the count of runs at the best guess, and the words stay as they are.
  const sentence = new Element("p");
  sentence.append(`SimPy · ${check.details.says}`);
  const before = sentence.textContent;
  expect(glyph(sentence, check) !== null && sentence.querySelector("svg.simpy-glyph") !== null, `${name}: a glyph is drawn`);
  expect(sentence.textContent === before, `${name}: the glyph changed the words`);
  const counted = sentence.querySelector("span.simpy-counted")?.textContent;
  expect(counted === `${fine} of ${total} ${shows.plural}`, `${name}: the glyph sits under the count of ${shows.plural}: ${counted}`);

  // The form: the ordinary run, one stroke for each, and words that count what the strokes show.
  expect(root.dataset.state === "given", `${name}: the form starts at the best guess`);
  expect(text("simpy-tally").endsWith(` on ${fine} of ${total} ${shows.plural}.`), `${name}: the tally counts the ${shows.plural}: ${text("simpy-tally")}`);
  const strokes = paths(root, "simpy-day");
  expect(strokes.length === total, `${name}: ${strokes.length} strokes for ${total} ${shows.plural}`);
  expect(strokes.filter(path => path.classList.contains("simpy-miss")).length === total - fine, `${name}: the missed ${shows.plural} are marked`);
  expect(!/differs from SimPy/.test(text("simpy-note")), `${name}: the page's own check holds: ${text("simpy-note")}`);
  form.move();
  const Run = shows.run[0].toUpperCase() + shows.run.slice(1);
  expect(text("simpy-readout").startsWith(`${Run} ${shows.ordinary + 1} of ${total}, an ordinary ${shows.run}: `),
    `${name}: the one move shows the ordinary ${shows.run}: ${text("simpy-readout")}`);

  // Pulled worlds: the same people with the same luck live the run again, as Python's replay says.
  for (const pull of pulls) {
    form.pull(pull.world);
    const tally = text("simpy-tally"), where = `${name}: ${JSON.stringify(pull.world)}`;
    if (pull.expect === "nothing") {
      expect(root.dataset.state === "nothing" && tally.endsWith("The page replays only what SimPy kept."), `${where} has nothing to replay: ${tally}`);
      expect(!tally.includes("more people") || (shows.who ?? "people") === "people", `${where} calls them by the steps' own name: ${tally}`);
    } else if (pull.expect === "unused") {
      expect(root.dataset.state === "given" && text("simpy-note").startsWith("The steps do not use "), `${where} is unused: ${text("simpy-note")}`);
    } else {
      expect(root.dataset.state === "pulled" && tally.includes(` on ${pull.expect} of ${total} ${shows.plural}.`), `${where} gives ${pull.expect}: ${tally}`);
      // The early sign was read at the best guess, so a pulled world draws none and its legend names none.
      expect(paths(root, "simpy-sign").length === 0 && !text("simpy-legend").includes("early sign"), `${where} shows no early sign: ${text("simpy-legend")}`);
    }
  }
  form.pull(null);
  expect(root.dataset.state === "given" && text("simpy-tally").endsWith(` on ${fine} of ${total} ${shows.plural}.`), `${name}: a pull of null goes back`);
  const signed = Boolean(shows.sign && "level" in shows.sign);
  expect(paths(root, "simpy-sign").length === Number(signed) && text("simpy-legend").includes("early sign") === signed,
    `${name}: back at the best guess, the early sign is drawn and named where there is one: ${text("simpy-legend")}`);
}
for (const failure of failures) console.log(failure);
console.log(`${failures.length} problems`);
process.exit(failures.length ? 1 : 0);
