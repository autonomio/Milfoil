// SymPy's living form, driven in node with evidence SymPy really returned (tests/fixtures/sympy_checks.json, written by
// tests/test_solver_sympy.py). Each case has one pulled world and what SymPy finds there, so the form's answers for that
// world are checked against the solver's own, not against the form's arithmetic. Give another fixture as the argument, or
// none for that one.
import {Element} from "./dom.mjs";
import {readFileSync} from "node:fs";
import {work} from "../milfoil/web/rule.js";
import * as form from "../milfoil/web/solvers/sympy.js";

const cases = JSON.parse(readFileSync(process.argv[2] ?? new URL("./fixtures/sympy_checks.json", import.meta.url), "utf8"));
const problems = [];
const check = (ok, what) => { if (!ok) problems.push(what); };
const sleep = ms => new Promise(done => setTimeout(done, ms));
let reduced = true;
globalThis.matchMedia = query => ({matches: reduced && query.includes("reduce")});
const numbers = text => [...String(text).replaceAll("−", "-").replaceAll(",", "").matchAll(/-?\d*\.?\d+(?:e-?\d+)?/g)].map(m => Number(m[0]));
const near = (a, b, within = 6e-3) => Math.abs(a - b) <= within * Math.max(Math.abs(a), Math.abs(b), 1e-12);
const link = (place, name) => place.querySelectorAll(".sympy-link").find(node => node.dataset.name === name);
const value = (place, name) => link(place, name)?.children[0]?.textContent ?? null;
// All the form says of a world: the sentence for it, each scale's tip and the steps.
const shown = place => [place.querySelector(".sympy-here")?.textContent,
  ...place.querySelectorAll(".sympy-link").map(node => node.children.map(child => child.textContent).join(" ")),
  ...place.querySelectorAll(".sympy-step").map(item => item.textContent)].join("|");

for (const [name, {check: evidence, pulled}] of Object.entries(cases)) {
  const shows = evidence.details.shows, rule = shows.rule;
  const place = new Element("div");
  const made = form.show(place, evidence, {});
  check(made && ["move", "pull", "mark"].every(key => typeof made[key] === "function"), `${name}: show gives move, pull and mark`);
  if (!made) continue;
  check(place.querySelector(".sympy-law")?.textContent.includes(shows.law), `${name}: the law is drawn as SymPy wrote it`);
  if (shows.comes_down_to) check(place.querySelector(".sympy-core")?.textContent.includes(shows.comes_down_to.text), `${name}: what it comes down to`);
  // At the best guess every tip is what SymPy found there, with the number SymPy's sentences give it, so that one flip
  // has one number.
  for (const quantity of shows.moves) {
    const found = numbers(value(place, quantity)), flips = (shows.flips[quantity] ?? []).slice(0, 2);
    check(flips.length ? found.length === flips.length && found.every((v, i) => near(v, flips[i])) : link(place, quantity).dataset.state === "never",
      `${name}: the tip on ${quantity} at the best guess is SymPy's (${value(place, quantity)} against ${flips})`);
    const told = shows.told?.[quantity], unit = quantity === shows.result ? shows.unit : shows.units?.[quantity];
    if (told) check(value(place, quantity) === told.slice(0, 2).join(" or ") + (unit && unit.length <= 24 ? ` ${unit}` : ""),
      `${name}: the tip on ${quantity} reads as SymPy's sentence has it (${value(place, quantity)} against ${told})`);
  }
  const steps = place.querySelectorAll(".sympy-step");
  const stepped = Object.keys(shows.cost).filter(quantity => !(shows.absent ?? []).includes(quantity));
  check(steps.length === Math.min(4, stepped.length), `${name}: one step more for each quantity that the law depends on`);
  const top = shows.moves[0];
  if (steps.length && shows.cost[top].adds) check(near(numbers(steps[0].textContent).at(-1), Math.abs(shows.cost[top].adds)),
    `${name}: the first step is SymPy's own (${steps[0].textContent})`);
  // Each step names its quantity as SymPy's sentences do: a capital to start a word, never on a symbol such as t or pH.
  const named = steps.map(item => item.textContent.split(",")[0]);
  const stepping = shows.moves.filter(key => !(shows.absent ?? []).includes(key) && Number.isFinite(shows.cost[key]?.step));
  check(named.every((text, i) => {
    const quantity = stepping[i].replaceAll("_", " "), first = quantity.split(" ")[0];
    const word = first === first.toLowerCase() && first !== first.toUpperCase() && first.length > 2;
    return text === (word ? quantity[0].toUpperCase() + quantity.slice(1) : quantity);
  }), `${name}: each step keeps its quantity's case (${named})`);
  if (name === "clock") check(named.join("|") === "t|T", `${name}: t and T stay apart (${named})`);
  check(place.querySelector(".sympy-here")?.textContent === "", `${name}: nothing more is said at the best guess`);
  // What it takes as given, in SymPy's own sentence: one writer for the numbers, the sentence's.
  const taken = shows.leans?.says, given = place.querySelector(".sympy-leans")?.textContent;
  check(taken ? evidence.details.says.includes(taken) && given === `${taken} A doubt about one place changes the law only there.` : !given,
    `${name}: the form takes as given what SymPy says it does (${given} against ${taken})`);

  // Another world: each tip is what SymPy finds with that world as the best guess.
  made.pull(pulled.world);
  for (const [quantity, places] of Object.entries(pulled.tips)) {
    const shown = value(place, quantity);
    if (shown === null) continue;
    if ((shows.absent ?? []).includes(quantity)) {
      // SymPy found the law does not depend on it, so it tips nowhere in this world either, as at the best guess.
      const caption = link(place, quantity).children[1].textContent;
      check(shown === "—" && link(place, quantity).dataset.state === "never" && caption === `${quantity.replaceAll("_", " ")}, nowhere on its range`,
        `${name}: ${quantity} drops out altogether, yet in the pulled world it reads ${shown} (${caption})`);
      continue;
    }
    if (!rule || !rule.gives[quantity]) {
      check(shown === "–" && link(place, quantity).dataset.state === "none", `${name}: no tip on ${quantity} where SymPy did not turn the rule`);
      continue;
    }
    const [low, , high] = shows.at[quantity], inside = places.filter(v => v > low && v < high).slice(0, 2);
    const found = numbers(shown);
    check(inside.length ? found.length === inside.length && found.every((v, i) => near(v, inside[i])) : link(place, quantity).dataset.state === "never",
      `${name}: in the pulled world the tip on ${quantity} is ${shown}, SymPy finds ${inside}`);
  }
  const here = place.querySelector(".sympy-here").textContent;
  check(rule ? near(numbers(here.split(" is ")[1])[0], pulled.result, 2e-3) : /no rule/.test(here),
    `${name}: the world on the thread gives ${here}, SymPy ${pulled.result}`);
  if (rule) check(place.querySelectorAll(".sympy-step").every(item => /adds|takes off/.test(item.textContent)), `${name}: steps in the pulled world`);
  // Back to the claim's own world, and a world the form does not know.
  made.pull(null);
  check(numbers(value(place, top)).every((v, i) => near(v, (shows.flips[top] ?? [])[i])), `${name}: a pull of null goes back to SymPy's`);
  made.pull({not_a_quantity: 3});
  check(place.querySelector(".sympy-here").textContent === "SymPy has nothing for this world." &&
    shows.moves.every(quantity => value(place, quantity) === "–"), `${name}: a name it does not know has nothing`);
  made.pull("words");
  check(place.querySelector(".sympy-here").textContent === "SymPy has nothing for this world.", `${name}: a world that is not one`);
  made.pull(null);

  // The page draws a claim again when a pull is let go, and its thread tells the new form that world before the form's
  // sentence is read. The move the page then asks for leaves that world on show, so that the form and the thread agree.
  // Back on the claim's own world, the move ends on SymPy's own answers as before.
  const redrawn = new Element("div");
  const again = form.show(redrawn, evidence, {});
  const own = shown(redrawn);
  again.pull(pulled.world);
  const there = shown(redrawn);
  check(there !== own, `${name}: the pulled world says something of its own`);
  again.move();
  check(shown(redrawn) === there, `${name}: the page's move undid a pull the thread still shows: ${redrawn.querySelector(".sympy-here").textContent}`);
  again.pull(null);
  again.move();
  check(shown(redrawn) === own && redrawn.querySelector(".sympy-here").textContent === "" &&
    numbers(value(redrawn, top)).every((v, i) => near(v, (shows.flips[top] ?? [])[i])), `${name}: back on its own world, the move ends on SymPy's`);

  // The move, with reduced motion: every link lit at once.
  made.move();
  check(place.querySelectorAll(".sympy-link").every(node => node.classList.contains("lit")), `${name}: reduced motion lights every scale at once`);

  // Its mark: a pink stroke across each scale where the thread's rule tips, placed only with the chart's own at and along.
  if (rule) {
    const saved = Object.fromEntries(Object.entries(shows.at).map(([key, row]) => [key, row[1]]));
    const order = [...rule.names, rule.result];
    const chart = {result: rule.result, names: rule.names, order, limit: {op: shows.claim[0], at: shows.claim[1]},
      at: (key, v) => ({x: order.indexOf(key) * 100, y: v}), along: () => ({x: 0, y: 1}),
      turn: (key, values) => rule.gives[key] ? work(rule.gives[key][0], {...(rule.fixed ?? {}), ...saved, ...values}) : null};
    const layer = new Element("g", "http://www.w3.org/2000/svg");
    made.mark(layer, chart);
    const strokes = layer.children.filter(node => node.tagName === "line" && node.getAttribute("class") === "sympy-tip");
    const turned = rule.names.filter(key => Number.isFinite(chart.turn(key, {[rule.result]: shows.claim[1]})));
    check(strokes.length === turned.length, `${name}: one stroke for each scale the rule turns (${strokes.length} of ${turned.length})`);
    for (const stroke of strokes) {
      const key = order[Math.round((Number(stroke.getAttribute("x1")) + Number(stroke.getAttribute("x2"))) / 200)];
      check(key && near((Number(stroke.getAttribute("y1")) + Number(stroke.getAttribute("y2"))) / 2, chart.turn(key, {[rule.result]: shows.claim[1]}), 1e-9),
        `${name}: the stroke on ${key} sits where the chart says the rule tips`);
    }
  }

  // The glyph, under the number the sentence gives. The stand-in has no text walker, so it follows the sentence.
  const sentence = new Element("p");
  sentence.textContent = evidence.details.says;
  const svg = form.glyph(sentence, evidence);
  check(svg && sentence.lastElementChild === svg && svg.getAttribute("class") === "sympy-glyph", `${name}: a glyph after the sentence`);
  const tips = (shows.flips[top] ?? []).length;
  if (svg && rule) check(svg.querySelectorAll("path").length === 1 && svg.querySelectorAll("circle").length === tips,
    `${name}: the glyph draws the answer along ${top} and its ${tips} tips`);
}

// The button runs the question backwards again, and with motion one scale lights after another.
reduced = false;
const {check: till} = cases.till;
const place = new Element("div");
const made = form.show(place, till, {});
made.move();
const lit = () => place.querySelectorAll(".sympy-link").filter(node => node.classList.contains("lit")).length;
check(lit() === 0, "with motion, nothing is lit before the move starts");
await sleep(60 + 420 + 40);
check(lit() >= 1 && lit() < place.querySelectorAll(".sympy-link").length, `with motion, the scales light one after another (${lit()})`);
await sleep(420 * 3);
check(lit() === place.querySelectorAll(".sympy-link").length, "every scale is lit at the end");
place.querySelector(".sympy-again").click();
check(lit() === 0, "the button starts it again");
// With motion too, the move only lights the scales: a world on the thread stays on show while they light, and after.
const away = new Element("div");
const pulledForm = form.show(away, till, {});
pulledForm.pull(cases.till.pulled.world);
const before = shown(away);
pulledForm.move();
await sleep(60 + 420 * 4 + 40);
check(away.querySelectorAll(".sympy-link").every(node => node.classList.contains("lit")) && shown(away) === before,
  `with motion, the move keeps the pulled world on show: ${away.querySelector(".sympy-here").textContent}`);
check(form.show(new Element("div"), {details: {}}, {}) === null, "no form without what SymPy returned");
// The form writes what it takes as given in SymPy's words alone, and writes nothing there without them.
const many = structuredClone(cases.caffeine.check);
many.details.shows.leans = {held: {held_1: 0.0000175, held_2: 0.0000175, held_3: 0.0000175}, says: "It takes 1.75e-05 as given, in three places."};
const counted = new Element("div");
form.show(counted, many, {});
const line = counted.querySelector(".sympy-leans")?.textContent;
check(line === "It takes 1.75e-05 as given, in three places. A doubt about one place changes the law only there.",
  `the form writes SymPy's own words for what it takes as given (${line})`);
delete many.details.shows.leans.says;
const unsaid = new Element("div");
form.show(unsaid, many, {});
check(!unsaid.querySelector(".sympy-leans"), "without SymPy's words, the form names no number it takes as given");

if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log(`${Object.keys(cases).length} cases, 0 problems`);
