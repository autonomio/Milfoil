// pyAgrum's living form, driven in node with the small DOM stand-in. Run by tests/test_pyagrum_form.py with a folder of
// evidence that pyAgrum's solver itself returned: node pyagrum_form.mjs FOLDER. Prints "0 problems" when all is well.
import {readFileSync} from "node:fs";
import {Element, Text} from "./dom.mjs";

// What the form needs beyond the shared stand-in: text it can split, and a walk over the text of a sentence.
Object.defineProperty(Text.prototype, "data", {get() { return this.textContent; }});
Text.prototype.splitText = function (offset) {
  const rest = new Text(this.textContent.slice(offset));
  this.textContent = this.textContent.slice(0, offset);
  const siblings = this.parentNode.childNodes;
  siblings.splice(siblings.indexOf(this) + 1, 0, rest);
  rest.parentNode = this.parentNode;
  return rest;
};
Text.prototype.replaceWith = Element.prototype.replaceWith = function (node) {
  const siblings = this.parentNode.childNodes, at = siblings.indexOf(this);
  node.parentNode?.childNodes.splice(node.parentNode.childNodes.indexOf(node), 1);
  siblings.splice(at, 1, node);
  node.parentNode = this.parentNode;
  this.parentNode = null;
};
globalThis.NodeFilter = {SHOW_TEXT: 4};
document.createTreeWalker = root => {
  const texts = [];
  (function visit(node) { for (const child of node.childNodes) child.nodeType === 3 ? texts.push(child) : visit(child); })(root);
  return {nextNode: () => texts.shift() ?? null};
};

const {glyph, show, pct, num} = await import("../milfoil/web/solvers/pyagrum.js");
const folder = process.argv[2];
const problems = [];
const expect = (ok, what) => { if (!ok) problems.push(what); };
const load = name => JSON.parse(readFileSync(`${folder}/${name}.json`, "utf8"));
const press = node => (node.listeners.click || []).forEach(handler => handler({target: node}));
const all = (root, test) => [...root.descendants()].filter(test);
const text = (root, name) => all(root, node => node.classes().includes(name)).map(node => node.textContent);

function form(name) {
  const check = load(name);
  const sentence = document.createElement("p");
  sentence.textContent = "pyagrum · " + check.details.says;
  const words = sentence.textContent;
  glyph(sentence, check);
  const place = document.createElement("div");
  const made = show(place, check, {claim: {statement: name}, checks: [check]});
  expect(made && typeof made.move === "function" && typeof made.pull === "function", `${name}: show gives move and pull`);
  expect(sentence.textContent === words, `${name}: the glyph leaves the words of the sentence as they were`);
  expect(all(sentence, node => node.classes().includes("pyagrum-glyph")).length === 1, `${name}: one glyph`);
  return {check, sentence, place, made, head: () => text(place, "pyagrum-head")[0]};
}

// The same words for numbers as the solver's own sentences.
for (const [share, said] of [[0.2388, "24%"], [0.044, "4.4%"], [0.04, "4%"], [0.0004, "under 0.1%"], [0, "0%"], [0.996, "99.6%"], [1, "100%"]])
  expect(pct(share) === said, `pct(${share}) is ${pct(share)}, not ${said}`);
for (const [value, unit, said] of [[1561.03, "pounds", "1,561 pounds"], [78.75, "euros", "78.8 euros"], [105.6, "", "106"], [5, "minutes", "5 minutes"],
                                  [1, "minutes", "1 minute"], [1, "glass", "1 glass"]])
  expect(num(value, unit) === said, `num(${value}) is ${num(value, unit)}, not ${said}`);

{ // Too much to send: the solver drops it, and the form draws nothing rather than half of it.
  const sentence = document.createElement("p"), place = document.createElement("div");
  sentence.textContent = "pyagrum · Just comparing.";
  const dropped = {details: {says: "Just comparing.", shows: {kind: "effect", drawing: null, dropped: true}}};
  glyph(sentence, dropped);
  expect(show(place, dropped) === null && place.childNodes.length === 0, "dropped: no form");
  expect(all(sentence, node => node.classes().includes("pyagrum-glyph")).length === 0, "dropped: no glyph");
}

{ // Smoking: the fair comparison, and what cutting an arrow or holding age equal shows.
  const {place, made, head, sentence} = form("whickham");
  expect(head() === "With age held equal, it is 30% against 26%.", "whickham head: " + head());
  expect(text(sentence, "pyagrum-number")[0] === "30%", "whickham: the glyph sits under 30%");
  expect(JSON.stringify(text(place, "pyagrum-value")) === '["30%","26%"]', "whickham bars: " + text(place, "pyagrum-value"));
  made.pull({cut: ["smokes", "died"]});
  expect(head() === "Without the arrow from smoking to dying within 20 years: just comparing, 21% against 33%; compared fairly, 28% against 28%.",
    "whickham cut: " + head());
  const taut = all(place, node => node.tagName === "path" && node.classes().includes("taut")).map(node => node.getAttribute("class"));
  expect(taut.filter(c => c.includes("arrow")).every(c => c.includes("link")) && taut.length === 4, "whickham cut leaves only age's links taut: " + taut);
  made.pull({hold: ["age"]});
  expect(head() === "With age held equal: 30% against 26%. That is the fair comparison.", "whickham hold: " + head());
  made.pull({rule_out: "nothing like it"});
  expect(head() === "With age held equal: 30% against 26%. That is the fair comparison.", "whickham ignores a pull it does not know");
  made.pull({});
  expect(head() === "With age held equal, it is 30% against 26%.", "whickham back: " + head());
  const chips = all(place, node => node.classes().includes("pyagrum-chip"));
  press(chips.find(chip => chip.textContent === "age → smoking"));
  expect(head().startsWith("Without the arrow from age to smoking: just comparing, 30% against 26%"), "whickham chip: " + head());
}
{ // Without ages it cannot be known, and the form says so in its own look.
  const {place, head} = form("whickham_without_age");
  expect(place.classes().includes("cannot"), "without age: the cannot-be-known look");
  expect(JSON.stringify(text(place, "pyagrum-value")) === '["?","?"]', "without age bars: " + text(place, "pyagrum-value"));
  expect(head().startsWith("These numbers cannot say what smoking does to dying within 20 years: age could drive both"), "without age: " + head());
  expect(text(place, "pyagrum-tag").includes("measure this"), "without age: measuring age is marked");
}
{ // Oak: one group nobody was counted in; the group that was seen is still shown.
  const {place} = form("oak");
  expect(JSON.stringify(text(place, "pyagrum-value")) === '["27%","?"]', "oak bars: " + text(place, "pyagrum-value"));
}
{ // Wi-Fi: the first check is marked, the worthless one too, and an answer moves the belief as pyAgrum worked it out.
  const {place, made, head} = form("wifi");
  const tags = text(place, "pyagrum-tag");
  expect(tags.includes("check first · 5 minutes") && tags.includes("worth nothing · 1 minute"), "wifi tags: " + tags);
  made.pull({answer: ["cable_slow", "yes"]});
  expect(JSON.stringify(text(place, "pyagrum-value").slice(0, 4)) === '["3.1%","16%","50%","31%"]', "wifi after yes: " + text(place, "pyagrum-value"));
  expect(head().startsWith("Suppose the answer is yes to whether the cable is slow in the evening too. Limit that device: 138 minutes"), "wifi: " + head());
  expect(!text(place, "pyagrum-tag").some(tag => tag.startsWith("worth nothing")), "wifi: worth nothing is pyAgrum's answer only");
}
{ // The boiler: the plan, and another plan when pressed.
  const {check, place, made, head} = form("boiler");
  expect(check.details.says.startsWith(head()), "boiler head is pyAgrum's own sentence: " + head());
  made.pull({plan: 0});
  expect(head() === "Replace the boiler now: 2,380 pounds on average, 819 pounds more than the best plan.", "boiler plan 0: " + head());
  expect(text(place, "pyagrum-doing")[0] === "replace the boiler", "boiler plan 0 acts in winter 1");
}
{ // The ticket: wait a week.
  const {check, head} = form("ticket");
  expect(check.details.says.startsWith(head()), "ticket head is pyAgrum's own sentence: " + head());
}
console.log(problems.length + " problems");
for (const problem of problems) console.log(" - " + problem);
