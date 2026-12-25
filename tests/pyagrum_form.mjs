// pyAgrum's living form, driven in node with the small DOM stand-in. Run by tests/test_pyagrum_form.py with a folder of
// evidence that pyAgrum's solver itself returned: node pyagrum_form.mjs FOLDER. Prints how many problems it found, then
// each one, and leaves with 1 where it found any: "0 problems" alone when all is well.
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
const {voice} = await import("../milfoil/web/solver-forms.js");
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
  expect(![sentence, place].some(root => all(root, node => node.nodeType === 1 && node.hasAttribute("style")).length),
    `${name}: no style attribute, which the desk's content policy refuses`);
  return {check, sentence, place, made, head: () => text(place, "pyagrum-head")[0]};
}

// The same words for numbers as the solver's own sentences.
for (const [share, said] of [[0.2388, "24%"], [0.044, "4.4%"], [0.04, "4%"], [0.0004, "under 0.1%"], [0, "0%"], [0.996, "99.6%"], [1, "100%"]])
  expect(pct(share) === said, `pct(${share}) is ${pct(share)}, not ${said}`);
for (const [value, unit, said] of [[1561.03, "pounds", "1,561 pounds"], [78.75, "euros", "78.8 euros"], [105.6, "", "106"], [5, "minutes", "5 minutes"],
                                  [1, "minutes", "1 minute"], [1, "glass", "1 glass"]])
  expect(num(value, unit) === said, `num(${value}) is ${num(value, unit)}, not ${said}`);

{ // A number's noun follows it, as in the sentence: 1 point, 1 redraw.
  const check = load("whickham");
  check.details.shows = {...check.details.shows, margins: [-0.0099, 0.12], redraws: 1};
  const place = document.createElement("div");
  show(place, check, {claim: {statement: "one"}, checks: [check]});
  const note = text(place, "pyagrum-note")[0];
  expect(note === "4.4 points higher for smokers (from 1 point lower to 12 points higher in 95% of 1 redraw of the counts).",
    "one point: " + note);
}

{ // Two ends that read the same are said once, the way the solver says them: never 4.4 to 4.4.
  for (const [margins, said] of [[[0.0436, 0.0444], "(4.4 in 95%"], [[0.03, 0.06], "(3 to 6 in 95%"],
                                 [[0, 0.06], "(from no different to 6 points higher in 95%"], [[-0.0004, 0.0004], "(no different in 95%"]]) {
    const check = load("whickham");
    check.details.shows = {...check.details.shows, margins, redraws: 1000};
    const place = document.createElement("div");
    show(place, check, {claim: {statement: "once"}, checks: [check]});
    const note = text(place, "pyagrum-note")[0];
    expect(note === `4.4 points higher for smokers ${said} of 1,000 redraws of the counts).`, `once ${margins}: ` + note);
  }
}

{ // Where too few redraws kept somebody in every group, the solver sends no margin, and the form says how many were used.
  const check = load("whickham");
  check.details.shows = {...check.details.shows, margins: null, redraws: 12, few: true};
  const place = document.createElement("div");
  show(place, check, {claim: {statement: "few"}, checks: [check]});
  const note = text(place, "pyagrum-note")[0];
  expect(note === "4.4 points higher for smokers. Too few were counted in some groups to say how sure this is: only 12 of the " +
    "1,000 redraws of the counts could be used.", "few: " + note);
}

{ // A walk along the drawing cut short is said under the board.
  const check = load("whickham");
  check.details.shows = {...check.details.shows, threads: {...check.details.shows.threads, cut_short: true}};
  const place = document.createElement("div");
  show(place, check, {claim: {statement: "cut short"}, checks: [check]});
  expect(text(place, "pyagrum-key").includes("Smoking and dying within 20 years are linked in too many ways to follow them all, " +
    "so only the shortest are drawn."), "cut short: " + text(place, "pyagrum-key"));
  const whole = document.createElement("div");
  show(whole, load("whickham"), {claim: {statement: "whole"}, checks: [load("whickham")]});
  expect(!text(whole, "pyagrum-key").some(key => key.includes("too many ways")), "not cut short: nothing said");
}

{ // Too much to send: the solver drops it, and the form draws nothing rather than half of it.
  const sentence = document.createElement("p"), place = document.createElement("div");
  sentence.textContent = "pyagrum · Just comparing.";
  const dropped = {details: {says: "Just comparing.", shows: {kind: "effect", drawing: null, dropped: true}}};
  glyph(sentence, dropped);
  expect(show(place, dropped) === null && place.childNodes.length === 0, "dropped: no form");
  expect(all(sentence, node => node.classes().includes("pyagrum-glyph")).length === 0, "dropped: no glyph");
}

const values = place => text(place, "pyagrum-value");
const buttons = place => all(place, node => node.tagName === "button");

{ // Smoking: the fair comparison. Holding age equal and cutting an arrow are the form's own; the thread carries worlds.
  const {place, made, head, sentence} = form("whickham");
  expect(head() === "With age held equal, it is 30% against 26%.", "whickham head: " + head());
  expect(text(sentence, "pyagrum-number")[0] === "30%", "whickham: the glyph sits under 30%");
  expect(JSON.stringify(values(place)) === '["30%","26%"]', "whickham bars: " + values(place));
  const chips = all(place, node => node.classes().includes("pyagrum-chip"));
  press(chips.find(chip => chip.textContent === "smoking → dying within 20 years"));
  expect(head() === "Without the arrow from smoking to dying within 20 years: just comparing, 21% against 33%; compared fairly, 28% against 28%.",
    "whickham cut: " + head());
  const taut = all(place, node => node.tagName === "path" && node.classes().includes("taut")).map(node => node.getAttribute("class"));
  expect(taut.filter(c => c.includes("arrow")).every(c => c.includes("link")) && taut.length === 4, "whickham cut leaves only age's links taut: " + taut);
  press(chips.find(chip => chip.textContent === "age"));
  expect(head() === "With age held equal: 30% against 26%. That is the fair comparison.", "whickham hold: " + head());
  // A world pyAgrum worked out: everybody among the smokers.
  made.pull({smokes: "yes"});
  expect(head() === "As if everybody were among smokers: 30% died within 20 years.", "whickham everybody: " + head());
  expect(JSON.stringify(values(place)) === '["30%",""]', "whickham everybody bars: " + values(place));
  expect(text(place, "pyagrum-note")[0] === "Just comparing: 24% of smokers died within 20 years.", "whickham everybody note: " + text(place, "pyagrum-note"));
  expect(text(place, "pyagrum-tag").includes("if yes"), "whickham: the moved thing is marked: " + text(place, "pyagrum-tag"));
  expect(buttons(place).every(node => node.disabled) && place.classes().includes("pulled"), "whickham: its own controls rest while the thread is pulled");
  press(chips.find(chip => chip.textContent === "age"));
  expect(head() === "As if everybody were among smokers: 30% died within 20 years.", "whickham: a resting control changes nothing: " + head());
  made.pull({smokes: "no"});
  expect(head() === "As if everybody were among non-smokers: 26% died within 20 years.", "whickham everybody else: " + head());
  expect(JSON.stringify(values(place)) === '["","26%"]', "whickham everybody else bars: " + values(place));
  // Worlds it has nothing for: it says so, and shows no other world's answer.
  const nothing = "pyAgrum worked nothing out for this world. It has one where everybody is among smokers, and one where everybody is among non-smokers.";
  for (const world of [{age: "75 or more"}, {smokes: "yes", age: "18-24"}, {died: "yes"}, {smokes: "sometimes"}, {hold: ["age"]}]) {
    made.pull(world);
    expect(head() === nothing, `whickham ${JSON.stringify(world)}: ` + head());
    expect(JSON.stringify(values(place)) === '["",""]', `whickham ${JSON.stringify(world)} bars: ` + values(place));
    expect(!place.classes().includes("cannot"), `whickham ${JSON.stringify(world)}: nothing is not the cannot-be-known look`);
    expect(!all(place, node => node.tagName === "path" && node.classes().includes("taut") && !node.classes().includes("plain")).length,
      `whickham ${JSON.stringify(world)}: no thread is drawn taut`);
  }
  made.pull({age: "75 or more"});
  expect(text(place, "pyagrum-tag").includes("if 75 or more"), "whickham: the moved age is marked: " + text(place, "pyagrum-tag"));
  made.pull(null);
  expect(head() === "With age held equal, it is 30% against 26%.", "whickham back: " + head());
  expect(buttons(place).every(node => !node.disabled) && !place.classes().includes("pulled"), "whickham: its own controls come back");
  made.pull({smokes: "yes"});
  made.pull({});
  expect(head() === "With age held equal, it is 30% against 26%.", "whickham back from {}: " + head());
  press(chips.find(chip => chip.textContent === "age → smoking"));
  expect(head().startsWith("Without the arrow from age to smoking: just comparing, 30% against 26%"), "whickham chip: " + head());
  made.pull({smokes: "yes"});
  made.move();
  expect(head().startsWith("Just comparing"), "whickham: the move starts from just comparing: " + head());
}
{ // Without ages it cannot be known, and the form says so in its own look, in every world it has.
  const {place, made, head} = form("whickham_without_age");
  expect(place.classes().includes("cannot"), "without age: the cannot-be-known look");
  expect(JSON.stringify(values(place)) === '["?","?"]', "without age bars: " + values(place));
  expect(head().startsWith("These numbers cannot say what smoking does to dying within 20 years: age could drive both"), "without age: " + head());
  expect(text(place, "pyagrum-tag").includes("measure this"), "without age: measuring age is marked");
  made.pull({smokes: "yes"});
  expect(head() === "These numbers cannot say what share died within 20 years as if everybody were among smokers: age could drive both, " +
    "and nothing measured gets round it. Measuring age would let them.", "without age everybody: " + head());
  expect(JSON.stringify(values(place)) === '["?",""]' && place.classes().includes("cannot"), "without age everybody bars: " + values(place));
}
{ // Oak: one group nobody was counted in; the group that was seen is still shown, and so is everybody in it.
  const {place, made, head} = form("oak");
  expect(JSON.stringify(values(place)) === '["27%","?"]', "oak bars: " + values(place));
  made.pull({oak: "yes"});
  expect(head().startsWith("As if everybody were among ") && head().includes(": 27% "), "oak everybody seen: " + head());
  made.pull({oak: "no"});
  expect(head().startsWith("These numbers cannot say what share ") && head().includes("nobody was counted with"), "oak everybody unseen: " + head());
}
{ // Wi-Fi: the first check is marked, the worthless one too. Answering a check is the form's own, and a world on the thread.
  const {place, made, head} = form("wifi");
  const tags = text(place, "pyagrum-tag");
  expect(tags.includes("check first · 5 minutes") && tags.includes("worth nothing · 1 minute"), "wifi tags: " + tags);
  const cable = buttons(place).find(node => node.classes().includes("pyagrum-node") && node.textContent.startsWith("whether the cable"));
  press(cable);
  press(buttons(place).find(node => node.classes().includes("pyagrum-chip") && node.textContent === "yes"));
  const after = "Suppose the answer is yes to whether the cable is slow in the evening too. Limit that device: 138 minutes";
  expect(JSON.stringify(values(place).slice(0, 4)) === '["3.1%","16%","50%","31%"]', "wifi after yes: " + values(place));
  expect(head().startsWith(after), "wifi: " + head());
  expect(!text(place, "pyagrum-tag").some(tag => tag.startsWith("worth nothing")), "wifi: worth nothing is pyAgrum's answer only");
  made.pull({cable_slow: "yes"});
  expect(head().startsWith(after) && JSON.stringify(values(place).slice(0, 4)) === '["3.1%","16%","50%","31%"]', "wifi world: " + head());
  expect(text(place, "pyagrum-tag").includes("answered yes"), "wifi world: the answered check is marked");
  expect(buttons(place).every(node => node.disabled), "wifi: its own controls rest while the thread is pulled");
  press(cable);
  expect(all(place, node => node.classes().includes("answers"))[0].hidden === true, "wifi: a resting check asks nothing");
  made.pull({fault: "router overheats"});
  expect(head() === "Suppose it is router overheats. Buy a new router: 120 minutes on average.", "wifi known: " + head());
  expect(JSON.stringify(values(place)) === '["0%","100%","0%","0%","120 minutes"]', "wifi known values: " + values(place));
  expect(text(place, "pyagrum-tag").includes("if router overheats"), "wifi known: the cause is marked");
  for (const world of [{cable_slow: "yes", fine_alone: "no"}, {cable_slow: "maybe"}, {router: "on"}]) {
    made.pull(world);
    expect(head() === "pyAgrum worked nothing out for this world. It has one for each answer to one check, and one for each cause it could be.",
      `wifi ${JSON.stringify(world)}: ` + head());
    expect(values(place).every(value => value === ""), `wifi ${JSON.stringify(world)}: no belief, no costs: ` + values(place));
  }
  made.pull({});
  expect(head().startsWith("First check whether the cable is slow in the evening too: 106 minutes"), "wifi back: " + head());
  expect(buttons(place).every(node => !node.disabled), "wifi: its own controls come back");
}
{ // Wi-Fi with no fix to price: the check that tells the most for its cost, no cost of putting it right, and what is next.
  const {place, made, head} = form("wifi_unpriced");
  const tells = "it tells the most about the fault for what it costs.";
  expect(head() === "First check whether the router is hot to the touch: " + tells, "unpriced: " + head());
  expect(text(place, "pyagrum-tag").includes("check first · 1 minute"), "unpriced tags: " + text(place, "pyagrum-tag"));
  expect(JSON.stringify(values(place)) === '["35%","15%","30%","20%"]', "unpriced: how likely each is, and no costs: " + values(place));
  const hot = buttons(place).find(node => node.classes().includes("pyagrum-node") && node.textContent.startsWith("whether the router"));
  press(hot);
  press(buttons(place).find(node => node.classes().includes("pyagrum-chip") && node.textContent === "yes"));
  expect(head() === "Suppose the answer is yes to whether the router is hot to the touch. Most likely router overheats (57%). " +
    "Check whether it is better on the 5 GHz band next: " + tells, "unpriced after yes: " + head());
  expect(values(place).length === 4, "unpriced after yes: no costs: " + values(place));
  press(buttons(place).find(node => node.classes().includes("pyagrum-row") && node.textContent.startsWith("Neighbours")));
  expect(head() === "Suppose it is not neighbours crowd the channel. Most likely provider's line is overloaded (46%). " +
    "Check whether the router is hot to the touch next: " + tells, "unpriced ruled out: " + head());
  made.pull({fault: "router overheats"});
  expect(head() === "Suppose it is router overheats. No check can tell more.", "unpriced known: " + head());
  made.pull({router_hot: "no"});
  expect(head() === "Suppose the answer is no to whether the router is hot to the touch. Most likely neighbours crowd the channel (41%). " +
    "Check whether it is better on the 5 GHz band next: " + tells, "unpriced world: " + head());
  made.pull({});
  expect(head() === "First check whether the router is hot to the touch: " + tells, "unpriced back: " + head());
}
{ // Wi-Fi with the cable already found slow: it stays marked, and a world that changes it is one pyAgrum has nothing for.
  const {place, made, head} = form("wifi_seen");
  expect(text(place, "pyagrum-tag").includes("seen yes"), "seen: marked: " + text(place, "pyagrum-tag"));
  expect(JSON.stringify(values(place).slice(0, 4)) === '["3.1%","16%","50%","31%"]', "seen: as if answered yes: " + values(place));
  const answer = head();
  made.pull({cable_slow: "yes"});
  expect(head() === answer, "seen: restating what is seen is pyAgrum's answer: " + head());
  made.pull({cable_slow: "no"});
  expect(head().startsWith("pyAgrum worked nothing out for this world."), "seen: changing what is seen: " + head());
  expect(text(place, "pyagrum-tag").includes("if no"), "seen: the changed check is the world's: " + text(place, "pyagrum-tag"));
}
{ // The boiler: the plan, and another plan when pressed. One cost moved toward where the choice turns, and past it, is a world.
  const {check, place, made, head} = form("boiler");
  expect(check.details.says.startsWith(head()), "boiler head is pyAgrum's own sentence: " + head());
  const chances = all(place, node => node.classes().includes("pyagrum-chance-fill")).map(node => node.style.height);
  expect(JSON.stringify(chances) === '["3.00%","5.00%","12.00%","30.00%"]', "boiler: the chance in each winter: " + chances);
  const turnsAt = all(place, node => node.tagName === "li").map(node => node.textContent);
  expect(turnsAt[0] === "With the cost of acting under 2,081 pounds instead of 2,900: replace the boiler now." &&
    turnsAt[3] === "With the chance that it breaks down over 1.7 times what it is: replace the boiler now.", "boiler turns: " + turnsAt);
  const plans = buttons(place).filter(node => node.classes().includes("pyagrum-row"));
  press(plans[0]);
  expect(head() === "Replace the boiler now: 2,380 pounds on average, 819 pounds more than the best plan.", "boiler plan 0: " + head());
  expect(text(place, "pyagrum-doing")[0] === "replace the boiler", "boiler plan 0 acts in winter 1");
  made.pull({act_cost: 2000});
  expect(head() === "If the cost of acting were 2,000 pounds instead of 2,900: best to replace the boiler now. The choice turns at 2,081 pounds. " +
    "What each plan costs there was not worked out.", "boiler cheaper: " + head());
  expect(text(place, "pyagrum-doing").join("|") === "replace the boiler||||", "boiler cheaper acts now: " + text(place, "pyagrum-doing"));
  expect(values(place).slice(5).every(value => value === "") && plans.every(node => node.disabled), "boiler cheaper: no plan's cost is shown");
  expect(all(place, node => node.classes().includes("used")).length === 1, "boiler cheaper: the turn it read is marked");
  made.pull({act_cost: 2500});
  expect(head() === "If the cost of acting were 2,500 pounds instead of 2,900: still best to wait, at least through winter 1. " +
    "The choice turns at 2,081 pounds. What each plan costs there was not worked out.", "boiler a little cheaper: " + head());
  expect(text(place, "pyagrum-doing").join("|") === "wait||||", "boiler a little cheaper waits: " + text(place, "pyagrum-doing"));
  made.pull({wrong_cost: 6000});
  expect(head().startsWith("If the cost when it breaks down were 6,000 pounds instead of 3,700: best to replace the boiler now. The choice turns at 5,594 pounds."),
    "boiler dearer breakdown: " + head());
  for (const world of [{act_cost: 4000}, {act_cost: 2900 * 11}, {chance: 0.1}, {act_cost: "cheap"}, {plan: 0}, {act_cost: 2000, gain: 200}]) {
    made.pull(world);
    expect(head() === "pyAgrum worked nothing out for this world. It has only where the choice turns as one number moves, listed below.",
      `boiler ${JSON.stringify(world)}: ` + head());
    expect(text(place, "pyagrum-doing").every(doing => doing === "") && values(place).slice(5).every(value => value === ""),
      `boiler ${JSON.stringify(world)}: shows no plan`);
  }
  made.pull({act_cost: 2900});
  expect(check.details.says.startsWith(head()) && plans.every(node => !node.disabled), "boiler: its own numbers are the claim's world: " + head());
}
{ // The ticket: wait a week. Its costs differ by week, so one number for them all is a world it has nothing for.
  const {check, made, head} = form("ticket");
  expect(check.details.says.startsWith(head()), "ticket head is pyAgrum's own sentence: " + head());
  made.pull({wrong_cost: 200});
  expect(head() === "If the cost when it sells out were 200 euros instead of 150: best to buy the ticket now. The choice turns at 175 euros. " +
    "What each plan costs there was not worked out.", "ticket dearer: " + head());
  made.pull({act_cost: 60});
  expect(head().startsWith("pyAgrum worked nothing out for this world."), "ticket one cost for every week: " + head());
}
// Each form's head speaks only where the reader works: in the reading while the reader works in the claim's item, and in
// the copy while the reader works in that copy. A claim the page puts back for another claim's pull says nothing.
for (const [name, world] of [["whickham", {smokes: "yes"}], ["wifi", {cable_slow: "yes"}], ["boiler", {act_cost: 2000}]]) {
  const check = load(name), {reading, knob, away, copied} = room();
  const near = show(reading, check, {claim: {statement: name}, checks: [check], voice});
  const twin = structuredClone(check), far = show(copied, twin, {claim: {statement: name}, checks: [twin], copy: true, voice});
  const ears = listen(new Map([[reading.querySelector("p.pyagrum-head"), "reading"], [copied.querySelector("p.pyagrum-head"), "copy"]]));
  const both = world => { near.pull(world); far.pull(world); };
  tellWindow("keydown", away);
  both(world);
  both(null);
  const put = ears.told();
  tellWindow("keydown", knob);
  both(world);
  const keyed = ears.told();
  tellWindow("focusin", copied.querySelector("button"));
  both(null);
  const inCopy = ears.told();
  ears.done();
  expect(put === "", `${name}: a claim pulled and put back while the reader works on another claim read out: ${put}`);
  expect(keyed === "reading", `${name}: a key on the claim's thread read out "${keyed}", not the reading's head once`);
  expect(inCopy === "copy", `${name}: a pull while the reader works in the copy read out "${inCopy}", not the copy's head once`);
}
console.log(problems.length + " problems");
for (const problem of problems) console.log(" - " + problem);
process.exitCode = problems.length ? 1 : 0;
