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
// The page's voice listens to the window for where the reader works.
const windowListeners = {};
globalThis.addEventListener = (type, fn) => (windowListeners[type] ??= []).push(fn);
const tellWindow = (type, target) => { for (const fn of windowListeners[type] ?? []) fn({type, target}); };
const flush = () => new Promise(done => setTimeout(done, 5));
// A browser finds the nearest element, itself or above it, that matches: the claim's item a readout belongs to.
Element.prototype.closest = function (selector) {
  for (let node = this; node; node = node.parentNode) if (node.matches?.(selector)) return node;
  return null;
};

const {decode, each, glyph, holds, numbersAt, replay, show, taken} = await import("../milfoil/web/solvers/simpy.js");
const {keepFocus, voice} = await import("../milfoil/web/solver-forms.js");

const failures = [];
const expect = (ok, message) => ok || failures.push(message);
const near = (a, b) => (Number.isNaN(a) && Number.isNaN(b)) || Math.abs(a - b) <= 1e-5 * Math.max(1, Math.abs(b));
const paths = (root, cls) => root.querySelectorAll("path").filter(path => path.classList.contains(cls));
// Where the first of the day's people stands on the strip, if anyone came: the x a press there picks them by.
const firstStroke = place => ["simpy-strokes", "simpy-capped", "simpy-none"]
  .map(cls => Number(/^M([-\d.]+)/.exec(paths(place, cls)[0]?.getAttribute("d") ?? "")?.[1])).find(Number.isFinite);
// An event sent as a browser sends it: down the tree to the listeners that capture, then to the target's own, then up.
const send = (target, event) => {
  const above = [];
  for (let node = target.parentNode; node; node = node.parentNode) above.unshift(node);
  const capture = options => options === true || !!options?.capture;
  const call = (node, when) => (node.listeners[event.type] ?? []).forEach((listen, k) => { if (when(capture(node.listenerOptions[event.type][k]))) listen(event); });
  above.forEach(node => call(node, yes => yes));
  call(target, () => true);
  [...above].reverse().forEach(node => call(node, yes => !yes));
};

// The claim is tested as SimPy's sentence tests it, ties and all (issue 213): 7 of 100 is 7.000000000000001, at most 7%,
// and 29 of 100 is 28.999999999999996, at least 29%. Below 7 it is not.
expect(holds(["<=", 7, 7], 7 / 100 * 100) && holds([">=", 29, 29], 29 / 100 * 100) && !holds(["<", 7, 7], 7 / 100 * 100),
  "a tie with the claim's limit is held otherwise than SimPy's sentence holds it");

for (const file of process.argv.slice(2)) {
  const {name, check, claim, model = null, pulls} = JSON.parse(readFileSync(file, "utf8"));
  const shows = check.details.shows;
  const host = new Element("div");
  const form = show(host, check, {claim, checks: [check], model});
  const root = host.children[0], text = cls => root.querySelector(`p.${cls}`)?.textContent ?? "";
  // Every line the form can show has its place from the start (figures never jump while used): under any pull, the title
  // and the tally, and the legend and the note, each say no more than one of the unseen pairs laid in their place.
  const pairsOf = (there, cls) => (there.querySelector(`div.${cls}`)?.querySelector("div.simpy-unseen")?.children ?? [])
    .map(pair => pair.children.map(line => line.textContent));
  const inRoom = (there, cls, lines, what) => {
    const both = lines.map(line => there.querySelector(`p.${line}`)?.textContent ?? "");
    expect(pairsOf(there, cls).some(pair => pair.length === 2 && both.every((said, k) => said.length <= pair[k].length)),
      `${name}: no room laid for the ${lines.join(" and ")} holds what they say ${what}: "${both.join('" / "')}"`);
  };
  const laid = there => JSON.stringify(["simpy-head", "simpy-foot"].map(cls => pairsOf(there, cls)));
  const given = laid(root);

  if (shows.kind !== "steps") {
    // Code and the formula alone: the runs as returned, and nothing for a pulled world.
    expect(form && paths(root, "simpy-run").length === 2, `${name}: the runs are drawn`);
    expect(typeof form.mark !== "function", `${name}: no mark on the thread where no run can be replayed for its world`);
    // Each run is marked as SimPy's sentence holds it, to the last digit its verdict needs (issue 214).
    const told = /\b[Ii]n ([\d,]+) of ([\d,]+) runs\b/.exec(check.details.says);
    const held = (paths(root, "simpy-run").find(path => !path.classList.contains("simpy-miss"))?.getAttribute("d").match(/M/g) ?? []).length;
    expect(!told || Number(told[1].replaceAll(",", "")) === held, `${name}: the page holds the claim on ${held} runs, SimPy's sentence on ${told?.[1]}`);
    expect(glyph(new Element("p"), check) === null, `${name}: no glyph where no day can be replayed`);
    inRoom(root, "simpy-foot", ["simpy-legend", "simpy-note"], "at the best guess");
    form.pull({anything: 1});
    expect(/Nothing was played for this world[.]$/.test(text("simpy-note")), `${name}: a pull says nothing was played: ${text("simpy-note")}`);
    inRoom(root, "simpy-foot", ["simpy-legend", "simpy-note"], "in a pulled world");
    expect(laid(root) === given, `${name}: the room laid for the form's lines changed under a pull`);
    form.pull(null);
    expect(text("simpy-note") === "", `${name}: a pull of null goes back`);
    continue;
  }

  // Every kept day, replayed here from its luck, gives the number SimPy gave for it.
  const luck = decode(shows.luck), world = numbersAt(shows.rule, shows.world), total = shows.days.length;
  expect(luck.length === total, `${name}: one record of luck for each ${shows.run}`);
  const records = luck.map(day => replay(shows.rule, world, day, shows.luck.grain));
  const values = records.map(record => taken(shows.measure, each(shows.measure, world, record), shows.whole));
  const off = values.filter((value, d) => !near(value, shows.days[d] ?? NaN)).length;
  expect(off === 0, `${name}: the replay differs from SimPy on ${off} ${shows.plural}`);
  // The page's clock, like SimPy's, never goes back: nobody comes before the one who came before them (issue 213).
  const back = records.filter(record => record.came.some((at, i) => i > 0 && at < record.came[i - 1])).length;
  expect(back === 0, `${name}: on ${back} of ${total} ${shows.plural}, someone came before the one who came before them`);
  // On the days it replays itself, the page holds the claim as often as SimPy's sentence says it does.
  const python = / it holds on ([\d,]+) of ([\d,]+) /.exec(check.details.says);
  const holding = values.filter(value => Number.isFinite(value) && holds(shows.claim, value)).length;
  expect(Number(python?.[1].replaceAll(",", "")) === holding, `${name}: the page holds the claim on ${holding} ${shows.plural}, SimPy's sentence on ${python?.[1]}`);
  // A run gives no number where nobody came, or nobody reached the step whose wait is measured. It leaves no stroke, and
  // the tally counts it apart.
  const numbered = shows.days.filter(Number.isFinite), fine = numbered.filter(value => holds(shows.claim, value)).length;
  const nobody = "at" in shows.measure ? `nobody reached the ${shows.rule.steps[shows.measure.at].name}` : "nobody came";
  const tallied = (holding, known = numbered.length) => ` on ${holding} of ${known} ${shows.plural}` +
    (known < total ? `; on ${total - known} more, ${nobody}.` : ".");
  // A pulled world's tally keeps the shape it has at the best guess, and its note says the rest: that the world is the one
  // pulled, the runs with no number, and the tally at the best guess.
  const pulledTally = (holding, known) => ` on ${holding} of ${known} ${shows.plural}.`;
  const pulledNote = known => `In the world you pulled. ${known < total ? `On ${total - known} more, ${nobody}. ` : ""}At your best guess, `;

  // The glyph goes under the count of runs at the best guess, and the words stay as they are.
  const sentence = new Element("p");
  sentence.append(`SimPy · ${check.details.says}`);
  const before = sentence.textContent;
  expect(glyph(sentence, check) !== null && sentence.querySelector("svg.simpy-glyph") !== null, `${name}: a glyph is drawn`);
  expect(sentence.textContent === before, `${name}: the glyph changed the words`);
  const counted = sentence.querySelector("span.simpy-counted")?.textContent;
  expect(counted === `${fine} of ${numbered.length} ${shows.plural}`, `${name}: the glyph sits under the count of ${shows.plural}: ${counted}`);

  // The form: the ordinary run, one stroke for each, and words that count what the strokes show.
  expect(root.dataset.state === "given", `${name}: the form starts at the best guess`);
  expect(text("simpy-tally").endsWith(tallied(fine)), `${name}: the tally counts the ${shows.plural}: ${text("simpy-tally")}`);
  const strokes = paths(root, "simpy-day");
  expect(strokes.length === numbered.length, `${name}: ${strokes.length} strokes for ${numbered.length} ${shows.plural} with a number`);
  expect(strokes.filter(path => path.classList.contains("simpy-miss")).length === numbered.length - fine, `${name}: the missed ${shows.plural} are marked`);
  expect(!/differs from SimPy/.test(text("simpy-note")), `${name}: the page's own check holds: ${text("simpy-note")}`);
  form.move();
  const Run = shows.run[0].toUpperCase() + shows.run.slice(1);
  expect(text("simpy-readout").startsWith(`${Run} ${shows.ordinary + 1} of ${total}, an ordinary ${shows.run}: `),
    `${name}: the one move shows the ordinary ${shows.run}: ${text("simpy-readout")}`);
  // The page makes the one move when the sentence is read, and the reader may have picked a run, and someone on it, before
  // that. The move leaves what they picked, still and in motion, from the keys and from the buttons, and the focus with it.
  for (const calm of [true, false]) {
    const frames = [], raf = globalThis.requestAnimationFrame, media = globalThis.matchMedia;
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    globalThis.matchMedia = () => ({matches: calm});
    const played = () => frames.splice(0).forEach(fn => fn(performance.now() + 1e4));
    for (const way of ["keys", "buttons"]) {
      const again = new Element("div"), drawn = show(again, check, {claim, checks: [check], model});
      const there = again.children[0], strip = there.querySelector("svg"), said = () => there.querySelector("p.simpy-readout")?.textContent ?? "";
      const key = pressed => strip.listeners.keydown.forEach(listen => listen({key: pressed, preventDefault() {}}));
      const click = control => there.querySelector(`[data-figure-control="${control}"]`).listeners.click.forEach(listen => listen({}));
      strip.focus();
      if (way === "keys") { key("ArrowUp"); key("ArrowUp"); } else click(shows.worst === null ? "simpy-after" : "simpy-worst");
      key("ArrowRight");
      played();
      const picked = said(), who = paths(there, "simpy-who").length;
      drawn.move();
      played();
      expect(said() === picked && paths(there, "simpy-who").length === who && document.activeElement === strip,
        `${name}: ${calm ? "still" : "in motion"}, the page's one move undid what the reader picked with the ${way}: "${picked}" is now "${said()}"`);
    }
    globalThis.requestAnimationFrame = raf;
    globalThis.matchMedia = media;
  }
  // Where the page draws the sentence a second time, the copy's readout speaks only while the reader works in it, so that a
  // pull both forms answer is read out once (milfoil/web/solvers/README.md). Moving between its own controls keeps it on.
  {
    const copied = new Element("div");
    show(copied, check, {claim, checks: [check], model, copy: true});
    const there = copied.children[0], live = node => node.querySelector("p.simpy-readout").getAttribute("aria-live");
    const tell = (type, event = {}) => (there.listeners[type] ?? []).forEach(listen => listen(event));
    const heard = [live(there)];
    tell("focusin");
    heard.push(live(there));
    tell("focusout", {relatedTarget: there.querySelector("button")});
    heard.push(live(there));
    tell("focusout", {relatedTarget: null});
    heard.push(live(there), live(root));
    expect(heard.join() === "off,polite,polite,off,polite",
      `${name}: a copy's readout speaks as ${heard.slice(0, 4).join(", then ")} as the reader comes, moves within and leaves; the reading's as ${heard[4]}`);
    // A press that picks someone in the copy's strip comes before the focus does, and its pick is written at once.
    const pressed = new Element("div");
    show(pressed, check, {claim, checks: [check], model, copy: true});
    const readout = pressed.children[0].querySelector("p.simpy-readout"), replace = readout.replaceChildren, stroke = firstStroke(pressed);
    let spoken = null;
    readout.replaceChildren = function (...nodes) { replace.apply(this, nodes); spoken = this.getAttribute("aria-live") === "off" ? null : this.textContent; };
    if (stroke !== undefined) {
      send(pressed.children[0].querySelector("svg"), {type: "pointerdown", clientX: stroke});
      expect(spoken !== null && / The \d+(st|nd|rd|th) (came|started) /.test(spoken), `${name}: a copy's first pick in its strip, by a press, is written while its readout keeps quiet`);
    }
  }
  // The readout speaks where the reader works, by the page's voice: on the reading, in the claim's item, and in a copy, in
  // the copy, and only when it changes. A claim put back for another claim's pull says nothing. A drag on the thread is
  // read out once, at its end, by the reading's readout, even with the focus left in the copy. A key in the copy reads out
  // the copy's alone, and so does a pick in the copy's strip, once, when the pointer lets go (milfoil/web/solvers/README.md).
  const pulled = pulls.filter(one => typeof one.expect === "number").map(one => one.world);
  if (pulled.length) {
    const page = new Element("div"), item = new Element("li"), elsewhere = new Element("li"), record = new Element("div");
    const reading = new Element("div"), knob = new Element("button"), away = new Element("button"), copied = new Element("div");
    page.connected = true;
    page.append(item, elsewhere, record);
    item.append(reading, knob);
    elsewhere.append(away);
    record.append(copied);
    const near = show(reading, check, {claim, checks: [check], model, voice}), far = show(copied, check, {claim, checks: [check], model, copy: true, voice});
    const readoutOf = place => place.children[0].querySelector("p.simpy-readout"), strip = copied.children[0].querySelector("svg");
    const heard = [];
    for (const [where, node] of [["reading", readoutOf(reading)], ["copy", readoutOf(copied)]]) {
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
    const told = () => JSON.stringify(heard.splice(0)), once = where => JSON.stringify([[where, readoutOf(where === "copy" ? copied : reading).textContent]]);
    const both = world => { near.pull(world); far.pull(world); };
    tellWindow("keydown", away);
    both(pulled[0]);
    both(null);
    const put = told();
    expect(put === "[]", `${name}: a claim pulled and put back while the reader works on another claim read out ${put}`);
    tellWindow("keydown", knob);
    both(pulled[0]);
    expect(told() === once("reading"), `${name}: a key on the claim's thread did not read out the reading's readout once`);
    tellWindow("focusin", strip);
    tellWindow("pointerdown", knob);
    for (const world of [null, pulled.at(-1), null]) both(world);
    const dragged = told();
    expect(dragged === "[]", `${name}: a drag on the thread, with the focus in the copy, was read out at its steps: ${dragged}`);
    tellWindow("pointerup", knob);
    await flush();
    expect(told() === once("reading"), `${name}: a drag on the thread, with the focus in the copy, was not read out once, by the reading's readout, at its end`);
    tellWindow("keydown", strip);
    strip.listeners.keydown.forEach(listen => listen({key: "ArrowUp", preventDefault() {}}));
    expect(told() === once("copy"), `${name}: a key in the copy did not read out the copy's readout alone`);
    const stroke = firstStroke(copied);
    if (stroke !== undefined) {
      tellWindow("pointerdown", strip);
      strip.listeners.pointerdown.forEach(listen => listen({clientX: stroke}));
      const held = told();
      tellWindow("pointerup", strip);
      await flush();
      expect(held === "[]" && told() === once("copy") && / The \d+(st|nd|rd|th) (came|started) /.test(readoutOf(copied).textContent),
        `${name}: a pick in the copy's strip was not read out once, by the copy's readout, when the pointer let go: ${held}`);
    }
  }
  // The biggest miss, or the closest call, is a run with a number, and is called what it is.
  const worstButton = root.querySelectorAll("button").find(one => /^The (biggest miss|closest call)$/.test(one.textContent));
  expect(worstButton?.textContent === (holds(shows.claim, shows.days[shows.worst]) ? "The closest call" : "The biggest miss") &&
    Number.isFinite(shows.days[shows.worst]), `${name}: the button for ${shows.plural}[${shows.worst}] reads ${worstButton?.textContent}`);
  // Every run in turn: nothing is drawn from a number that is not there, and a run with no number says why.
  const svg = root.querySelector("svg"), press = key => svg.listeners.keydown.forEach(listen => listen({key, preventDefault() {}}));
  // The readout's room holds the longest words it says, so the buttons under it keep their place: on every run, with the
  // first and the last one picked, while the clock runs, and in a pulled world (figures never jump while used).
  const roomOf = there => (there.querySelector("div.simpy-spoken")?.querySelector("div.simpy-unseen")?.querySelectorAll("p") ?? []).map(line => line.textContent);
  const fits = (there, what) => {
    const said = there.querySelector("p.simpy-readout").textContent, widest = Math.max(0, ...roomOf(there).map(line => line.length));
    expect(said.length <= widest, `${name}: the readout's room, ${widest} long, is shorter than what it says ${what}: "${said}"`);
  };
  for (let d = 0; d < total; d++) {
    press("ArrowUp");
    const at = (shows.ordinary + d + 1) % total, said = text("simpy-readout");
    fits(root, `on ${shows.run} ${at + 1}`);
    for (const key of ["End", "Home"]) { press(key); fits(root, `on ${shows.run} ${at + 1}, with ${key === "End" ? "the last" : "the first"} one picked`); }
    // Also from a run in which nobody came, the arrow key goes on to the next (issue 214).
    expect(said.startsWith(`${Run} ${at + 1} of ${total}`), `${name}: the arrow key did not go on to ${shows.run} ${at + 1}: ${said}`);
    const broken = root.querySelectorAll("path").filter(path => /NaN|undefined|Infinity/.test(path.getAttribute("d") ?? "")).length;
    expect(!broken && !/\bnone\b|NaN| from 1 /.test(said), `${name}: ${shows.run} ${at + 1} draws ${broken} broken paths and says ${said}`);
    expect(Number.isFinite(shows.days[at]) || said === `${Run} ${at + 1} of ${total}: ${nobody}, so it gives no number.`,
      `${name}: ${shows.run} ${at + 1}, with no number, says ${said}`);
  }
  // Back to the run the loop ended on, with nobody picked.
  press("ArrowDown");
  press("ArrowUp");
  {
    const frames = [], raf = globalThis.requestAnimationFrame;
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    const play = root.querySelector('[data-figure-control="simpy-play"]'), begun = performance.now();
    for (const control of ["simpy-ordinary", "simpy-worst"]) {
      root.querySelector(`[data-figure-control="${control}"]`)?.listeners.click.forEach(listen => listen({}));
      play.listeners.click.forEach(listen => listen({}));
      for (const share of [.01, .3, .6, .9, 1.1]) { frames.splice(0).forEach(fn => fn(begun + share * 2600)); fits(root, `while the clock runs, at ${share}`); }
      press("End");
      fits(root, "when the clock has run, with the last one picked");
    }
    globalThis.requestAnimationFrame = raf;
    press("ArrowDown");
    press("ArrowUp");
  }
  const givenRoom = roomOf(root).join(" | ");

  // The mark on the claim's thread: one stroke for each kept run, on the inner side of the result's scale, muted where it
  // misses, with an arrow where runs go past the scale's end. A thread places values on an upright scale here.
  const top = Math.max(...shows.days.map(Math.abs)) * .8 || 1, result = model?.result ?? "result";
  const chart = {result, order: ["a", result], ranges: {[result]: [0, top]}, small: false, width: 640,
                 at: (scale, v) => (scale === result ? {x: 500, y: 240 - 200 * v / top} : null), along: () => ({x: 0, y: -1})};
  const marked = () => {
    const layer = new Element("g");
    form.mark(layer, chart);
    const strokes = paths(layer, "simpy-mark");
    return {strokes, misses: strokes.filter(path => path.classList.contains("simpy-mark-miss")).length, past: paths(layer, "simpy-mark-past").length,
            inside: strokes.every(path => { const x = Number(/^M([\d.]+)/.exec(path.getAttribute("d"))?.[1]); return x < 500 && x > 500 - 3 - 52 - 1; })};
  };
  const marks = (seen, holding, where, known = numbered.length) => {
    expect(seen.strokes.length === known && seen.misses === known - holding && seen.inside, `${where}: the mark has ${seen.strokes.length} strokes, ${seen.misses} muted`);
  };
  const atBest = marked();
  marks(atBest, fine, `${name} at the best guess`);
  expect((atBest.past > 0) === shows.days.some(value => value > top), `${name}: an arrow marks the runs past the scale's end`);
  // The result is what each run gives, not a setting: a pull that moves it alone changes nothing and names nothing.
  form.pull({[result]: top / 2});
  expect(root.dataset.state === "given" && text("simpy-note") === "", `${name}: a pull of the result is no setting: ${text("simpy-note")}`);
  form.pull(null);

  // Pulled worlds: the same people with the same luck live the run again, as Python's replay says.
  inRoom(root, "simpy-head", ["simpy-title", "simpy-tally"], "at the best guess");
  inRoom(root, "simpy-foot", ["simpy-legend", "simpy-note"], "at the best guess");
  for (const pull of pulls) {
    form.pull(pull.world);
    const tally = text("simpy-tally"), where = `${name}: ${JSON.stringify(pull.world)}`;
    // Above the strip and under the buttons, as in the readout, nothing says more than its room holds, and no room changes.
    inRoom(root, "simpy-head", ["simpy-title", "simpy-tally"], `in ${where}`);
    if (Object.keys(pull.world).every(key => key in (model?.quantities ?? {}))) inRoom(root, "simpy-foot", ["simpy-legend", "simpy-note"], `in ${where}`);
    expect(laid(root) === given && roomOf(root).join(" | ") === givenRoom, `${where}: a room laid for the form's lines changed under the pull`);
    if (pull.expect === "nothing") {
      // The strip's own place says why, so that the form keeps its size.
      const why = text("simpy-why");
      expect(root.dataset.state === "nothing" && why.endsWith("The page replays only what SimPy kept.") && tally === "", `${where} has nothing to replay: "${why}" / "${tally}"`);
      expect(!why.includes("more people") || (shows.who ?? "people") === "people", `${where} calls them by the steps' own name: ${why}`);
      expect(marked().strokes.length === 0, `${where} leaves no mark where nothing was played`);
    } else if (pull.expect === "unused") {
      expect(root.dataset.state === "given" && text("simpy-note").startsWith("The steps do not use "), `${where} is unused: ${text("simpy-note")}`);
    } else {
      expect(root.dataset.state === "pulled" && tally.endsWith(pulledTally(pull.expect, pull.known ?? total)), `${where} gives ${pull.expect}: ${tally}`);
      expect(text("simpy-note").startsWith(pulledNote(pull.known ?? total)) && text("simpy-note").includes(` on ${fine} of ${numbered.length} ${shows.plural}.`),
        `${where}: the note says the world is the one pulled, the runs with no number, and the tally at the best guess: ${text("simpy-note")}`);
      // The early sign was read at the best guess, so a pulled world draws none and its legend names none.
      expect(paths(root, "simpy-sign").length === 0 && !text("simpy-legend").includes("early sign"), `${where} shows no early sign: ${text("simpy-legend")}`);
      marks(marked(), pull.expect, `${where}, its mark`, pull.known ?? total);
      for (let d = 0; d < total; d++) { press("ArrowUp"); fits(root, `${where}, on ${shows.run} ${d + 1} along`); press("End"); fits(root, `${where}, with the last one picked`); }
      // The clock runs in a pulled world as well, as far as its days go, and its words stay within the room laid at the start.
      const frames = [], raf = globalThis.requestAnimationFrame, begun = performance.now();
      globalThis.requestAnimationFrame = fn => frames.push(fn);
      root.querySelector('[data-figure-control="simpy-play"]').listeners.click.forEach(listen => listen({}));
      for (const share of [.5, .99, 1.1]) { frames.splice(0).forEach(fn => fn(begun + share * 2600)); fits(root, `${where}, while the clock runs, at ${share}`); }
      globalThis.requestAnimationFrame = raf;
    }
  }
  // The last pull named a quantity the steps do not use. A pull of null, as on Reset, takes back what it said.
  form.pull(null);
  expect(root.dataset.state === "given" && text("simpy-tally").endsWith(tallied(fine)), `${name}: a pull of null goes back`);
  expect(roomOf(root).join(" | ") === givenRoom, `${name}: letting the pulls go did not give back the readout's room`);
  expect(text("simpy-note") === "", `${name}: a pull of null takes back the note: ${text("simpy-note")}`);
  const signed = Boolean(shows.sign && "level" in shows.sign);
  expect(paths(root, "simpy-sign").length === Number(signed) && text("simpy-legend").includes("early sign") === signed,
    `${name}: back at the best guess, the early sign is drawn and named where there is one: ${text("simpy-legend")}`);

  // "early sign" can be read wherever the strokes are, in a narrow form and a wide one, still and in motion: on every run,
  // and on the biggest miss as it plays, no stroke or other mark of the strip comes into its words. The words stay where
  // they are, beside their line, as the run changes and the clock runs. A text is given more room here than 11px type
  // takes.
  if (signed) {
    const room = node => {
      const x = Number(node.getAttribute("x")), y = Number(node.getAttribute("y")), wide = 7 * node.textContent.length;
      const from = {end: x - wide, middle: x - wide / 2}[node.getAttribute("text-anchor")] ?? x;
      return [from, y - 11, from + wide, y + 3];
    };
    // Each straight piece of a path, as the box it fills. The form draws with M, L, H, V and Z, in both cases.
    const pieces = d => {
      const out = [];
      let x = 0, y = 0, x0 = 0, y0 = 0;
      const to = (u, v) => { out.push([Math.min(x, u), Math.min(y, v), Math.max(x, u), Math.max(y, v)]); [x, y] = [u, v]; };
      for (const [, c, rest] of d.matchAll(/([MLHVZ])([^MLHVZ]*)/gi)) {
        const n = rest.trim() ? rest.trim().split(/[\s,]+/).map(Number) : [], by = c === c.toLowerCase(), C = c.toUpperCase();
        if (C === "M" || C === "L") {
          for (let i = 0; i + 1 < n.length; i += 2) {
            const [u, v] = by ? [x + n[i], y + n[i + 1]] : [n[i], n[i + 1]];
            if (C === "M" && i === 0) [x, y, x0, y0] = [u, v, u, v]; else to(u, v);
          }
        } else if (C === "H") n.forEach(u => to(by ? x + u : u, y));
        else if (C === "V") n.forEach(v => to(x, by ? y + v : v));
        else to(x0, y0);
      }
      return out;
    };
    const meets = (a, b, pad) => a[0] - pad < b[2] && a[2] + pad > b[0] && a[1] - pad < b[3] && a[3] + pad > b[1];
    const crossed = [];
    for (const wide of [340, 720]) for (const calm of [true, false]) {
      const frames = [], raf = globalThis.requestAnimationFrame, media = globalThis.matchMedia;
      globalThis.requestAnimationFrame = fn => frames.push(fn);
      globalThis.matchMedia = () => ({matches: calm});
      const again = new Element("div");
      again.clientWidth = wide;
      const drawn = show(again, check, {claim, checks: [check], model});
      const there = again.children[0], strip = there.querySelector("svg"), where = `${name}, ${wide} wide, ${calm ? "still" : "in motion"}`;
      const click = control => there.querySelector(`[data-figure-control="${control}"]`).listeners.click.forEach(listen => listen({}));
      const tick = at => frames.splice(0).forEach(fn => fn(at));
      const placed = new Set();
      const look = when => {
        const label = strip.querySelectorAll("text").find(node => node.classList.contains("simpy-label")), line = paths(strip, "simpy-sign")[0];
        if (!label || !line) return crossed.push(`${where}, ${when}: no words or no line`);
        const words = room(label), lineAt = Number(/^M([-\d.]+)/.exec(line.getAttribute("d"))?.[1]);
        const marks = [
          ...strip.querySelectorAll("path").filter(path => path !== line)
            .flatMap(path => pieces(path.getAttribute("d") ?? "").map(box => [path.getAttribute("class"), box])),
          ...strip.querySelectorAll("text").filter(node => node !== label).map(node => [`"${node.textContent}"`, room(node)]),
          ...strip.querySelectorAll("rect").map(node => {
            const [x, y, w, h] = ["x", "y", "width", "height"].map(k => Number(node.getAttribute(k)));
            return [node.getAttribute("class"), [x, y, x + w, y + h]];
          }),
        ];
        const hit = new Set(marks.filter(([, box]) => meets(box, words, 2)).map(([what]) => what));
        if (hit.size) crossed.push(`${where}, ${when}: ${[...hit].join(", ")}`);
        placed.add([label.getAttribute("x"), label.getAttribute("y"), Number(label.getAttribute("x")) - lineAt, strip.getAttribute("height")].join(" "));
      };
      drawn.move();
      tick(performance.now() + 1e4);
      for (let d = 0; d < total; d++) {
        strip.listeners.keydown.forEach(listen => listen({key: "ArrowUp", preventDefault() {}}));
        look(`${shows.run} ${(shows.ordinary + d + 1) % total + 1}`);
      }
      click("simpy-worst");
      const begun = performance.now();
      click("simpy-play");
      for (const share of [.05, .2, .35, .5, .65, .8, .95, 1.1]) {
        tick(begun + share * 2600);
        look(`${shows.run} ${shows.worst + 1}, ${Math.min(100, Math.round(share * 100))}% played`);
      }
      expect(placed.size === 1, `${where}: "early sign" moved as the ${shows.run} changed or the clock ran: ${[...placed].join(" | ")}`);
      globalThis.requestAnimationFrame = raf;
      globalThis.matchMedia = media;
    }
    expect(!crossed.length, `${name}: "early sign" is crossed: ${crossed.slice(0, 3).join("; ")}${crossed.length > 3 ? `, and ${crossed.length - 3} more` : ""}`);
  }

  // One clock under every day. A day ends at its set length, or else when the last of them left. The strip is as long as
  // the longest day among the runs played, and as far as the early sign where it is read past every day's end, and a
  // faint line marks where a shorter day ended. Days that all end alike draw no line, whatever the marks of the early
  // sign come to in the six digits details keep (issue 227). The hours under the strip and the early sign's line keep their
  // place on every day and while the clock runs, narrow and wide, still and in motion. A pull lengthens the strip only
  // where the new world's days do not fit it, and letting the pull go gives back the strip at the best guess.
  {
    const ended = (here, record) => here.until ?? Math.max(0, ...record.came,
      ...record.steps.flatMap(step => step.flatMap(row => (row && Number.isFinite(row[2]) ? [row[2]] : []))));
    const ends = records.map(record => ended(world, record)), longest = Math.max(...ends, signed ? shows.sign.at : 0);
    const firstX = d => Number(/^M([-\d.]+)/.exec(d ?? "")?.[1]);
    const frames = [], raf = globalThis.requestAnimationFrame, media = globalThis.matchMedia;
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    for (const wide of [340, 720]) for (const calm of [true, false]) {
      globalThis.matchMedia = () => ({matches: calm});
      const where = `${name}, ${wide} wide, ${calm ? "still" : "in motion"}`;
      const drawn = (pull = null) => {
        const again = new Element("div");
        again.clientWidth = wide;
        const form = show(again, check, {claim, checks: [check], model});
        if (pull) form.pull(pull);
        const there = again.children[0], strip = there.querySelector("svg");
        // The hours under the strip with their words, and the early sign's line.
        const hours = () => {
          const ticks = paths(strip, "simpy-axis").map(path => path.getAttribute("d"));
          const under = String(Number(/ ([-\d.]+)v4$/.exec(ticks.find(d => d.endsWith("v4")) ?? "")?.[1]) + 16);
          return [...ticks, ...strip.querySelectorAll("text").filter(node => node.getAttribute("y") === under).map(node => `${node.getAttribute("x")} ${node.textContent}`)].join(" ");
        };
        const signLine = () => paths(strip, "simpy-sign").map(path => path.getAttribute("d")).join();
        const press = () => strip.listeners.keydown.forEach(listen => listen({key: "ArrowUp", preventDefault() {}}));
        const play = () => there.querySelector('[data-figure-control="simpy-play"]').listeners.click.forEach(listen => listen({}));
        return {form, there, strip, hours, signLine, press, play};
      };
      const {form, there, strip, hours, signLine, press, play} = drawn();
      const looks = new Set(), lines = [];
      const look = d => {
        looks.add(`${hours()} | ${signLine()}`);
        const end = paths(strip, "simpy-end"), short = ends[d] > 0 && ends[d] < longest * (1 - 1e-9);
        expect(end.length === Number(short), `${where}: ${shows.run} ${d + 1}, which ends at ${ends[d]} of ${longest}, has ${end.length} lines where it ended`);
        if (!end.length) return;
        const line = firstX(end[0].getAttribute("d"));
        const came = [...(paths(strip, "simpy-strokes")[0]?.getAttribute("d") ?? "").matchAll(/M([-\d.]+) /g)].map(one => Number(one[1]));
        expect(came.every(x => x <= line + .05), `${where}: on ${shows.run} ${d + 1}, someone is drawn after the line where it ended`);
        lines.push([ends[d], line]);
      };
      // In motion, the page's one move plays the ordinary day; still, it shows it at once. Every day in turn, the keys
      // draw it whole either way.
      form.move();
      const movedAt = performance.now();
      for (const share of [.1, .5, 1.1]) { frames.splice(0).forEach(fn => fn(movedAt + share * 2600)); look(shows.ordinary); }
      let now = shows.ordinary;
      if (calm) for (let k = 0; k < total; k++) { press(); now = (now + 1) % total; look(now); }
      // The longest day and the shortest, as they play.
      const going = ends.filter(end => end > 0);
      for (const d of new Set([ends.indexOf(Math.max(...ends)), going.length ? ends.indexOf(Math.min(...going)) : -1].filter(d => d >= 0))) {
        while (now !== d) { press(); now = (now + 1) % total; }
        const begun = performance.now();
        play();
        for (const share of [.1, .4, .7, 1.1]) { frames.splice(0).forEach(fn => fn(begun + share * 2600)); look(d); }
      }
      expect(looks.size === 1, `${where}: the hours under the strip or the early sign's line moved as the ${shows.run} changed or the clock ran, to ${looks.size} places`);
      const told = there.querySelector("p.simpy-legend").textContent.includes("A faint line marks where a shorter one ended.");
      expect(told === ends.some(end => end > 0 && end < longest * (1 - 1e-9)), `${where}: ${told ? "the legend names a faint line that is never drawn" : "the legend does not name the faint line where a shorter one ended"}`);
      lines.sort((a, b) => a[0] - b[0]);
      expect(lines.every(([, x], i) => !i || x >= lines[i - 1][1]), `${where}: the lines where the ${shows.plural} ended are not in the order of their ends`);
      if (!calm || wide !== 720) continue;
      const best = hours();
      // Every run in turn as the strip shows it: the hours under it, the line where it ended, and the legend.
      const seenAll = one => {
        const all = [];
        for (let k = 0; k < total; k++) { one.press(); all.push(`${one.hours()} | ${paths(one.strip, "simpy-end").map(path => path.getAttribute("d")).join()}`); }
        return [...all, one.there.querySelector("p.simpy-legend").textContent].join("\n");
      };
      const given = seenAll(drawn()), numbered = pulls.filter(one => typeof one.expect === "number");
      const lengths = numbered.map(pull => {
        const moved = Object.fromEntries(Object.entries(pull.world).filter(([key]) => key in shows.world && key !== model?.result));
        const here = numbersAt(shows.rule, {...shows.world, ...moved});
        return Math.max(...luck.map(day => ended(here, replay(shows.rule, here, day, shows.luck.grain))));
      });
      numbered.forEach((pull, p) => {
        const pulled = drawn(pull.world), seen = new Set();
        for (let k = 0; k < total; k++) { pulled.press(); seen.add(pulled.hours()); }
        const pulledWhere = `${where}, under ${JSON.stringify(pull.world)}`;
        expect(seen.size === 1, `${pulledWhere}: the hours moved from one ${shows.run} to the next, to ${seen.size} places`);
        expect(!(lengths[p] <= longest * (1 + 1e-9)) || pulled.hours() === best, `${pulledWhere}: the new world's ${shows.plural} fit the strip, yet its hours changed`);
        // Letting the pull go, which is the reader's own act, gives back the figure they began from (issue 227).
        pulled.form.pull(null);
        expect(seenAll(pulled) === given, `${pulledWhere}: letting the pull go did not give back the figure at the best guess`);
      });
      // A pulled world looks the same whatever pull came before it: here, the one with the longest days.
      const far = lengths.indexOf(Math.max(...lengths));
      for (const [p, pull] of numbered.entries()) {
        if (p === far) continue;
        const after = drawn(numbered[far].world);
        after.form.pull(pull.world);
        expect(seenAll(after) === seenAll(drawn(pull.world)), `${where}: under ${JSON.stringify(pull.world)} after ${JSON.stringify(numbered[far].world)}, the strip is not as it is under that pull alone`);
        break;
      }
    }
    globalThis.requestAnimationFrame = raf;
    globalThis.matchMedia = media;
  }

  // The page draws a claim again when a pull is let go, and its thread tells the new form that world before the form's
  // sentence is read. The move the page then asks for leaves that world on show, so that the form and the thread agree.
  // Back on the claim's own world, the move plays as before.
  for (const pull of pulls.filter(one => typeof one.expect === "number")) {
    const again = new Element("div"), redrawn = show(again, check, {claim, checks: [check], model});
    const there = again.children[0], said = cls => there.querySelector(`p.${cls}`)?.textContent ?? "";
    const where = `${name}: drawn again under ${JSON.stringify(pull.world)}`;
    const view = () => [there.dataset.state, said("simpy-title"), said("simpy-tally"),
      paths(there, "simpy-day").map(path => `${path.getAttribute("class")} ${path.getAttribute("d")}`).join()].join("|");
    const layer = () => { const g = new Element("g"); redrawn.mark(g, chart); return paths(g, "simpy-mark-miss").length; };
    redrawn.pull(pull.world);
    const pulledView = view();
    redrawn.move();
    expect(view() === pulledView && there.dataset.state === "pulled" && said("simpy-tally").endsWith(pulledTally(pull.expect, pull.known ?? total)),
      `${where}, the page's move undid a pull the thread still shows: ${said("simpy-tally")}`);
    expect(said("simpy-readout").startsWith(`${Run} ${shows.ordinary + 1} of ${total}: `), `${where}, the move shows the ordinary ${shows.run} in that world: ${said("simpy-readout")}`);
    expect(layer() === (pull.known ?? total) - pull.expect, `${where}, the mark left the pulled world: ${layer()} muted`);
    redrawn.pull(null);
    redrawn.move();
    expect(there.dataset.state === "given" && said("simpy-tally").endsWith(tallied(fine)) &&
      said("simpy-readout").startsWith(`${Run} ${shows.ordinary + 1} of ${total}, an ordinary ${shows.run}: `),
      `${where}, back on its own world the move plays as before: ${said("simpy-readout")}`);
  }

  // The claim's own numbers are written with the digits they need (issue 213): a time below 0.004 s is not below 0 s, and a
  // share of at least 0.995 is not at least 100%. Nor is the 99.5th percentile the 100th (issue 214).
  if (name === "server") {
    const drawn = change => {
      const again = new Element("div");
      show(again, {...check, details: {...check.details, shows: {...shows, ...change}}}, {claim, checks: [check], model});
      return cls => again.children[0].querySelector(`p.${cls}`)?.textContent ?? "";
    };
    const tiny = drawn({claim: ["<", 0.004, shows.claim[2]]})("simpy-tally");
    expect(tiny.startsWith("Below 0.004 s on "), `${name}: a claim below 0.004 s reads ${tiny}`);
    const share = drawn({measure: {of: "time in", take: "share within", than: 1}, whole: 1, claim: [">=", 0.995, 1]})("simpy-tally");
    expect(share.startsWith("At least 99.5% on "), `${name}: a share of at least 0.995 reads ${share}`);
    const legend = drawn({measure: {...shows.measure, p: 99.5}})("simpy-legend");
    expect(legend.includes(" at its 99.5th percentile of time in"), `${name}: p 99.5 reads ${legend}`);
  }

  // Every control the keyboard reaches has its own name, so the page gives it back the focus when it draws the claim
  // again: in a form put where the page puts it, the one that had the focus has it again in the form drawn after it.
  {
    const frames = [], raf = globalThis.requestAnimationFrame;
    globalThis.requestAnimationFrame = fn => frames.push(fn);
    const room = new Element("div");
    room.connected = true;
    const drawn = () => {
      const place = new Element("div");
      place.className = "solver-form";
      place.dataset.solver = "simpy";
      room.replaceChildren(place);
      show(place, check, {claim, checks: [check], model});
      return [...place.descendants()].filter(node => node.tagName === "button" || node.tabIndex >= 0);
    };
    const reached = drawn(), named = reached.map(node => node.dataset.figureControl);
    expect(named.every(control => control?.startsWith("simpy-")) && new Set(named).size === named.length, `${name}: the form's controls are named ${named}`);
    for (const control of named.filter(Boolean)) {
      room.querySelector(`[data-figure-control="${control}"]`).focus();
      const back = keepFocus(room);
      drawn();
      back();
      frames.splice(0).forEach(fn => fn());
      const now = document.activeElement;
      expect(now?.isConnected && now.dataset.figureControl === control, `${name}: ${control} has not got the focus back in the form drawn again`);
    }
    globalThis.requestAnimationFrame = raf;
  }
}
for (const failure of failures) console.log(failure);
console.log(`${failures.length} problems`);
process.exit(failures.length ? 1 : 0);
