// PyMC's living form. 100 worlds that fit what you know, each a thread from the unknowns down to the result, and 100
// beads on the result: filled where the claim holds. Ring a measurement and the same draws are counted again by how well
// they fit it. Under 200 draws' worth it gives no odds and says that PyMC has to draw again. On the claim's thread, its
// mark is the band those worlds make on each scale. It never draws anything new.

const SVG = "http://www.w3.org/2000/svg";
const STEPS = 65535;
const DRAWN = 4; // Unknowns drawn as scales. The rest can still be ringed.
let notes = 0; // Each form's note has its own id, for the buttons that point to it.

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function shape(tag, attributes = {}) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

const still = () => globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches || document.documentElement?.dataset?.motion === "reduced";
const label = name => String(name).replaceAll("_", " ");
const sentence = text => text.charAt(0).toUpperCase() + text.slice(1);
// A chance in words, as the solver's sentence words it: Python's f"{chance:.0%}" rounds an exact half to the even whole
// number, so that 500 of 4,000 draws are 12% and 2,500 are 62%. Rounded the same way, the form's line and the sentence
// give the same number, and the glyph finds it.
const even = x => { const near = Math.round(x); return near - x === 0.5 && near % 2 ? near - 1 : near; };
export const odds = p => p < 0.005 ? "under 1%" : p >= 0.995 ? "over 99%" : `${even(100 * p)}%`;
const unit = column => column.unit ? (column.unit === "%" ? "%" : ` ${column.unit}`) : "";
const WORDS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"};
// A name the data gives may be one every object has, such as toString or valueOf: a lookup by it finds only what is there.
const owned = (table, name) => table != null && Object.hasOwn(table, name) ? table[name] : undefined;

// Just enough digits to place a value in a range this wide, as the solver's sentences do.
function coarse(value, width) {
  const digits = width > 0 ? Math.max(0, Math.min(8, 2 - Math.floor(Math.log10(width)))) : 4;
  return Number(value).toLocaleString("en", {maximumFractionDigits: digits, minimumFractionDigits: 0});
}

// A number as the claim gives it: up to 12 significant digits, never rounded to a range.
function exact(value) {
  return (Number(value.toPrecision(12)) + 0).toLocaleString("en", {maximumSignificantDigits: 12});
}

// A give or take of a tenth of the range, at one significant digit.
function tenth(width) {
  if (!(width > 0)) return 1;
  const step = 10 ** Math.floor(Math.log10(width / 10));
  return Math.max(1, Math.round(width / 10 / step)) * step;
}

function bytes(text) {
  const raw = atob(text), out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
  return out;
}

// What the solver handed over, unpacked: each column's values for every draw, and whether the claim holds in each.
export function read(shows) {
  const {columns, count} = shows, raw = bytes(shows.draws), bits = bytes(shows.holds);
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const values = columns.map((column, c) => {
    const out = new Float64Array(count), width = column.high - column.low;
    for (let i = 0; i < count; i++) out[i] = column.low + view.getUint16(2 * (i * columns.length + c), true) / STEPS * width;
    return out;
  });
  const holds = new Uint8Array(count);
  for (let i = 0; i < count; i++) holds[i] = (bits[i >> 3] >> (i & 7)) & 1;
  return {columns, count, drawn: shows.drawn ?? count, values, holds, result: values[columns.length - 1], worth: shows.worth, enough: shows.enough};
}

// One draw at each hundredth of the result, each draw counted by its weight, as the solver picks its 100.
export function picked(results, weight) {
  const order = Array.from(results, (_, i) => i).sort((a, b) => results[a] - results[b] || a - b);
  const total = new Float64Array(order.length);
  let sum = 0;
  order.forEach((i, k) => { sum += weight ? weight[i] : 1; total[k] = sum; });
  const out = [];
  for (let n = 0; n < 100; n++) {
    const target = (n + 0.5) * sum / 100;
    let low = 0, high = total.length;
    while (low < high) { const mid = (low + high) >> 1; if (total[mid] > target) high = mid; else low = mid + 1; }
    out.push(order[Math.min(low, order.length - 1)]);
  }
  return out;
}

// The odds with every draw counted by how well it fits the rings, how many draws' worth fit, and the 100 to show.
export function weigh(model, rings) {
  const {count, values, holds} = model, weight = new Float64Array(count).fill(1);
  for (const {column, value, give} of rings) {
    const seen = values[column];
    for (let i = 0; i < count; i++) weight[i] *= Math.exp(-0.5 * ((seen[i] - value) / give) ** 2);
  }
  // Counted against the best fit, so that draws' worth stays the same and nothing underflows.
  let most = 0;
  for (let i = 0; i < count; i++) most = Math.max(most, weight[i]);
  if (most > 0) for (let i = 0; i < count; i++) weight[i] /= most;
  let total = 0, squares = 0, yes = 0;
  for (let i = 0; i < count; i++) { total += weight[i]; squares += weight[i] ** 2; yes += weight[i] * holds[i]; }
  const worth = total > 0 ? model.worth * total ** 2 / squares : 0;
  if (!(worth >= model.enough)) return {odds: null, worth, show: null};
  return {odds: yes / total, worth, show: rings.length ? picked(model.result, weight) : null};
}

// The scales to draw: the unknowns that move the odds most across their thirds, then the result.
function scales(model) {
  const {columns, values, holds, count} = model, spread = [];
  for (let c = 0; c < columns.length - 1; c++) {
    const order = Array.from(values[c], (_, i) => i).sort((a, b) => values[c][a] - values[c][b] || a - b), shares = [];
    for (let t = 0; t < 3; t++) {
      const part = order.slice(Math.floor(t * count / 3), Math.floor((t + 1) * count / 3));
      shares.push(part.reduce((s, i) => s + holds[i], 0) / Math.max(1, part.length));
    }
    spread.push([Math.max(...shares) - Math.min(...shares), c]);
  }
  const chosen = spread.sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, DRAWN).map(([, c]) => c).sort((a, b) => a - b);
  return [...chosen, columns.length - 1];
}

// The sentence's own number gets the glyph under it: 100 beads, filled where the claim holds.
export function glyph(sentence, check) {
  const shows = check?.details?.shows;
  if (!shows?.draws || !sentence) return;
  const model = read(shows), filled = shows.show.reduce((s, i) => s + model.holds[i], 0);
  const mark = make("button", "pymc-glyph");
  mark.type = "button";
  mark.setAttribute("aria-label", `${filled} of 100 worlds that fit what you know. Press to see the beads move again.`);
  const art = shape("svg", {viewBox: "0 0 40 10", width: 40, height: 10, "aria-hidden": "true", focusable: "false"});
  for (let n = 0; n < 100; n++) {
    const x = Math.floor(n / 5) * 2 + 1, y = (n % 5) * 2 + 1;
    art.append(shape("circle", {cx: x, cy: y, r: 0.8, class: n < filled ? "pymc-glyph-yes" : "pymc-glyph-no"}));
  }
  mark.append(art);
  mark.addEventListener("click", () => {
    const form = sentence.nextElementSibling;
    if (form?.dataset?.solver === "pymc") form.dispatchEvent?.(new CustomEvent("pymc-move"));
  });
  const said = odds(shows.odds);
  for (const lead of ["moved it to ", "left it at ", " is ", " at "]) {
    const walker = document.createTreeWalker?.(sentence, NodeFilter.SHOW_TEXT);
    for (let node = walker?.nextNode(); node; node = walker.nextNode()) {
      const at = node.data.indexOf(lead + said);
      if (at < 0) continue;
      const rest = node.splitText(at + lead.length), after = rest.splitText(said.length);
      const holder = make("span", "pymc-number");
      holder.append(rest, mark);
      after.before(holder);
      return mark;
    }
  }
  sentence.append(" ", mark);
  return mark;
}

export function show(place, check, context = {}) {
  const shows = check?.details?.shows;
  if (!shows?.draws) return;
  const model = read(shows), {columns} = model, result = columns.length - 1;
  // The claim's limit comes as text where the solver's six digits would cut it, as at most 1.88417038536.
  const drawn = scales(model), claim = [shows.claim[0], Number(shows.claim[1])], quantities = context.claim?.domain ?? {}, units = context.claim?.units ?? {};
  const small = check.details.small, code = columns.some(column => column.own);
  // The thread's world is the thread's: only a pull sets told, pulled, said and elsewhere. The move plays the claim's own
  // worlds, so it waits while the thread is pulled. The reader's own controls change the ring and which odds to show, and
  // nothing else.
  let rings = [], pulled = [], when = "now", said = null, moving = null, elsewhere = false, told = null;
  const give = columns.map(column => tenth(column.high - column.low));
  // The result's scale fits the beads on show, before your results or now, so that they spread out instead of piling into a
  // tower when the results narrowed them a lot. The reader's limit is on it when it is near; otherwise a pink arrow at the
  // end points to it, and the words say so.
  function fit(values) {
    let low = Math.min(...values), high = Math.max(...values);
    const width = high - low;
    if (claim[1] >= low - width && claim[1] <= high + width) [low, high] = [Math.min(low, claim[1]), Math.max(high, claim[1])];
    const margin = (high - low) * 0.05 || Math.abs(high) * 0.1 || 1;
    return [low - margin, high + margin];
  }
  const nowView = fit(shows.show.map(i => model.result[i])), beforeView = shows.before ? fit(shows.before.results) : nowView;
  let zoom = null, tallest = 0; // zoom: the result's scale while the move opens it up.
  const span = c => c === result ? zoom ?? (when === "before" ? beforeView : nowView) : [columns[c].low, columns[c].high];
  const BEAD = 7;

  const root = make("div", "pymc");
  const head = make("p", "pymc-head");
  const line = make("p", "pymc-line");
  // Where the page draws the sentence a second time, as the record does, the copy speaks only while the reader works in it,
  // so that a pull both copies answer is read out once, by the reading's. The page's voice also keeps the reading's line
  // to the claim's item: a claim the page puts back for another claim's pull says nothing, and a drag is read out once,
  // when it ends.
  // A copy's words belong to the copy and to the sentence it is drawn after, which holds the glyph: a press on the glyph
  // plays the copy's move, and counts as working in the copy.
  line.setAttribute("aria-live", context.copy ? "off" : "polite");
  const siblings = [...(place.parentNode?.children ?? [])], sentence = siblings[siblings.indexOf(place) - 1] ?? null;
  const speak = context.voice?.(line, () => context.copy ? [root, sentence] : root.closest("li") ?? root) ?? (text => { line.textContent = text; });
  const art = shape("svg", {class: "pymc-art", role: "img"});
  const note = make("p", "pymc-note");
  note.id = `pymc-note-${++notes}`;
  const controls = make("div", "pymc-controls");
  root.append(head, art, line, controls, note);
  if (context.copy && !context.voice) {
    const quiet = e => { if (!root.contains(e.relatedTarget ?? null)) line.setAttribute("aria-live", "off"); };
    root.addEventListener("focusin", () => line.setAttribute("aria-live", "polite"));
    root.addEventListener("focusout", quiet);
    // The glyph's press plays this copy's move, so the copy speaks it, until the focus leaves the glyph.
    place.addEventListener?.("pymc-move", () => line.setAttribute("aria-live", "polite"));
    sentence?.addEventListener?.("focusout", quiet);
  }
  place.append(root);

  // The limit is written as the claim gives it, to 12 digits, so that the line reads the claim that was tested: rounded to
  // the result's range, "at most 1.88417038536" would read "at most 1.88", which a world at 1.884 does not keep.
  const claimed = `${label(columns[result].name)} is ${owned(WORDS, claim[0]) ?? claim[0]} ${exact(claim[1])}${unit(columns[result])}`;
  head.textContent = code ? "100 worlds the code drew that fit your results" : shows.before ? "100 worlds that fit what you know, after your results" :
    "100 worlds that fit your ranges. Nothing measured on this case yet";

  // The reader's own ring: which unknown, where, give or take how much.
  const which = make("select", "pymc-which");
  which.setAttribute("aria-label", "Ring a measurement on");
  which.append(Object.assign(make("option", "", "Ring a measurement on…"), {value: ""}));
  columns.forEach((column, c) => which.append(Object.assign(make("option", "", label(column.name)), {value: String(c)})));
  const where = make("input", "pymc-where");
  Object.assign(where, {type: "range"});
  where.setAttribute("aria-label", "Measured value");
  const spread = make("input", "pymc-give");
  Object.assign(spread, {type: "number"});
  spread.setAttribute("aria-label", "Give or take");
  const clear = make("button", "pymc-clear", "Clear");
  clear.type = "button";
  const sides = make("div", "pymc-when");
  sides.setAttribute("role", "radiogroup");
  sides.setAttribute("aria-label", "Which odds to show");
  const before = make("button", "pymc-side", "Before your results"), now = make("button", "pymc-side", "Now");
  for (const [button, side] of [[before, "before"], [now, "now"]]) {
    button.type = "button";
    button.setAttribute("role", "radio");
    // From before your results to now, the beads travel there as in the move. Each side has its own scale for the result.
    // While the thread is pulled they wait: PyMC kept no worlds from before your results for another world. They stay
    // in reach, so that the keyboard keeps its place, and the note says why.
    button.addEventListener("click", () => {
      if (told) return;
      if (side === "now" && when === "before") return move();
      when = side; rings = []; which.value = ""; draw();
    });
  }
  if (shows.before) sides.append(before, now);
  const ring = make("div", "pymc-ring"), details = make("span", "pymc-detail");
  details.append(make("span", "pymc-at", "at"), where, make("span", "pymc-pm", "give or take"), spread, clear);
  ring.append(which, details);
  controls.append(ring, sides);
  // Where the page is drawn again, as for a new turn, each control has a name it is found by, to get the focus back.
  for (const [node, name] of [[which, "ring"], [where, "at"], [spread, "give"], [clear, "clear"], [before, "before"], [now, "now"]]) {
    node.dataset.figureControl = `pymc-${name}`;
  }

  function own() {
    const c = which.value === "" ? null : Number(which.value);
    return c == null ? [] : [{column: c, value: Number(where.value), give: Math.max(Number(spread.value) || give[c], 1e-12)}];
  }
  // What the thread holds while it is pulled. A ring on one of these would name two values for it and answer for neither,
  // so the form offers no ring on them, and a pull takes away a ring that is on one.
  const held = () => new Set(Object.keys(told ?? {}).map(name => columns.findIndex(column => column.name === name)).filter(c => c >= 0));
  // While the thread is pulled, what waits in the form and why, said in the form itself: a title reaches neither touch
  // nor the keyboard. Reset is on the thread's own bar while it is pulled.
  function waiting(holds) {
    if (!told) return "";
    const names = [...holds].map(c => label(columns[c].name)), words = [];
    if (names.length) words.push(`The thread holds ${names.join(" and ")} while it is pulled, so ${names.length > 1 ? "they" : "it"} cannot be ringed here.`);
    if (shows.before) words.push(`Before your results and Now wait ${names.length ? "too" : "while the thread is pulled"}: ` +
      "PyMC kept no worlds from before your results for this world.");
    words.push(`The beads' move waits ${words.length ? "too" : "while the thread is pulled"}: it plays the claim's own worlds.`);
    words.push(`Reset on the thread brings ${names.length || shows.before ? "them" : "it"} back.`);
    return words.join(" ");
  }
  function choose(c, value) {
    if (c != null && held().has(c)) { which.value = rings.length ? String(rings[0].column) : ""; return; }
    which.value = c == null ? "" : String(c);
    if (c != null) {
      const column = columns[c], step = (column.high - column.low) / 200 || 1;
      Object.assign(where, {min: column.low, max: column.high, step, value: value ?? column.best ?? (column.low + column.high) / 2});
      spread.value = give[c];
      spread.step = give[c] / 10;
    }
    when = "now"; rings = own(); draw();
  }
  which.addEventListener("change", () => choose(which.value === "" ? null : Number(which.value)));
  for (const input of [where, spread]) input.addEventListener("input", () => { when = "now"; rings = own(); draw(); });
  clear.addEventListener("click", () => choose(null));

  // Pixels: the drawing takes the width it is given.
  const size = () => Math.max(280, Math.min(760, place.clientWidth || root.clientWidth || 640));
  function layout() {
    const width = size(), pad = 12, gap = 50, top = 26;
    const y = drawn.map((_, k) => top + k * gap);
    const x = (c, v, [low, high] = span(c)) => pad + (width - 2 * pad) * Math.min(1, Math.max(0, (v - low) / (high - low || 1)));
    return {width, pad, y, x, base: y.at(-1) + 22};
  }
  // Where each bead sits: at its value, stacked where beads meet.
  function stack(values, place) {
    const stacks = new Map();
    return values.map(value => {
      const bin = Math.round(place(value) / BEAD), level = stacks.get(bin) ?? 0;
      stacks.set(bin, level + 1);
      return [bin * BEAD, level];
    });
  }

  function draw() {
    const {width, pad, y, x, base} = layout();
    let off = 0; // Where the reader's limit lies when it is off the result's scale: -1 to the left, 1 to the right.
    const holds = held();
    art.replaceChildren();
    const weighed = when === "now" && (rings.length || pulled.length) ? weigh(model, [...rings, ...pulled]) : null;
    const lost = weighed && weighed.odds == null;
    const shown = when === "before" ? null : weighed?.show ?? shows.show;
    // The threads: one world each, from scale to scale. Under the names, which keep a halo.
    const threads = shape("g", {class: "pymc-threads"});
    if (shown && !lost) {
      for (const i of shown) {
        const points = drawn.map((c, k) => `${x(c, model.values[c][i]).toFixed(1)},${y[k]}`);
        threads.append(shape("polyline", {points: points.join(" "), class: model.holds[i] ? "pymc-thread pymc-yes" : "pymc-thread", "data-draw": i}));
      }
    }
    art.append(threads);
    // Scales: a name above, the ends below, the reader's limit in pink on the result.
    drawn.forEach((c, k) => {
      const column = columns[c], group = shape("g", {class: ["pymc-scale", c === result && "pymc-result", holds.has(c) && "pymc-held"].filter(Boolean).join(" "),
                                                     "data-column": column.name});
      const name = shape("text", {x: pad, y: y[k] - 8, class: "pymc-name"});
      name.textContent = label(column.name) + (c === result ? "" : column.own ? " (the code's own)" : "");
      const [first, last] = span(c), low = shape("text", {x: pad, y: y[k] + 14, class: "pymc-end"});
      low.textContent = coarse(first, last - first) + unit(column);
      const high = shape("text", {x: width - pad, y: y[k] + 14, class: "pymc-end", "text-anchor": "end"});
      high.textContent = coarse(last, last - first) + unit(column);
      const axis = shape("line", {x1: pad, x2: width - pad, y1: y[k], y2: y[k], class: "pymc-axis"});
      // Press the scale to ring a measurement there.
      const hit = shape("line", {x1: pad, x2: width - pad, y1: y[k], y2: y[k], class: "pymc-hit"});
      hit.addEventListener("click", event => {
        const box = art.getBoundingClientRect(), at = (event.clientX - box.left) / (box.width || width) * width;
        const [first, last] = span(c);
        choose(c, first + Math.min(1, Math.max(0, (at - pad) / (width - 2 * pad))) * (last - first));
      });
      group.append(name, low, high, axis, hit);
      for (const {column: ringed, value, give: g} of [...rings, ...pulled].filter(r => r.column === c)) {
        group.append(shape("rect", {x: x(c, value - g), y: y[k] - 4, width: Math.max(2, x(c, value + g) - x(c, value - g)), height: 8, rx: 4, class: "pymc-band"}),
                     shape("circle", {cx: x(c, value), cy: y[k], r: 6, class: "pymc-ringed", "data-ringed": ringed}));
      }
      if (c === result) {
        off = claim[1] < first ? -1 : claim[1] > last ? 1 : 0;
        const at = x(result, claim[1]);
        group.append(off ? shape("polygon", {points: [[at, y[k]], [at - 8 * off, y[k] - 5], [at - 8 * off, y[k] + 5]].join(" "), class: "pymc-off-limit"})
          : shape("line", {x1: at, x2: at, y1: y[k] - 10, y2: y[k] + 6, class: "pymc-limit"}));
      }
      art.append(group);
    });
    // The beads: 100 results, stacked under the result scale, filled where the claim holds.
    const beads = shape("g", {class: lost || elsewhere ? "pymc-beads pymc-lost" : "pymc-beads"});
    const results = when === "before" ? shows.before.results : (shown ?? shows.show).map(i => model.result[i]);
    const yes = when === "before" ? shows.before.holds : (shown ?? shows.show).map(i => model.holds[i]);
    const places = stack(results, value => x(result, value));
    places.forEach(([cx, level], n) => beads.append(shape("circle", {cx: cx.toFixed(1), cy: (base + level * (BEAD - 1)).toFixed(1),
      r: BEAD / 2 - 0.6, class: yes[n] ? "pymc-bead pymc-yes" : "pymc-bead", "data-bead": n})));
    art.append(beads);
    tallest = Math.max(tallest, ...places.map(([, level]) => level + 1), 4);
    const height = base + tallest * (BEAD - 1) + 6;
    art.setAttribute("viewBox", `0 0 ${width} ${height}`);
    art.setAttribute("width", width);
    art.setAttribute("height", height);
    const filled = yes.reduce((s, h) => s + Number(h), 0);
    art.setAttribute("aria-label", lost ? "Too few worlds fit this to count." : elsewhere ? "The beads still show the worlds PyMC drew, not the one pulled." :
      `${filled} of 100 beads where ${claimed}.`);
    // Words: what the beads say, for this world.
    const ringed = [...rings, ...pulled].map(({column, value, give: g}) => {
      const c = columns[column];
      return `${label(c.name)} near ${coarse(value, c.high - c.low)}${unit(c)}, give or take ${Number(g.toPrecision(2)).toLocaleString("en", {maximumSignificantDigits: 2})}`;
    });
    let text;
    if (said) text = said;
    else if (when === "before") text = `Before your results: in ${filled} of 100 worlds ${claimed}, ${odds(shows.before.odds)} in all.`;
    else if (lost) text = `Too few of the ${model.count.toLocaleString("en")} worlds PyMC ` +
      (model.drawn > model.count ? `handed over, of the ${model.drawn.toLocaleString("en")} it drew,` : "drew") + ` fit ${ringed.join(" and ")}: ` +
      `under ${model.enough} draws' worth. PyMC has to draw again to say what that would do.`;
    else if (weighed) text = `With ${ringed.join(" and ")}, ${filled} of 100 worlds that fit have ${claimed.replace(" is ", " ")}: ${odds(weighed.odds)}.`;
    else text = `In ${filled} of 100 worlds that fit what you know, ${claimed}: ${odds(shows.odds)}.`;
    if (code && small && when === "now" && !weighed && !said) {
      const alone = small.after ?? small.before;
      if (alone != null) text += ` The formula alone gives ${odds(alone)}.`;
    }
    if (off && !lost && !said) text += ` The limit is off the scale, to the ${off < 0 ? "left" : "right"}.`;
    // The line is read out whenever it changes, so it is written only when it says something new.
    if (line.textContent !== text) speak(text);
    for (const option of which.querySelectorAll("option")) option.disabled = option.value !== "" && holds.has(Number(option.value));
    note.textContent = [drawn.length - 1 < columns.length - 1 &&
      `${columns.length - drawn.length} more unknowns are not drawn as scales, and can still be ringed.`, waiting(holds)].filter(Boolean).join(" ");
    note.hidden = !note.textContent;
    before.setAttribute("aria-checked", String(when === "before"));
    now.setAttribute("aria-checked", String(when === "now"));
    for (const button of [before, now]) {
      button.setAttribute("aria-disabled", String(!!told));
      if (told) button.setAttribute("aria-describedby", note.id);
      else button.removeAttribute("aria-describedby");
    }
    details.hidden = which.value === "";
  }

  // The one move. With results: the worlds from before them gather where your results put them, on the old scale, and then
  // the scale opens up around them. Without: the worlds fan out from your best guesses. The page is drawn as it ends first,
  // and only the beads and threads travel there.
  // The move plays the claim's own worlds, so it plays only while the thread is not pulled, and a pull stops it.
  function move() {
    cancelAnimationFrame(moving);
    rings = []; pulled = []; said = null; elsewhere = false; which.value = "";
    if (still()) { when = "now"; draw(); return; }
    const places = () => [...art.querySelectorAll(".pymc-bead")].map(bead => [+bead.getAttribute("cx"), +bead.getAttribute("cy")]);
    const {y, x, base} = layout();
    let first = null, wasYes = null;
    if (shows.before) {
      when = "before"; draw();
      first = places();
      wasYes = shows.before.holds;
    }
    when = "now"; draw();
    const beads = [...art.querySelectorAll(".pymc-bead")], last = places(), nowYes = shows.show.map(i => model.holds[i]);
    const threads = [...art.querySelectorAll(".pymc-thread")], ends = threads.map(thread => thread.getAttribute("points").split(" ").map(p => p.split(",").map(Number)));
    const scale = art.querySelector(".pymc-result"), labels = scale ? [...scale.querySelectorAll(".pymc-end")] : [], limit = scale?.querySelector(".pymc-limit");
    // Gathered on the old scale the beads pile up, packed closer so that the pile fits the drawing as it ends.
    const piled = shows.before ? stack(shows.show.map(i => model.result[i]), value => x(result, value, beforeView)) : [];
    const room = +art.getAttribute("height") - base - 6, rise = Math.min(BEAD - 1, room / Math.max(1, ...piled.map(([, level]) => level + 1)));
    const middle = shows.before ? piled.map(([cx, level]) => [cx, base + level * rise])
      : last.map(() => [x(result, columns[result].best ?? (nowView[0] + nowView[1]) / 2), base]);
    const starts = shows.before ? null : ends.map(points => points.map(([, py], k) => [x(drawn[k], columns[drawn[k]].best ?? (span(drawn[k])[0] + span(drawn[k])[1]) / 2), py]));
    const put = (from, to, t) => beads.forEach((bead, n) => {
      const [fx, fy] = from[n] ?? to[n], [tx, ty] = to[n];
      bead.setAttribute("cx", (fx + (tx - fx) * t).toFixed(1));
      bead.setAttribute("cy", (fy + (ty - fy) * t).toFixed(1));
    });
    const paint = yes => beads.forEach((bead, n) => bead.setAttribute("class", yes[n] ? "pymc-bead pymc-yes" : "pymc-bead"));
    const open = t => { // The result's scale, from before your results to now.
      const view = beforeView.map((end, e) => end + (nowView[e] - end) * t);
      labels.forEach((text, e) => { text.textContent = coarse(view[e], view[1] - view[0]) + unit(columns[result]); });
      const at = x(result, claim[1], view).toFixed(1);
      limit?.setAttribute("x1", at); limit?.setAttribute("x2", at);
    };
    const ease = t => t * t * (3 - 2 * t), started = performance.now();
    if (shows.before) {
      root.classList.add("pymc-moving");
      put(first, first, 1); paint(wasYes); open(0);
    } else {
      put(middle, middle, 1);
      threads.forEach((thread, n) => thread.setAttribute("points", starts[n].map(([px, py]) => `${px.toFixed(1)},${py}`).join(" ")));
    }
    const step = time => {
      const t = Math.min(1, (time - started) / (shows.before ? 1400 : 900));
      if (shows.before) {
        if (t < 0.5) { put(first, middle, ease(t / 0.5)); if (t >= 0.25) paint(nowYes); }
        else { put(middle, last, ease((t - 0.5) / 0.5)); open(ease((t - 0.5) / 0.5)); paint(nowYes); root.classList.remove("pymc-moving"); }
      } else {
        const e = ease(t);
        put(middle, last, e);
        threads.forEach((thread, n) => thread.setAttribute("points",
          ends[n].map(([px, py], k) => `${(starts[n][k][0] + (px - starts[n][k][0]) * e).toFixed(1)},${py}`).join(" ")));
      }
      if (t < 1) moving = requestAnimationFrame(step);
    };
    moving = requestAnimationFrame(step);
  }

  // A pull of the claim's thread: the same draws counted again for that world, or a plain word where there is nothing.
  // A choice's odds were worked out at each step with everything else as PyMC drew it, so they answer only a world that
  // moves that one choice and nothing else. The thread passes the result it works out along with every pull, and that
  // result is not something else moved: the step's odds are for the worlds PyMC drew with the choice there.
  // A ring on what the thread now holds goes. If the keyboard was in its controls, which hide with it, it goes back to
  // the choice of what to ring rather than off the page.
  function pull(world) {
    cancelAnimationFrame(moving);
    root.classList.remove("pymc-moving");
    pulled = []; said = null; when = "now"; elsewhere = false;
    const named = Object.entries(world ?? {}), choices = [], words = [], missing = [];
    told = named.length ? world : null;
    const inside = details.contains(globalThis.document?.activeElement ?? null), holds = held();
    if (rings.some(ring => holds.has(ring.column))) { rings = []; which.value = ""; }
    for (const [name, value] of named) {
      const c = columns.findIndex(column => column.name === name);
      const quantity = owned(quantities, name);
      if (c >= 0 && !(quantity?.each_time && columns[c].own) && typeof value === "number") pulled.push({column: c, value, give: give[c]});
      else if (owned(shows.choices, name) && typeof value === "number") choices.push([name, value]);
      else if (c >= 0 && !quantity?.each_time) words.push(name);
      else missing.push(name);
    }
    if (choices.length) {
      const [[name, value]] = choices, steps = shows.choices[name], wide = steps.at(-1)[0] - steps[0][0];
      const shown = `${label(name)} ${coarse(value, wide)}${owned(units, name) ? " " + units[name] : ""}`;
      const others = named.filter(([other]) => other !== name && other !== columns[result].name).map(([other]) => label(other));
      const hit = steps.find(([at]) => Math.abs(at - value) <= 1e-9 * Math.max(1, Math.abs(at)));
      said = others.length ? `PyMC worked out the odds at each ${label(name)} only with everything else as it drew it, and this world ` +
          `moves ${others.join(" and ")} too. Ask again to see it.` :
        !hit ? `PyMC worked out ${label(name)} only at ${steps.map(([at]) => coarse(at, wide)).join(", ")}. Ask again to see it at ${shown}.` :
        hit[1] == null ? `At ${shown} the formula mostly does not apply, so PyMC gives no odds there.` :
        `At ${shown}, PyMC's draws give ${odds(hit[1])}: the same worlds, with ${label(name)} there.`;
    } else if (words.length || missing.length) {
      said = [words.length && `PyMC drew ${words.map(label).join(" and ")} as numbers, so it has nothing to weigh for a word. Ask again to see that world.`,
        missing.length && `PyMC has no draws of ${missing.map(label).join(" or ")} to weigh: ` +
          (missing.every(name => owned(quantities, name)?.each_time) ? "it differs each time, so no one value belongs to this case." :
            "it does not vary in what PyMC drew. Ask again to see that world.")].filter(Boolean).join(" ");
    }
    if (said) { elsewhere = true; pulled = []; }
    draw();
    if (inside && details.hidden) which.focus?.();
  }

  // Its mark on the claim's thread: on each scale of a quantity it drew, and on the result's, the band its worlds make now.
  // The middle half of them is darker, and a tick stands where half lie on either side. Worked out once, from the draws it
  // handed over alone, and placed with the thread's own scales. A quantity the code drew under its own name is not the
  // claim's, so it gets none. Under a pull the band would be the claim's own worlds beside a form that answers the pulled
  // one, so there is none until the thread is back. The thread's layer lets every press through, and the mark adds nothing
  // that takes one.
  const bands = new Map(columns.flatMap((column, c) => {
    if (column.own) return [];
    const sorted = Float64Array.from(model.values[c]).sort();
    return [[column.name, [0.05, 0.25, 0.5, 0.75, 0.95].map(p => sorted[Math.round(p * (sorted.length - 1))])]];
  }));
  function mark(layer, chart) {
    if (told) return;
    const group = shape("g", {class: "pymc-mark"});
    for (const name of chart.order ?? []) {
      const band = bands.get(name), [low, high] = chart.ranges?.[name] ?? [];
      if (!band || !(high > low)) continue;
      // Along the scale from one value to another, kept to its range, in steps so that a curved scale is followed.
      const path = (from, to) => {
        const a = Math.max(low, from), b = Math.min(high, to), points = [];
        for (let k = 0; b > a && k <= 24; k++) {
          const p = chart.at(name, a + (b - a) * k / 24);
          if (p) points.push(`${p.x.toFixed(1)} ${p.y.toFixed(1)}`);
        }
        return points.length > 1 ? "M" + points.join("L") : null;
      };
      for (const [from, to, kind] of [[band[0], band[4], "pymc-mark-band"], [band[1], band[3], "pymc-mark-core"]]) {
        const d = path(from, to);
        if (d) group.append(shape("path", {d, class: kind, "data-name": name}));
      }
      const middle = band[2], p = middle >= low && middle <= high ? chart.at(name, middle) : null, t = p && chart.along(name, middle);
      if (p && t) group.append(shape("path", {class: "pymc-mark-middle", "data-name": name,
        d: `M${(p.x - 7 * t.y).toFixed(1)} ${(p.y + 7 * t.x).toFixed(1)}L${(p.x + 7 * t.y).toFixed(1)} ${(p.y - 7 * t.x).toFixed(1)}`}));
    }
    if (group.childNodes.length) layer.append(group);
  }

  // A press on the beads plays the move again, but not while the thread is pulled: the move plays the claim's own worlds,
  // and the words stay on the pulled one.
  place.addEventListener?.("pymc-move", () => { if (!told) move(); });
  globalThis.ResizeObserver && new ResizeObserver(() => draw()).observe?.(place);
  draw();
  // The page asks for the one move when the sentence is read. Under a pulled thread the move would put back the claim's own
  // world, so it leaves the pull on show. A ring the reader made before it is theirs, and the move would take it, so a form
  // the reader has rung keeps it. A press on the beads plays the move.
  return {move: () => { if (!told && !rings.length) move(); }, pull, mark};
}
