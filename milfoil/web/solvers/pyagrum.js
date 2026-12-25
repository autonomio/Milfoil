// pyAgrum's living form: the drawing of what can influence what, as the agent drew it, and what pyAgrum found in it.
//
// Every form keeps one rule: the page may turn, look up, count, weigh and replay what a solver returned. It may never
// search, prove, draw anything new or invent. Everything here comes from details.shows: the drawing and where each
// thing stands, which links carry each comparison (taut) and which carry none (slack), and what pyAgrum worked out in
// advance: each thing held equal, each arrow cut, each answer of each check, each cause ruled out or known, each plan.
//
// Its own move, once, when its sentence is read: the plain comparison turns into the fair one; or the comparison that
// cannot be known fills with its own hatching; or the check to do first is marked; or the plan walks to its time.
//
// Holding a thing equal, cutting an arrow, answering a check, ruling out a cause and picking a plan are its own controls,
// inside it. pull(world) follows the claim's thread: world is {name: value}, only what the reader moved, named as the
// binding names its things and numbers. The form answers it from what pyAgrum worked out for that world: everybody put
// among one of the two groups compared, one check answered, the cause known, or one number moved toward where the choice
// turns and on past it. For any other world it says it has nothing, and shows no other world's answer. While the thread
// is pulled its own controls rest, as they answer the claim as it stands. null goes back to what pyAgrum answered.

const NS = "http://www.w3.org/2000/svg";
const forms = new WeakMap();

function still() {
  return document.documentElement.dataset.motion === "reduced" ||
    (typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches);
}

// A form's head speaks only where the reader works: in the reading while the reader works in the claim's item, and in a
// copy the page draws a second time, as the record does, while the reader works in that copy. A claim the page puts back
// for another claim's pull says nothing. Without the page's voice, the words go in as they are.
function speaker(head, place, context) {
  return context.voice?.(head, () => context.copy ? place : place.closest("li") ?? place) ?? (text => { head.textContent = text; });
}

function el(tag, className, text, parent) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

function draw(tag, attrs, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
  if (parent) parent.append(node);
  return node;
}

function button(className, text, parent, press) {
  const node = el("button", className, text, parent);
  node.type = "button";
  node.addEventListener("click", press);
  return node;
}

// The same words for numbers as the sentence pyAgrum's solver wrote.
export function pct(share) {
  if (share === null || share === undefined) return "?";
  const value = 100 * share;
  if (value === 0 || Math.abs(value) >= 99.95) return value.toFixed(0) + "%";
  if (Math.abs(value) < 0.05) return "under 0.1%";
  if (Math.abs(value) >= 99.5) return value.toFixed(1) + "%";
  return Math.abs(value) >= 10 ? value.toFixed(0) + "%" : value.toFixed(1).replace(/\.0$/, "") + "%";
}

export function num(value, unit) {
  const shown = Math.abs(value) >= 100 ? Math.round(value).toLocaleString("en-US") : String(Number(value.toPrecision(3)));
  if (!unit) return shown;
  return shown + " " + (shown === "1" && /[^s]s$/.test(unit) ? unit.slice(0, -1) : unit);  // 1 minute, 1 pound.
}

function points(gap) {
  const value = Math.abs(100 * gap);
  return value >= 10 ? value.toFixed(0) : value.toFixed(1).replace(/\.0$/, "");
}

// A number as shown, with its noun: 1 point, 0.9 points, 12 points.
function counted(shown, noun) {
  return `${shown} ${noun}${shown === "1" ? "" : "s"}`;
}

// How many times as much, in three significant digits, or more where three would read as 1: never 1 times.
function times(value) {
  for (let digits = 3; digits < 7; digits++) {
    const shown = String(Number(value.toPrecision(digits)));
    if (shown !== "1") return shown;
  }
  return "1";
}

const cap = text => text ? text[0].toUpperCase() + text.slice(1) : "";
const and = items => items.length < 2 ? items.join("") : items.slice(0, -1).join(", ") + " and " + items.at(-1);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

function labels(drawing) {
  const named = new Map(drawing.nodes.map(node => [node.name, node.label]));
  return name => named.get(name) || String(name).replaceAll("_", " ");
}

// The thread: what the reader moved, as [name, value] pairs. A value the claim already has is no move.
function moves(world, own = {}) {
  if (!world || typeof world !== "object") return [];
  return Object.entries(world).filter(([name, value]) => value !== null && value !== undefined &&
    !(Object.hasOwn(own, name) && String(own[name]) === String(value)));
}

// What the reader moved, marked on the things in the drawing.
const marked = moved => Object.fromEntries(moved.map(([name, value]) => [name, ["if " + String(value), "world"]]));

// While the thread is pulled, the form's own controls rest.
function rest(place, pulled) {
  place.classList.toggle("pulled", pulled);
  for (const node of place.querySelectorAll("button")) node.disabled = pulled;
}

// ------------------------------------------------------------------ the glyph under the sentence's number

function token(shows) {
  if (shows.kind === "effect") {
    const values = shows.fair || shows.plain;
    return values && values[shows.doing] !== null ? pct(values[shows.doing]) : null;
  }
  if (shows.kind === "diagnose") return pct(Math.max(...Object.values(shows.belief)));
  return num(Math.min(...shows.plans));
}

function wrap(sentence, text, mark) {
  if (!text) return false;
  const pattern = new RegExp("(^|[^\\d.,])(" + text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")(?![\\d])");
  const walk = document.createTreeWalker(sentence, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    const found = pattern.exec(node.data);
    if (!found) continue;
    const start = found.index + found[1].length;
    const rest = node.splitText(start);
    rest.splitText(text.length);
    const number = el("span", "pyagrum-number");
    rest.replaceWith(number);
    number.append(rest, mark);
    return true;
  }
  return false;
}

export function glyph(sentence, check) {
  const shows = check?.details?.shows;
  if (!sentence || !shows?.kind || shows.dropped) return;
  const mark = el("button", "pyagrum-glyph");
  mark.type = "button";
  mark.title = "Show pyAgrum's move again";
  mark.setAttribute("aria-label", "Show pyAgrum's move again");
  const svg = draw("svg", {viewBox: "0 0 36 10", width: 36, height: 10, "aria-hidden": "true", focusable: "false"}, mark);
  if (shows.kind === "effect") {
    const values = shows.cannot ? null : shows.fair;
    if (!values) {
      draw("rect", {x: .5, y: .5, width: 35, height: 9, class: "unknown"}, svg);
      for (let x = -6; x < 36; x += 5) draw("line", {x1: x, y1: 10, x2: x + 9, y2: 0, class: "hatch"}, svg);
    } else {
      [shows.doing, shows.instead].forEach((state, i) =>
        draw("rect", {x: 0, y: i ? 5.5 : 1, width: Math.max(1, 36 * values[state]), height: 3.5, class: i ? "instead" : "doing"}, svg));
    }
  } else if (shows.kind === "diagnose") {
    const beliefs = Object.values(shows.belief).slice(0, 8), step = 36 / beliefs.length;
    beliefs.forEach((share, i) => draw("rect", {x: i * step + .5, y: 10 - Math.max(1, 10 * share), width: step - 1.5,
      height: Math.max(1, 10 * share), class: shows.belief && share === Math.max(...beliefs) ? "doing" : "instead"}, svg));
  } else {
    const n = shows.periods.length, act = shows.plan.indexOf("act"), step = 34 / n;
    draw("line", {x1: 1, y1: 5, x2: 35, y2: 5, class: "track"}, svg);
    for (let i = 0; i < n; i += 1) draw("circle", {cx: 1 + step * (i + .5), cy: 5, r: i === act ? 3.5 : 1.5, class: i === act ? "doing" : "instead"}, svg);
    if (act < 0) draw("circle", {cx: 34.5, cy: 5, r: 1.5, class: "instead"}, svg);
  }
  mark.addEventListener("click", () => forms.get(check)?.replay());
  if (!wrap(sentence, token(shows), mark)) sentence.append(" ", mark);
}

// ------------------------------------------------------------------ the drawing: things, arrows, taut and slack

function board(place, drawing, {ends = [], press = () => null, cut = null} = {}) {
  const box = el("div", "pyagrum-board", "", place);
  const xs = [...new Set(drawing.nodes.map(node => node.at[0]))].sort((a, b) => a - b);
  const ys = [...new Set(drawing.nodes.map(node => node.at[1]))].sort((a, b) => a - b);
  box.style.gridTemplateColumns = `repeat(${xs.length}, minmax(0, 1fr))`;
  const lines = draw("svg", {class: "pyagrum-lines", "aria-hidden": "true", focusable: "false"}, box);
  const nodes = new Map();
  for (const node of drawing.nodes) {
    const handler = press(node.name);
    const item = handler ? button("pyagrum-node", "", box, handler) : el("div", "pyagrum-node", "", box);
    item.style.gridColumn = String(xs.indexOf(node.at[0]) + 1);
    item.style.gridRow = String(ys.indexOf(node.at[1]) + 1);
    item.classList.toggle("hidden", node.hidden);
    item.classList.toggle("end", ends.includes(node.name));
    el("span", "pyagrum-name", node.label, item);
    item.append(" ");
    const tag = el("span", "pyagrum-tag", node.hidden ? "not measured" : "", item);
    nodes.set(node.name, {item, tag, hidden: node.hidden});
  }
  const arrows = drawing.arrows.map(({a, b, hidden}) => {
    const key = a + ">" + b;
    const handler = cut && !hidden ? cut(a, b) : null;
    const hit = handler ? draw("path", {class: "hit"}, lines) : null;
    if (hit) hit.addEventListener("click", handler);
    const line = draw("path", {class: "arrow" + (hidden ? " hidden" : "")}, lines);
    const head = draw("path", {class: "head" + (hidden ? " hidden" : "")}, lines);
    const snip = draw("path", {class: "snip"}, lines);
    return {a, b, key, hidden, line, head, hit, snip, sag: 1, goal: 1, from: 1};
  });
  let frame = 0, shape = new Map(), started = 0;

  function rect(item, base) {
    const r = item.getBoundingClientRect();
    return {x: r.left - base.left, y: r.top - base.top, w: r.width, h: r.height};
  }
  function inside(p, r) {
    return p[0] > r.x - 3 && p[0] < r.x + r.w + 3 && p[1] > r.y - 3 && p[1] < r.y + r.h + 3;
  }
  function curve(p0, c, p1, t) {
    return [0, 1].map(i => (1 - t) * (1 - t) * p0[i] + 2 * (1 - t) * t * c[i] + t * t * p1[i]);
  }
  // Where each arrow runs: from the side of one thing that faces the other, straight when nothing stands in its way,
  // else bowed until it clears the other things.
  function anchors(ra, rb) {
    const cy = r => r.y + r.h / 2, cx = r => r.x + r.w / 2;
    if (rb.x >= ra.x + ra.w - 4) return [[ra.x + ra.w, cy(ra)], [rb.x, cy(rb)]];
    if (rb.x + rb.w <= ra.x + 4) return [[ra.x, cy(ra)], [rb.x + rb.w, cy(rb)]];
    return rb.y > ra.y ? [[cx(ra), ra.y + ra.h], [cx(rb), rb.y]] : [[cx(ra), ra.y], [cx(rb), rb.y + rb.h]];
  }
  function layout() {
    const base = box.getBoundingClientRect();
    if (!base.width) return;
    lines.setAttribute("width", base.width);
    lines.setAttribute("height", base.height);
    lines.setAttribute("viewBox", `0 0 ${base.width} ${base.height}`);
    const rects = new Map([...nodes].map(([name, {item}]) => [name, rect(item, base)]));
    shape = new Map();
    for (const arrow of arrows) {
      const ra = rects.get(arrow.a), rb = rects.get(arrow.b);
      const [p0, p1] = anchors(ra, rb);
      const d = [p1[0] - p0[0], p1[1] - p0[1]], length = Math.hypot(...d) || 1;
      let up = [d[1] / length, -d[0] / length];
      if (up[1] > 0 || (up[1] === 0 && up[0] > 0)) up = [-up[0], -up[1]];
      const others = [...rects].filter(([name]) => name !== arrow.a && name !== arrow.b).map(([, r]) => r);
      let bend = 0;
      for (const tried of [0, 34, 54, 78, 104, -34, -54, -78]) {
        bend = tried;
        const c = [(p0[0] + p1[0]) / 2 + up[0] * bend, (p0[1] + p1[1]) / 2 + up[1] * bend];
        if ([...Array(15).keys()].every(i => !others.some(r => inside(curve(p0, c, p1, (i + 1) / 16), r)))) break;
      }
      shape.set(arrow.key, {p0, p1, up, bend});
    }
    paint();
  }
  function paint() {
    for (const arrow of arrows) {
      const s = shape.get(arrow.key);
      if (!s) continue;
      const {p0, p1} = s, mid = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2], down = [-s.up[0], -s.up[1]];
      const c = [mid[0] + s.up[0] * s.bend + down[0] * 16 * arrow.sag, mid[1] + s.up[1] * s.bend + down[1] * 16 * arrow.sag];
      const u = [p1[0] - c[0], p1[1] - c[1]], ul = Math.hypot(...u) || 1, dir = [u[0] / ul, u[1] / ul];
      const tip = [p1[0] - dir[0] * 3, p1[1] - dir[1] * 3], back = [tip[0] - dir[0] * 8, tip[1] - dir[1] * 8];
      const start = [p0[0] + (c[0] - p0[0]) / (Math.hypot(c[0] - p0[0], c[1] - p0[1]) || 1) * 3, p0[1] + (c[1] - p0[1]) / (Math.hypot(c[0] - p0[0], c[1] - p0[1]) || 1) * 3];
      const path = `M${start[0].toFixed(1)},${start[1].toFixed(1)} Q${c[0].toFixed(1)},${c[1].toFixed(1)} ${back[0].toFixed(1)},${back[1].toFixed(1)}`;
      arrow.line.setAttribute("d", path);
      arrow.hit?.setAttribute("d", path);
      arrow.head.setAttribute("d", `M${tip[0].toFixed(1)},${tip[1].toFixed(1)} L${(back[0] - dir[1] * 4).toFixed(1)},${(back[1] + dir[0] * 4).toFixed(1)} ` +
        `L${(back[0] + dir[1] * 4).toFixed(1)},${(back[1] - dir[0] * 4).toFixed(1)} Z`);
      const at = curve(start, c, back, .5);
      arrow.snip.setAttribute("d", `M${at[0] - 5},${at[1] - 5} L${at[0] + 5},${at[1] + 5} M${at[0] - 5},${at[1] + 5} L${at[0] + 5},${at[1] - 5}`);
    }
  }
  function tick(now) {
    const t = Math.min(1, (now - started) / 700), ease = t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
    for (const arrow of arrows) arrow.sag = arrow.from + (arrow.goal - arrow.from) * ease;
    paint();
    frame = t < 1 ? requestAnimationFrame(tick) : 0;
  }
  // taut: [[a, b, "causal" | "link"]], the arrows that carry what is compared. Every other arrow hangs slack.
  function set({taut = null, held = [], through = [], snipped = null, tags = {}} = {}, animate = false) {
    const kinds = new Map((taut || []).map(([a, b, kind]) => [a + ">" + b, kind]));
    for (const arrow of arrows) {
      const kind = taut ? kinds.get(arrow.key) : "plain";
      const cut = snipped === arrow.key;
      arrow.line.setAttribute("class", ["arrow", arrow.hidden && "hidden", kind ? "taut " + kind : "slack", cut && "cut"].filter(Boolean).join(" "));
      arrow.head.setAttribute("class", ["head", arrow.hidden && "hidden", kind ? "taut " + kind : "slack", cut && "cut"].filter(Boolean).join(" "));
      arrow.snip.classList.toggle("shown", cut);
      arrow.from = arrow.sag;
      arrow.goal = kind && !cut ? 0 : 1;
      if (!animate || still()) arrow.sag = arrow.goal;
    }
    for (const [name, {item, tag, hidden}] of nodes) {
      item.classList.toggle("held", held.includes(name));
      item.classList.toggle("through", through.includes(name));
      const [text, kind] = tags[name] || [hidden ? "not measured" : "", ""];
      tag.textContent = text;
      tag.dataset.kind = kind;
    }
    cancelAnimationFrame(frame);
    if (animate && !still()) {
      started = performance.now();
      frame = requestAnimationFrame(tick);
    } else paint();
  }
  if (typeof ResizeObserver === "function") new ResizeObserver(() => layout()).observe(box);
  document.fonts?.ready?.then(layout);
  requestAnimationFrame(layout);
  return {set, layout, nodes};
}

// ------------------------------------------------------------------ bars: a share for each group, and where it started

function bars(place, rows) {
  const box = el("div", "pyagrum-bars", "", place);
  const made = rows.map(({label, kind}) => {
    const row = el("div", "pyagrum-row " + (kind || ""), "", box);
    el("span", "pyagrum-label", label, row);
    const track = el("span", "pyagrum-track", "", row);
    const fill = el("span", "pyagrum-fill", "", track);
    const mark = el("span", "pyagrum-mark", "", track);
    const value = el("span", "pyagrum-value", "", row);
    return {row, fill, mark, value};
  });
  // values: shares, or null where it cannot be known; marks: where the plain comparison put each, or null; blanks: the
  // rows this world has nothing for.
  function set(values, marks = [], animate = false, blanks = []) {
    box.classList.toggle("still", !animate || still());
    made.forEach(({row, fill, mark, value}, i) => {
      const share = values?.[i], blank = !!blanks?.[i];
      const unknown = !blank && (share === null || share === undefined);
      row.classList.toggle("unknown", unknown);
      row.classList.toggle("blank", blank);
      fill.style.width = blank ? "0%" : unknown ? "100%" : (100 * share).toFixed(2) + "%";
      value.textContent = blank ? "" : unknown ? "?" : pct(share);
      const at = blank ? null : marks?.[i];
      mark.hidden = at === null || at === undefined;
      if (!mark.hidden) mark.style.left = (100 * at).toFixed(2) + "%";
    });
  }
  return {set, box};
}

// ------------------------------------------------------------------ what one thing does to another

function effect(place, s, check, context) {
  const say = labels(s.drawing);
  const group = state => (state === s.doing ? s.words?.doing : s.words?.instead) || `those with ${say(s.of)} ${state}`;
  const outcome = s.words?.outcome || `had ${say(s.on)} ${s.outcome}`;
  const states = [s.doing, s.instead];
  const pair = values => states.map(state => values ? values[state] : null);
  const head = el("p", "pyagrum-head", "", place);
  head.setAttribute("aria-live", "polite");
  const speak = speaker(head, place, context);
  const pulls = s.pulls || [];
  const holds = new Map(pulls.filter(p => p.pull === "hold" && p.held.length === 1).map(p => [p.held[0], p]));
  const cuts = new Map(pulls.filter(p => p.pull === "cut").map(p => [p.arrow.join(">"), p]));
  let current = null, world = null;
  const picture = board(place, s.drawing, {
    ends: [s.of, s.on],
    press: name => holds.has(name) ? () => choose(holds.get(name)) : null,
    cut: (a, b) => cuts.has(a + ">" + b) ? () => choose(cuts.get(a + ">" + b)) : null});
  // The walk along the drawing stops after so many paths, shortest first, and says so.
  if (s.threads?.cut_short) el("p", "pyagrum-key", `${cap(say(s.of))} and ${say(s.on)} are linked in too many ways to follow them all, ` +
    "so only the shortest are drawn.", place);
  const shares = bars(place, states.map((state, i) => ({label: cap(group(state)), kind: i ? "instead" : "doing"})));
  el("p", "pyagrum-key", `The share who ${outcome}. The thin mark is where just comparing puts them.`, place);
  const note = el("p", "pyagrum-note", "", place);
  const chips = el("div", "pyagrum-pulls", "", place);
  const chip = new Map();
  if (pulls.length) {
    const hold = pulls.filter(p => p.pull === "hold"), cut = pulls.filter(p => p.pull === "cut");
    if (hold.length) {
      el("span", "pyagrum-ask", "Hold equal", chips);
      for (const p of hold) chip.set(p, button("pyagrum-chip", and(p.held.map(say)), chips, () => choose(p)));
    }
    if (cut.length) {
      el("span", "pyagrum-ask", "Cut an arrow", chips);
      for (const p of cut) chip.set(p, button("pyagrum-chip", say(p.arrow[0]) + " → " + say(p.arrow[1]), chips, () => choose(p)));
    }
    chip.set(null, button("pyagrum-chip back", "Back to pyAgrum's answer", chips, () => choose(null)));
  }
  el("p", "pyagrum-risk", check.limitations?.[0] || "The arrows are a belief. Check the drawing.", place);

  const tags = {};
  for (const name of s.hold || []) tags[name] = ["held equal", "held"];
  for (const name of s.through || []) tags[name] = ["the way through", "through"];
  for (const {name, why} of s.never_hold || []) tags[name] = ["do not hold equal", "never"];
  for (const name of (s.measure || [])[0] || []) tags[name] = ["measure this", "measure"];
  const plainly = values => `${pct(values[0])} of ${group(s.doing)} against ${pct(values[1])} of ${group(s.instead)} ${outcome}`;
  const start = {head: `Just comparing, ${plainly(pair(s.plain))}.`, values: pair(s.plain), marks: [],
    threads: s.threads?.seen || [], tags: Object.fromEntries(Object.entries(tags).filter(([, [, kind]]) => kind === "never"))};
  const known = !s.cannot && s.fair;
  // Why the comparison cannot be known, and what would let it be.
  const why = s.unseen?.length && s.unseen[0].thing ? "nobody was counted with " + Object.entries(s.unseen[0].given)
    .map(([name, state]) => say(name) + " " + state).join(" and ") + ", and what happens there changes the answer"
    : and(s.drawing.nodes.filter(node => node.hidden).map(node => node.label)) + " could drive both, and nothing measured gets round it";
  const measure = s.measure?.length ? ` Measuring ${and(s.measure[0].map(say))} would let them.` : "";
  // With nobody in one group, holding equal still gives the groups that were seen; the others stay unknown.
  const held = !known && s.unseen?.length && s.hold ? pulls.find(p => p.pull === "hold" && same(p.held, s.hold)) : null;
  const answer = (() => {
    if (!known) {
      return {head: `These numbers cannot say what ${say(s.of)} does to ${say(s.on)}: ${why}.${measure}`,
        values: held ? pair(held.compare) : [null, null], marks: pair(s.plain), threads: (held && s.threads?.fair) || s.threads?.seen || [],
        held: held ? s.hold : [], tags, note: `Just comparing: ${plainly(pair(s.plain))}.`};
    }
    const values = pair(s.fair), fair = `${pct(values[0])} against ${pct(values[1])}`;
    const lead = !(s.threads?.fair || []).length ? `In the drawing nothing leads from ${say(s.of)} to ${say(s.on)}: ${fair}`
      : s.way === "hold" && !(s.hold || []).length ? `Nothing else drawn links them, so just comparing is already fair: ${fair}`
      : s.way === "hold" ? `With ${and(s.hold.map(say))} held equal, it is ${fair}`
      : s.way === "through" ? `Going through ${and(s.through.map(say))}, the only way ${say(s.of)} reaches ${say(s.on)}, it is ${fair}`
      : `Worked out as if everybody were put in each group, it is ${fair}`;
    const gap = values[0] - values[1], [low, high] = s.margins || [];
    const draws = s.redraws ? `in 95% of ${counted(s.redraws.toLocaleString("en-US"), "redraw")} of the counts` : "";
    // As the solver says them: the way the difference is where both ends lie that way, and once where both read the same.
    const side = share => Math.abs(share) < 5e-4 ? "no different" : `${counted(points(share), "point")} ${share > 0 ? "higher" : "lower"}`;
    const along = Math.abs(gap) >= 5e-4 && low * gap > 0 && high * gap > 0;
    const ends = !s.margins ? [] : along ? [Math.abs(low), Math.abs(high)].sort((a, b) => a - b).map(points) : [side(low), side(high)];
    const margin = !s.margins ? "" : ` (${ends[0] === ends[1] ? ends[0] : `${along ? "" : "from "}${ends[0]} to ${ends[1]}`} ${draws})`;
    // Margins only where enough redraws kept somebody in every group; the solver leaves them out otherwise.
    const few = s.few ? ` Too few were counted in some groups to say how sure this is: only ${s.redraws.toLocaleString("en-US")} ` +
      "of the 1,000 redraws of the counts could be used." : "";
    return {head: lead + ".", values, marks: pair(s.plain), threads: s.threads?.fair || [], held: s.hold || [], through: s.through || [], tags,
      note: (Math.abs(gap) < 5e-4 ? "No different."
        : `${counted(points(gap), "point")} ${gap > 0 ? "higher" : "lower"} for ${group(s.doing)}${margin}.`) + few};
  })();

  function view(p) {
    if (!p) return answer;
    if (p.pull === "hold") {
      const names = and(p.held.map(say)), values = pair(p.compare);
      const never = (s.never_hold || []).find(item => p.held.includes(item.name));
      const why = p.fair ? " That is the fair comparison." : never?.why === "caused"
        ? ` Not the fair one: ${say(s.of)} influences ${say(never.name)}, so holding it equal leaves out what ${say(s.of)} does through it.`
        : never?.why === "opens" ? ` Not the fair one: holding it equal links ${say(s.of)} and ${say(s.on)} where nothing links them.`
        : " Not the fair one: something else drawn still links them.";
      const text = values.includes(null) ? `With ${names} held equal, nobody was counted in some groups, so it cannot be worked out.`
        : `With ${names} held equal: ${pct(values[0])} against ${pct(values[1])}.${why}`;
      return {head: text, values, marks: pair(s.plain), threads: p.threads, held: p.held,
        tags: Object.fromEntries(p.held.map(name => [name, ["held equal", "held"]]))};
    }
    const [a, b] = p.arrow.map(say);
    if (p.unseen || !p.compare) {
      return {head: `Without the arrow from ${a} to ${b}, the counts have nobody to learn that from, so it cannot be known.`,
        values: [null, null], marks: [], threads: p.threads, snipped: p.arrow.join(">")};
    }
    const plain = pair(p.compare), fair = p.fair_compare ? pair(p.fair_compare) : null;
    return {head: `Without the arrow from ${a} to ${b}: just comparing, ${pct(plain[0])} against ${pct(plain[1])}` +
      (fair ? `; compared fairly, ${pct(fair[0])} against ${pct(fair[1])}.` : "."), values: fair || [null, null], marks: plain,
      threads: p.threads, snipped: p.arrow.join(">")};
  }
  // A world pyAgrum worked out: everybody put among one of the two groups, as the fair comparison puts them.
  function everybody(state) {
    const i = states.indexOf(state), share = known ? s.fair[state] : held?.fair ? held.compare[state] : null;
    const values = [null, null], marks = [null, null];
    values[i] = share ?? null;
    marks[i] = s.plain?.[state] ?? null;
    const found = values[i] !== null;
    return {head: found ? `As if everybody were among ${group(state)}: ${pct(share)} ${outcome}.`
      : `These numbers cannot say what share ${outcome} as if everybody were among ${group(state)}: ${why}.${measure}`,
      values, marks, blanks: [i !== 0, i !== 1], threads: found ? s.threads?.fair || s.threads?.seen || [] : s.threads?.seen || [],
      held: found ? s.hold || [] : [], through: found ? s.through || [] : [], tags: {...tags, ...marked([[s.of, state]])},
      note: s.plain ? `Just comparing: ${pct(s.plain[state])} of ${group(state)} ${outcome}.` : ""};
  }
  function elsewhere(moved) {
    const [[name, value], ...more] = moved;
    if (!more.length && name === s.of && states.includes(String(value))) return everybody(String(value));
    return {head: `pyAgrum worked nothing out for this world. It has one where everybody is among ${group(s.doing)}, and one ` +
      `where everybody is among ${group(s.instead)}.`, values: [null, null], marks: [], blanks: [true, true], threads: null,
      tags: marked(moved)};
  }
  function render(shown, animate) {
    speak(shown.head);
    note.textContent = shown.note || "";
    picture.set({taut: shown.threads, held: shown.held || [], through: shown.through || [], snipped: shown.snipped || null, tags: shown.tags || {}}, animate);
    shares.set(shown.values, shown.marks, animate, shown.blanks);
    const open = shown.values.filter((value, i) => !shown.blanks?.[i]);
    place.classList.toggle("cannot", open.length > 0 && open.every(value => value === null));
    for (const [p, node] of chip) {
      node.setAttribute("aria-pressed", String(p === current));
      if (p === null) node.hidden = current === null;
    }
  }
  function choose(p) {
    if (world) return;
    current = p === current ? null : p;
    render(view(current), true);
  }
  const now = () => world ? elsewhere(world) : view(current);
  let timer = 0;
  const form = {
    replay() {
      clearTimeout(timer);
      current = null;
      render(start, false);
      timer = setTimeout(() => render(now(), true), still() ? 0 : 500);
    },
    pull(next) {
      const moved = moves(next);
      world = moved.length ? moved : null;
      current = null;
      rest(place, !!world);
      render(now(), true);
    }};
  const waiting = typeof IntersectionObserver === "function" && !still();
  render(waiting ? start : answer, false);
  return form;
}

// ------------------------------------------------------------------ what is wrong, and which check to do first

function diagnose(place, s, check, context) {
  const say = labels(s.drawing);
  const unit = s.unit || "";
  const causes = Object.keys(s.belief);
  const pulls = s.pulls || [];
  const head = el("p", "pyagrum-head", "", place);
  head.setAttribute("aria-live", "polite");
  const speak = speaker(head, place, context);
  let current = null, asking = null, world = null;
  const picture = board(place, s.drawing, {ends: [s.cause], press: name => s.checks[name] ? () => ask(name) : null});
  const answers = el("div", "pyagrum-pulls answers", "", place);
  answers.hidden = true;
  const box = el("div", "pyagrum-bars beliefs", "", place);
  const rows = causes.map(cause => {
    const out = pulls.find(p => p.pull === "rule_out" && p.cause === cause);
    const row = el(out ? "button" : "div", "pyagrum-row", "", box);
    if (out) {
      row.type = "button";
      row.title = "Suppose it is not " + cause;
      row.addEventListener("click", () => choose(out));
    }
    el("span", "pyagrum-label", cap(cause), row);
    const track = el("span", "pyagrum-track", "", row);
    const fill = el("span", "pyagrum-fill", "", track);
    const mark = el("span", "pyagrum-mark", "", track);
    const value = el("span", "pyagrum-value", "", row);
    return {cause, row, fill, mark, value, out};
  });
  el("p", "pyagrum-key", "How likely each is. Press one to rule it out, or a check in the drawing to answer it.", place);
  const costs = el("div", "pyagrum-costs", "", place);
  const back = button("pyagrum-chip back", "Back to pyAgrum's answer", place, () => choose(null));
  el("p", "pyagrum-risk", check.limitations?.[0] || "The drawing is a belief. Check it.", place);

  // Whether a check is worth nothing is known for pyAgrum's answer only; after a pull it says just what is next. What was
  // already seen when pyAgrum was asked stays marked in every view.
  function tagsFor(first, done = null) {
    const tags = Object.fromEntries(Object.entries(s.seen || {}).map(([name, state]) => [name, ["seen " + state, "held"]]));
    for (const [name, row] of Object.entries(s.checks)) {
      const price = num(row.price, unit);
      tags[name] = done?.[name] ? ["answered " + done[name], "held"]
        : name === first ? [(done ? "check next · " : "check first · ") + price, "first"]
        : row.changes_nothing && !done ? ["worth nothing · " + price, "nothing"] : [price, ""];
    }
    return tags;
  }
  const most = belief => causes.slice().sort((a, b) => belief[b] - belief[a]);
  // What putting it right costs. With no fixes priced there is no cost: a check is picked for what it tells.
  function lines(now, first, next) {
    costs.replaceChildren();
    if (!now) return;
    const items = [{label: `${cap(now.fix)} at once`, cost: now.cost}];
    if (first && next) items.push({label: `Check ${say(first)} first`, cost: next.cost, first: true});
    const top = Math.max(...items.map(item => item.cost), 1);
    for (const item of items) {
      const row = el("div", "pyagrum-row" + (item.first ? " first" : ""), "", costs);
      el("span", "pyagrum-label", item.label, row);
      const track = el("span", "pyagrum-track", "", row);
      el("span", "pyagrum-fill", "", track).style.width = (100 * item.cost / top).toFixed(1) + "%";
      el("span", "pyagrum-value", num(item.cost, unit), row);
    }
  }
  const start = {belief: s.belief, tags: tagsFor(null), now: s.now, head: s.now
    ? `Putting it right at once: ${s.now.fix}, ${num(s.now.cost, unit)} on average.`
    : `Most likely ${most(s.belief)[0]} (${pct(s.belief[most(s.belief)[0]])}).`};
  const first = s.first ? s.checks[s.first] : null;
  const nothing = Object.entries(s.checks).filter(([, row]) => row.changes_nothing).map(([name]) => say(name));
  const answer = {belief: s.belief, tags: tagsFor(s.first), now: s.now, first: s.first, next: first,
    head: (s.first && s.now ? `First check ${say(s.first)}: ${num(first.cost, unit)} on average, against ${num(s.now.cost, unit)} if you ${s.now.fix} at once.`
      : s.first ? `First check ${say(s.first)}: it tells the most about ${say(s.cause)} for what it costs.`
      : s.now ? `No check pays for itself: ${s.now.fix} at once, ${num(s.now.cost, unit)} on average.` : "")
      + (nothing.length ? ` Checking ${and(nothing)} is worth nothing: no answer would change what you do.` : "")};

  function view(p) {
    if (!p) return answer;
    const top = most(p.belief)[0];
    const then = p.now ? `${cap(p.now.fix)}: ${num(p.now.cost, unit)} on average` : `Most likely ${top} (${pct(p.belief[top])})`;
    const next = !p.first ? "." : p.now ? `, or check ${say(p.first)} first: ${num(p.next.cost, unit)}.`
      : `. Check ${say(p.first)} next: it tells the most about ${say(s.cause)} for what it costs.`;
    const lead = p.pull === "answer" ? `Suppose the answer is ${p.answer} to ${say(p.check)}. `
      : p.pull === "known" ? `Suppose it is ${p.cause}. ` : `Suppose it is not ${p.cause}. `;
    return {belief: p.belief, tags: tagsFor(p.first, p.pull === "answer" ? {[p.check]: p.answer} : {}), now: p.now, first: p.first,
      next: p.next, head: lead + (p.pull === "known" && !p.now ? "No check can tell more." : then + next),
      out: p.pull === "rule_out" ? p.cause : null};
  }
  // Worlds pyAgrum worked out: one check answered, or the cause known, with everything else as seen.
  function elsewhere(moved) {
    const none = text => ({belief: null, tags: {...tagsFor(null, {}), ...marked(moved)}, now: null, first: null, next: null, head: text});
    if (moved.length === 1) {
      const [[name, value]] = moved, state = String(value);
      const p = pulls.find(q => q.pull === "answer" ? q.check === name && q.answer === state : q.pull === "known" && name === s.cause && q.cause === state);
      if (p?.pull === "known") return {...view(p), tags: {...tagsFor(null, {}), ...marked(moved)}};
      if (p) return view(p);
      if (name === s.cause && s.belief[state] === 1) return answer;
      if (name === s.cause && s.belief[state] === 0) return none(`Given what is seen, it cannot be ${state}.`);
      if (Object.hasOwn(s.checks, name) && s.checks[name].answers?.[state] === 0) {
        return none(`Given what is seen, the answer to ${say(name)} cannot be ${state}.`);
      }
    }
    return none("pyAgrum worked nothing out for this world. It has one for each answer to one check, and one for each cause it could be.");
  }
  function render(shown, animate) {
    speak(shown.head);
    picture.set({taut: null, tags: shown.tags}, animate);
    box.classList.toggle("still", !animate || still());
    for (const {cause, row, fill, mark, value, out} of rows) {
      const blank = !shown.belief;
      row.classList.toggle("blank", blank);
      fill.style.width = blank ? "0%" : (100 * shown.belief[cause]).toFixed(2) + "%";
      value.textContent = blank ? "" : pct(shown.belief[cause]);
      mark.hidden = blank || same(shown.belief, s.belief);
      mark.style.left = (100 * s.belief[cause]).toFixed(2) + "%";
      row.classList.toggle("out", shown.out === cause);
      if (out) row.setAttribute("aria-pressed", String(shown.out === cause));
    }
    lines(shown.now, shown.first, shown.next);
    back.hidden = current === null;
  }
  function ask(name) {
    if (world) return;
    asking = asking === name ? null : name;
    answers.replaceChildren();
    answers.hidden = !asking;
    if (!asking) return;
    el("span", "pyagrum-ask", cap(say(name)) + "?", answers);
    for (const p of pulls.filter(q => q.pull === "answer" && q.check === name)) {
      const node = button("pyagrum-chip", p.answer, answers, () => choose(p));
      node.setAttribute("aria-pressed", String(p === current));
    }
    answers.querySelector("button")?.focus();
  }
  function choose(p) {
    if (world) return;
    current = p === current ? null : p;
    for (const node of answers.querySelectorAll("button")) node.setAttribute("aria-pressed", String(node.textContent === current?.answer && current?.check === asking));
    render(view(current), true);
  }
  const now = () => world ? elsewhere(world) : view(current);
  let timer = 0;
  const form = {
    replay() {
      clearTimeout(timer);
      current = null;
      render(start, false);
      timer = setTimeout(() => render(now(), true), still() ? 0 : 500);
    },
    pull(next) {
      const moved = moves(next, s.seen || {});
      world = moved.length ? moved : null;
      current = asking = null;
      answers.replaceChildren();
      answers.hidden = true;
      rest(place, !!world);
      render(now(), true);
    }};
  render(typeof IntersectionObserver === "function" && !still() ? start : answer, false);
  return form;
}

// ------------------------------------------------------------------ act now, or wait and see

function wait(place, s, check, context) {
  const unit = s.unit || "", n = s.periods.length, best = s.plans.indexOf(Math.min(...s.plans));
  const head = el("p", "pyagrum-head", "", place);
  head.setAttribute("aria-live", "polite");
  const speak = speaker(head, place, context);
  const line = el("div", "pyagrum-time", "", place);
  line.style.gridTemplateColumns = `repeat(${n + 1}, minmax(0, 1fr))`;
  const name = k => k === 0 ? `${cap(s.act)} now` : k < n ? `${cap(s.act)} in ${s.periods[k]}`
    : s.after === "act anyway" ? `Wait through ${s.periods[n - 1]}, then ${s.act}` : `Wait through ${s.periods[n - 1]}`;
  const cells = [];
  for (let k = 0; k <= n; k += 1) {
    const cell = el("div", "pyagrum-period", "", line);
    el("span", "pyagrum-when", k < n ? s.periods[k] : "after", cell);
    const chance = el("span", "pyagrum-chance", "", cell);
    if (k < n) {
      // A height set on the element, not a style attribute: the desk's content policy refuses those.
      el("span", "pyagrum-chance-fill", "", chance).style.height = (100 * s.chance[k]).toFixed(2) + "%";
      chance.title = `Chance that ${s.risk} in ${s.periods[k]}: ${pct(s.chance[k])}`;
      el("span", "pyagrum-value", pct(s.chance[k]), cell);
    } else el("span", "pyagrum-value", s.after === "act anyway" ? "then " + s.act : "nothing more", cell);
    cells.push({cell, doing: el("span", "pyagrum-doing", "", cell)});
  }
  const marker = el("span", "pyagrum-marker", "", line);
  const last = s.periods[n - 1], cost = k => num(s.plans[k], unit);
  const said = best === 0 ? `Best to ${s.act} now: ${cost(0)} on average, against ${num(Math.min(...s.plans.slice(1)), unit)} at best by waiting.`
    : best < n ? `Best to wait and ${s.act} in ${s.periods[best]}, unless ${s.risk} first: ${cost(best)} on average, against ${cost(0)} to ${s.act} now.`
    : s.after === "act anyway" ? `Best to wait through ${last} and ${s.act} after it, unless ${s.risk} first: ${cost(best)} on average, against ${cost(0)} to ${s.act} now.`
    : `Best to wait through ${last}: ${cost(best)} on average, against ${cost(0)} to ${s.act} now, as long as nothing more is paid after ${last}.`;
  el("p", "pyagrum-key", `The chance that ${s.risk} in each period, and when to ${s.act}. Press a plan to compare it.`, place);
  const box = el("div", "pyagrum-bars plans", "", place);
  const top = Math.max(...s.plans.map(Math.abs), 1);
  let current = null, world = null;
  const rows = s.plans.map((cost, k) => {
    const row = button("pyagrum-row" + (k === best ? " best" : ""), "", box, () => choose(k));
    el("span", "pyagrum-label", name(k), row);
    const track = el("span", "pyagrum-track", "", row);
    const fill = el("span", "pyagrum-fill", "", track);
    const value = el("span", "pyagrum-value", num(cost, unit), row);
    return {row, fill, cost, value};
  });
  const quantity = {act_cost: "the cost of acting", wrong_cost: `the cost when ${s.risk}`, gain: "the gain in each period",
    chance: `the chance that ${s.risk}`};
  // The claim's own numbers, each where one number stands for every period.
  const one = key => {
    const values = [].concat(s[key]);
    return values.every(value => value === values[0]) ? values[0] : undefined;
  };
  const own = {act_cost: one("act_cost"), wrong_cost: one("wrong_cost"), gain: s.gain, chance: one("chance"), discount: s.discount,
    after: s.after};
  const amount = (key, value, named = true) => key === "chance" ? pct(value) : num(value, named ? unit : "");
  // Where the choice turns: as an amount, as pyAgrum's sentence says it, where one number stands for every period.
  const flips = el("ul", "pyagrum-flips", "", place);
  const turns = (s.flips || []).map(flip => {
    const now = best === 0 ? "act" : "wait";
    const turn = flip.below === now ? ["over", flip.above] : ["under", flip.below];
    const base = own[flip.of];
    const at = typeof base === "number" && base > 0 ? `${amount(flip.of, base * flip.scale)} instead of ${amount(flip.of, base, false)}`
      : `${times(flip.scale)} times what it is`;
    return {flip, item: el("li", "", `With ${quantity[flip.of]} ${turn[0]} ${at}: ` + (turn[1] === "act" ? `${s.act} now.` : "wait."), flips)};
  });
  el("p", "pyagrum-risk", "The plan follows the chances and costs as given. pyAgrum cannot know that they are right.", place);
  // Worlds pyAgrum worked out: one number moved from the claim's own toward where acting now and waiting trade places, and
  // on past it as far as pyAgrum looked: to ten times as much, or a chance up to certain.
  function elsewhere(moved) {
    if (moved.length === 1) {
      const [[key, value]] = moved, base = own[key], flip = turns.find(turn => turn.flip.of === key)?.flip;
      if (flip && typeof value === "number" && Number.isFinite(value) && base > 0) {
        const scale = value / base, end = key === "chance" ? 1 / base : 10;
        if (flip.scale > 1 ? scale >= 1 && scale <= end : scale >= 0 && scale <= 1) {
          const move = scale < flip.scale ? flip.below : flip.above;
          const what = move === "act" ? `${s.act} now` : `wait, at least through ${s.periods[0]}`;
          const named = key === "chance" && n > 1 ? quantity.chance + " in each period" : quantity[key];
          return {move, flip, head: `If ${named} were ${amount(key, value)} instead of ${amount(key, base, false)}: ` +
            `${move === s.plan[0] ? "still " : ""}best to ${what}. The choice turns at ${amount(key, base * flip.scale)}. ` +
            "What each plan costs there was not worked out."};
        }
      }
    }
    return {move: null, flip: null, head: "pyAgrum worked nothing out for this world." +
      (turns.length ? " It has only where the choice turns as one number moves, listed below." : "")};
  }

  // k: the period it acts in, n for never; first: all a world has, its first move, "act" or "wait", or "none".
  function walk(k, animate, first = null) {
    line.classList.toggle("still", !animate || still());
    const at = first ? (first === "act" ? 0 : null) : k;
    marker.hidden = at === null;
    if (at !== null) marker.style.left = `calc(${(100 * (at + .5) / (n + 1)).toFixed(2)}% - 6px)`;
    cells.forEach(({cell, doing}, i) => {
      const waited = first ? first === "wait" && i === 0 : i < k, acted = first ? first === "act" && i === 0 : i === k;
      cell.classList.toggle("waited", waited);
      cell.classList.toggle("acted", acted);
      doing.textContent = waited ? "wait" : !acted ? "" : first || k < n || s.after === "act anyway" ? s.act : "done waiting";
    });
  }
  function render(k, grown, animate) {
    const chosen = k ?? best;
    speak(k === null || k === best ? said : `${name(k)}: ${num(s.plans[k], unit)} on average, ` +
      `${num(s.plans[k] - s.plans[best], unit)} more than the best plan.`);
    walk(chosen, animate);
    box.classList.toggle("still", !animate || still());
    rows.forEach(({row, fill, cost, value}, i) => {
      row.classList.remove("blank");
      value.textContent = num(cost, unit);
      fill.style.width = grown ? (100 * Math.abs(cost) / top).toFixed(2) + "%" : "0%";
      row.setAttribute("aria-pressed", String(i === k));
    });
    for (const {item} of turns) item.classList.remove("used");
  }
  function there(found, animate) {
    speak(found.head);
    walk(null, animate, found.move || "none");
    box.classList.toggle("still", !animate || still());
    rows.forEach(({row, fill, value}) => {
      row.classList.add("blank");
      value.textContent = "";
      fill.style.width = "0%";
      row.setAttribute("aria-pressed", "false");
    });
    for (const {flip, item} of turns) item.classList.toggle("used", flip === found.flip);
  }
  function choose(k) {
    if (world) return;
    current = k === current ? null : k;
    render(current, true, true);
  }
  let timer = 0;
  const form = {
    replay() {
      clearTimeout(timer);
      current = null;
      render(0, false, false);
      timer = setTimeout(() => world ? there(elsewhere(world), true) : render(null, true, true), still() ? 0 : 400);
    },
    pull(next) {
      const moved = moves(next, own);
      world = moved.length ? moved : null;
      current = null;
      rest(place, !!world);
      if (world) there(elsewhere(world), true);
      else render(null, true, true);
    }};
  if (typeof IntersectionObserver === "function" && !still()) render(0, false, false);
  else render(null, true, false);
  return form;
}

export function show(place, check, context = {}) {
  const shows = check?.details?.shows;
  const kinds = {effect, diagnose, wait};
  if (!place || !shows || shows.dropped || !kinds[shows.kind]) return null;
  place.classList.add("pyagrum-" + shows.kind);
  const form = kinds[shows.kind](place, shows, check, context);
  forms.set(check, form);
  return {move: () => form.replay(), pull: world => form.pull(world)};
}
