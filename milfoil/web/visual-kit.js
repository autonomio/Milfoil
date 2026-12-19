import {svg} from "./plot.js";

// The figure kit: one set of pens, inks, numbers, scales, lettering and
// selection for every built-in figure, so a mark means the same in each.

// Pens on the √2 width series. A guide is never heavier than a mark.
export const PEN = {guide:.7, mark:1, bold:1.4, heavy:2};

// Data marks take the figure's certainty pen (--mark). The information pen
// (blue) shows what the reader inspects. The decision pen (pink) shows what
// the reader sets: probes, cursors and sliders.
export const INK = {
  text:"var(--ink)", mark:"var(--mark,var(--ink))", muted:"var(--muted)", line:"var(--line)",
  info:"var(--blue)", decision:"var(--pink)", paper:"var(--paper)"
};

// The shapes that carry what a figure says. Only they take the certainty pen.
export const content = node => (node.classList.add("mf-mark"), node);

const MINUS = "−";
const GROUP = " ", SPACE = " ";

// At most four significant figures, but never fewer than a whole number below
// a million needs. Groups of three from 10 000, M, B and T from a million, a
// real minus sign, and an exponent only for extreme values. number() takes one
// argument, so it is safe in .map(); figures() takes the precision.
export const number = v => figures(v, 4);
export function figures(v, digits) {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return (v < 0 ? MINUS : "") + "∞";
  if (v === 0) return "0";
  const sign = v < 0 ? MINUS : "", a = Math.abs(v);
  if (a >= 1e15 || a < 1e-4) return sign + exponent(a, digits);
  for (const [size, word] of [[1e12, "T"], [1e9, "B"], [1e6, "M"]]) {
    const r = Number((a / size).toPrecision(digits));
    if (r >= 1) return sign + group(String(r)) + SPACE + word;
  }
  const whole = Math.floor(Math.log10(a)) + 1;
  return sign + group(String(Number(a.toPrecision(Math.max(digits, whole)))));
}
export function group(s) {
  const [whole, fraction] = s.split(".");
  const grouped = whole.length > 4 ? whole.replace(/\B(?=(\d{3})+$)/g, GROUP) : whole;
  return fraction ? grouped + "." + fraction : grouped;
}
function exponent(a, digits) {
  const [m, e] = a.toExponential(digits - 1).split("e");
  return String(Number(m)) + "e" + (e.startsWith("-") ? MINUS + e.slice(1) : e.slice(1));
}
// One style for every tick on an axis: when one value needs an exponent, all do.
export function axis(values) {
  if (!values.some(v => v && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e15))) return number;
  return v => v ? (v < 0 ? MINUS : "") + exponent(Math.abs(v), 4) : "0";
}
export const signed = (v, digits = 4) => (v > 0 ? "+" : "") + figures(v, digits);
export const percent = (p, digits = 3) => figures(100 * p, digits) + "%";
// A value with its unit. Percent and degrees sit close, other units after a space.
export function quantity(v, unit = "", digits = 4) {
  const s = figures(v, digits);
  if (!unit) return s;
  return s + (/^[%°′″]$/.test(unit) ? "" : SPACE) + unit;
}

// Finlandica advance widths in em, measured from the served font with tabular
// figures. Layout reads them directly, so a browser and the render test agree.
const WIDTHS = [[.13, " "], [.19, "‘"], [.2, " "], [.21, "'"], [.26, "!  "], [.27, ".:·"],
  [.28, ",;l"], [.29, "`ijí’"], [.3, "|"], [.33, "-′"], [.34, "t"], [.35, "r"], [.36, "[]¹"], [.37, "\"f"],
  [.4, "²"], [.42, "()I"], [.44, "cç"], [.45, "JLsz"], [.46, "“”"], [.47, "^vxy"], [.48, "Yek{}°éè"],
  [.49, "/?T\\aäåá«»"], [.5, "CSšž"], [.51, "*Zoöóø"], [.52, "FXg″"], [.53, "$bdpqu×üú"], [.54, "<=>KVhn−–µñ"],
  [.55, "EP_"], [.56, "BR£"], [.57, "AÄÅ"], [.58, "+w"], [.59, "D"], [.6, "G~¥"], [.61, "OQUÖÜØŽ"],
  [.62, "HNW±"], [.65, "&€ß"], [.67, "M…Š"], [.68, "@"], [.7, "0123456789%"], [.71, "—"], [.73, "#"],
  [.75, "æ"], [.83, "m"], [.85, "Æ"], [.97, "©®"], [1.01, "¼"], [1.02, "¾"], [1.05, "½"]];
const advance = new Map(WIDTHS.flatMap(([w, chars]) => [...chars].map(c => [c, w])));
let canvas;
// A character outside the table is measured once in its fallback face.
function glyph(c) {
  let w = advance.get(c);
  if (w !== undefined) return w;
  canvas ??= globalThis.document?.createElement("canvas").getContext?.("2d") ?? null;
  if (canvas) {
    canvas.font = "100px Finlandica,sans-serif";
    w = canvas.measureText(c).width / 100;
  }
  w = w > 0 ? w : .55;
  advance.set(c, w);
  return w;
}
export function measure(value, size) {
  let em = 0;
  for (const c of String(value)) em += glyph(c);
  return em * size;
}

// Lettering grows with the figure: 12.5 px on a phone, 16 px on a wide canvas.
export const letterSize = width => width < 420 ? 12.5 : width < 640 ? 14 : width < 860 ? 15 : 16;

// Wrap on spaces into at most `lines` rows. A row ends in an ellipsis only
// when the words still do not fit. Numbers never come through here.
export function wrap(value, width, size, lines = 1) {
  width += 1e-6;
  const words = String(value).trim().split(/\s+/u).filter(Boolean);
  const rows = [];
  let k = 0;
  while (k < words.length && rows.length < lines) {
    let row = words[k++];
    while (k < words.length && measure(row + " " + words[k], size) <= width) row += " " + words[k++];
    rows.push(row);
  }
  let cut = k < words.length;
  rows.forEach((row, i) => {
    const rest = i === rows.length - 1 && k < words.length;
    if (!rest && measure(row, size) <= width) return;
    rows[i] = clip(rest ? row + " " + words.slice(k).join(" ") : row, width, size);
    cut = true;
  });
  return {rows: rows.filter(r => r !== "…"), cut};
}
function clip(s, width, size) {
  // Cut at a word when one fits, inside a word only when none does.
  const words = s.split(" ");
  for (let n = words.length - 1; n > 0; n--) {
    const head = words.slice(0, n).join(" ");
    if (measure(head + "…", size) <= width) return head + "…";
  }
  const chars = Array.from(s);
  let lo = 0, hi = chars.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (measure(chars.slice(0, mid).join("").trimEnd() + "…", size) <= width) lo = mid;
    else hi = mid - 1;
  }
  return chars.slice(0, lo).join("").trimEnd() + "…";
}

// Every label a figure paints, with its box, so the render test can check
// what a reader would miss: overlaps, text outside the frame, dropped labels.
export const BOX = Symbol("box");

// One lettering call for every figure. `y` is the middle of the block. A cut
// label keeps its full text in a title. Returns null when nothing fits.
export function text(parent, value, x, y, {width = Infinity, anchor = "start", size = 14, fill = INK.text,
  lines = 1, leading = 1.28, halo = true} = {}) {
  const full = String(value);
  const {rows, cut} = width === Infinity ? {rows: [full], cut: false} : wrap(full, width, size, lines);
  if (!rows.length || !full.trim()) return null;
  const step = size * leading, top = y - (rows.length - 1) * step / 2;
  const node = svg("text", {"text-anchor": anchor, "font-size": size, "font-family": "Finlandica,sans-serif",
    "font-variant": "tabular-nums", "pointer-events": "none", fill,
    ...(halo && {stroke: INK.paper, "stroke-width": 4, "paint-order": "stroke", "stroke-linejoin": "round"})}, parent);
  rows.forEach((row, i) => svg("tspan", {x, y: top + i * step + .34 * size}, node, row));
  if (cut) svg("title", {}, node, full);
  const wide = Math.max(...rows.map(r => measure(r, size)));
  const x0 = anchor === "start" ? x : anchor === "end" ? x - wide : x - wide / 2;
  node[BOX] = {x0, x1: x0 + wide, y0: top - .5 * size, y1: top + (rows.length - 1) * step + .5 * size, text: full, cut};
  return node;
}

// The box a single line of lettering takes, centred on y.
export function box(value, x, y, anchor, size) {
  const w = measure(value, size), x0 = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
  return {x0, x1: x0 + w, y0: y - size / 2, y1: y + size / 2};
}
// The straight runs of a polyline, so lettering can keep off the data.
export const runs = points => points.slice(1).map((p, i) => [...points[i], ...p]);
// Whether any run meets the box (clipped with Liang–Barsky).
function crossing(b, list) {
  return list.some(([ax, ay, bx, by]) => {
    let t0 = 0, t1 = 1;
    const dx = bx - ax, dy = by - ay;
    for (const [p, q] of [[-dx, ax - b.x0], [dx, b.x1 - ax], [-dy, ay - b.y0], [dy, b.y1 - ay]]) {
      if (p === 0) {
        if (q < 0) return false;
        continue;
      }
      const t = q / p;
      if (p < 0) t0 = Math.max(t0, t);
      else t1 = Math.min(t1, t);
      if (t0 > t1) return false;
    }
    return true;
  });
}
// The first candidate where a reading fits inside the frame, crossing no
// data, or null.
export function spot(value, candidates, {frame: [left, top, right, bottom], size, data = []}) {
  return candidates.find(c => {
    const b = box(value, c.x, c.y, c.anchor, size);
    return b.x0 >= left && b.x1 <= right && b.y0 >= top && b.y1 <= bottom && !crossing(b, data);
  }) ?? null;
}
// Letter a reading beside a point: the first candidate inside the frame that
// crosses no data, or a flag above the plot when the data leave no room.
export function flag(parent, value, candidates, {frame, size, fill, data = []}) {
  const c = spot(value, candidates, {frame, size, data}), [left, top, right] = frame;
  if (c) return text(parent, value, c.x, c.y, {anchor: c.anchor, size, fill});
  const w = Math.min(measure(value, size), right - left), x = Math.max(left + w / 2, Math.min(right - w / 2, candidates[0].x));
  return text(parent, value, x, top - size * .6, {anchor: "middle", size, fill, width: right - left});
}

// A value with the most significant figures that fit a width, or null. A
// number drops digits, never to an ellipsis; the readout keeps it whole.
export function compact(v, unit, width, size) {
  for (const digits of [4, 3, 2, 1]) {
    const s = quantity(v, unit, digits);
    if (measure(s, size) <= width) return s;
  }
  return null;
}

// Round steps of 1, 2, 2.5 and 5. The domain grows to whole steps, as little
// as it can for about `count` intervals, and zero is a tick whenever the data
// cross it.
export function ticks(lo, hi, count = 5) {
  if (!(hi > lo)) {
    const pad = Math.abs(lo) * .1 || 1;
    lo -= pad;
    hi += pad;
  }
  const raw = (hi - lo) / Math.max(1, count), power = 10 ** Math.floor(Math.log10(raw));
  let step, start, end, best = Infinity;
  for (const p of [power / 10, power, power * 10]) for (const d of [1, 2, 2.5, 5]) {
    const s = p * d, a = Math.floor(lo / s + 1e-9) * s, b = Math.ceil(hi / s - 1e-9) * s;
    const n = Math.round((b - a) / s);
    if (n < 1 || n > count + 2) continue;
    const score = (b - a) / (hi - lo) + .08 * Math.abs(n - count);
    if (score < best - 1e-9) [best, step, start, end] = [score, s, a, b];
  }
  const values = [];
  for (let k = 0; start + k * step <= end + step * 1e-9; k++) {
    const v = start + k * step;
    values.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(12)));
  }
  return {values, domain: [values[0], values.at(-1)], step};
}
// A positive range spanning a thousandfold or more reads on a log axis, with a
// tick at each decade.
export const logarithmic = values => values.length > 1 && values.every(v => v > 0)
  && Math.max(...values) / Math.min(...values) >= 1000;
export function logTicks(lo, hi) {
  const a = Math.floor(Math.log10(lo) + 1e-9), b = Math.ceil(Math.log10(hi) - 1e-9);
  const values = Array.from({length: b - a + 1}, (_, k) => Number((10 ** (a + k)).toPrecision(12)));
  return {values, domain: [values[0], values.at(-1)], log: true};
}
export function logScale([d0, d1], [r0, r1]) {
  const l0 = Math.log10(d0), l1 = Math.log10(d1), k = (r1 - r0) / (l1 - l0);
  const f = v => r0 + (Math.log10(v) - l0) * k;
  f.invert = p => 10 ** (l0 + (p - r0) / k);
  return f;
}
// A regime map as drawn: the positions from its labels, the floor under its
// first regime, and each regime's share of the map, in log terms on a log axis.
// The floor is zero, or the round value at least a tenth of the map's span
// under its lowest boundary when that is far from zero: on a log axis, the
// decade under it.
export function regimeMap({labels, items}) {
  const xs = labels.map(s => Number(String(s).trim().replace(/^−/, "-"))), bounds = items.map(it => it.values);
  const all = bounds.flat(), log = logarithmic(all), lo = Math.min(...all), top = Math.max(...bounds.at(-1));
  const floor = log ? 10 ** (Math.ceil(Math.log10(lo) - 1e-9) - 1)
    : lo >= 0 && lo <= top / 4 ? 0 : ticks(lo - (top - lo) / 10, top).domain[0];
  const t = log ? Math.log10 : v => v;
  const area = row => row.slice(1).reduce((s, v, j) => s + (t(v) + t(row[j])) / 2 * (xs[j + 1] - xs[j]), 0);
  const under = area(xs.map(() => floor)), areas = bounds.map(area), whole = areas.at(-1) - under;
  const shares = areas.map((a, i) => whole > 0 ? (a - (i ? areas[i - 1] : under)) / whole : 1 / bounds.length);
  return {xs, bounds, floor, top, log, shares};
}
export function scale([d0, d1], [r0, r1]) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  const f = v => d1 === d0 ? (r0 + r1) / 2 : r0 + (v - d0) * k;
  f.invert = p => k ? d0 + (p - r0) / k : d0;
  return f;
}

// Tick labels thinned to every n-th, with the smallest n at which no two
// touch. `span` gives a label's extent along the axis. Zero stays when shown.
export function thin(values, span, gap = 8) {
  const spans = values.map(v => {
    const [a, b] = span(v);
    return [Math.min(a, b), Math.max(a, b)];
  });
  const zero = values.indexOf(0);
  for (let n = 1; n <= values.length; n++) {
    const phase = zero >= 0 ? zero % n : 0;
    const kept = values.map((_, i) => i).filter(i => (i - phase) % n === 0);
    if (kept.every((i, k) => !k || spans[kept[k - 1]][1] + gap <= spans[i][0] || spans[i][1] + gap <= spans[kept[k - 1]][0])) {
      return kept.map(i => values[i]);
    }
  }
  return values.slice(0, 1);
}

// One way to inspect an item in every figure. A pointer, Enter or Space
// selects; the arrow keys move to the neighbouring item. Only the selected
// item is in the tab order, so a figure is one tab stop.
export function item(ctx, i, title) {
  const {chart, selected, select, element} = ctx;
  const g = svg("g", {class: "mf-item", role: "button", tabindex: i === selected ? 0 : -1, "aria-label": title,
    "aria-pressed": String(i === selected), "data-figure-control": "item-" + i}, chart);
  svg("title", {}, g, title);
  g.onclick = () => select(i);
  g.onkeydown = e => {
    const n = element.items.length;
    const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[e.key];
    const next = e.key === "Enter" || e.key === " " ? i : step ? (i + step + n) % n : null;
    if (next === null) return;
    e.preventDefault();
    select(next);
  };
  return g;
}
// A transparent target the size of what the reader would point at.
export const hit = (parent, x, y, width, height) => svg("rect", {class: "mf-hit", x, y, width: Math.max(0, width),
  height: Math.max(0, height), fill: "transparent", stroke: "none"}, parent);

// Place labels beside their points. A label goes to the first side that
// clears the frame, every point, every placed label and the obstacles. One
// that finds no side gets a number at its point and a line in the key, so a
// label is never dropped. Points come in order of importance. With no parent
// it only lays out, so a chart can reserve room for the key first.
export function place(parent, points, {frame: [left, top, right, bottom], size, fill = () => INK.text,
  obstacles = [], gap = 7}) {
  const boxes = [...obstacles], keyed = [];
  const free = b => b.x0 >= left && b.x1 <= right && b.y0 >= top && b.y1 <= bottom &&
    boxes.every(o => b.x1 + 2 <= o.x0 || b.x0 >= o.x1 + 2 || b.y1 + 1 <= o.y0 || b.y0 >= o.y1 + 1) &&
    points.every(p => clear(b, p));
  const clear = (b, p) => p.x + p.r + 1 <= b.x0 || p.x - p.r - 1 >= b.x1 || p.y + p.r + 1 <= b.y0 || p.y - p.r - 1 >= b.y1;
  function spot(p, w) {
    const h = size, d = p.r + gap;
    const sides = [[p.x + d, p.y, "start"], [p.x - d, p.y, "end"], [p.x, p.y - d - h * .4, "middle"],
      [p.x, p.y + d + h * .4, "middle"], [p.x + d * .8, p.y - d, "start"], [p.x - d * .8, p.y - d, "end"],
      [p.x + d * .8, p.y + d, "start"], [p.x - d * .8, p.y + d, "end"]];
    for (const [x, y, anchor] of sides) {
      const x0 = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
      const b = {x0, x1: x0 + w, y0: y - h * .5, y1: y + h * .5};
      if (free(b)) return {x, y, anchor, b};
    }
    return null;
  }
  const letter = (value, at, p) => {
    if (parent) text(parent, value, at.x, at.y, {anchor: at.anchor, size, fill: fill(p)});
    boxes.push(at.b);
  };
  let marks = 0;
  for (const p of points) {
    const at = spot(p, measure(p.label, size));
    if (at) {
      letter(p.label, at, p);
      continue;
    }
    const mark = String(marks + 1), small = spot(p, measure(mark, size));
    if (small) {
      marks++;
      letter(mark, small, p);
    }
    keyed.push({...p, mark: small ? mark : null});
  }
  return keyed;
}

// The key under a chart for labels that found no place at their points: the
// number drawn at the point, or the point's values when even that found none.
// Returns the rows it needs; with no parent it only measures.
export function key(parent, keyed, x, y, width, size, describe) {
  const step = size * 1.35, gap = measure("   ", size);
  let line = 0, cursor = 0;
  for (const p of keyed) {
    const entry = p.mark ? p.mark + " " + p.label : p.label + " " + describe(p);
    const w = Math.min(width, measure(entry, size));
    if (cursor && cursor + w > width) {
      line++;
      cursor = 0;
    }
    if (parent) text(parent, entry, x + cursor, y + line * step, {size, fill: INK.muted, width});
    cursor += w + gap;
  }
  return keyed.length ? line + 1 : 0;
}

// An axis label may carry its unit after a middle dot: "Density · people per km²".
export const parts = label => {
  const at = String(label ?? "").lastIndexOf(" · ");
  return at < 0 ? [String(label ?? ""), ""] : [label.slice(0, at), label.slice(at + 3)];
};

// What a value means, by name, for the readout under a figure.
export function reading(element, i, column) {
  const {form, items, labels, unit} = element;
  const [x, xUnit] = parts(element.x_label), [y, yUnit] = parts(element.y_label);
  const v = items[i]?.values ?? [];
  const q = n => quantity(n, unit);
  const range = (lo, hi) => number(lo) + " to " + q(hi);
  const share = (part, whole) => whole ? " · " + percent(part / whole) : "";
  const total = items.reduce((sum, it) => sum + (it.values[0] ?? 0), 0);
  switch (form) {
    case "bars": return q(v[0]);
    case "slope": return (labels[0] || x || "Before") + ": " + q(v[0]) + " · " + (labels[1] || y || "After") + ": "
      + q(v[1]) + " (" + signed(v[1] - v[0]) + ")";
    case "waterfall": {
      const running = items.slice(0, i + 1).reduce((sum, it) => sum + it.values[0], 0);
      return signed(v[0]) + (unit ? SPACE + unit : "") + " · running total " + q(running);
    }
    case "interval": return q(v[1]) + " (" + range(v[0], v[2]) + ")";
    case "box": return "Median " + q(v[2]) + " · middle half " + range(v[1], v[3]) + " · all " + range(v[0], v[4]);
    case "scatter": return (x || "x") + ": " + quantity(v[0], xUnit) + " · " + (y || "y") + ": " + quantity(v[1], unit || yUnit);
    case "pareto": {
      const beaten = items.some(({values: [a, b]}) => a <= v[0] && b >= v[1] && (a < v[0] || b > v[1]));
      return (x || "Cost") + ": " + quantity(v[0], xUnit) + " · " + (y || "Gain") + ": " + quantity(v[1], unit || yUnit)
        + (beaten ? " · dominated" : " · on the frontier");
    }
    case "scorecard": {
      const a = labels[0] || "Lens", b = labels[1] || "Rival";
      return a + " " + q(v[0]) + " · " + b + " " + q(v[1]) + " · "
        + (v[0] < v[1] ? a + " lower" : v[1] < v[0] ? b + " lower" : "level") + (v[2] ? " · held back" : "");
    }
    case "regime": return percent(regimeMap(element).shares[i]) + " of the map";
    case "calibration": return "Predicted " + percent(v[0]) + " · observed " + percent(v[1])
      + (v.length > 2 ? " · " + number(v[2]) + (v[2] === 1 ? " forecast" : " forecasts") : "");
    case "band": return q(v[1]) + " (" + range(v[0], v[2]) + ")" + (v.length > 3 ? " · observed " + q(v[3]) : "");
    case "histogram": return range(v[0], v[1]) + ": " + number(v[2]);
    case "line": {
      const j = column ?? v.length - 1;
      return (labels[j] || String(j + 1)) + " · " + quantity(v[j], unit || yUnit);
    }
    case "heatmap": {
      const lo = Math.min(...v), hi = Math.max(...v), name = j => labels[j] || String(j + 1);
      return "Lowest " + q(lo) + " at " + name(v.indexOf(lo)) + " · highest " + q(hi) + " at " + name(v.indexOf(hi));
    }
    case "dots": return number(v[0]) + " of " + q(v[1]) + share(v[0], v[1]);
    case "treemap": case "budget": case "allocation": return q(v[0]) + share(v[0], total) + (total ? " of the total" : "");
    case "funnel": {
      if (!i) return q(v[0]);
      const first = items[0].values[0], before = items[i - 1].values[0];
      return q(v[0]) + share(v[0], first) + (first ? " of the first stage" : "")
        + share(v[0], before) + (before ? " of the stage before" : "");
    }
    case "timeline": return v.length ? q(v[0]) : "Event " + (i + 1) + " of " + items.length;
    case "cycle": {
      if (!v.length) return "";
      const loop = items.reduce((sign, it) => sign * Math.sign(it.values[0]), 1) > 0 ? "reinforcing" : "balancing";
      return "Moves " + items[(i + 1) % items.length].label + (v[0] > 0 ? " the same way" : " the opposite way")
        + " · " + loop + " loop";
    }
    case "tree": {
      const parent = items[items[i].links[0]];
      if (!v.length) return "";
      return q(v[0]) + (parent?.values[0] ? share(v[0], parent.values[0]) + " of " + parent.label : "");
    }
    case "venn": {
      const [left, right] = labels;
      if (i === 1) return "In both";
      return left && right ? "Only in " + (i ? right : left) : i ? "Right only" : "Left only";
    }
    default: return v.length ? v.map(n => number(n)).join(" · ") + (unit ? SPACE + unit : "") : "";
  }
}

// One timeline for every figure that moves. It advances 25 points a second,
// so a whole pass takes four seconds, and stops at 100. Play runs on from
// where the reader is, and Replay from the start. Pausing, dragging or any
// other setting stops it where it is. The position travels through the view
// with `started` (Unix seconds), so every page showing the figure moves with
// it, and it plays here at once even where nothing is shared.
export const RATE = 25;
export const played = ({progress, started}, rest = 100) => progress == null ? rest : started == null ? progress
  : Math.min(100, progress + Math.floor(Math.max(0, Date.now() / 1000 - started) * RATE));
export function player(parent, {selection, rest, show, commit}) {
  const make = (tag, control) => {
    const node = document.createElement(tag);
    if (control) node.dataset.figureControl = control;
    return node;
  };
  const row = make("div"), button = make("button", "play"), slider = make("input", "progress"), percent = make("span");
  row.className = "mf-timeline";
  row.append(button, slider, percent);
  parent.append(row);
  button.type = "button";
  Object.assign(slider, {type: "range", min: 0, max: 100, step: 1});
  slider.setAttribute("aria-label", "Timeline");
  let at = played(selection, rest), clock = null, task = 0;
  function set(p) {
    at = p;
    slider.value = p;
    percent.textContent = p + "%";
    slider.setAttribute("aria-valuetext", percent.textContent);
    button.textContent = clock ? "Pause" : p === 100 ? "Replay" : "Play";
  }
  function stop() {
    cancelAnimationFrame(task);
    clock = null;
    set(at);
  }
  function tick() {
    if (!row.isConnected || !clock) return;
    const p = played(clock);
    if (p !== at) {
      set(p);
      show(p);
    }
    if (p === 100) stop();
    else task = requestAnimationFrame(tick);
  }
  function run(from) {
    cancelAnimationFrame(task);
    clock = from;
    set(at);
    task = requestAnimationFrame(tick);
  }
  button.onclick = () => {
    if (clock) {
      stop();
      return commit({progress: at, started: null});
    }
    const from = {progress: at === 100 ? 0 : at, started: Date.now() / 1000};
    set(from.progress);
    show(from.progress);
    run(from);
    commit(from);
  };
  slider.oninput = () => {
    // Stopping puts the slider back where the clock was, so read where the reader moved it first.
    const moved = slider.valueAsNumber;
    stop();
    set(moved);
    show(at);
  };
  slider.onchange = () => commit({progress: at, started: null});
  set(at);
  if (selection.started != null && at < 100) run({progress: selection.progress, started: selection.started});
  return {set, stop, get at() { return at; }};
}
