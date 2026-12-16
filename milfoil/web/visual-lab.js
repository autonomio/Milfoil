import {svg} from "./plot.js";
import {INK, PEN, content, figures, flag, hit, item, letterSize, measure, number, percent, quantity, runs, scale, text,
  thin, ticks, wrap} from "./visual-kit.js";

// Each plate is a pure view of the current controls: no simulation clock,
// random state or executable expression arrives from the agent. What a model
// computes takes the certainty pen. Pictures, references and hatching stay in
// plain ink, and the probe at the reader's time or weight is the decision pen,
// as in every other figure.

const DANGER = "var(--danger)";
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const round = v => Number(v.toFixed(2));
const point = (x, y) => round(x) + " " + round(y);
const trace = (x, y, n = 128) => Array.from({length: n + 1}, (_, i) => [x(i / n), y(i / n)]);
const line = points => "M" + points.map(([x, y]) => point(x, y)).join("L");
const curve = (x, y, n) => line(trace(x, y, n));
const path = (parent, d, stroke = INK.mark, weight = PEN.mark, extra = {}) =>
  svg("path", {d, stroke, fill: "none", "stroke-width": weight, ...extra}, parent);
const dot = (parent, cx, cy, r, stroke = INK.mark, fill = INK.paper, weight = PEN.mark) =>
  svg("circle", {cx: round(cx), cy: round(cy), r: round(r), fill, stroke, "stroke-width": weight}, parent);

// The answer names its time unit in labels, seconds when it does not.
const WORDS = Object.assign(Object.create(null), {s: "second", sec: "second", ms: "millisecond", min: "minute",
  h: "hour", hr: "hour", d: "day", wk: "week", mo: "month", q: "quarter", y: "year", yr: "year"});
const TIMED = new Set(["balance", "queue", "oscillator", "cooling", "sampling", "growth", "diffusion"]);
const clock = element => TIMED.has(element.form) && element.labels[0]?.trim() || "s";
// A symbol stands as it is ("10 h"); a spelled unit counts ("10 days", "1 day")
// whether the answer wrote it singular or plural.
const spelled = unit => /^[a-z]+$/i.test(unit) && !(unit.toLowerCase() in WORDS);
const word = unit => WORDS[unit] ?? (spelled(unit) && /[^s]s$/.test(unit) ? unit.slice(0, -1) : unit);
const plural = unit => WORDS[unit] || spelled(unit) ? word(unit) + "s" : unit;
const time = (v, unit) => quantity(v, !spelled(unit) ? unit : figures(v, 4) === "1" ? word(unit) : plural(unit));
const criteria = element => element.labels.length === 2 ? element.labels : ["A", "B"];
// A rate: "4 m³/h", or "4/h" when nothing is counted.
const per = (v, amount, unit, u = spelled(unit) ? word(unit) : unit) =>
  amount ? quantity(v, amount + "/" + u) : number(v) + "/" + u;
// Cycles: hertz in seconds, otherwise per the answer's unit.
const cycles = (v, unit) => unit === "s" ? quantity(v, "Hz") : number(v) + " per " + word(unit);
const titled = (name, unit) => unit ? name + " · " + unit : name;

// The catalog words its controls for any time unit ("Arrivals per time
// unit"), so the agent reads them as written; the page names the answer's.
export function controlLabel(element, label) {
  if (element.form === "tradeoff") return label.replace(/ A$/, " " + criteria(element)[0]);
  const unit = clock(element);
  return label.replace("time units", plural(unit)).replace("time unit", word(unit));
}

// A round span at least v, so a window or a scale reads 10, 12, 15 or 20.
function span(v) {
  if (!(v > 0) || !Number.isFinite(v)) return null;
  const p = 10 ** Math.floor(Math.log10(v));
  return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map(k => Number((k * p).toPrecision(12))).find(s => s >= v * (1 - 1e-9));
}

// A slider spans the answer's neighbourhood: up to about three times its
// value, in some hundred steps, inside the catalog's bounds. A signed control
// or a zero keeps the catalog's range.
export function controlRange({min, max, step}, ...values) {
  const v = Math.max(...values.map(Math.abs));
  const top = min >= 0 && v > 0 ? span(3 * v) : null;
  if (!top || top >= max) return {min, max, step};
  return {min, max: top, step: Math.min(step, 10 ** Math.floor(Math.log10((top - min) / 100)))};
}

// The plot band below a header row and above an axis row. It grows with the
// room a reading surface offers.
function band({width: w, size, available}, header = 1) {
  const top = Math.round(size * (1.3 * header + 1));
  const plot = w < 420 ? 150 : available ? clamp(available - top - size * 3.4, 160, 330) : 170;
  return {top, bottom: Math.round(top + plot)};
}

// An axis under the plot with round ticks and a title at its end.
function ruler(ctx, f, lo, hi, title) {
  const {chart, width: w, size} = ctx;
  const t = ticks(lo, hi, Math.max(2, Math.floor((f.right - f.left) / (size * 5))));
  const x = scale(t.domain, [f.left, f.right]);
  path(chart, `M${f.left} ${f.bottom}H${f.right}`, INK.muted, PEN.guide);
  const half = v => measure(number(v), size) / 2;
  for (const v of thin(t.values, v => [x(v) - half(v), x(v) + half(v)])) {
    path(chart, `M${round(x(v))} ${f.bottom}v4`, INK.muted, PEN.guide);
    text(chart, number(v), clamp(x(v), half(v) + 1, w - half(v) - 1), f.bottom + size * 1.3,
      {anchor: "middle", size, fill: INK.muted});
  }
  text(chart, title, f.right, f.bottom + size * 2.7, {anchor: "end", size, fill: INK.muted, width: f.right - f.left});
  return {x, domain: t.domain};
}

// Ticks up the left of a plot, sized to their widest label.
function margin(values, size) {
  return Math.max(...values.map(v => measure(number(v), size))) + 14;
}
function upright(ctx, f, yt, y) {
  const {chart, size} = ctx;
  path(chart, `M${f.left} ${f.top - 6}V${f.bottom}`, INK.muted, PEN.guide);
  for (const v of thin(yt.values, v => [y(v) - size * .55, y(v) + size * .55], 2)) {
    path(chart, `M${f.left} ${round(y(v))}h-4`, INK.muted, PEN.guide);
    text(chart, number(v), f.left - 7, y(v), {anchor: "end", size, fill: INK.muted});
  }
}

// The reader's place: a stem from the axis and a ring where it meets the curve.
function probe(chart, x, y, from) {
  path(chart, `M${round(x)} ${round(from)}V${round(y)}`, INK.decision, PEN.bold);
  dot(chart, x, y, 4.5, INK.decision, INK.paper, PEN.heavy);
}
// Pointing along the time axis moves the probe, as playback does.
const along = f => px => Math.round(100 * clamp((px - f.left) / (f.right - f.left), 0, 1));

// A reference level across the plot, named at an end where the curve leaves
// room: first the free side at the start, then the other places.
function reference(ctx, f, y, label, points, above) {
  const {chart, size} = ctx;
  path(chart, `M${f.left} ${round(y)}H${f.right}`, INK.muted, PEN.guide);
  const sides = above ? [-.9, .9] : [.9, -.9];
  const candidates = [f.left + 7, f.right].flatMap(x => sides.map(dy => ({x, y: y + dy * size,
    anchor: x === f.left + 7 ? "start" : "end"})));
  flag(chart, label, candidates, {frame: [f.left, f.top - size, f.right, f.bottom], size, fill: INK.muted,
    data: runs(points)});
}

// A vessel filling and draining at constant rates, floored at empty.
function balance(ctx, p, [initial, inlet, outlet, duration]) {
  const {chart, width: w, size, element: e} = ctx, unit = clock(e), amount = e.unit;
  const volume = t => Math.max(0, initial + (inlet - outlet) * t);
  const t = p * duration, now = volume(t), delivered = now > 0 ? outlet : Math.min(inlet, outlet);
  const [i0, in0, out0, d0] = e.parameters;
  const full = span(Math.max(initial, volume(duration), i0, i0 + (in0 - out0) * d0)) ?? 1;
  const pipe = 8, half = Math.min(140, w * .26), l = w / 2 - half, r = w / 2 + half, x = l + half * .45;
  const inletY = Math.round(size * 1.4), rim = inletY + pipe + Math.round(size * 1.6);
  const {top, bottom} = band(ctx);
  const floor = rim + bottom - top;
  ctx.height(Math.ceil(floor + size * 2.4));
  const level = scale([0, full], [floor - 2, rim + 4]), y = level(now);
  // The vessel, its scale and the water's hatching are the picture.
  for (let b = floor - 6; b > y + 3; b -= 6) path(chart, `M${round(l + 4)} ${b}H${round(r - 4)}`, INK.line, PEN.guide);
  path(chart, `M${round(l)} ${rim}V${floor}H${round(r)}V${rim}`, INK.text, PEN.bold);
  for (let k = 0; k <= 10; k++) path(chart, `M${round(l - 1)} ${round(level(full * k / 10))}h${k % 5 ? -4 : -9}`, INK.muted, PEN.guide);
  path(chart, `M${round(l)} ${round(level(initial))}H${round(r)}`, INK.muted, PEN.guide);
  const end = w - 8, outY = floor - pipe - 10;
  path(chart, `M8 ${inletY}H${round(x + 4)}V${rim + 4}M${round(x - 4)} ${rim + 4}V${inletY + pipe}H8` +
    `M${round(r)} ${outY}H${end}M${end} ${outY + pipe}H${round(r)}`, INK.text, PEN.mark);
  if (inlet > 0) {
    path(chart, `M${round(x)} ${rim + 4}V${round(y)}`, INK.muted, PEN.guide);
    for (let d = (t * inlet * 7) % 16; d < y - rim - 4; d += 16) dot(chart, x, rim + 4 + d, 1.9, INK.muted, INK.muted);
  }
  if (delivered > 0) for (let d = (t * delivered * 7) % 14; d < end - r; d += 14) {
    dot(chart, r + d, outY + pipe / 2, 1.9, INK.muted, INK.muted);
  }
  // The level is what the model computes; the probe marks it at the wall.
  content(path(chart, `M${round(l)} ${round(y)}H${round(r)}`, INK.mark, PEN.heavy));
  dot(chart, r, y, 3.8, INK.decision, INK.paper, PEN.bold);
  const side = l - 22, out = w - r - 12;
  text(chart, "In", 8, inletY + pipe + size * 1.2, {size, fill: INK.muted, width: side});
  text(chart, per(inlet, amount, unit), 8, inletY + pipe + size * 2.5, {size, width: side});
  text(chart, "Start " + quantity(initial, amount), r, rim - size * .75, {anchor: "end", size, fill: INK.muted,
    width: r - x - 12});
  text(chart, "Out", end, outY - size * 2.1, {anchor: "end", size, fill: INK.muted, width: out});
  text(chart, per(delivered, amount, unit), end, outY - size * .8, {anchor: "end", size, width: out});
  const net = inlet - outlet;
  text(chart, delivered < outlet ? "Empty · outflow limited by supply" : "Net flow " + (net > 0 ? "+" : "") +
    per(net, amount, unit), w / 2, floor + size * 1.4, {anchor: "middle", size, fill: INK.muted, width: w - 16});
  return {name: (e.y_label || "Stored") + " at " + time(t, unit), value: quantity(now, amount)};
}

// Time in an M/M/1 queue against utilization. There is no steady state once
// arrivals reach service.
function queue(ctx, p, [arrival, service]) {
  const {chart, width: w, size, element: e} = ctx, unit = clock(e);
  const load = arrival / service, stable = load < 1, base = 1 / service;
  const delay = stable ? 1 / (service - arrival) : Infinity;
  const [a0, s0] = e.parameters;
  const cap = span(Math.max(15 * base, 15 / s0, stable ? 1.1 * delay : 0, a0 < s0 ? 1.1 / (s0 - a0) : 0));
  const k = unit === "s" && cap < 1 ? 1000 : 1, shown = k === 1000 ? "ms" : unit;
  const wait = v => k === 1000 ? quantity(1000 * v, "ms") : time(v, unit);
  const {top, bottom} = band(ctx);
  const yt = ticks(0, cap * k, Math.max(2, Math.floor((bottom - top) / 46)));
  const f = {left: margin(yt.values, size), right: w - 10, top, bottom};
  ctx.height(Math.ceil(bottom + size * 3.4));
  const x = scale([0, 1.3], [f.left, f.right]), y = scale(yt.domain, [bottom, top]), edge = round(x(1));
  path(chart, `M${edge} ${top - 6}H${f.right}V${bottom}H${edge}Z`, "none", 0, {fill: DANGER});
  path(chart, `M${edge} ${top - 6}V${bottom}`, INK.muted, PEN.guide);
  upright(ctx, f, yt, y);
  path(chart, `M${f.left} ${bottom}H${f.right}`, INK.muted, PEN.guide);
  for (const v of [0, .5, 1]) {
    path(chart, `M${round(x(v))} ${bottom}v4`, INK.muted, PEN.guide);
    text(chart, percent(v), x(v), bottom + size * 1.3, {anchor: "middle", size, fill: INK.muted});
  }
  text(chart, titled(e.y_label || "Time in system", shown), 1, size * .8, {size, fill: INK.muted, width: w - 2});
  text(chart, e.x_label || "Utilization", f.right, bottom + size * 2.7, {anchor: "end", size, fill: INK.muted,
    width: f.right - f.left});
  // Traced in the wait, so the curve nears the wall without sampling it.
  const traced = u => base + (cap - base) * u * u;
  content(path(chart, curve(u => x(1 - base / traced(u)), u => y(k * traced(u))), INK.mark, PEN.bold));
  if (stable) probe(chart, x(load), y(k * delay), bottom);
  else {
    const at = round(x(Math.min(load, 1.3)));
    path(chart, `M${at} ${top - 6}V${bottom}`, INK.decision, PEN.heavy);
    if (load > 1.3) path(chart, `M${at - 7} ${bottom - 14}l7 6 -7 6`, INK.decision, PEN.heavy);
  }
  text(chart, "No steady state", (edge + f.right) / 2, top + size * 1.2, {anchor: "middle", size,
    width: f.right - edge - 8, lines: 2});
  return {name: "Time in system at " + percent(load) + " load", value: stable ? wait(delay) : "No steady state"};
}

// A damped spring: displacement and its envelope over a few cycles of the
// answer's frequency, or until the envelope has nearly died away.
function oscillator(ctx, p, [amplitude, frequency, damping]) {
  const {chart, width: w, size, element: e} = ctx, unit = clock(e);
  const [a0, f0, d0] = e.parameters;
  const window = span(Math.min(6 / f0, Math.max(2 / f0, d0 > 0 ? 3 / d0 : Infinity))) ?? 4;
  const envelope = t => amplitude * Math.exp(-damping * t);
  const displacement = t => envelope(t) * Math.cos(2 * Math.PI * frequency * t);
  const extent = span(Math.max(amplitude, a0)) ?? 1, yt = ticks(-extent, extent, 2);
  const {top, bottom} = band(ctx);
  const pivot = w < 420 ? 24 : 40;
  const f = {left: 2 * pivot + margin(yt.values, size), right: w - 10, top, bottom};
  ctx.height(Math.ceil(bottom + size * 3.4));
  const {x, domain} = ruler(ctx, f, 0, window, titled(e.x_label || "Time", unit));
  const end = domain[1], t = p * end, y = scale(yt.domain, [bottom - 8, top]), b = y(displacement(t));
  path(chart, `M${f.left} ${round(y(0))}H${f.right}`, INK.muted, PEN.guide);
  // The spring hangs from a bar above the plot and stretches to the mass.
  path(chart, `M${pivot - 18} 8h36`, INK.text, PEN.bold);
  for (let i = -16; i <= 16; i += 8) path(chart, `M${pivot + i} 8l5 -6`, INK.muted, PEN.guide);
  const coil = scale([0, 11], [12, b - 11]);
  const turns = Array.from({length: 10}, (_, i) => point(pivot + (i % 2 ? 10 : -10), coil(i + 1)));
  path(chart, `M${pivot} 8V12L${turns.join("L")}L${pivot} ${round(b - 11)}V${round(b - 8)}`, INK.text, PEN.mark);
  for (const sign of [-1, 1]) content(path(chart, curve(u => x(end * u), u => y(sign * envelope(end * u))), INK.muted, PEN.guide));
  content(path(chart, curve(u => x(end * u), u => y(displacement(end * u)), Math.max(160, Math.ceil(frequency * end * 40))),
    INK.mark, PEN.bold));
  path(chart, `M${pivot} ${round(b)}H${round(x(t))}`, INK.decision, PEN.guide);
  dot(chart, pivot, b, 8, INK.text, INK.paper, PEN.bold);
  dot(chart, pivot, b, 2.4, INK.decision, INK.decision);
  probe(chart, x(t), b, bottom);
  upright(ctx, f, yt, y);
  const name = e.y_label || "Displacement";
  text(chart, titled(name, e.unit), f.left, size * .8, {size, fill: INK.muted, width: f.right - f.left});
  return {name: name + " at " + time(t, unit), value: quantity(displacement(t), e.unit), locate: along(f)};
}

// Newton cooling toward ambient, over about four time constants of the answer.
function cooling(ctx, p, [initial, ambient, rate]) {
  const {chart, width: w, size, element: e} = ctx, unit = clock(e);
  const [i0, a0, r0] = e.parameters;
  const window = span(r0 > 0 ? 4 / r0 : 0) ?? 10;
  const temperature = t => ambient + (initial - ambient) * Math.exp(-rate * t);
  const lo = Math.min(initial, ambient, i0, a0), hi = Math.max(initial, ambient, i0, a0);
  const {top, bottom} = band(ctx);
  const f = {left: 52, right: w - 10, top, bottom};
  ctx.height(Math.ceil(bottom + size * 3.4));
  const {x, domain} = ruler(ctx, f, 0, window, titled(e.x_label || "Time", unit));
  const end = domain[1], t = p * end, value = temperature(t);
  const y = lo === hi ? () => (top + bottom) / 2 : scale([lo, hi], [bottom - size * 1.6, top + size * 1.6]);
  // The thermometer reads the probe's temperature.
  const cx = 24, bulb = bottom - 12;
  path(chart, `M${cx - 5} ${bulb - 9}V${top}a5 5 0 0 1 10 0V${bulb - 9}a11 11 0 1 1 -10 0`, INK.text, PEN.bold);
  for (let k = 0; k <= 10; k++) path(chart, `M${cx + 10} ${round(top + 6 + k * (bulb - 24 - top) / 10)}h${k % 5 ? 4 : 9}`,
    INK.muted, PEN.guide);
  path(chart, `M${cx} ${bulb}V${round(y(value))}`, INK.decision, PEN.heavy);
  dot(chart, cx, bulb, 6, INK.decision, INK.decision);
  const points = trace(u => x(end * u), u => y(temperature(end * u)));
  content(path(chart, line(points), INK.mark, PEN.bold));
  reference(ctx, f, y(ambient), "Ambient " + quantity(ambient, e.unit), points, initial < ambient);
  flag(chart, "Initial " + quantity(initial, e.unit), [
    {x: f.left + 7, y: y(initial) + (initial < ambient ? .9 : -.9) * size, anchor: "start"},
    {x: f.left + 7, y: y(initial) + (initial < ambient ? -.9 : .9) * size, anchor: "start"}],
  {frame: [f.left, top - size, f.right, bottom], size, fill: INK.muted, data: runs(points)});
  path(chart, `M${cx} ${round(y(value))}H${round(x(t))}`, INK.decision, PEN.guide);
  probe(chart, x(t), y(value), bottom);
  const name = e.y_label || "Temperature";
  return {name: name + " at " + time(t, unit), value: quantity(value, e.unit), locate: along(f)};
}

// A sinusoid and what a sampler sees of it over one time unit.
function sampling(ctx, p, [frequency, rate]) {
  const {chart, width: w, size, element: e} = ctx, unit = clock(e);
  const alias = frequency - rate * Math.round(frequency / rate);
  // A sine from phase zero vanishes at every half-rate multiple.
  const nulls = frequency > 0 && Number.isInteger(2 * frequency / rate);
  const folded = nulls ? 0 : alias, amp = w < 420 ? 26 : 32, left = 10, right = w - 10;
  const rows = [[frequency, "Signal"], [folded, "Apparent"]].map(([f, name], k) => {
    const head = size * .9 + k * (2 * amp + size * 2.9);
    return {f, name, head, cy: head + size * .9 + amp + 4};
  });
  const bottom = Math.round(rows[1].cy + amp + 10), frame = {left, right, top: rows[0].cy - amp, bottom};
  ctx.height(Math.ceil(bottom + size * 3.4));
  const {x} = ruler(ctx, frame, 0, 1, titled(e.x_label || "Time", unit));
  const wave = (f, t) => amp * .9 * Math.sin(2 * Math.PI * f * t), small = rate > (right - left) / 10;
  rows.forEach(({f, name, head, cy}, k) => {
    path(chart, `M${left} ${round(cy)}H${right}`, INK.muted, PEN.guide);
    content(path(chart, curve(x, u => cy - wave(f, u), Math.max(120, Math.ceil(24 * Math.abs(f)))), INK.mark,
      k ? PEN.bold : PEN.mark));
    for (let n = 0; n <= rate; n++) {
      const s = n / rate;
      content(dot(chart, x(s), cy - wave(frequency, s), small ? 1.65 : 2.55, s <= p ? INK.mark : INK.muted));
    }
    text(chart, name + " · " + cycles(Math.abs(f), unit), left, head, {size, width: right - left});
    path(chart, `M${round(x(p))} ${round(cy - amp - 4)}V${round(k ? bottom : cy + amp + 4)}`, INK.decision, PEN.bold);
    dot(chart, x(p), cy - wave(f, p), 3.7, INK.decision, INK.paper, PEN.bold);
  });
  const value = nulls ? "Every sample reads 0" : frequency < rate / 2 ? "Resolved" : "Aliased to " + cycles(Math.abs(folded), unit);
  return {name: number(rate) + " samples per " + word(unit), value, locate: along(frame)};
}

// Logistic growth toward capacity, until the answer's population is within 1%
// of it. Equal areas of the disc are equal populations.
function growth(ctx, p, [initial, rate, capacity]) {
  const {chart, width: w, size, element: e} = ctx, unit = clock(e);
  const [n0, r0, k0] = e.parameters;
  const gap = n0 > 0 ? Math.abs(k0 - n0) / n0 : 0;
  const window = span(r0 > 0 ? (gap > .01 ? Math.log(100 * gap) : 3) / r0 : 0) ?? 10;
  const population = t => initial * capacity / (initial + (capacity - initial) * Math.exp(-rate * t));
  const max = span(Math.max(initial, capacity, n0, k0)) ?? 1;
  const {top, bottom} = band(ctx);
  const radius = Math.min(size * 4.4, w * .15), cx = radius + 6, cy = (top + bottom) / 2 - size * .6;
  const f = {left: Math.round(2 * radius + 22), right: w - 10, top, bottom};
  ctx.height(Math.ceil(bottom + size * 3.4));
  const {x, domain} = ruler(ctx, f, 0, window, titled(e.x_label || "Time", unit));
  const end = domain[1], t = p * end, value = population(t), y = scale([0, max], [bottom - 2, top + size * 1.6]);
  const count = 140, extent = radius * Math.sqrt(value / max);
  for (let i = 0; i < count * value / max; i++) {
    const r = radius * Math.sqrt((i + .5) / count);
    if (r > extent) break;
    const theta = i * Math.PI * (3 - Math.sqrt(5));
    dot(chart, cx + r * Math.cos(theta), cy + r * Math.sin(theta), radius / 42, INK.muted, INK.muted, PEN.guide);
  }
  dot(chart, cx, cy, radius * Math.sqrt(capacity / max), INK.muted, "none", PEN.guide);
  dot(chart, cx, cy, extent, INK.decision, "none", PEN.bold);
  text(chart, percent(value / capacity) + " of capacity", cx, cy + radius + size * 1.3, {anchor: "middle", size,
    fill: INK.info, width: 2 * radius + 10, lines: 2});
  const points = trace(u => x(end * u), u => y(population(end * u)));
  content(path(chart, line(points), INK.mark, PEN.bold));
  reference(ctx, f, y(capacity), "Capacity " + quantity(capacity, e.unit), points, initial <= capacity);
  probe(chart, x(t), y(value), bottom);
  const name = e.y_label || "Population";
  return {name: name + " at " + time(t, unit), value: quantity(value, e.unit), locate: along(f)};
}

// A unit-area mosaic: prior mass across, test outcomes down. Hatching marks
// the positive results in each population.
function bayes(ctx, p, [prevalence, sensitivity, specificity]) {
  const {chart, width: w, size} = ctx;
  const tp = prevalence * sensitivity, fp = (1 - prevalence) * (1 - specificity), total = tp + fp;
  const left = 8, right = w - 8, mid = left + (right - left) * prevalence, half = (right - left) * .48;
  const top = Math.round(size * 2.1), bottom = top + (w < 420 ? 96 : 116);
  const lane = bottom + size * 1.2, bar = lane + size * 1.5, note = bar + size * 1.4;
  ctx.height(Math.ceil(note + size));
  text(chart, "Condition · " + percent(prevalence), left, size * .9, {size, width: half});
  text(chart, "Absent · " + percent(1 - prevalence), right, size * .9, {anchor: "end", size, fill: INK.muted, width: half});
  for (const [a, b, share] of [[left, mid, sensitivity], [mid, right, 1 - specificity]]) {
    if (b - a < .5) continue;
    const y = top + share * (bottom - top);
    let d = "";
    for (let i = 3; i < b - a + y - top; i += 3 * Math.SQRT2) {
      const start = Math.max(0, i - (y - top)), stop = Math.min(i, b - a);
      d += "M" + point(a + start, top + i - start) + "L" + point(a + stop, top + i - stop);
    }
    if (share > 0 && d) path(chart, d, INK.muted, PEN.guide);
    content(path(chart, `M${round(a)} ${round(y)}H${round(b)}`, INK.mark, PEN.bold));
  }
  path(chart, `M${left} ${top}H${right}V${bottom}H${left}ZM${round(mid)} ${top}V${bottom}`, INK.muted, PEN.guide);
  text(chart, "True positives · " + percent(tp), left, lane, {size, width: half});
  text(chart, "False positives · " + percent(fp), right, lane, {anchor: "end", size, fill: INK.muted, width: half});
  if (total > 0) {
    const split = round(left + (right - left) * tp / total);
    content(path(chart, `M${left} ${round(bar - 4)}V${round(bar)}H${split}V${round(bar - 4)}`, INK.mark, PEN.heavy));
    path(chart, `M${split} ${round(bar)}H${right}V${round(bar - 4)}`, INK.muted, PEN.mark);
  }
  text(chart, total > 0 ? "Share of all positives that are true" : "No positive results are possible", w / 2, note,
    {anchor: "middle", size, fill: INK.muted, width: w - 16});
  return {name: "Given a positive", value: total > 0 ? percent(tp / total) : "Undefined"};
}

// A linear response against a limit for x from zero to ten. The answer says
// which side of the limit is the breach; above unless it says below.
function threshold(ctx, p, [intercept, slope, limit]) {
  const {chart, width: w, size, element: e} = ctx;
  const below = e.labels[0] === "below", breach = v => below ? v < limit : v > limit;
  const response = v => intercept + slope * v;
  const [i0, s0, l0] = e.parameters;
  const values = [intercept, response(10), limit, i0, i0 + 10 * s0, l0];
  const {top, bottom} = band(ctx);
  const yt = ticks(Math.min(...values), Math.max(...values), Math.max(2, Math.floor((bottom - top) / 46)));
  const f = {left: margin(yt.values, size), right: w - 10, top, bottom};
  ctx.height(Math.ceil(bottom + size * 3.4));
  const y = scale(yt.domain, [bottom, top]), edge = round(y(limit));
  if (below ? yt.domain[0] < limit : yt.domain[1] > limit) {
    path(chart, `M${f.left} ${edge}H${f.right}V${below ? bottom : top - 6}H${f.left}Z`, "none", 0, {fill: DANGER});
  }
  const {x} = ruler(ctx, f, 0, 10, e.x_label || "x");
  upright(ctx, f, yt, y);
  const t = 10 * p, value = response(t), cross = slope ? (limit - intercept) / slope : NaN;
  if (cross >= 0 && cross <= 10) path(chart, `M${round(x(cross))} ${edge}V${bottom}`, INK.muted, PEN.guide);
  const points = [[x(0), y(intercept)], [x(10), y(response(10))]];
  content(path(chart, line(points), INK.mark, PEN.bold));
  reference(ctx, f, y(limit), "Limit " + quantity(limit, e.unit), points,
    intercept < limit || intercept === limit && slope < 0);
  probe(chart, x(t), y(value), bottom);
  const note = cross >= 0 && cross <= 10 ? "Crosses at " + number(cross)
    : breach(intercept) && breach(response(10)) ? "In breach throughout"
    : intercept === limit && !slope ? "On the limit" : "Within the limit throughout";
  const name = e.y_label || "Response";
  text(chart, titled(name, e.unit), 1, size * .8, {size, fill: INK.muted, width: w / 2 - 8});
  text(chart, note, w - 1, size * .8, {anchor: "end", size, width: w / 2 - 8});
  const state = value === limit ? "at the limit" : breach(value) ? "in breach" : "within the limit";
  return {name: (e.x_label || "x") + " = " + number(t), value: quantity(value, e.unit) + " · " + state,
    locate: along(f)};
}

// Gaussian spreading with variance 2Dt. The scale holds the answer's final
// spread, and grows only when the controls spread further.
let nextPattern = 0;
const patterns = new WeakMap();
function diffusion(ctx, p, [diffusivity, elapsed]) {
  const {chart, width: w, size, element: e} = ctx, unit = clock(e);
  const [d0, e0] = e.parameters;
  const t = p * elapsed, sigma = Math.sqrt(2 * diffusivity * t), final = Math.sqrt(2 * diffusivity * elapsed);
  const half = span(3.2 * Math.max(final, Math.sqrt(2 * d0 * e0))) ?? 1;
  const {top, bottom} = band(ctx);
  const f = {left: 10, right: w - 10, top, bottom};
  ctx.height(Math.ceil(bottom + size * 3.4));
  const {x} = ruler(ctx, f, -half, half, titled(e.x_label || "Position", e.unit));
  if (sigma > 0) {
    // Sampled in standard deviations, so a narrow early peak cannot vanish.
    const gain = (bottom - top) * .95 * sigma / (1 + .38 * sigma / final);
    const at = (z, s) => bottom - gain / s * Math.exp(-.5 * (z / s) ** 2);
    const profile = (s, reach = Math.min(half, 5 * s)) => curve(u => x((2 * u - 1) * reach), u => at((2 * u - 1) * reach, s), 160);
    if (!patterns.has(chart)) patterns.set(chart, "mf-density-" + (++nextPattern));
    const id = patterns.get(chart);
    const hatch = svg("pattern", {id, patternUnits: "userSpaceOnUse", width: 3, height: 3, patternTransform: "rotate(45)"},
      svg("defs", {}, chart));
    svg("path", {d: "M1 0V3", stroke: INK.muted, "stroke-width": PEN.guide}, hatch);
    path(chart, profile(sigma, sigma) + "V" + bottom + "H" + round(x(-sigma)) + "Z", "none", 0, {fill: `url(#${id})`});
    content(path(chart, profile(final), INK.muted, PEN.guide));
    content(path(chart, profile(sigma), INK.mark, PEN.bold));
    for (const z of [-sigma, sigma]) path(chart, `M${round(x(z))} ${round(at(z, sigma))}V${bottom}`, INK.decision, PEN.mark);
  } else content(path(chart, `M${round(x(0))} ${bottom}V${top + 4}m-5 7l5 -7 5 7`, INK.mark, PEN.bold));
  text(chart, sigma > 0 ? percent(.6827) + " within one σ" : "Point source", w / 2, size * .8, {anchor: "middle", size,
    fill: INK.muted, width: w - 16});
  return {name: "Spread σ at " + time(t, unit), value: quantity(sigma, e.unit)};
}

// Options ranked by a weighted score of two criteria. The slopes on the left
// carry each option from its B score to its A score; the weight cuts them.
function tradeoff(ctx, p, [weight]) {
  const {chart, width: w, size, element: e, selected} = ctx, {items} = e, [nameA, nameB] = criteria(e);
  const score = it => weight * it.values[0] + (1 - weight) * it.values[1];
  const order = items.map((it, i) => ({i, v: score(it)})).sort((a, b) => b.v - a.v || a.i - b.i);
  const x0 = 9, x1 = Math.round(w * .43), offset = Math.round(w * .56), panel = x1 - x0, lead = size * 1.28;
  // The criteria head their ends of the slopes, side by side when both fit,
  // else B over A, each with the panel's width.
  const together = measure(nameA, size) + measure(nameB, size) + size <= panel;
  const heads = together ? [1, 0] : [nameB, nameA].map(n => wrap(n, panel, size, 2).rows.length);
  const top = Math.round(lead * (heads[0] + heads[1]) + size * 1.1);
  const scoreW = Math.max(measure("Score", size), ...order.map(o => measure(number(o.v), size)));
  const step = Math.max(size * 2, Math.min(36, 260 / items.length)), lines = step >= size * 2.6 ? 2 : 1;
  const bottom = Math.round(top + Math.max(150, step * items.length));
  ctx.height(Math.ceil(bottom + size * .8));
  const x = scale([0, 1], [x0, x1]), y = scale([0, 100], [bottom - 8, top + 8]);
  const first = top - size * .7 - lead * (heads[0] + heads[1] - 1);
  text(chart, nameB, x0, first + lead * (heads[0] - 1) / 2, {size, fill: INK.muted, width: panel, lines: 2});
  text(chart, nameA, x1, together ? first : first + lead * (heads[0] + (heads[1] - 1) / 2), {anchor: "end", size,
    fill: INK.muted, width: panel, lines: 2});
  text(chart, "Score", w - 4, top - size * .7, {anchor: "end", size, fill: INK.muted});
  for (const {i} of order.filter(o => o.i !== selected).concat(order.filter(o => o.i === selected))) {
    const active = i === selected;
    content(path(chart, `M${x0} ${round(y(items[i].values[1]))}L${x1} ${round(y(items[i].values[0]))}`,
      active ? INK.info : INK.mark, active ? PEN.bold : PEN.guide));
  }
  path(chart, `M${round(x(weight))} ${top}V${bottom}`, INK.decision, PEN.bold);
  order.forEach(({i, v}, rank) => {
    const row = top + (bottom - top) * (rank + .5) / items.length, active = i === selected;
    const g = item(ctx, i, items[i].label + " · " + number(v) + " · ranked " + (rank + 1) + " of " + items.length);
    hit(g, offset - 6, row - step / 2, w - offset + 6, step);
    const at = x(weight), b = y(v);
    path(g, `M${round(at)} ${round(b)}C${x1 + 7} ${round(b)} ${x1 + 14} ${round(row)} ${offset - 6} ${round(row)}`,
      active ? INK.info : INK.line, PEN.guide);
    content(dot(g, at, b, 3.2, active ? INK.info : INK.mark, INK.paper, PEN.bold));
    text(g, items[i].label, offset, row, {size, width: w - offset - scoreW - 12, lines, fill: active ? INK.info : INK.text});
    text(g, number(v), w - 4, row, {anchor: "end", size, fill: active ? INK.info : INK.text});
  });
  const rank = order.findIndex(o => o.i === selected);
  return {readout: "Score " + number(order[rank].v) + " · ranked " + (rank + 1) + " of " + items.length};
}

const labs = {balance, queue, oscillator, cooling, sampling, growth, bayes, threshold, diffusion, tradeoff};

export function renderLab(ctx) {
  return labs[ctx.element.form]({...ctx, size: letterSize(ctx.width)}, clamp(ctx.progress / 100, 0, 1), ctx.parameters);
}
