import {svg} from "./plot.js";
import {BOX, INK, PEN, axis, box, content, figures, flag, hit, item, key, letterSize, logScale, logTicks, logarithmic, measure,
  number, parts, percent, place, quantity, reading, regimeMap, runs, scale, signed, spot, text, thin, ticks, wrap}
  from "./visual-kit.js";

// Data charts on the figure kit. Marks that carry data take the certainty pen;
// axes, ticks, zero lines and guides are muted hairlines; the selected item is
// the information pen, one weight heavier; the reader's cursor is the decision pen.

const extent = values => [Math.min(...values), Math.max(...values)];
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const round = v => Number(v.toFixed(2));
const series = points => "M" + points.map(([x, y]) => round(x) + " " + round(y)).join("L");
const path = (parent, d, stroke = INK.mark, weight = PEN.mark, extra = {}) =>
  svg("path", {d, stroke, "stroke-width": weight, fill: "none", ...extra}, parent);
const dot = (parent, cx, cy, r, stroke = INK.mark, weight = PEN.mark) =>
  svg("circle", {cx, cy, r, stroke, "stroke-width": weight, fill: INK.paper}, parent);
const disc = (parent, cx, cy, r, fill = INK.text) => svg("circle", {cx, cy, r, fill, stroke: "none"}, parent);
// A lettered box as runs, so later lettering keeps off it as it keeps off the data.
const outline = ({x0, y0, x1, y1}) => [[x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0],
  [x0, (y0 + y1) / 2, x1, (y0 + y1) / 2]];
// The selected item is drawn last, so it stays on top.
const later = (keys, selected) => [...keys].filter(i => i !== selected).concat(selected);
const title = (...words) => words.filter(Boolean).join(" · ");
// "customers" counts per customer; symbols, "species" and other words stay as given.
const singular = unit => /^[a-z]+[^s]s$/i.test(unit) && !/(ies|us|is)$/i.test(unit) ? unit.slice(0, -1) : unit;
// Labels that are all numbers, ascending, give the positions their real
// spacing; any other labels space them evenly.
function positions(labels) {
  const v = labels.map(s => String(s).trim() ? Number(String(s).trim().replace(/^−/, "-")) : NaN);
  return v.length > 1 && v.every((a, i) => Number.isFinite(a) && (!i || a > v[i - 1])) ? v : null;
}
// The x axis of a series: real positions, on a log axis across a thousandfold,
// or evenly spaced columns named by their labels.
const along = (real, names) => real
  ? {xs: extent(real), edges: real, xFormat: v => names[real.indexOf(v)], xLog: logarithmic(real)}
  : {xs: [0, Math.max(0, names.length - 1)], categories: names};
const nearest = (xs, px) => xs.reduce((best, x, j) => Math.abs(x - px) < Math.abs(xs[best] - px) ? j : best, 0);
// The stretch of the axis nearest each position, for pointing.
function stretch(xs, i, lo, hi) {
  const n = xs.length, half = j => n > 1 ? Math.abs(xs[j + 1] - xs[j]) / 2 : (hi - lo) / 2;
  return [i ? (xs[i - 1] + xs[i]) / 2 : Math.max(lo, xs[0] - half(0)),
    i < n - 1 ? (xs[i] + xs[i + 1]) / 2 : Math.min(hi, xs[i] + half(n - 2))];
}
let patternId = 0;

// Readouts beside rows never lose digits to an ellipsis: the whole column
// drops a significant figure until it fits.
function column(values, width, size, format) {
  for (const digits of [4, 3, 2]) {
    const out = values.map((v, i) => format(v, digits, i));
    if (Math.max(...out.map(s => measure(s, size))) <= width) return out;
  }
  return values.map((v, i) => format(v, 2, i));
}

// Tick labels centred on their ticks, nudged inside [lo, hi] at the ends, then
// thinned so no two touch. A label wider than `widest` is cut.
function labelled(values, at, label, size, lo, hi, widest = Infinity) {
  const spans = new Map(values.map(v => {
    const half = Math.min(widest, measure(label(v), size)) / 2, c = clamp(at(v), lo + half, hi - half);
    return [v, [c - half, c + half, c]];
  }));
  // Evenly spaced labels thin to every n-th; uneven ones keep each that fits.
  const xs = values.map(at), even = xs.every((x, i) => i < 2 || Math.abs(x - xs[i - 1] - (xs[1] - xs[0])) < 1);
  return (even ? thin : sparse)(values, v => spans.get(v)).map(v => ({v, x: spans.get(v)[2]}));
}
// Labels at uneven positions: the first and the last, and between them each
// one that clears the label kept before it and the last.
function sparse(values, span, gap = 8) {
  const s = values.map(span), last = values.length - 1, kept = [0];
  for (let i = 1; i < last; i++) if (s[kept.at(-1)][1] + gap <= s[i][0] && s[i][1] + gap <= s[last][0]) kept.push(i);
  if (last > 0 && s[kept.at(-1)][1] + gap <= s[last][0]) kept.push(last);
  return kept.map(i => values[i]);
}

// Move lettering rather than data when neighbouring endpoints are close.
function spread(ys, top, bottom, gap) {
  const pos = [], order = ys.map((_, i) => i).sort((a, b) => ys[a] - ys[b]);
  gap = Math.min(gap, (bottom - top) / Math.max(1, ys.length - 1));
  let next = top;
  for (const [k, i] of order.entries()) {
    pos[i] = Math.min(bottom - (ys.length - k - 1) * gap, Math.max(next, ys[i]));
    next = pos[i] + gap;
  }
  return pos;
}

// Bars, waterfalls, intervals and boxes: one row per item on a shared scale.
function ranked(k) {
  const {chart, width: w, element, selected, size} = k;
  const {form, items, unit} = element;
  const data = items.map(d => d.values), n = items.length;
  const waterfall = form === "waterfall", bars = form === "bars";
  const sums = [0];
  if (waterfall) for (const [d] of data) sums.push(sums.at(-1) + d);
  const rows = n + Number(waterfall);
  const middle = v => v[form === "box" ? 2 : form === "interval" ? 1 : 0];
  const values = waterfall ? [...data.map(v => v[0]), sums.at(-1)] : data.map(middle);
  const readouts = column(values, w * .26, size, (v, d, i) => waterfall && i < n ? signed(v, d) : figures(v, d));
  const left = clamp(Math.max(measure("Net", size), ...items.map(d => measure(d.label, size))) + 14, size * 3, w * .32);
  const unitWidth = unit ? Math.min(measure(unit, size), w * .3) : 0;
  const right = w - Math.max(size * 2.5, unitWidth + 8, ...readouts.map(r => measure(r, size) + 14));
  const targets = marked(element, "x"), aims = targets.map(r => r.value);
  const domain = extent([...(waterfall ? sums : bars ? [0, ...data.flat()] : data.flat()), ...aims]);
  // Bars and waterfalls stand on zero. Estimates and quartiles spanning a
  // thousandfold read on a log axis.
  const log = !bars && !waterfall && logarithmic([...data.flat(), ...aims]);
  const t = log ? logTicks(...domain) : ticks(domain[0], domain[1], Math.max(2, Math.floor((right - left) / 72)));
  const x = (log ? logScale : scale)(t.domain, [left, right]), tick = axis(t.values);
  const step = clamp(238 / rows, size * 2, size * 3.3), lines = step >= size * 2.45 ? 2 : 1;
  const top = size * 2.2, bottom = top + rows * step;
  // Targets run down the rows, each named under them.
  const ends = beyond(k, targets.map(r => ({x: x(r.value), label: r.label})));
  const under = row => bottom + size * 1.1 + keyLine(size) * row;
  const below = ends.length ? under(Math.max(...ends.map(e => e.row))) + size * .5 : bottom;
  for (const e of ends) {
    path(chart, `M${e.at} ${top}V${under(e.row) - size * .65}`, INK.muted, PEN.guide);
    text(chart, e.value, e.x, under(e.row), {anchor: "middle", size, fill: INK.muted, width: w - 2});
  }
  k.height(legend(k, ends.filter(e => e.mark), below + size * 1.1) + 6);
  path(chart, `M${left} ${top}H${right}`, INK.muted, PEN.guide);
  for (const {v, x: at} of labelled(t.values, x, tick, size, 1, unit ? w - 10 - unitWidth : w - 1)) {
    path(chart, `M${x(v)} ${top}v-4`, INK.muted, PEN.guide);
    text(chart, tick(v), at, size * .75, {anchor: "middle", size, fill: INK.muted});
  }
  if (unit) text(chart, unit, w - 2, size * .75, {anchor: "end", size, fill: INK.muted, width: unitWidth + .5});
  if (t.domain[0] <= 0 && t.domain[1] >= 0) path(chart, `M${x(0)} ${top}V${bottom}`, INK.muted, PEN.guide);
  const bar = Math.min(12, step * .34);
  for (let i = 0; i < rows; i++) {
    const total = i === n, y = top + (i + .5) * step, active = i === selected;
    const g = total ? chart : item(k, i, items[i].label + " · " + reading(element, i));
    const pen = active ? INK.info : INK.mark, weight = active ? PEN.heavy : total ? PEN.bold : PEN.mark;
    const fill = active ? INK.info : INK.text;
    text(g, total ? "Net" : items[i].label, 1, y, {width: left - 12, size, fill, lines});
    text(g, readouts[i], w - 2, y, {anchor: "end", size, fill});
    if (bars || waterfall) {
      const a = x(waterfall && !total ? sums[i] : 0);
      const b = x(total ? sums.at(-1) : waterfall ? sums[i + 1] : data[i][0]);
      if (waterfall && !total) path(g, `M${b} ${y + bar / 2}v${step - bar}`, INK.muted, PEN.guide);
      if (Math.abs(a - b) < .5) content(dot(g, a, y, 3, pen, weight));
      else if (waterfall && !total) {
        const shoulder = b - Math.sign(b - a) * Math.min(5, Math.abs(b - a));
        content(path(g, `M${a} ${y - bar / 2}H${shoulder}L${b} ${y}L${shoulder} ${y + bar / 2}H${a}Z`, pen, weight));
      } else content(path(g, `M${a} ${y - bar / 2}H${b}v${bar}H${a}Z`, pen, weight));
      if (total) path(g, `M1 ${y - step / 2}H${w - 2}`, INK.muted, PEN.guide);
    } else {
      const s = data[i].map(x);
      content(path(g, `M${s[0]} ${y - bar / 2}v${bar}M${s[0]} ${y}H${s.at(-1)}M${s.at(-1)} ${y - bar / 2}v${bar}`, pen, weight));
      if (form === "box") {
        content(svg("rect", {x: s[1], y: y - bar * .7, width: s[3] - s[1], height: bar * 1.4, fill: INK.paper,
          stroke: pen, "stroke-width": weight}, g));
        content(path(g, `M${s[2]} ${y - bar * .7}v${bar * 1.4}`, pen, PEN.heavy));
      } else content(dot(g, s[1], y, 4, pen, weight));
    }
    if (!total) hit(g, 0, y - step / 2, w, step);
  }
}

// Paired changes. The headers stand over their columns.
function slope(k) {
  const {chart, width: w, element, selected, size} = k;
  const {items, labels, x_label, y_label, unit} = element;
  const data = items.map(d => d.values), n = items.length;
  const heads = [labels[0] || x_label || "Before", labels[1] || y_label || "After"];
  const starts = data.map(v => number(v[0])), changes = data.map(v => number(v[1]) + " (" + signed(v[1] - v[0]) + ")");
  const labelWidth = Math.min(w * .3, Math.max(...items.map(d => measure(d.label, size))));
  const a = Math.min(w * .46, 1 + labelWidth + 8 + Math.max(...starts.map(s => measure(s, size))) + 13);
  const b = Math.max(a + w * .2, w - 15 - Math.max(...changes.map(s => measure(s, size))));
  // Every end shows its change, or none does when one would not fit.
  const ends = changes.every(s => measure(s, size) <= w - 14.9 - b) ? changes : data.map(v => number(v[1]));
  const halves = [Math.min(a - 2, (b - a) / 2 - 4), Math.min(w - b - 2, (b - a) / 2 - 4)];
  text(chart, heads[0], a, size * .8, {anchor: "middle", size, fill: INK.muted, width: 2 * halves[0]});
  text(chart, heads[1], b, size * .8, {anchor: "middle", size, fill: INK.muted, width: 2 * halves[1]});
  // The unit sits before the first header, or on its own row when there is no room.
  const head = Math.min(halves[0], measure(heads[0], size) / 2);
  const unitRow = unit && measure(unit, size) > a - head - 10;
  if (unit) text(chart, unit, 1, unitRow ? size * 2.1 : size * .8, {size, fill: INK.muted, width: unitRow ? a - 10 : a - head - 9});
  const gap = size * 1.3, top = size * (unitRow ? 4.2 : 3), bottom = Math.max(top + size * 12, top + n * gap + size);
  k.height(bottom + size);
  path(chart, `M${a} ${top - size}V${bottom}M${b} ${top - size}V${bottom}`, INK.line, PEN.guide);
  const y = scale(extent(data.flat()), [bottom, top]);
  const left = spread(data.map(v => y(v[0])), top, bottom, gap), right = spread(data.map(v => y(v[1])), top, bottom, gap);
  for (const i of later(data.keys(), selected)) {
    const g = item(k, i, items[i].label + " · " + reading(element, i)), active = i === selected;
    const pen = active ? INK.info : INK.mark, fill = active ? INK.info : INK.text;
    const l = y(data[i][0]), r = y(data[i][1]);
    const d = `M${a - 9} ${left[i]}L${a} ${l}L${b} ${r}L${b + 9} ${right[i]}`;
    path(g, d, "transparent", 12);
    content(path(g, d, active ? INK.info : INK.muted, active ? PEN.heavy : PEN.mark));
    content(dot(g, a, l, 3, pen));
    content(dot(g, b, r, 3, pen));
    text(g, items[i].label, 1, left[i], {width: a - 22 - measure(starts[i], size), size, fill});
    text(g, starts[i], a - 13, left[i], {anchor: "end", size, fill});
    text(g, ends[i], b + 13, right[i], {size, fill});
    hit(g, 0, left[i] - gap / 2, a - 8, gap);
    hit(g, b + 8, right[i] - gap / 2, w - b - 8, gap);
  }
}

// Diagonal hatching inside a cell. The pitch carries the value: denser is more.
function hatching(x0, y0, w, h, pitch) {
  let d = "";
  for (let c = pitch / 2; c < w + h; c += pitch) {
    const ax = x0 + Math.max(0, c - h), ay = y0 + Math.min(h, c);
    const bx = x0 + Math.min(w, c), by = y0 + Math.max(0, c - w);
    d += `M${round(ax)} ${round(ay)}L${round(bx)} ${round(by)}`;
  }
  return d;
}

// A matrix of values. The selected row is bracketed, never recoloured, so its
// density still compares fairly with the other rows. What the columns are
// heads them at the right, as an x axis title would; what the rows are heads
// the row names.
function heatmap(k) {
  const {chart, width: w, element, selected, size} = k;
  const {items, labels, unit, x_label, y_label} = element;
  const data = items.map(d => d.values), n = items.length, cols = data[0].length;
  const [xName, xUnit] = parts(x_label), [yName, yUnit] = parts(y_label);
  const columns = title(xName, xUnit), rows = title(yName, yUnit);
  const left = clamp(Math.max(...items.map(d => measure(d.label, size)), rows ? Math.min(measure(rows, size), w * .3) : 0)
    + 16, size * 3, w * .3);
  const dx = (w - left - 2) / cols, dy = clamp(232 / n, size * 1.8, size * 3);
  const head = columns ? size * 1.4 : 0, names = head + size * .75;
  const top = head + size * 1.6, [lo, hi] = extent(data.flat());
  const pitch = v => hi === lo ? 4.5 : 9 - 6.6 * (v - lo) / (hi - lo);
  const name = j => labels[j] || String(j + 1), widest = Math.max(dx - 4, size * 3);
  // Every cell carries its number when all of them fit, else none does and
  // the readout carries the selected row, as in a histogram.
  const numbered = data.flat().every(v => measure(number(v), size) + 8 < dx);
  if (columns) text(chart, columns, w - 1, size * .75, {anchor: "end", size, fill: INK.muted, width: w - left - 1});
  if (rows) text(chart, rows, 1, names, {size, fill: INK.muted, width: left - 16});
  for (const {v: j, x} of labelled([...Array(cols).keys()], j => left + (j + .5) * dx, name, size, 1, w - 1, widest))
    text(chart, name(j), x, names, {anchor: "middle", size, fill: INK.muted, width: widest});
  data.forEach((v, i) => {
    const g = item(k, i, items[i].label + " · " + reading(element, i)), y = top + i * dy, active = i === selected;
    text(g, items[i].label, 1, y + dy / 2, {width: left - 16, size, fill: active ? INK.info : INK.text,
      lines: dy >= size * 2.7 ? 2 : 1});
    v.forEach((value, j) => {
      const x = left + j * dx, inset = Math.min(2, dx * .1);
      path(g, hatching(x + inset, y + inset, dx - 2 * inset, dy - 2 * inset, pitch(value)), INK.mark, PEN.guide);
      if (numbered) text(g, number(value), x + dx / 2, y + dy / 2, {anchor: "middle", size, fill: INK.text});
    });
    if (active) path(g, `M${left - 7} ${y + 3}h-3V${y + dy - 3}h3`, INK.info, PEN.bold);
    hit(g, 0, y, w, dy);
  });
  // The key shows both ends of the hatching scale.
  const legend = top + n * dy + size * 1.4, inset = size * 1.9;
  const swatch = (x, y, v) => path(chart, hatching(x, y - size * .5, size * 1.4, size, pitch(v)), INK.mark, PEN.guide);
  const low = quantity(lo, unit), high = quantity(hi, unit);
  swatch(left, legend, lo);
  text(chart, low, left + inset, legend, {size, fill: INK.muted, width: w - left - inset - 1});
  const second = left + inset + measure(low, size) + size * 1.5;
  const fits = second + inset + measure(high, size) <= w - 1;
  const x2 = fits ? second : left, y2 = fits ? legend : legend + size * 1.4;
  swatch(x2, y2, hi);
  text(chart, high, x2 + inset, y2, {size, fill: INK.muted, width: w - x2 - inset - 1});
  k.height(y2 + size * 1.1);
}

// The shared frame for point and trace charts: round ticks with zero among
// them, a zero line when the data cross it, and axis titles with the unit.
// A log axis has a tick at each decade.
function layout(k, {xs, ys, xFormat, yFormat, categories, edges, extra = 0, margin = 12, xLog = false, yLog = false,
  floor}) {
  const {width: w, size, available} = k;
  const top = size * 3;
  const bottom = Math.round(w < 420 ? 214 : clamp((available ?? 302) - size * 3.8 - extra, 164, 394));
  let yt = yLog ? logTicks(...ys) : ticks(ys[0], ys[1], Math.max(2, Math.floor((bottom - top) / 46)));
  // A map starts at its floor, lettered unless a tick is close above it.
  if (floor !== undefined && yt.domain[0] < floor) {
    const above = yt.values.filter(v => v > floor), step = above[1] - above[0];
    yt = {...yt, values: above[0] - floor < step / 2 ? above : [floor, ...above], domain: [floor, yt.domain[1]]};
  }
  const yLabel = yFormat ?? axis(yt.values);
  const left = clamp(Math.max(...yt.values.map(v => measure(yLabel(v), size))) + 12, 30, w * .25);
  const right = w - margin;
  const xt = categories ? null : edges ? {values: edges, domain: [edges[0], edges.at(-1)]}
    : xLog ? logTicks(...xs) : ticks(xs[0], xs[1], Math.max(2, Math.floor((right - left) / 80)));
  const x = (xLog ? logScale : scale)(categories ? xs : xt.domain, [left, right]);
  const y = (yLog ? logScale : scale)(yt.domain, [bottom, top]);
  const xLabel = categories ? j => categories[j] : xFormat ?? axis(xt.values);
  return {x, y, xt, yt, xLabel, yLabel, left, right, top, bottom, height: bottom + size * 3.4 + extra};
}
function axes(k, f, {categories, xTitle, yTitle}) {
  const {chart, width: w, size} = k;
  k.height(f.height);
  path(chart, `M${f.left} ${f.top - 6}V${f.bottom}H${f.right}`, INK.muted, PEN.guide);
  for (const v of thin(f.yt.values, v => [f.y(v) - size * .55, f.y(v) + size * .55], 2)) {
    path(chart, `M${f.left} ${f.y(v)}h-4`, INK.muted, PEN.guide);
    text(chart, f.yLabel(v), f.left - 7, f.y(v), {anchor: "end", size, fill: INK.muted});
  }
  if (f.yt.domain[0] < 0 && f.yt.domain[1] > 0) path(chart, `M${f.left} ${f.y(0)}H${f.right}`, INK.muted, PEN.guide);
  const values = categories ? [...categories.keys()] : f.xt.values, label = f.xLabel;
  const widest = categories ? Math.max(size * 3, (f.right - f.left) / 3) : Infinity;
  for (const {v, x} of labelled(values, f.x, label, size, 1, w - 1, widest)) {
    path(chart, `M${f.x(v)} ${f.bottom}v4`, INK.muted, PEN.guide);
    text(chart, label(v), x, f.bottom + size * 1.3, {anchor: "middle", size, fill: INK.muted, width: widest});
  }
  if (f.xt && f.xt.domain[0] < 0 && f.xt.domain[1] > 0) path(chart, `M${f.x(0)} ${f.top - 6}V${f.bottom}`, INK.muted, PEN.guide);
  if (yTitle) text(chart, yTitle, 1, size * .8, {size, fill: INK.muted, width: w - 2});
  if (xTitle) text(chart, xTitle, f.right, f.bottom + size * 2.7, {anchor: "end", size, fill: INK.muted, width: f.right - 1});
}

// Series over aligned columns, named at their ends. The cursor is the
// reader's, so it is the decision pen; playback or pointing moves it.
function line(k) {
  const {chart, width: w, element, selected, size, progress} = k;
  const {items, labels, x_label, y_label, unit} = element;
  const data = items.map(d => d.values), n = items.length, count = data[0].length;
  const named = n > 1 && n <= 10 ? [...data.keys()] : n > 1 ? [selected] : [];
  const margin = named.length ? clamp(Math.max(...named.map(i => measure(items[i].label, size))) + 20, 44, w * .26) : 12;
  const categories = [...Array(count).keys()].map(j => labels[j] || String(j + 1));
  const [yName, yUnit] = parts(y_label), [xName, xUnit] = parts(x_label);
  const real = positions(labels), xAt = j => real ? real[j] : j;
  const ys = [...data.flat(), ...levels(element, "y")];
  const traced = f => {
    const at = data[0].map((_, j) => f.x(xAt(j))), found = data.flatMap(v => runs(v.map((a, j) => [at[j], f.y(a)])));
    if (count < 13) for (const v of data) v.forEach((a, j) => found.push([at[j] - 2.4, f.y(a), at[j] + 2.4, f.y(a)]));
    return found;
  };
  const {f, refs, reserved} = settle(k, extra => layout(k, {...along(real, categories), ys: extent(ys),
    yLog: logarithmic(ys), margin, extra}), traced);
  axes(k, f, {categories: real ? null : categories, yTitle: title(yName, unit || yUnit), xTitle: title(xName, xUnit)});
  guides(k, f);
  const sample = clamp(Math.round(progress * (count - 1) / 100), 0, count - 1);
  path(chart, `M${f.x(xAt(sample))} ${f.top - 6}V${f.bottom}`, INK.decision, PEN.guide);
  const ends = spread(named.map(i => f.y(data[i].at(-1))), f.top, f.bottom, size * 1.3);
  for (const i of later(data.keys(), selected)) {
    const v = data[i], active = i === selected, pen = active ? INK.info : INK.mark;
    const g = item(k, i, items[i].label + " · " + reading(element, i, sample));
    const points = v.map((a, j) => [f.x(xAt(j)), f.y(a)]);
    path(g, series(points), "transparent", 12);
    content(path(g, series(points), pen, active ? PEN.heavy : PEN.mark, {opacity: active ? 1 : .6}));
    if (count < 13) for (const [cx, cy] of points) content(dot(g, cx, cy, 2.4, pen));
    const at = named.indexOf(i);
    if (at >= 0) {
      path(g, `M${f.right + 2} ${points.at(-1)[1]}L${f.right + 8} ${ends[at]}`, INK.muted, PEN.guide);
      text(g, items[i].label, f.right + 11, ends[at], {size, fill: active ? INK.info : INK.text, width: w - f.right - 12});
    }
  }
  const value = data[selected][sample], cx = f.x(xAt(sample)), cy = f.y(value);
  dot(chart, cx, cy, 4.5, INK.decision, PEN.bold);
  const xs = data[0].map((_, j) => f.x(xAt(j)));
  flag(chart, categories[sample] + " · " + quantity(value, unit || yUnit), beside(cx, cy, f, size),
    {frame: [f.left, f.top - 6, f.right, f.bottom], size, fill: INK.info, data: refs.taken});
  references(k, f, refs, f.bottom + size * 4.1, reserved);
  return {locate: px => Math.round(nearest(xs, px) * 100 / Math.max(1, count - 1))};
}

// A central path with its range across successive settings, and the outcome
// observed so far. Now stands at the last setting observed.
function band(k) {
  const {chart, width: w, element, selected, size} = k;
  const {items, x_label, y_label, unit} = element;
  const data = items.map(d => d.values), n = items.length, categories = items.map(d => d.label);
  const observed = data.filter(v => v.length > 3).length, all = [...data.flat(), ...levels(element, "y")];
  const [yName, yUnit] = parts(y_label), [xName, xUnit] = parts(x_label);
  const real = positions(categories), xAt = i => real ? real[i] : i;
  // The range's edges, the central path, the outcome and the now line, as runs.
  const traced = f => {
    const at = data.map((_, i) => f.x(xAt(i))), trail = j => data.map((v, i) => [at[i], f.y(v[j])]);
    const found = [0, 1, 2].flatMap(j => runs(trail(j))).concat(runs(data.slice(0, observed).map((v, i) => [at[i], f.y(v[3])])));
    if (observed && observed < n) found.push([at[observed - 1], f.top - 6, at[observed - 1], f.bottom]);
    return found;
  };
  // A reference is named outside the range, not over its hatching: runs
  // across the range, eight to each step, keep its name out.
  const across = f => data.slice(1).flatMap((v, i) => [...Array(8).keys()].map(s => {
    const t = s / 8, x = f.x(xAt(i) + (xAt(i + 1) - xAt(i)) * t), y = j => f.y(data[i][j] + (v[j] - data[i][j]) * t);
    return [x, y(0), x, y(2)];
  })).concat([[f.x(xAt(n - 1)), f.y(data[n - 1][0]), f.x(xAt(n - 1)), f.y(data[n - 1][2])]]);
  const {f, refs, reserved} = settle(k, extra => layout(k, {...along(real, categories), ys: extent(all),
    yLog: logarithmic(all), extra}), f => [...traced(f), ...across(f)]);
  const yTitle = title(yName, unit || yUnit);
  axes(k, f, {categories: real ? null : categories, yTitle, xTitle: title(xName, xUnit)});
  guides(k, f);
  const id = "mf-band-" + (++patternId), pattern = svg("pattern", {id, width: 8, height: 8,
    patternUnits: "userSpaceOnUse", patternTransform: "rotate(-45)"}, svg("defs", {}, chart));
  path(pattern, "M1 0V8", INK.mark, PEN.guide);
  const xs = data.map((_, i) => f.x(xAt(i)));
  const trace = j => data.map((v, i) => [xs[i], f.y(v[j])]);
  content(path(chart, series([...trace(0), ...trace(2).reverse()]) + "Z", INK.muted, PEN.guide, {fill: `url(#${id})`}));
  content(path(chart, series(trace(1)), INK.mark, PEN.bold));
  const outcome = data.slice(0, observed).map((v, i) => [xs[i], f.y(v[3])]);
  if (observed > 1) content(path(chart, series(outcome), INK.text, PEN.mark));
  const marks = [...traced(f), ...refs.lines, ...refs.boxes.flatMap(outline)];
  if (observed && observed < n) {
    const now = xs[observed - 1], half = measure("Now", size) / 2;
    path(chart, `M${now} ${f.top - 6}V${f.bottom}`, INK.muted, PEN.guide);
    text(chart, "Now", clamp(now, half + 1, w - 1 - half), f.top - size * 1.05, {anchor: "middle", size, fill: INK.muted});
  }
  for (const i of later(data.keys(), selected)) {
    const g = item(k, i, items[i].label + " · " + reading(element, i)), [lo, mid, hi] = data[i].map(f.y), cx = xs[i];
    const active = i === selected;
    if (active) path(g, `M${cx - 5} ${lo}h10M${cx} ${lo}V${hi}m-5 0h10`, INK.info, PEN.bold);
    content(dot(g, cx, mid, active ? 4.5 : 2.5, active ? INK.info : INK.mark, PEN.bold));
    if (i < observed) content(disc(g, cx, f.y(data[i][3]), active ? 3.5 : 2.5, active ? INK.info : INK.text));
    const [x0, x1] = stretch(xs, i, 0, w);
    hit(g, x0, f.top, x1 - x0, f.bottom - f.top);
  }
  // The outcome is named beside its latest value, or keyed over the plot when
  // the data leave no room there. The selected value is lettered beside its
  // range, clear of the data and of that name.
  const frame = [f.left, f.top - 6, f.right, f.bottom];
  if (observed) {
    const [ox, oy] = outcome.at(-1), c = spot("Observed", beside(ox, oy, f, size), {frame, size, data: marks});
    const x = c ? c.x : w - 1 - measure("Observed", size);
    const y = c ? c.y : measure(yTitle, size) + size * 2 < x - 12 ? size * .8 : f.top - size * 1.05;
    if (!c) disc(chart, x - 8, y, 3, INK.text);
    marks.push(...outline(text(chart, "Observed", x, y, {anchor: c ? c.anchor : "start", size, fill: INK.text})[BOX]));
  }
  const [lo, , hi] = data[selected].map(f.y), cx = xs[selected];
  flag(chart, quantity(data[selected][1], unit || yUnit), [...beside(cx, hi, f, size), ...beside(cx, lo, f, size)],
    {frame, size, fill: INK.info, data: marks});
  references(k, f, refs, f.bottom + size * 4.1, reserved);
}

// Reference lines from the answer: a level across the plot on y, a position
// down it on x. They are guides, never data. Each is named beside its line
// where the data leave room, else numbered there and named under the chart.
const marked = (element, axis) => (element.references ?? []).filter(r => r.axis === axis);
const levels = (element, axis) => marked(element, axis).map(r => r.value);
const guide = (f, r) => r.axis === "y" ? [f.left, f.y(r.value), f.right, f.y(r.value)]
  : [f.x(r.value), f.top - 6, f.x(r.value), f.bottom];
const keyLine = size => size * 1.35;
function keyEntries(k, keyed) {
  const {size, width: w} = k, swatch = size * 1.2;
  let x = 1, row = 0;
  return keyed.map(entry => {
    const words = (entry.mark ? entry.mark + " " : "") + entry.label;
    const width = swatch + size * .5 + Math.min(measure(words, size), w - 2 - swatch - size * .5);
    if (x > 1 && x + width > w - 1) {
      x = 1;
      row++;
    }
    const at = {x, row, words};
    x += width + size * 1.2;
    return at;
  });
}
// The height the key under a chart needs for the references named there.
const keyHeight = (k, keyed) => keyed.length ? (keyEntries(k, keyed).at(-1).row + 1) * keyLine(k.size) + k.size * .5 : 0;

// Where each reference is named, beside its line or by a number there, and
// the runs the data and all of it take, so later lettering keeps off them.
// A name keeps off every reference line, not only the ones before it.
function referenced(k, f, data) {
  const {size, element} = k, all = element.references ?? [], lines = all.map(r => guide(f, r));
  const taken = [...data, ...lines], boxes = [], frame = [f.left + 2, f.top - 4, f.right, f.bottom - 2];
  const named = [], keyed = [];
  for (const r of all) {
    const [x0, y0, x1] = guide(f, r);
    const candidates = r.axis === "y"
      ? [[x1 - 2, "end"], [x0 + 6, "start"]].flatMap(([x, anchor]) => [-.85, .85].map(dy => ({x, y: y0 + dy * size, anchor})))
      : [f.top + size * .6, f.bottom - size * .8].flatMap(y => [{x: x0 + 5, y, anchor: "start"}, {x: x0 - 5, y, anchor: "end"}]);
    let value = r.label, c = spot(value, candidates, {frame, size, data: taken});
    if (!c) {
      value = String(keyed.filter(entry => entry.mark).length + 1);
      c = spot(value, candidates, {frame, size, data: taken});
      keyed.push({label: r.label, mark: c ? value : null, axis: r.axis});
    }
    if (!c) continue;
    const b = box(value, c.x, c.y, c.anchor, size);
    boxes.push(b);
    taken.push(...outline(b));
    named.push({value, ...c});
  }
  return {named, keyed, taken, lines, boxes};
}

// Lay out a chart and its references. A second pass makes room under the
// chart for the names that find none beside their lines.
function settle(k, frame, dataOf, extra = 0) {
  let f = frame(extra), refs = referenced(k, f, dataOf(f));
  const reserved = keyHeight(k, refs.keyed);
  if (reserved) {
    f = frame(extra + reserved);
    refs = referenced(k, f, dataOf(f));
  }
  return {f, refs, reserved};
}

// The reference lines, drawn under the data.
function guides(k, f) {
  for (const r of k.element.references ?? []) {
    const [x0, y0, x1, y1] = guide(f, r);
    path(k.chart, `M${x0} ${y0}L${x1} ${y1}`, INK.muted, PEN.guide);
  }
}

// The key from y down: a stroke along each line's direction, its number and
// its name. Returns where the key ends.
function legend(k, keyed, y) {
  const {chart, size} = k, swatch = size * 1.2;
  const entries = keyEntries(k, keyed);
  entries.forEach((at, j) => {
    const cy = y + at.row * keyLine(size);
    path(chart, keyed[j].axis === "y" ? `M${at.x} ${cy}h${swatch}` : `M${at.x + swatch / 2} ${cy - size * .45}v${size * .9}`,
      INK.muted, PEN.guide);
    text(chart, at.words, at.x + swatch + size * .5, cy, {size, fill: INK.muted, width: k.width - 2 - at.x - swatch - size * .5});
  });
  return entries.length ? y + entries.at(-1).row * keyLine(size) + size * .5 : y - size * 1.1;
}

// The names beside the lines, then the key from y down. The figure grows when
// the key takes more than was reserved for it.
function references(k, f, {named, keyed}, y, reserved = 0, below = 0) {
  for (const n of named) text(k.chart, n.value, n.x, n.y, {anchor: n.anchor, size: k.size, fill: INK.muted});
  legend(k, keyed, y);
  const need = keyHeight(k, keyed);
  if (need > reserved || below) k.height(f.height + Math.max(0, need - reserved) + below);
}

// Names for lines down a chart of rows, beyond its end, each centred on its
// line, in the rows nearest the chart that keep every name clear of the
// others and of the lines to names further out, which cross the rows nearer
// the chart. A name that cannot keep clear is numbered there and named in the
// key. Up to four lines, so every choice is tried.
function beyond(k, lines) {
  const {size, width: w} = k, n = lines.length, choices = 2 * n;
  const at = (j, value, row) => {
    const half = Math.min(measure(value, size), w - 2) / 2, x = clamp(lines[j].x, 1 + half, w - 1 - half);
    return {at: lines[j].x, x, row, label: lines[j].label, value, x0: x - half - 3, x1: x + half + 3};
  };
  const clear = (a, b) => a.row === b.row ? a.x1 <= b.x0 || b.x1 <= a.x0
    : a.row > b.row ? a.at <= b.x0 || a.at >= b.x1 : b.at <= a.x0 || b.at >= a.x1;
  const options = lines.map((l, j) => [...Array(choices).keys()].map(pick => at(j, pick % 2 ? "0" : l.label, pick >> 1)));
  let best = null, least = Infinity;
  for (let c = 0; c < choices ** n; c++) {
    const placed = options.map((o, j) => o[Math.floor(c / choices ** j) % choices]);
    if (!placed.every((a, i) => placed.slice(i + 1).every(b => clear(a, b)))) continue;
    const cost = placed.reduce((s, p) => s + (p.value === "0" ? 100 : 0) + p.row, 0);
    if (cost < least) [best, least] = [placed, cost];
  }
  // Lines too close for any choice take a row each.
  best ??= lines.map((l, j) => at(j, l.label, j));
  let mark = 0;
  return best.map(p => p.value === "0" ? {...p, value: String(++mark), mark: String(mark)} : p);
}

// Places beside a point for its reading: away from the middle first, above
// before below.
function beside(cx, cy, f, size) {
  const away = cx > (f.left + f.right) / 2 ? "end" : "start", near = away === "end" ? "start" : "end";
  return [[away, -1.2], [away, 1.2], [near, -1.2], [near, 1.2], [away, -2.4], [away, 2.4], [near, -2.4], [near, 2.4]]
    .map(([anchor, dy]) => ({anchor, x: cx + (anchor === "end" ? -9 : 9), y: cy + dy * size}));
}

// Ordered bins on a numeric axis. Unequal bins are drawn as density.
function histogram(k) {
  const {chart, element, selected, size} = k;
  const {items, x_label, y_label, unit} = element;
  const data = items.map(d => d.values);
  const width = data[0][1] - data[0][0];
  const unequal = data.some(v => Math.abs(v[1] - v[0] - width) > Math.abs(width) * 1e-8);
  const heights = data.map(([a, b, count]) => unequal ? count / (b - a) : count);
  if (!heights.every(Number.isFinite)) {
    k.height(size * 3);
    text(chart, "Bin density is out of range.", 1, size * 1.5, {size, fill: INK.muted});
    return;
  }
  const [yName] = parts(y_label), [xName, xUnit] = parts(x_label);
  // Ticks stand on the bin edges, so each bin reads off the axis.
  const edges = [...new Set(data.flatMap(v => v.slice(0, 2)))].sort((a, b) => a - b);
  // Bins spanning a thousandfold read on a log axis, and so do heights that
  // span one; the bars then stand on the lowest decade.
  const tall = [...heights, ...levels(element, "y")], xLog = logarithmic(edges), yLog = logarithmic(tall);
  const binsOf = f => data.map(([a, b], i) => ({i, x0: f.x(a), x1: f.x(b), h: f.y(heights[i]), s: number(data[i][2])}));
  const counted = bins => bins.every(b => measure(b.s, size) + 4 < b.x1 - b.x0);
  // The bins' outlines and the counts lettered over them, as runs.
  const traced = f => {
    const bins = binsOf(f), all = counted(bins);
    return bins.flatMap(b => [[b.x0, f.bottom, b.x0, b.h], [b.x0, b.h, b.x1, b.h], [b.x1, b.h, b.x1, f.bottom],
      ...(all || b.i === selected ? outline(box(b.s, (b.x0 + b.x1) / 2, b.h - size * .9, "middle", size)) : [])]);
  };
  const {f, refs, reserved} = settle(k, extra => layout(k, {xs: [edges[0], edges.at(-1)],
    ys: yLog ? extent(tall) : [0, Math.max(...tall) || 1], edges, xLog, yLog, extra}), traced);
  axes(k, f, {yTitle: unequal ? "Count per " + singular(unit || xUnit || "unit") : yName || "Count",
    xTitle: title(xName, unit || xUnit)});
  guides(k, f);
  const bins = binsOf(f);
  for (const {i, x0, x1, h} of later(data.keys(), selected).map(i => bins[i])) {
    const g = item(k, i, items[i].label + " · " + reading(element, i)), active = i === selected;
    content(path(g, `M${x0} ${f.bottom}V${h}H${x1}V${f.bottom}Z`, active ? INK.info : INK.mark, active ? PEN.heavy : PEN.mark));
    hit(g, x0, f.top, x1 - x0, f.bottom - f.top);
  }
  // Every count stands over its bin when all of them fit; otherwise only the
  // selected one does, and the readout carries the rest.
  const all = counted(bins);
  for (const b of bins) {
    if (all || b.i === selected) text(chart, b.s, (b.x0 + b.x1) / 2, b.h - size * .9, {anchor: "middle", size,
      fill: b.i === selected ? INK.info : INK.text});
  }
  references(k, f, refs, f.bottom + size * 4.1, reserved);
}

// Points with their names. A name that finds no room gets a number at its
// point and a line in the key under the chart, so none is dropped.
function points(k) {
  const {chart, width: w, element, selected, size} = k;
  const {form, items, x_label, y_label, unit} = element;
  const data = items.map(d => d.values), n = items.length;
  const pareto = form === "pareto", calibration = form === "calibration";
  const efficient = i => !data.some(([a, b]) => a <= data[i][0] && b >= data[i][1] && (a < data[i][0] || b > data[i][1]));
  const [xName, xUnit] = parts(x_label), [yName, yUnit] = parts(y_label);
  const fmt = calibration ? v => percent(v, 3) : number;
  const across = [...data.map(v => v[0]), ...levels(element, "x")], up = [...data.map(v => v[1]), ...levels(element, "y")];
  const xs = calibration ? [0, 1] : extent(across), ys = calibration ? [0, 1] : extent(up);
  const xLog = !calibration && logarithmic(across), yLog = !calibration && logarithmic(up);
  // A calibration point's area carries its number of forecasts, when given.
  const counts = calibration && data[0].length > 2 ? data.map(v => v[2]) : null, most = Math.max(1, ...(counts ?? []));
  const area = c => 1.5 + 5.5 * Math.sqrt(c / most), radius = i => counts ? area(counts[i]) : 4;
  const sizes = counts ? size * 1.9 : 0;
  const describe = p => "(" + fmt(data[p.i][0]) + ", " + fmt(data[p.i][1]) + ")";
  const spots = f => data.map(([a, b], i) => ({i, x: f.x(a), y: f.y(b), r: radius(i) + (i === selected ? 4 : .5),
    label: items[i].label}));
  // Names keep off the reference lines and their names as off the frontier.
  const sides = ([x0, y0, x1, y1]) => ({x0: Math.min(x0, x1) - 1, x1: Math.max(x0, x1) + 1,
    y0: Math.min(y0, y1) - 1, y1: Math.max(y0, y1) + 1});
  const options = f => ({frame: [f.left + 2, f.top - size, f.right, f.bottom - 2], size,
    fill: p => p.i === selected ? INK.info : INK.text,
    obstacles: [...(pareto ? frontierBoxes(f) : calibration ? stems(f) : []), ...refs.lines.map(sides), ...refs.boxes]});
  const reserve = rows => rows ? rows * size * 1.35 + size * .5 : 0;
  // The points, the frontier and the calibration stems, as runs.
  const traced = f => spots(f).flatMap(p => outline({x0: p.x - p.r, x1: p.x + p.r, y0: p.y - p.r, y1: p.y + p.r}))
    .concat(pareto ? frontierBoxes(f).flatMap(outline) : [],
      calibration ? [[f.x(0), f.y(0), f.x(1), f.y(1)], ...stems(f).flatMap(outline)] : []);
  // Lay out, place the references and the names, and give the keys the rows they need.
  let rows = 0, extra = 0, f, keyed, refs;
  for (let pass = 0; pass < 4; pass++) {
    f = layout(k, {xs, ys, xFormat: calibration ? fmt : undefined, yFormat: calibration ? fmt : undefined,
      extra: reserve(rows) + sizes + extra, xLog, yLog});
    refs = referenced(k, f, traced(f));
    keyed = place(null, rank(spots(f)), options(f));
    const need = key(null, keyed, 1, 0, w - 2, size, describe), lines = keyHeight(k, refs.keyed);
    if (need <= rows && lines <= extra) break;
    rows = Math.max(rows, need);
    extra = Math.max(extra, lines);
  }
  axes(k, f, {xTitle: calibration ? "Predicted" : title(xName, xUnit),
    yTitle: calibration ? "Observed" : title(yName, unit || yUnit)});
  guides(k, f);
  if (pareto) content(path(chart, frontier(f), INK.mark, PEN.bold));
  if (calibration) {
    path(chart, `M${f.x(0)} ${f.y(0)}L${f.x(1)} ${f.y(1)}`, INK.muted, PEN.guide);
    for (const [a, b] of data) content(path(chart, `M${f.x(a)} ${f.y(a)}V${f.y(b)}`, INK.muted, PEN.guide));
  }
  for (const i of later(data.keys(), selected)) {
    const cx = f.x(data[i][0]), cy = f.y(data[i][1]), active = i === selected, beaten = pareto && !efficient(i);
    const g = item(k, i, items[i].label + " · " + reading(element, i));
    if (active) dot(g, cx, cy, radius(i) + 4, INK.info, PEN.mark);
    content(dot(g, cx, cy, beaten ? 2.5 : radius(i), active ? INK.info : beaten ? INK.muted : INK.mark, PEN.bold));
    svg("circle", {class: "mf-hit", cx, cy, r: Math.max(11, radius(i) + 5), fill: "transparent", stroke: "none"}, g);
  }
  place(chart, rank(spots(f)), options(f));
  const used = key(chart, keyed, 1, f.bottom + size * 4.1, w - 2, size, describe);
  references(k, f, refs, f.bottom + size * 4.1 + reserve(used) + sizes, extra, Math.max(0, reserve(used) - reserve(rows)));
  // Circles key the areas: the fewest forecasts and the most.
  if (counts) {
    const y = f.bottom + size * 4.35 + reserve(used);
    let x = 1;
    for (const c of new Set([Math.min(...counts), Math.max(...counts)])) {
      const r = area(c);
      dot(chart, x + r + 1, y, r, INK.mark, PEN.bold);
      x = text(chart, number(c) + (c === 1 ? " forecast" : " forecasts"), x + 2 * r + 7, y, {size, fill: INK.muted})[BOX].x1 + size;
    }
  }

  // The selected point first, then the frontier, then the points farthest out.
  function rank(list) {
    const cx = list.reduce((s, p) => s + p.x, 0) / n, cy = list.reduce((s, p) => s + p.y, 0) / n;
    const weight = p => (p.i === selected ? 1e9 : 0) + (pareto && efficient(p.i) ? 1e6 : 0) + Math.hypot(p.x - cx, p.y - cy);
    return [...list].sort((a, b) => weight(b) - weight(a));
  }
  function steps(f) {
    return data.map((_, i) => i).filter(efficient).sort((a, b) => data[a][0] - data[b][0])
      .map(i => [f.x(data[i][0]), f.y(data[i][1])]);
  }
  function frontier(f) {
    return steps(f).map(([x, y], j) => (j ? "H" + round(x) + "V" + round(y) : "M" + round(x) + " " + round(y))).join("");
  }
  // Each calibration stem runs from the diagonal to the observed rate.
  function stems(f) {
    return data.map(([a, b]) => ({x0: f.x(a) - 1, x1: f.x(a) + 1, y0: Math.min(f.y(a), f.y(b)), y1: Math.max(f.y(a), f.y(b))}));
  }
  // The frontier is a staircase. Each tread and riser is a thin box names must clear.
  function frontierBoxes(f) {
    const s = steps(f), boxes = [];
    for (let j = 1; j < s.length; j++) {
      const [x0, y0] = s[j - 1], [x1, y1] = s[j];
      boxes.push({x0: Math.min(x0, x1), x1: Math.max(x0, x1), y0: y0 - 1, y1: y0 + 1});
      boxes.push({x0: x1 - 1, x1: x1 + 1, y0: Math.min(y0, y1), y1: Math.max(y0, y1)});
    }
    return boxes;
  }
}

const RANKED = new Set(["bars", "interval", "box", "waterfall"]);
const POINTS = new Set(["scatter", "pareto", "calibration"]);

// A lens against its rival, source by source, on one error scale where lower
// is better. The tally heads the chart, and the held-back sources come last
// under their own heading.
function scorecard(k) {
  const {chart, width: w, element, selected, size} = k;
  const {items, labels, x_label, unit} = element;
  const data = items.map(d => d.values), n = items.length, names = [labels[0] || "Lens", labels[1] || "Rival"];
  const held = data.map(v => v[2] === 1), kept = held.filter(Boolean).length, first = held.indexOf(true);
  const lower = data.map(v => v[0] < v[1]);
  const count = (m, of, what) => m + " of " + of + " " + what;
  const tally = names[0] + " lower on " + count(lower.filter(Boolean).length, n, n === 1 ? "source" : "sources")
    + (kept === n ? ", all held back" : kept ? ", " + count(lower.filter((l, i) => l && held[i]).length, kept, "held back") : "");
  // The key: a disc for the lens, a ring for the rival, on one row when both
  // fit. The ring is the wider, so a source where the two are level shows both.
  const glyph = (parent, x, y, lens, pen) => lens ? disc(parent, x, y, 3, pen) : dot(parent, x, y, 4.6, pen, PEN.bold);
  const entry = j => 15 + measure(names[j], size);
  const stacked = entry(0) + size * 1.2 + entry(1) > w - 2;
  let x = 1;
  names.forEach((name, j) => {
    const y = size * (.8 + (stacked ? 1.4 * j : 0));
    if (stacked) x = 1;
    glyph(chart, x + 5, y, j === 0, INK.mark);
    x = text(chart, name, x + 15, y, {size, width: w - x - 16})[BOX].x1 + size * 1.2;
  });
  // The tally takes the rows under the key, two at most.
  const below = size * (stacked ? 3.6 : 2.2), wrapped = wrap(tally, w - 2, size, 2).rows.length;
  const said = text(chart, tally, 1, below + (wrapped - 1) * size * .64, {size, fill: INK.muted, width: w - 2, lines: 2});
  const targets = marked(element, "x"), all = [...data.flatMap(v => v.slice(0, 2)), ...targets.map(r => r.value)];
  const log = logarithmic(all);
  const left = clamp(Math.max(...items.map(d => measure(d.label, size)), measure("Held back", size)) + 14, size * 3, w * .32);
  const right = w - 10, t = log ? logTicks(...extent(all)) : ticks(0, Math.max(...all) || 1,
    Math.max(2, Math.floor((right - left) / 72)));
  const xAt = (log ? logScale : scale)(t.domain, [left, right]), tick = axis(t.values);
  const step = clamp(238 / n, size * 2, size * 3.3), lines = step >= size * 2.45 ? 2 : 1, heading = size * 1.8;
  // Targets run down the rows to the axis, each named over them, a row
  // higher when names meet.
  const ends = beyond(k, targets.map(r => ({x: xAt(r.value), label: r.label})));
  const over = ends.length ? Math.max(...ends.map(e => e.row)) + 1 : 0;
  const top = said[BOX].y1 + size * .9 + over * keyLine(size);
  const rowY = i => top + (i + .5) * step + (first >= 0 && i >= first ? heading : 0);
  const bottom = top + n * step + (first >= 0 ? heading : 0);
  for (const e of ends) {
    const y = top - size * .75 - e.row * keyLine(size);
    text(chart, e.value, e.x, y, {anchor: "middle", size, fill: INK.muted, width: w - 2});
    path(chart, `M${e.at} ${y + size * .65}V${bottom + 4}`, INK.muted, PEN.guide);
  }
  if (first >= 0) {
    const y = top + first * step + heading * .55;
    if (first) path(chart, `M1 ${y - heading * .45}H${w - 2}`, INK.line, PEN.guide);
    text(chart, "Held back", 1, y, {size, fill: INK.muted});
  }
  path(chart, `M${left} ${bottom + 4}H${right}`, INK.muted, PEN.guide);
  for (const {v, x: at} of labelled(t.values, xAt, tick, size, 1, w - 1)) {
    path(chart, `M${xAt(v)} ${bottom + 4}v4`, INK.muted, PEN.guide);
    text(chart, tick(v), at, bottom + 4 + size * 1.1, {anchor: "middle", size, fill: INK.muted});
  }
  const [xName, xUnit] = parts(x_label), xTitle = title(xName, unit || xUnit);
  if (xTitle) text(chart, xTitle, right, bottom + 4 + size * 2.5, {anchor: "end", size, fill: INK.muted, width: right - 1});
  const keyed = ends.filter(e => e.mark), end = bottom + 4 + size * (xTitle ? 3.2 : 1.9);
  k.height(keyed.length ? legend(k, keyed, end + size * .9) + 6 : end);
  for (const i of later(data.keys(), selected)) {
    const y = rowY(i), active = i === selected, pen = active ? INK.info : INK.mark;
    const g = item(k, i, items[i].label + " · " + reading(element, i));
    text(g, items[i].label, 1, y, {width: left - 12, size, fill: active ? INK.info : INK.text, lines});
    const [a, b] = data[i].slice(0, 2).map(xAt);
    content(path(g, `M${a} ${y}H${b}`, active ? INK.info : INK.muted, active ? PEN.bold : PEN.mark));
    content(glyph(g, b, y, false, pen));
    content(glyph(g, a, y, true, pen));
    hit(g, 0, y - step / 2, w, step);
  }
}

// Regimes over two parameters. Each region runs from the boundary under it to
// its own; the boundaries between regimes are the marks, the floor and the top
// of the map are guides. Every regime is named in its region when all fit,
// else all are keyed under the map.
const FILLS = [null, [-45, 8], [45, 8], [0, 7], [-45, 4], [90, 7]];
function regime(k) {
  const {chart, width: w, element, selected, size} = k;
  const {items, x_label, y_label} = element;
  const {xs, bounds, floor, top, log} = regimeMap(element), n = items.length;
  const [xName, xUnit] = parts(x_label), [yName, yUnit] = parts(y_label);
  const under = i => i ? bounds[i - 1] : xs.map(() => floor);
  // The map spans its positions exactly, each lettered where it fits.
  const frame = extra => layout(k, {...along(xs, element.labels), ys: [floor, top], yLog: log, floor, extra});
  const edge = (f, row) => xs.map((x, j) => [f.x(x), f.y(row[j])]);
  // A name goes at its region's centre of area, else where the region is
  // tallest: inside the region and clear of every edge.
  const named = f => {
    const sides = [[f.x(xs[0]), f.y(floor), f.x(xs[0]), f.y(bounds.at(-1)[0])],
      [f.x(xs.at(-1)), f.y(floor), f.x(xs.at(-1)), f.y(bounds.at(-1).at(-1))]];
    const lines = [...bounds, under(0)].flatMap(row => runs(edge(f, row))).concat(sides,
      (element.references ?? []).map(r => guide(f, r)));
    return items.map((it, i) => {
      const lo = edge(f, under(i)), hi = edge(f, bounds[i]), half = measure(it.label, size) / 2;
      const at = (row, px) => {
        const j = clamp(row.findIndex(([x]) => x >= px), 1, row.length - 1), [x0, y0] = row[j - 1], [x1, y1] = row[j];
        return x1 === x0 ? y0 : y0 + (y1 - y0) * (px - x0) / (x1 - x0);
      };
      const inside = ({x, y}) => at(hi, x) < y && y < at(lo, x);
      const polygon = [...hi, ...lo.slice().reverse()];
      let a = 0, cx = 0, cy = 0;
      polygon.forEach(([x0, y0], j) => {
        const [x1, y1] = polygon[(j + 1) % polygon.length], c = x0 * y1 - x1 * y0;
        a += c;
        cx += (x0 + x1) * c;
        cy += (y0 + y1) * c;
      });
      const centre = Math.abs(a) > 1 ? [{anchor: "middle", x: clamp(cx / (3 * a), f.left + half + 3, f.right - half - 3),
        y: cy / (3 * a)}] : [];
      const order = xs.map((_, j) => j).sort((p, q) => (lo[q][1] - hi[q][1]) - (lo[p][1] - hi[p][1]));
      const tallest = order.slice(0, 16).map(j => ({anchor: "middle", y: (lo[j][1] + hi[j][1]) / 2,
        x: clamp(hi[j][0], f.left + half + 3, f.right - half - 3)}));
      return spot(it.label, [...centre, ...tallest].filter(inside), {frame: [f.left + 1, f.top, f.right - 1, f.bottom - 1],
        size, data: lines});
    });
  };
  // The key, when it is needed: a swatch and a name for every regime, in rows.
  const swatchW = size * 1.6, gap = size * 1.2, rowH = size * 1.5;
  const keyRows = () => {
    let rows = 1, x = 0;
    for (const it of items) {
      const width = swatchW + size * .5 + Math.min(measure(it.label, size), w - 2 - swatchW - size * .5);
      if (x && x + width > w - 2) {
        rows++;
        x = 0;
      }
      x += width + gap;
    }
    return rows;
  };
  // The boundaries and the names in the map, as runs for the references to keep off.
  const traced = (f, spots) => [...bounds, under(0)].flatMap(row => runs(edge(f, row)))
    .concat(spots.flatMap((s, i) => s ? outline(box(items[i].label, s.x, s.y, "middle", size)) : []));
  let extra = 0, f, spots, keyed = false, refs;
  for (let pass = 0; pass < 3; pass++) {
    f = frame(extra);
    spots = named(f);
    keyed ||= spots.some(s => !s);
    refs = referenced(k, f, traced(f, keyed ? [] : spots));
    const need = (keyed ? keyRows() * rowH + size * .4 : 0) + keyHeight(k, refs.keyed);
    if (need <= extra) break;
    extra = need;
  }
  axes(k, f, {xTitle: title(xName, xUnit), yTitle: title(yName, yUnit)});
  guides(k, f);
  const defs = svg("defs", {}, chart);
  const fill = (i, stroke) => {
    if (!FILLS[i % FILLS.length]) return "none";
    const [angle, pitch] = FILLS[i % FILLS.length], id = "mf-regime-" + (++patternId);
    const p = svg("pattern", {id, width: pitch, height: pitch, patternUnits: "userSpaceOnUse",
      patternTransform: `rotate(${angle})`}, defs);
    path(p, `M1 0V${pitch}`, stroke, PEN.guide);
    return `url(#${id})`;
  };
  const shape = i => series([...edge(f, bounds[i]), ...edge(f, under(i)).reverse()]) + "Z";
  for (const i of later(items.keys(), selected)) {
    const active = i === selected, g = item(k, i, items[i].label + " · " + reading(element, i));
    svg("path", {d: shape(i), fill: fill(i, active ? INK.info : INK.muted), stroke: "none"}, g);
    if (active) path(g, shape(i), INK.info, PEN.bold);
    svg("path", {class: "mf-hit", d: shape(i), fill: "transparent", stroke: "none"}, g);
    if (!keyed) text(g, items[i].label, spots[i].x, spots[i].y, {anchor: "middle", size, fill: active ? INK.info : INK.text});
  }
  for (const row of bounds.slice(0, -1)) content(path(chart, series(edge(f, row)), INK.mark, PEN.bold));
  path(chart, series(edge(f, bounds.at(-1))), INK.muted, PEN.guide);
  if (f.y(floor) < f.bottom - .5) path(chart, series(edge(f, under(0))), INK.muted, PEN.guide);
  if (keyed) {
    let x = 1, y = f.bottom + size * 4.1;
    items.forEach((it, i) => {
      const width = swatchW + size * .5 + Math.min(measure(it.label, size), w - 2 - swatchW - size * .5);
      if (x > 1 && x + width > w - 1) {
        x = 1;
        y += rowH;
      }
      const active = i === selected;
      svg("rect", {x, y: y - size * .45, width: swatchW, height: size * .9, fill: fill(i, active ? INK.info : INK.muted),
        stroke: active ? INK.info : INK.muted, "stroke-width": PEN.guide}, chart);
      text(chart, it.label, x + swatchW + size * .5, y, {size, fill: active ? INK.info : INK.text,
        width: w - 2 - x - swatchW - size * .5});
      x += width + gap;
    });
  }
  references(k, f, refs, f.bottom + size * 4.1 + (keyed ? keyRows() * rowH : 0), extra);
}

export function renderData(ctx) {
  const k = {...ctx, size: letterSize(ctx.width), progress: ctx.progress ?? 100};
  const {form} = ctx.element;
  if (RANKED.has(form)) return ranked(k);
  if (POINTS.has(form)) return points(k);
  return {slope, heatmap, line, band, histogram, scorecard, regime}[form](k);
}
