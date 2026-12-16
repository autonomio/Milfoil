import {svg} from "./plot.js";
import {INK, PEN, compact, content, hit, item, key, letterSize, measure, number, percent, quantity, reading, text,
  wrap} from "./visual-kit.js";

// Diagrams on the figure kit. Relationships and quantities are the content
// marks and take the certainty pen. Nodes, arrows, guides and hit areas never
// do. The selected item is the information pen, one weight heavier. A label
// that does not fit wraps, then is cut with its full text kept in a title.

const tau = 2 * Math.PI, LEADING = 1.28;
const round = v => Number(v.toFixed(2));
const ink = active => active ? INK.info : INK.text;

function path(parent, d, stroke = INK.text, weight = PEN.mark) {
  return svg("path", {d, stroke, "stroke-width": weight, fill: "none"}, parent);
}
// A station or node. Paper inside, so lines meet it at its edge.
function marker(parent, cx, cy, r, active) {
  const at = {cx: round(cx), cy: round(cy)};
  const node = svg("circle", {...at, r, stroke: ink(active), fill: INK.paper, "stroke-width": PEN.mark}, parent);
  if (active) svg("circle", {...at, r: r + 3, stroke: INK.info, "stroke-width": PEN.bold}, parent);
  return node;
}
function arrow(parent, x, y, angle, stroke = INK.text) {
  svg("path", {d: "M-4 -3L1 0L-4 3", stroke, "stroke-width": PEN.mark,
    transform: `translate(${round(x)} ${round(y)}) rotate(${round(angle * 360 / tau)})`}, parent);
}
// The height a block of lettering takes, from its first line's top to its last line's bottom.
const block = (lines, size) => lines ? (lines - 1) * size * LEADING + size : 0;
// Each item is a button named by its label, its reading and its detail.
function button(ctx, i) {
  const it = ctx.element.items[i];
  return item(ctx, i, [it.label, reading(ctx.element, i), it.detail].filter(Boolean).join(" · "));
}
// A column of amounts shares its significant figures, dropping one at a time to fit.
function amounts(values, unit, width, size) {
  for (const digits of [4, 3, 2, 1]) {
    const out = values.map(v => quantity(v, unit, digits));
    if (out.every(s => measure(s, size) <= width)) return out;
  }
  return values.map(v => compact(v, unit, width, size));
}
const meets = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
const around = (value, x, y, size) => {
  const w = measure(value, size);
  return {x0: x - w / 2, x1: x + w / 2, y0: y - size / 2, y1: y + size / 2};
};
// The point `back` px before the end of a cubic route, with its heading there,
// so an arrowhead sits on the curve without measuring the page.
function along(p0, p1, p2, p3, back) {
  const at = t => [0, 1].map(k => (1-t)**3*p0[k] + 3*(1-t)**2*t*p1[k] + 3*(1-t)*t*t*p2[k] + t**3*p3[k]);
  const points = Array.from({length: 97}, (_, j) => at(j / 96)), lengths = [0];
  for (let j = 1; j < points.length; j++)
    lengths.push(lengths[j-1] + Math.hypot(points[j][0] - points[j-1][0], points[j][1] - points[j-1][1]));
  const target = Math.max(0, lengths.at(-1) - back);
  const j = Math.max(1, lengths.findIndex(l => l >= target));
  const [a, b] = [points[j-1], points[j]], f = (target - lengths[j-1]) / ((lengths[j] - lengths[j-1]) || 1);
  return {x: a[0] + f * (b[0] - a[0]), y: a[1] + f * (b[1] - a[1]), angle: Math.atan2(b[1] - a[1], b[0] - a[0])};
}

// An ordered process: one row while the labels fit, then rows that fold at
// the frame's edge and stay even, then one column with room to read.
function sequence(ctx) {
  const {chart, width, element: {items}, selected, size} = ctx;
  const n = items.length, R = Math.round(size * .95), ring = R + 3, gap = size * .45;
  const edge = Math.round(size * 1.2), span = width - 2 * edge, single = span / n;
  const plans = [];
  if (single >= 2 * ring + 2.6 * size) {
    const xs = items.map((_, i) => edge + (i + .5) * single);
    // Labels alternate above and below the rail, so each may reach its neighbours.
    plans.push({kind: "row", xs, widths: xs.map(x => Math.min(2 * single - size, 2 * Math.min(x, width - x) - 8))});
  }
  // Most columns first, so the fewest rows; balanced, so no station stands alone.
  for (let cols = Math.min(n - 1, Math.floor(span / (2 * ring + 2.6 * size))); cols >= 2; cols--) {
    const even = Math.ceil(n / Math.ceil(n / cols));
    if (plans.some(p => p.cols === even)) continue;
    plans.push({kind: "fold", cols: even, step: span / even, widths: items.map(() => span / even - size)});
  }
  const x0 = edge + R, labelX = x0 + ring + gap;
  plans.push({kind: "column", widths: items.map(() => width - 4 - labelX)});
  let plan, fits;
  for (plan of plans) {
    fits = plan.widths.map((w, i) => wrap(items[i].label, w, size, 3));
    if (!fits.some(f => f.cut)) break;
  }
  const lines = fits.map(f => f.rows.length), stations = [];
  let h;
  if (plan.kind === "row") {
    const up = i => n > 1 && i % 2 === 0;
    const most = side => Math.max(0, ...lines.filter((_, i) => up(i) === side));
    const yU = 4 + block(most(true), size) + gap + ring, yD = n > 1 ? yU + 2.4 * size : yU;
    h = yD + ring + gap + block(most(false), size) + 4;
    plan.xs.forEach((x, i) => {
      const y = up(i) ? yU : yD, b = block(lines[i], size);
      stations.push({x, y, lx: x, ly: up(i) ? y - ring - gap - b / 2 : y + ring + gap + b / 2, anchor: "middle", w: single});
    });
  } else if (plan.kind === "fold") {
    const {cols, step} = plan, rows = Math.ceil(n / cols), ys = [];
    let y = 4 + ring;
    for (let r = 0; r < rows; r++) {
      ys.push(y);
      y += ring + gap + block(Math.max(...lines.slice(r * cols, r * cols + cols)), size) + 1.1 * size + ring;
    }
    h = y - 1.1 * size - ring + 4;
    items.forEach((_, i) => {
      const r = Math.floor(i / cols), c = r % 2 ? cols - 1 - i % cols : i % cols, x = edge + (c + .5) * step;
      stations.push({x, y: ys[r], lx: x, ly: ys[r] + ring + gap + block(lines[i], size) / 2, anchor: "middle", w: step});
    });
  } else {
    let y = 4 + Math.max(ring, block(lines[0], size) / 2);
    items.forEach((_, i) => {
      if (i) y += Math.max(2 * ring + 1.4 * size, (block(lines[i - 1], size) + block(lines[i], size)) / 2 + 1.5 * gap);
      stations.push({x: x0, y, lx: labelX, ly: y, anchor: "start", w: width - 2});
    });
    h = y + Math.max(ring, block(lines.at(-1), size) / 2) + 4;
  }
  ctx.height(Math.ceil(h));
  stations.forEach((b, i) => {
    if (!i) return;
    const a = stations[i - 1];
    let d, tip;
    if (plan.kind === "column") {
      d = `M${round(a.x)} ${round(a.y + R)}V${round(b.y - R)}`;
      tip = {x: a.x, y: (a.y + b.y) / 2, angle: Math.PI / 2};
    } else if (a.y === b.y) {
      const dir = Math.sign(b.x - a.x);
      d = `M${round(a.x + dir * R)} ${round(a.y)}H${round(b.x - dir * R)}`;
      tip = {x: (a.x + b.x) / 2, y: a.y, angle: dir > 0 ? 0 : Math.PI};
    } else if (plan.kind === "row") {
      const p = a.x + R, q = b.x - R, m = (p + q) / 2;
      d = `M${round(p)} ${round(a.y)}C${round(m)} ${round(a.y)} ${round(m)} ${round(b.y)} ${round(q)} ${round(b.y)}`;
      tip = {x: m, y: (a.y + b.y) / 2, angle: Math.atan2(2 * (b.y - a.y), q - p)};
    } else {
      // A fold runs down the margin, outside every label.
      const right = a.x > width / 2, dir = right ? 1 : -1, xe = right ? width - edge / 2 : edge / 2;
      const k = Math.min(6, (b.y - a.y) / 2);
      d = `M${round(a.x + dir * R)} ${round(a.y)}H${round(xe - dir * k)}Q${round(xe)} ${round(a.y)} ${round(xe)} ${round(a.y + k)}`
        + `V${round(b.y - k)}Q${round(xe)} ${round(b.y)} ${round(xe - dir * k)} ${round(b.y)}H${round(b.x + dir * R)}`;
      tip = {x: xe, y: (a.y + b.y) / 2, angle: Math.PI / 2};
    }
    content(path(chart, d, INK.mark, PEN.guide));
    arrow(chart, tip.x, tip.y, tip.angle);
  });
  stations.forEach((s, i) => {
    const g = button(ctx, i), active = i === selected, b = block(lines[i], size);
    const top = Math.min(s.y - ring, s.ly - b / 2), bottom = Math.max(s.y + ring, s.ly + b / 2);
    hit(g, plan.kind === "column" ? 1 : s.x - s.w / 2, top - 2, s.w, bottom - top + 4);
    marker(g, s.x, s.y, R, active);
    text(g, String(i + 1), s.x, s.y, {anchor: "middle", size, fill: ink(active)});
    text(g, items[i].label, s.lx, s.ly, {anchor: s.anchor, width: plan.widths[i], size, lines: 3, fill: ink(active)});
  });
}

// A closed loop in item order, clockwise. With polarity each link carries +
// (the next item moves the same way) or − (the opposite way), and the loop is
// named in its middle: reinforcing when the minus signs pair up, else balancing.
function cycle(ctx) {
  const {chart, width, element: {items}, selected, size} = ctx;
  const n = items.length, half = Math.ceil(n / 2), gap = size * .45, R = 4, ring = R + 3;
  const polar = items[0].values.length === 1;
  const cx = width / 2, rx = Math.round(Math.max(width * .16, size * 4.4));
  const room = Math.max(size * 3, cx - rx - ring - gap - 4);
  const lines = Math.max(...items.map(it => wrap(it.label, room, size, 3).rows.length)), tall = block(lines, size);
  const ry = Math.round(Math.max(size * 5, half * (tall + 2 * gap) / 2));
  const cy = Math.ceil(Math.max(ry + size * 1.2, ry - ry / half + tall / 2 + 4));
  ctx.height(2 * cy);
  content(svg("ellipse", {cx: round(cx), cy, rx, ry, stroke: INK.mark, "stroke-width": PEN.mark, fill: "none"}, chart));
  // Equal spacing along y on each side keeps neighbouring labels apart near the poles.
  const angles = items.map((_, i) => i < half ? Math.asin((2 * i + 1) / half - 1)
    : Math.PI + Math.asin((2 * (i - half) + 1) / (n - half) - 1));
  const at = (t, inset = 0) => [cx + (rx - inset) * Math.cos(t), cy + (ry - inset) * Math.sin(t)];
  const signs = [];
  items.forEach((it, i) => {
    const g = button(ctx, i), active = i === selected, right = i < half, [x, y] = at(angles[i]);
    // A label starts clear of the loop across its whole height.
    const d = Math.max(0, Math.abs(y - cy) - tall / 2), bulge = rx * Math.sqrt(Math.max(0, 1 - (d / ry) ** 2));
    const lx = right ? cx + bulge + ring + gap : cx - bulge - ring - gap;
    hit(g, right ? x - ring : 1, y - Math.max(tall / 2, ring) - 2, right ? width - 1 - x + ring : x + ring - 1,
      Math.max(tall, 2 * ring) + 4);
    const t = (angles[i] + (angles[i + 1] ?? angles[0] + tau)) / 2, [ax, ay] = at(t);
    arrow(g, ax, ay, Math.atan2(ry * Math.cos(t), -rx * Math.sin(t)), ink(active));
    if (polar) {
      const [sx, sy] = at(t, size * 1.25), sign = it.values[0] > 0 ? "+" : "−";
      text(g, sign, sx, sy, {anchor: "middle", size, fill: ink(active)});
      signs.push(around(sign, sx, sy, size));
    }
    marker(g, x, y, R, active);
    text(g, it.label, lx, y, {anchor: right ? "start" : "end", width: right ? width - 4 - lx : lx - 4, size, lines,
      fill: ink(active)});
  });
  if (!polar) return;
  // The loop's name: a letter in a turning arrow, and the word when it has room.
  const reinforcing = items.reduce((sign, it) => sign * Math.sign(it.values[0]), 1) > 0;
  const ly = cy - .45 * size, r = size * .85, a0 = -Math.PI / 3, a1 = Math.PI * 4 / 3;
  const p = a => round(cx + r * Math.cos(a)) + " " + round(ly + r * Math.sin(a));
  path(chart, `M${p(a0)}A${round(r)} ${round(r)} 0 1 1 ${p(a1)}`, INK.text, PEN.mark);
  arrow(chart, cx + r * Math.cos(a1), ly + r * Math.sin(a1), Math.atan2(Math.cos(a1), -Math.sin(a1)));
  text(chart, reinforcing ? "R" : "B", cx, ly, {anchor: "middle", size});
  // The word keeps a letter's width from every sign, so the two never read as one.
  const word = reinforcing ? "Reinforcing" : "Balancing", wy = cy + 1.05 * size, box = around(word, cx, wy, size);
  const clear = {x0: box.x0 - size, x1: box.x1 + size, y0: box.y0 - size * .3, y1: box.y1 + size * .3};
  if (box.x1 - box.x0 < 1.6 * rx && !signs.some(s => meets(s, clear))) {
    text(chart, word, cx, wy, {anchor: "middle", size, fill: INK.muted});
  }
}

// A hierarchy. An indented outline, with any values in a column, unless the
// page is wide enough to read it left to right by depth without growing much
// taller. Then each label sits over its node and the links leave beyond its
// end, so no link crosses a label.
function tree(ctx) {
  const {chart, width, element: {items, unit}, selected, size} = ctx;
  const n = items.length, gap = size * .45, R = 4, ring = R + 3, valued = items[0].values.length === 1;
  const children = items.map(() => []), depth = [0];
  for (let i = 1; i < n; i++) {
    const parent = items[i].links[0];
    children[parent].push(i);
    depth.push(depth[parent] + 1);
  }
  const focus = new Set();
  for (let i = selected; i !== undefined; i = items[i].links[0]) focus.add(i);
  const levels = Math.max(...depth) + 1, column = (width - 8) / levels;
  const order = [];
  (function walk(i) {
    order.push(i);
    children[i].forEach(walk);
  })(0);
  const indent = Math.max(size, Math.min(2.6 * size, (width - 12 * size) / levels));
  const values = valued ? amounts(items.map(it => it.values[0]), unit, width * .3, size) : [];
  const valueW = valued ? Math.max(0, ...values.map(s => s ? measure(s, size) : 0)) : 0;
  const xs = items.map((_, i) => 4 + R + depth[i] * indent);
  const widths = items.map((_, i) => width - 4 - (xs[i] + ring + gap) - (valueW ? valueW + size : 0));
  const fits = items.map((it, i) => wrap(it.label, widths[i], size, 2));
  const rows = items.map((_, i) => Math.max(2 * ring, block(fits[i].rows.length, size)));
  const outline = rows.reduce((s, b) => s + b, 0) + (n - 1) * gap * 1.5 + 8;
  const leaves = children.filter(kids => !kids.length).length, lift = valued ? size * LEADING : 0;
  const wideWidths = items.map((_, i) => depth[i] === levels - 1 ? column - 4 : column - 2.4 * size);
  const wideFits = items.map((it, i) => wrap(it.label, wideWidths[i], size, 2));
  const head = gap + lift + block(Math.max(...wideFits.map(f => f.rows.length)), size) + ring;
  const pitch = head + ring + 1.4 * gap;
  const wide = column >= size * 7.4 && 4 + head + (leaves - 1) * pitch + ring + 4 <= 1.5 * outline;
  const drawLinks = links => order.filter(i => i && !focus.has(i)).concat(order.filter(i => i && focus.has(i)))
    .forEach(i => content(path(chart, links(i), focus.has(i) ? INK.info : INK.mark, focus.has(i) ? PEN.bold : PEN.guide)));
  if (wide) {
    const widths = wideWidths, fits = wideFits;
    const values = valued ? items.map((it, i) => compact(it.values[0], unit, widths[i], size)) : [];
    const positions = [];
    let leaf = 0;
    (function place(i) {
      const ys = children[i].map(place);
      const y = ys.length ? (ys[0] + ys.at(-1)) / 2 : 4 + head + leaf++ * pitch;
      positions[i] = {x: 4 + depth[i] * column + R, y};
      return y;
    })(0);
    ctx.height(Math.ceil(4 + head + (leaf - 1) * pitch + ring + 4));
    const drawn = items.map((_, i) => Math.max(2 * R, ...fits[i].rows.map(row => measure(row, size)),
      values[i] ? measure(values[i], size) : 0));
    drawLinks(i => {
      const p = positions[items[i].links[0]], c = positions[i], parent = items[i].links[0];
      const a = p.x - R + drawn[parent] + .6 * size, b = c.x - R - 1, m = (a + b) / 2;
      return `M${round(p.x + R)} ${round(p.y)}H${round(a)}C${round(m)} ${round(p.y)} ${round(m)} ${round(c.y)} ${round(b)} ${round(c.y)}`;
    });
    order.forEach(i => {
      const {x, y} = positions[i], g = button(ctx, i), active = i === selected, lines = fits[i].rows.length;
      const left = x - R, valueY = y - ring - gap - size / 2;
      const labelY = (valued ? valueY - size / 2 - .28 * size : y - ring - gap) - block(lines, size) / 2;
      hit(g, left - 2, labelY - block(lines, size) / 2 - 2, widths[i] + 4, y + ring - labelY + block(lines, size) / 2 + 4);
      marker(g, x, y, R, active);
      text(g, items[i].label, left, labelY, {width: widths[i], size, lines: 2, fill: focus.has(i) ? INK.info : INK.text});
      if (values[i]) text(g, values[i], left, valueY, {size, fill: active ? INK.info : INK.muted});
    });
    return;
  }
  const ys = [];
  let y = 4;
  order.forEach((i, k) => {
    y += (k ? gap * 1.5 : 0) + rows[i] / 2;
    ys[i] = y;
    y += rows[i] / 2;
  });
  ctx.height(Math.ceil(y + 4));
  drawLinks(i => {
    const a = xs[items[i].links[0]], top = ys[items[i].links[0]] + R, k = Math.min(8, (ys[i] - top) / 2);
    return `M${round(a)} ${round(top)}V${round(ys[i] - k)}Q${round(a)} ${round(ys[i])} ${round(a + k)} ${round(ys[i])}H${round(xs[i] - R)}`;
  });
  order.forEach(i => {
    const g = button(ctx, i), active = i === selected, b = rows[i];
    hit(g, xs[i] - ring, ys[i] - b / 2 - 2, width - 1 - xs[i] + ring, b + 4);
    marker(g, xs[i], ys[i], R, active);
    text(g, items[i].label, xs[i] + ring + gap, ys[i], {width: widths[i], size, lines: 2, fill: focus.has(i) ? INK.info : INK.text});
    if (values[i]) text(g, values[i], width - 4, ys[i], {anchor: "end", size, fill: active ? INK.info : INK.muted});
  });
}

// Routes from one question to each choice, with the consequence under it.
function choices(ctx) {
  const {chart, width, element: {items}, selected, size} = ctx;
  const n = items.length, gap = size * .45, R = 4, ring = R + 3, r0 = 6;
  const x = Math.round(Math.max(width * .3, size * 6)), lx = x + ring + gap, room = width - 4 - lx;
  const limit = n <= 4 ? 3 : 2;
  const heads = items.map(it => wrap(it.label, room, size, limit).rows.length);
  const notes = items.map(it => it.detail ? wrap(it.detail, room, size, 2).rows.length : 0);
  const tall = items.map((_, i) => block(heads[i] + notes[i], size));
  const pitch = tall.map(b => Math.max(b + 2.2 * gap, 2 * ring + 1.2 * size, 13 * size / n));
  const h = pitch.reduce((s, p) => s + p, 0), mid = h / 2;
  ctx.height(Math.ceil(h));
  let y = 0;
  items.forEach((it, i) => {
    y += (i ? pitch[i - 1] / 2 : 0) + pitch[i] / 2;
    const active = selected === i, g = button(ctx, i), top = y - tall[i] / 2;
    hit(g, x - 11, y - pitch[i] / 2, width - x + 10, pitch[i]);
    const route = [[6 + 2 * r0, mid], [x * .57, mid], [x * .5, y], [x - ring, y]], [p0, ...rest] = route.map(p => p.map(round).join(" "));
    content(path(g, `M${p0}C${rest.join(" ")}`, active ? INK.info : INK.mark, active ? PEN.bold : PEN.guide));
    const tip = along(...route, 18);
    arrow(g, tip.x, tip.y, tip.angle, ink(active));
    marker(g, x, y, R, active);
    text(g, it.label, lx, top + block(heads[i], size) / 2, {width: room, size, lines: limit, fill: ink(active)});
    if (notes[i]) {
      text(g, it.detail, lx, top + block(heads[i], size) + .28 * size + block(notes[i], size) / 2,
        {width: room, size, lines: 2, fill: INK.muted});
    }
  });
  marker(chart, 6 + r0, mid, r0, false);
}

// A chronology. Events sit at their dates on the rail. When dates are close the
// lettering moves apart, never the events. Without dates the events are evenly
// spaced and no position is printed, since an index is not a date.
function timeline(ctx) {
  const {chart, width, element: {items, unit}, selected, size} = ctx;
  const n = items.length, dated = items[0].values.length === 1, gap = size * .45, rail = 8;
  const x = Math.round(Math.min(Math.max(width * .12, size * 2.6), size * 5.5));
  const dates = dated ? items.map(it => quantity(it.values[0], unit)) : [];
  const gutter = dated ? Math.max(...dates.map(d => measure(d, size))) + size : 0;
  const room = width - 4 - x - gutter;
  const lines = items.map(it => wrap(it.label, room, size, 2).rows.length), heights = lines.map(l => block(l, size));
  const h = Math.ceil(Math.max(14 * size, heights.reduce((s, b) => s + b + 2 * gap, 0) + 16));
  ctx.height(h);
  const positions = items.map((it, i) => dated ? it.values[0] : i), lo = positions[0], span = positions.at(-1) - lo;
  const ys = positions.map(v => span ? 10 + heights[0] / 2 + (h - 20 - (heights[0] + heights.at(-1)) / 2) * (v - lo) / span : h / 2);
  const anchors = [...ys];
  anchors[0] = Math.max(anchors[0], 4 + heights[0] / 2);
  for (let i = 1; i < n; i++) anchors[i] = Math.max(anchors[i], anchors[i - 1] + (heights[i - 1] + heights[i]) / 2 + gap);
  for (let i = n - 1; i >= 0; i--) {
    anchors[i] = Math.min(anchors[i], i === n - 1 ? h - 4 - heights[i] / 2 : anchors[i + 1] - (heights[i] + heights[i + 1]) / 2 - gap);
  }
  path(chart, `M${rail} 4V${h - 4}`, INK.text, PEN.mark);
  items.forEach((it, i) => {
    const g = button(ctx, i), y = anchors[i], active = i === selected;
    hit(g, x - 6, y - heights[i] / 2 - 2, width - x + 5, heights[i] + 4);
    path(g, `M${rail + 4} ${round(ys[i])}L${x - 6} ${round(y)}`, active ? INK.info : INK.muted, PEN.guide);
    if (dated) text(g, dates[i], x, y, {size, fill: active ? INK.info : INK.muted});
    text(g, it.label, x + gutter, y, {width: room, size, lines: 2, fill: ink(active)});
    content(marker(g, rail, ys[i], 3, active));
  });
}

// Two overlapping sets: left only, shared, right only. The set names, when
// given, stand over each circle's own part.
function venn(ctx) {
  const {chart, width, element: {items, labels}, selected, size} = ctx;
  const gap = size * .45, named = labels.length === 2;
  const r = Math.min(size * 10, (width - 16) / 3), cx = width / 2;
  const nameW = Math.min(2 * r - size, width - 2 * r - 8);
  const names = named ? labels.map(l => wrap(l, nameW, size, 2).rows.length) : [];
  const nameH = named ? block(Math.max(...names), size) : 0;
  const cy = Math.ceil(6 + (named ? nameH + 2 * gap : 0) + r);
  ctx.height(Math.ceil(cy + r + 6));
  const dy = r * Math.sqrt(3) / 2;
  // Each pair of arcs traces the actual region, including the shared lens.
  const region = (outer, sweep, back) => `M${round(cx)} ${round(cy - dy)}a${round(r)} ${round(r)} 0 ${outer} ${sweep} 0 ${round(2 * dy)}`
    + `a${round(r)} ${round(r)} 0 0 ${back} 0 ${round(-2 * dy)}Z`;
  const paths = [region(1, 0, 1), region(0, 1, 1), region(1, 1, 0)];
  for (const x of [cx - r / 2, cx + r / 2]) {
    content(svg("circle", {cx: round(x), cy, r: round(r), stroke: INK.mark, "stroke-width": PEN.mark, fill: "none"}, chart));
  }
  if (named) labels.forEach((l, k) => text(chart, l, cx + (k ? r : -r), 6 + nameH - block(names[k], size) / 2,
    {anchor: "middle", width: nameW, size, lines: 2}));
  items.forEach((it, i) => {
    const g = button(ctx, i), active = i === selected;
    svg("path", {class: "mf-hit", d: paths[i], fill: "transparent", stroke: "none"}, g);
    if (active) svg("path", {d: paths[i], stroke: INK.info, "stroke-width": PEN.bold, fill: "none"}, g);
    // Every region is as wide as 2√(r²−h²)−r at height h from the centre line.
    let room = 0, lines = 1;
    for (let L = 1; L <= 4; L++) {
      const h = block(L, size) / 2 + 2, w = 2 * Math.sqrt(Math.max(0, r * r - h * h)) - r - size * .6;
      if (w < size * 2) break;
      [room, lines] = [w, L];
      if (!wrap(it.label, w, size, L).cut) break;
    }
    text(g, it.label, cx + (i - 1) * r, cy, {anchor: "middle", width: room, size, lines, fill: ink(active)});
  });
}

// One mark per unit, in groups of five.
function dots(ctx) {
  const {chart, width, element: {items, unit}, size} = ctx;
  const [yes, total] = items[0].values;
  const ideal = Math.sqrt(total * Math.min(width / 280, 2));
  const groups = 5 * Math.ceil(ideal / 5);
  const evenRows = total % groups && groups > 10 && total % (groups - 5) === 0;
  const cols = total <= 10 ? total : evenRows ? groups - 5 : groups;
  const rows = Math.ceil(total / cols);
  const slots = k => k + Math.floor((k - 1) / 5) * .4;
  const pitch = Math.min(34, (width - 12) / slots(cols), 246 / slots(rows));
  const top = 8, grid = slots(rows) * pitch, h = Math.ceil(top + grid + 2 * size + 8);
  ctx.height(h);
  const g = button(ctx, 0);
  hit(g, 0, 0, width, h);
  const offset = k => (k + .5 + Math.floor(k / 5) * .4) * pitch;
  for (let k = 0; k < total; k++) {
    const cx = (width - slots(cols) * pitch) / 2 + offset(k % cols), cy = top + offset(Math.floor(k / cols)), on = k < yes;
    content(svg("circle", {cx: round(cx), cy: round(cy), r: round(pitch * .285), stroke: on ? INK.mark : INK.muted,
      fill: on ? INK.mark : "none", "stroke-width": PEN.mark}, g));
  }
  text(g, `${number(yes)} of ${quantity(total, unit)} · ${percent(yes / total)}`, width / 2, top + grid + size * 1.2,
    {anchor: "middle", width: width - 8, size});
}

// Relative sizes as areas. A tile too small for its name gets a number and a
// line in the key below, so no name is dropped.
function treemap(ctx) {
  const {chart, width, element: {items, unit}, selected, size} = ctx;
  const area = Math.round(Math.min(308, Math.max(213, width * .65))), pad = size * .35, gap = size * .45;
  const weight = i => items[i].values[0];
  const order = items.map((_, i) => i).sort((a, b) => weight(b) - weight(a));
  const tiles = [];
  // Bisect along the long side, keeping each tile's area proportional to its weight.
  function divide(list, x, y, w, h) {
    if (list.length === 1) {
      tiles[list[0]] = {x, y, w, h};
      return;
    }
    const total = list.reduce((sum, i) => sum + weight(i), 0);
    let sum = weight(list[0]), k = 1;
    while (k < list.length - 1 && 2 * sum + weight(list[k]) <= total) sum += weight(list[k++]);
    const split = sum / total, dx = w >= h ? w * split : 0, dy = w >= h ? 0 : h * split;
    divide(list.slice(0, k), x, y, w >= h ? dx : w, w >= h ? h : dy);
    divide(list.slice(k), x + dx, y + dy, w - dx, h - dy);
  }
  divide(order, 3, 3, width - 6, area - 6);
  // What each tile can letter: its name, and its amount when there is room.
  let marks = 0;
  const keyed = [];
  const plans = order.map(i => {
    const {w, h} = tiles[i], iw = w - 2 * pad, ih = h - 2 * pad;
    const most = Math.min(3, Math.floor((ih - size) / (size * LEADING)) + 1);
    const f = most >= 1 && iw >= size ? wrap(items[i].label, iw, size, most) : {cut: true};
    if (!f.cut) {
      const value = compact(weight(i), unit, iw, size), lines = f.rows.length;
      return {i, lines, value: value && block(lines + 1, size) <= ih ? value : null};
    }
    const mark = String(marks + 1), fits = measure(mark, size) <= iw && size <= ih;
    if (fits) marks++;
    keyed.push({label: items[i].label, value: weight(i), mark: fits ? mark : null});
    return {i, mark: fits ? mark : null};
  });
  const describe = p => quantity(p.value, unit);
  const rows = key(null, keyed, 4, area + gap + size / 2, width - 8, size, describe);
  ctx.height(Math.ceil(area + (rows ? gap + rows * size * 1.35 + 2 : 0)));
  plans.filter(p => p.i !== selected).concat(plans.filter(p => p.i === selected)).forEach(p => {
    const {x, y, w, h} = tiles[p.i], active = p.i === selected, g = button(ctx, p.i);
    content(svg("rect", {x: round(x), y: round(y), width: round(w), height: round(h), fill: "transparent",
      stroke: active ? INK.info : INK.mark, "stroke-width": active ? PEN.bold : PEN.guide}, g));
    const cx = x + w / 2, cy = y + h / 2;
    if (p.mark) text(g, p.mark, cx, cy, {anchor: "middle", size, fill: ink(active)});
    if (!p.lines) return;
    const tall = block(p.lines + (p.value ? 1 : 0), size), top = cy - tall / 2;
    text(g, items[p.i].label, cx, top + block(p.lines, size) / 2, {anchor: "middle", width: w - 2 * pad, size,
      lines: p.lines, fill: ink(active)});
    if (p.value) text(g, p.value, cx, top + block(p.lines, size) + .28 * size + size / 2, {anchor: "middle", size,
      fill: active ? INK.info : INK.muted});
  });
  key(chart, keyed, 4, area + gap + size / 2, width - 8, size, describe);
}

// Successive stages, with the share of each stage that reaches the next.
function funnel(ctx) {
  const {chart, width, element: {items, unit}, selected, size} = ctx;
  const n = items.length, gap = size * .45, values = items.map(it => it.values[0]);
  const shown = amounts(values, "", width * .24, size);
  const rates = values.map((v, i) => i && values[i - 1] ? percent(v / values[i - 1]) : null);
  const right = Math.max(...shown.map(s => s ? measure(s, size) : 0), ...rates.map(s => s ? measure(s, size) : 0),
    unit ? Math.min(measure(unit, size), width * .3) : 0);
  const half = Math.max(size, Math.min(width * .19, (width * .68 - 8 - right - 2 * size) / 2));
  const cx = width - 4 - right - size - half, labelW = cx - half - size - 4;
  const lines = items.map(it => wrap(it.label, labelW, size, 2).rows.length);
  const top = unit ? 4 + size + gap : 4, step = Math.max(3.1 * size, block(Math.max(...lines), size) + 2 * gap);
  ctx.height(Math.ceil(top + n * step + 4));
  if (unit) text(chart, unit, width - 4, 4 + size / 2, {anchor: "end", width: width * .3, size, fill: INK.muted});
  const max = Math.max(...values) || 1, radii = values.map(v => half * v / max);
  items.forEach((it, i) => {
    const g = button(ctx, i), y = top + step * (i + .5), active = selected === i, r = radii[i];
    hit(g, 0, y - step / 2, width, step);
    if (i) for (const side of [-1, 1]) {
      path(g, `M${round(cx + side * radii[i - 1])} ${round(y - step)}L${round(cx + side * r)} ${round(y)}`, INK.muted, PEN.guide);
    }
    content(path(g, `M${round(cx - r)} ${round(y)}H${round(cx + r)}`, active ? INK.info : INK.mark, active ? PEN.bold : PEN.mark));
    marker(g, cx + r, y, 3, active);
    text(g, it.label, 4, y, {width: labelW, size, lines: 2, fill: ink(active)});
    if (shown[i]) text(g, shown[i], width - 4, y, {anchor: "end", size, fill: ink(active)});
    if (rates[i]) text(g, rates[i], width - 4, y - step / 2, {anchor: "end", size, fill: INK.muted});
  });
}

// Parts of one budget, stacked, with each part's amount beside its name.
function budget(ctx) {
  const {chart, width, element: {items, unit}, selected, size} = ctx;
  const n = items.length, gap = size * .45, total = items.reduce((sum, it) => sum + it.values[0], 0);
  const bar = Math.min(65, width * .125), x = Math.min(138, width * .28);
  const shown = amounts(items.map(it => it.values[0]), "", width * .22, size);
  const right = Math.max(...shown.map(s => s ? measure(s, size) : 0));
  const labelW = width - 4 - right - size - x;
  const lines = items.map(it => wrap(it.label, labelW, size, 2).rows.length);
  const head = 4 + size + 2 * gap, row = Math.max(2.6 * size, block(Math.max(...lines), size) + 2 * gap);
  const h = Math.ceil(Math.max(15 * size, head + n * row + 6)), length = h - head - 6;
  ctx.height(h);
  text(chart, "Total", 4, 4 + size / 2, {size, fill: INK.muted});
  text(chart, quantity(total, unit), width - 4, 4 + size / 2, {anchor: "end", width: width - 8 - measure("Total", size) - size, size});
  let y = head;
  items.forEach((it, i) => {
    const g = button(ctx, i), active = selected === i, v = it.values[0];
    const span = length * v / total, baseline = head + (i + .5) * length / n;
    hit(g, x - 4, baseline - row / 2, width - x + 3, row);
    content(svg("rect", {x: 4, y: round(y), width: round(bar), height: round(span), fill: "transparent",
      stroke: active ? INK.info : INK.mark, "stroke-width": active ? PEN.bold : PEN.guide}, g));
    path(g, `M${round(bar + 4)} ${round(y + span / 2)}L${round(x - 9)} ${round(baseline)}`, active ? INK.info : INK.muted, PEN.guide);
    if (active) marker(g, bar + 4, y + span / 2, 2.5, true);
    text(g, it.label, x, baseline, {width: labelW, size, lines: 2, fill: ink(active)});
    if (shown[i]) text(g, shown[i], width - 4, baseline, {anchor: "end", size, fill: ink(active)});
    y += span;
  });
}

// Saved answers name choices and budget by their old names.
const render = {sequence, cycle, tree, choices, timeline, venn, dots, treemap, funnel, budget,
  decision: choices, allocation: budget};
// The forms drawn here: the diagrams, and the count and part-to-whole charts
// that share their tiles.
export const diagramForms = new Set(Object.keys(render));

export function renderDiagrams(ctx) {
  render[ctx.element.form]({...ctx, size: letterSize(ctx.width)});
}
