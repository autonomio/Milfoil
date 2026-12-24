// SciPy's living form: how far the result can still go with one quantity held, and from where even the worst a search
// found will do.
//
// Every form keeps one rule: the page may turn, look up, count, weigh and replay what a solver returned. It may never
// search, prove, draw anything new or invent. Everything here comes from details.shows: for each quantity, the settings
// SciPy held it at, the best and the worst its search found at each, whether that worst meets the claim, and the
// stretches, found by halving, where even the worst found does. With code beside the model it also holds the best plan
// and what the person would do anyway.
//
// One bar per setting runs from the best to the worst found there. Blue is inside the reader's limit, pink beyond it.
// The reader's own setting is marked, and so is the stretch where even the worst found will do.
//
// Its own move, once, when its sentence is read: the cursor walks from the reader's own setting to the nearest setting
// where even the worst found will do. Choosing which quantity is held, stepping along the bars and showing the numbers
// as a table are its own controls, inside it. pull(world) follows the claim's thread: world is {name: value}, only what
// the reader moved. One moved quantity that SciPy held walks the cursor to the nearest setting it searched, and says what
// it found there. For any other world it says it has nothing, and shows no other world's answer. null goes back.

const NS = "http://www.w3.org/2000/svg";
const forms = new WeakMap();
const OPS = {"<": "under", "<=": "at most", ">": "over", ">=": "at least"};

function still() {
  return document.documentElement.dataset.motion === "reduced" ||
    (typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function el(tag, className, text, parent) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

function draw(tag, attrs, parent, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

const label = name => String(name).replaceAll("_", " ");
const cap = text => text ? text[0].toUpperCase() + text.slice(1) : "";
const finite = value => typeof value === "number" && Number.isFinite(value);

// A result in a few digits, as the sentence reads it.
export function num(value) {
  if (!finite(value)) return "no number";
  const rounded = Math.abs(value) >= 1000 ? Math.round(value) : Number(value.toPrecision(Math.abs(value) >= 100 ? 4 : 3));
  return rounded.toLocaleString("en-US", {maximumFractionDigits: 6});
}

// A setting rounded as the sentence rounds a quantity: to between a hundredth and a thousandth of its range. Towards
// the side where the claim still holds, where that side is known.
export function snap(value, width, toward = 0) {
  if (typeof value !== "number") return String(value);
  const digits = width > 0 ? 2 - Math.floor(Math.log10(width)) : 3, scale = 10 ** digits;
  const scaled = value * scale;
  const shown = (toward > 0 ? Math.ceil(scaled - 1e-6) : toward < 0 ? Math.floor(scaled + 1e-6) : Math.round(scaled)) / scale;
  return (shown + 0).toLocaleString("en-US", {maximumFractionDigits: Math.max(0, digits)});
}

// What SciPy handed over, the same for the shared model and for a plan written as code.
function read(check) {
  const shows = check?.details?.shows;
  if (!shows?.reach || !shows?.result) return null;
  const [op, limit] = shows.result.claim || [];
  if (!OPS[op] || !finite(limit)) return null;
  const code = !!shows.decide;
  const rows = [];
  for (const name of shows.order || Object.keys(shows.reach)) {
    const reach = shows.reach[name];
    if (!Array.isArray(reach) || !reach.length) continue;
    const decide = shows.decide?.[name], known = shows.quantities?.[name];
    if (!decide && !known) continue;
    const options = decide?.options || null;
    const bars = reach.map((row, i) => code
      ? {at: row[0], best: row[1], bestBroken: row[2] || [], worst: row[3], worstBroken: row[4] || [], meets: !!shows.meets?.[name]?.[i]}
      : {at: row[0], best: row[1], bestBroken: [], worst: row[2], worstBroken: [], meets: !!shows.meets?.[name]?.[i]});
    const low = options ? 0 : (decide || known).low, high = options ? options.length - 1 : (decide || known).high;
    rows.push({
      name, options, bars, low, high, width: options ? 0 : high - low,
      unit: (decide || known).unit || "", choice: !!decide || !!known?.choice,
      own: decide ? decide.anyway : known.best, best: decide ? decide.best : null,
      holds: shows.holds?.[name] || [],
    });
  }
  if (!rows.length) return null;
  return {shows, rows, op, limit, code, result: shows.result, needs: (shows.needs || []).map(need => need.text),
          bad: op === "<" || op === "<=" ? 1 : -1};
}

function claimWords(form) {
  return `${OPS[form.op]} ${num(form.limit)}${form.result.unit ? " " + form.result.unit : ""}`;
}

function setting(row, value, toward = 0) {
  if (row.options) return String(value);
  return snap(value, row.width, toward) + (row.unit ? " " + row.unit : "");
}

// Where even the worst found will do, for one quantity, in words.
function stretchWords(form, row) {
  if (row.options) {
    if (!row.holds.length) return null;
    return row.holds.length === row.options.length ? null : `${cap(label(row.name))} ${row.holds.join(" or ")} keeps even the worst found ${claimWords(form)}`;
  }
  const parts = [];
  for (const [low, high] of row.holds) {
    const first = low <= row.low + 1e-12 * Math.max(1, Math.abs(row.low)), last = high >= row.high - 1e-12 * Math.max(1, Math.abs(row.high));
    if (first && last) return null;
    parts.push(first ? `${setting(row, high, -1)} or less` : last ? `${setting(row, low, 1)} or more`
      : `${setting(row, low, 1)} to ${setting(row, high, -1)}`);
  }
  return parts.length ? `With ${label(row.name)} at ${parts.join(", or ")}, even the worst found is ${claimWords(form)}` : null;
}

function nearest(row, value) {
  if (row.options) return row.bars.findIndex(bar => String(bar.at) === String(value));
  let best = 0;
  row.bars.forEach((bar, i) => { if (Math.abs(bar.at - value) < Math.abs(row.bars[best].at - value)) best = i; });
  return best;
}

function inside(row, value) {
  if (row.options) return row.holds.map(String).includes(String(value));
  return row.holds.some(([low, high]) => value >= low - 1e-12 && value <= high + 1e-12);
}

// The words for one bar: what the search found with the quantity held there.
function barWords(form, row, i, nearestBar = false) {
  const bar = row.bars[i];
  const broken = bar.worstBroken.length ? `, where it breaks ${bar.worstBroken.map(n => form.needs[n] || "a need").join(" and ")}` : "";
  const range = finite(bar.best) && finite(bar.worst) && Math.abs(bar.best - bar.worst) > 1e-9 * Math.max(1, Math.abs(bar.worst))
    ? `the best a search found is ${num(bar.best)} and the worst ${num(bar.worst)}` : `a search found ${num(bar.worst)}`;
  const verdict = bar.meets ? "even the worst found is " + claimWords(form) : "the worst found is not " + claimWords(form);
  if (nearestBar) return `The nearest bar, ${setting(row, bar.at)}: ${range}${broken}, so ${verdict}.`;
  return `${cap(label(row.name))} ${setting(row, bar.at)}: ${range}${broken}. ${cap(verdict)}.`;
}

// ------------------------------------------------------------------ the glyph under the sentence's number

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
    const number = el("span", "scipy-number");
    rest.replaceWith(number);
    number.append(rest, mark);
    return true;
  }
  return false;
}

export function glyph(sentence, check) {
  const form = read(check);
  if (!sentence || !form) return;
  const row = form.rows[0];
  const mark = el("button", "scipy-glyph");
  mark.type = "button";
  mark.title = "Show SciPy's move again";
  mark.setAttribute("aria-label", "Show SciPy's move again");
  const svg = draw("svg", {viewBox: "0 0 36 10", width: 36, height: 10, "aria-hidden": "true", focusable: "false"}, mark);
  const {clipLo: lo, clipHi: hi} = scale(form, row), span = hi - lo || 1;
  const y = value => 9.5 - 9 * (Math.min(Math.max(value, lo), hi) - lo) / span;
  const step = 36 / row.bars.length;
  row.bars.forEach((bar, i) => {
    if (!finite(bar.best) || !finite(bar.worst)) return;
    const top = Math.min(y(bar.best), y(bar.worst)), bottom = Math.max(y(bar.best), y(bar.worst));
    draw("rect", {x: i * step + step * .2, y: top, width: Math.max(1, step * .6), height: Math.max(1, bottom - top),
                  class: bar.meets ? "inside" : "beyond"}, svg);
  });
  draw("line", {x1: 0, x2: 36, y1: y(form.limit), y2: y(form.limit), class: "limit"}, svg);
  const shows = check.details.shows;
  if (!wrap(sentence, shows.token ? String(shows.token).split(" ")[0] : "", mark)) sentence.append(" ", mark);
  mark.addEventListener("click", () => forms.get(check)?.replay());
}

// ------------------------------------------------------------------ the form beside the sentence

const SIZE = {top: 28, right: 18, bottom: 58, left: 50};

function ticks(lo, hi, count = 4) {
  const raw = (hi - lo) / count, power = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map(f => f * power).find(f => f >= raw) || raw;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) out.push(Number(t.toPrecision(12)));
  return out;
}

// The scale for the result: every best and worst found and the limit, without letting one far bar flatten the rest.
function scale(form, row) {
  const ends = row.bars.flatMap(bar => [bar.best, bar.worst]).filter(finite);
  let lo = Math.min(...ends, form.limit), hi = Math.max(...ends, form.limit);
  const sorted = [...ends].sort((a, b) => a - b);
  const typical = sorted[Math.floor(sorted.length / 2)] ?? form.limit;
  if (form.bad > 0) {
    const keep = Math.max(form.limit, typical);
    if (hi - lo > 4 * (keep - lo) && keep > lo) hi = lo + 2 * (keep - lo);
  } else {
    const keep = Math.min(form.limit, typical);
    if (hi - lo > 4 * (hi - keep) && hi > keep) lo = hi - 2 * (hi - keep);
  }
  if (hi === lo) { hi += 1; lo -= 1; }
  const pad = (hi - lo) * .06;
  return {lo: lo - pad, hi: hi + pad, clipLo: lo, clipHi: hi};
}

export function show(place, check, context = {}) {
  const form = read(check);
  if (!form) return null;
  place.classList.add("scipy-form");
  const head = el("p", "scipy-verdict", "", place);
  const tabs = form.rows.length > 1 ? el("div", "scipy-tabs", "", place) : null;
  if (tabs) tabs.setAttribute("role", "group");
  if (tabs) tabs.setAttribute("aria-label", "Which quantity SciPy holds");
  const chart = el("div", "scipy-chart", "", place);
  chart.tabIndex = 0;
  const caption = el("p", "scipy-caption", "", place);
  const reading = el("p", "scipy-reading", "", place);
  reading.setAttribute("aria-live", "polite");
  const more = el("button", "scipy-more", "Show the numbers", place);
  more.type = "button";
  more.setAttribute("aria-expanded", "false");
  const table = el("div", "scipy-table", "", place);
  table.hidden = true;
  const state = {row: 0, cursor: null, pulled: null, timer: null, nothing: null};

  const buttons = form.rows.map((row, i) => {
    if (!tabs) return null;
    const button = el("button", "scipy-tab", label(row.name), tabs);
    button.type = "button";
    button.addEventListener("click", () => { stop(); choose(i); });
    return button;
  });

  function row() { return form.rows[state.row]; }

  function headline() {
    const r = row(), words = stretchWords(form, r);
    const own = r.options ? r.bars.findIndex(bar => String(bar.at) === String(r.own)) : nearest(r, r.own);
    const ownBar = own >= 0 ? r.bars[own] : null;
    const parts = [];
    if (form.code && r.best !== null && r.best !== undefined) {
      parts.push(`Best plan: ${label(r.name)} ${setting(r, r.best)}. What you would do anyway: ${setting(r, r.own)}.`);
    }
    if (words) parts.push(words + ".");
    else if (r.holds.length) parts.push(`Anywhere in its range, even the worst found is ${claimWords(form)}.`);
    else parts.push(`Nowhere in its range is even the worst found ${claimWords(form)}.`);
    if (ownBar && !form.code) {
      parts.push(`At your ${setting(r, ownBar.at)}, the worst found is ${num(ownBar.worst)}: ${ownBar.meets ? claimWords(form) : "not " + claimWords(form)}.`);
    }
    return parts.join(" ");
  }

  function choose(i) {
    state.row = i;
    buttons.forEach((button, j) => button?.setAttribute("aria-pressed", String(j === i)));
    const r = row();
    state.cursor = null;
    head.textContent = headline();
    const flat = r.bars.every(bar => !finite(bar.best) || !finite(bar.worst) || Math.abs(bar.best - bar.worst) <= 1e-9 * Math.max(1, Math.abs(bar.worst)));
    const broken = [...new Set(r.bars.flatMap(bar => bar.worstBroken))].map(n => form.needs[n] || "a need");
    caption.textContent = `${r.bars.length} ${r.options ? "options" : "settings"} of ${label(r.name)}, a bar each: from the best to the worst a ` +
      `search found with ${form.code ? "the rest of the best plan and " : ""}every other unknown anywhere in its range. ` +
      (flat ? "Here the best and the worst found are the same, so each bar is a dash. " : "") +
      (broken.length ? `A grey bar with ✕ breaks ${broken.join(" or ")}. ` : "") + "The worst is the worst a search found, not a proof.";
    paint();
    fill();
  }

  function paint() {
    chart.replaceChildren();
    const r = row(), width = Math.max(260, Math.round(chart.clientWidth || place.clientWidth || 640)), height = width < 420 ? 230 : 250;
    const {lo, hi, clipLo, clipHi} = scale(form, r);
    const plotW = width - SIZE.left - SIZE.right, plotH = height - SIZE.top - SIZE.bottom;
    const n = r.bars.length, pad = r.options ? 0 : Math.min(18, plotW / n / 2);
    const x = r.options ? i => SIZE.left + plotW * (i + .5) / n : value => SIZE.left + pad + (plotW - 2 * pad) * (value - r.low) / (r.high - r.low || 1);
    const xAt = i => r.options ? x(i) : x(r.bars[i].at);
    const y = value => SIZE.top + plotH * (hi - value) / (hi - lo);
    const svg = draw("svg", {viewBox: `0 0 ${width} ${height}`, width, height, role: "img",
      "aria-label": `${cap(label(form.result.name))} with ${label(r.name)} held at ${n} settings: the best and the worst a search found at each.`}, chart);
    // The result's scale.
    for (const t of ticks(Math.max(lo, clipLo), Math.min(hi, clipHi))) {
      draw("line", {x1: SIZE.left, x2: width - SIZE.right, y1: y(t), y2: y(t), class: "grid"}, svg);
      draw("text", {x: SIZE.left - 6, y: y(t) + 4, class: "tick", "text-anchor": "end"}, svg, num(t));
    }
    draw("text", {x: SIZE.left - 6, y: 14, class: "axis", "text-anchor": "start"}, svg,
      `${label(form.result.name)}${form.result.unit ? " (" + form.result.unit + ")" : ""}`).setAttribute("x", 4);
    // The limit.
    draw("line", {x1: SIZE.left, x2: width - SIZE.right, y1: y(form.limit), y2: y(form.limit), class: "limit"}, svg);

    // Where even the worst found will do, along the bottom.
    const base = SIZE.top + plotH;
    draw("line", {x1: SIZE.left, x2: width - SIZE.right, y1: base, y2: base, class: "axis-line"}, svg);
    if (r.options) {
      r.bars.forEach((bar, i) => { if (bar.meets) draw("rect", {x: x(i) - plotW / n / 2 + 2, y: base + 3, width: plotW / n - 4, height: 5, class: "holds"}, svg); });
    } else {
      for (const [low, high] of r.holds) draw("rect", {x: x(low), y: base + 3, width: Math.max(2, x(high) - x(low)), height: 5, class: "holds"}, svg);
    }
    // One bar per setting.
    const barW = Math.max(3, Math.min(14, plotW / n * .42)), clipped = [];
    r.bars.forEach((bar, i) => {
      const cx = xAt(i), group = draw("g", {class: "bar" + (bar.worstBroken.length ? " broken" : "") + (bar.meets ? " meets" : " misses"), "data-i": i}, svg);
      if (!finite(bar.best) || !finite(bar.worst)) {
        draw("text", {x: cx, y: y((lo + hi) / 2), class: "none", "text-anchor": "middle"}, group, "–");
        return;
      }
      const a = Math.min(Math.max(bar.best, clipLo), clipHi), b = Math.min(Math.max(bar.worst, clipLo), clipHi);
      const top = Math.min(y(a), y(b)), bottom = Math.max(y(a), y(b));
      const edge = y(form.limit);
      // Inside the limit in blue, beyond it in pink.
      const insideTop = form.bad > 0 ? Math.max(top, edge) : top, insideBottom = form.bad > 0 ? bottom : Math.min(bottom, edge);
      const beyondTop = form.bad > 0 ? top : Math.max(top, edge), beyondBottom = form.bad > 0 ? Math.min(bottom, edge) : bottom;
      if (insideBottom - insideTop > 0) draw("rect", {x: cx - barW / 2, y: insideTop, width: barW, height: Math.max(1.5, insideBottom - insideTop), rx: barW / 2, class: "inside"}, group);
      if (beyondBottom - beyondTop > 0) draw("rect", {x: cx - barW / 2, y: beyondTop, width: barW, height: Math.max(1.5, beyondBottom - beyondTop), rx: barW / 2, class: "beyond"}, group);
      if (bottom - top < 1.5) draw("rect", {x: cx - barW / 2, y: top - 1, width: barW, height: 3, rx: 1.5, class: bar.meets ? "inside" : "beyond"}, group);
      if (bar.worst > clipHi || bar.worst < clipLo) {
        const tip = bar.worst > clipHi ? y(clipHi) : y(clipLo), dir = bar.worst > clipHi ? -1 : 1;
        draw("path", {d: `M${cx - barW / 2} ${tip} L${cx} ${tip + dir * 6} L${cx + barW / 2} ${tip} Z`, class: "beyond"}, group);
        clipped.push({at: cx, y: tip + dir * 9 + (dir > 0 ? 9 : 0), text: num(bar.worst), group});
      }
      if (bar.worstBroken.length) draw("text", {x: cx, y: top - 4, class: "broken-mark", "text-anchor": "middle"}, group, "✕");
      const hit = draw("rect", {x: cx - Math.max(barW, plotW / n) / 2, y: SIZE.top, width: Math.max(barW, plotW / n), height: plotH, class: "hit"}, group);
      hit.addEventListener("click", () => { stop(); state.pulled = null; state.nothing = null; point(i); });
    });
    // Far values past the scale's end, named where there is room: the farthest first.
    const named = [];
    for (const one of [...clipped].sort((a, b) => Number(b.text.replace(/,/g, "")) - Number(a.text.replace(/,/g, "")))) {
      if (named.every(other => Math.abs(other.at - one.at) > 7 * Math.max(one.text.length, other.text.length) + 4)) named.push(one);
    }
    for (const one of named) draw("text", {x: one.at, y: one.y, class: "clip", "text-anchor": "middle"}, one.group, one.text);
    // The limit's words, over the bars, at the end where fewer bars cross the line.
    const crossing = side => r.bars.filter((bar, i) => (side ? i >= n * 2 / 3 : i < n / 3) && finite(bar.best) && finite(bar.worst) &&
      Math.min(bar.best, bar.worst) <= form.limit && Math.max(bar.best, bar.worst) >= form.limit).length;
    const right = crossing(1) < crossing(0);
    const above = y(form.limit) - SIZE.top > 22;
    const limitBox = draw("rect", {class: "limit-box", rx: 3}, svg);
    const limitText = draw("text", {x: right ? width - SIZE.right - 4 : SIZE.left + 4, y: y(form.limit) + (above ? -7 : 16),
      class: "limit-label", "text-anchor": right ? "end" : "start"}, svg, `your limit: ${claimWords(form)}`);
    try {
      const box = limitText.getBBox();
      for (const [key, value] of Object.entries({x: box.x - 3, y: box.y - 1, width: box.width + 6, height: box.height + 2})) limitBox.setAttribute(key, value);
    } catch { limitBox.remove(); }
    // The settings along the bottom: the ends, a few between, the reader's own, and where the stretch starts.
    const labels = [];
    const mark = (value, text, kind, i) => labels.push({at: r.options ? x(i) : x(value), text, kind});
    if (r.options) r.options.forEach((option, i) => mark(option, String(option), "tick", i));
    else {
      mark(r.low, snap(r.low, r.width), "tick");
      mark(r.high, snap(r.high, r.width), "tick");
      for (const t of ticks(r.low, r.high, width < 420 ? 3 : 6)) if (t > r.low && t < r.high) mark(t, snap(t, r.width), "tick");
      for (const [low, high] of r.holds) {
        if (low > r.low + 1e-12) mark(low, snap(low, r.width, 1), "holds-label");
        if (high < r.high - 1e-12) mark(high, snap(high, r.width, -1), "holds-label");
      }
    }
    for (const {at, text, kind} of placed(labels)) draw("text", {x: at, y: base + 21, class: kind, "text-anchor": "middle"}, svg, text);
    const own = r.options ? r.options.findIndex(o => String(o) === String(r.own)) : -1;
    const ownX = r.options ? x(own) : x(r.own);
    draw("path", {d: `M${ownX - 5} ${base + 34} L${ownX} ${base + 27} L${ownX + 5} ${base + 34} Z`, class: "you"}, svg);
    const youText = form.code ? `you would: ${setting(r, r.own)}` : `yours: ${setting(r, r.own)}`;
    draw("text", {x: Math.min(Math.max(ownX, SIZE.left + 40), width - SIZE.right - 40), y: base + 46, class: "you-label", "text-anchor": "middle"}, svg, youText);
    if (form.code && r.best !== null && r.best !== undefined && String(r.best) !== String(r.own)) {
      const bestX = r.options ? x(r.options.findIndex(o => String(o) === String(r.best))) : x(r.best);
      draw("circle", {cx: bestX, cy: base + 30, r: 4, class: "plan"}, svg);
      const room = Math.abs(bestX - ownX) > 90;
      draw("text", {x: Math.min(Math.max(bestX, SIZE.left + 30), width - SIZE.right - 30), y: room ? base + 46 : base + 58, class: "plan-label", "text-anchor": "middle"},
        svg, `best plan: ${setting(r, r.best)}`);
    }
    draw("text", {x: width - SIZE.right, y: height - 2, class: "axis", "text-anchor": "end"}, svg,
      `${label(r.name)}${r.unit && !r.options ? " (" + r.unit + ")" : ""}`);
    // The cursor.
    state.svg = svg;
    state.geometry = {xAt, y, top: SIZE.top, base};
    draw("line", {x1: 0, x2: 0, y1: SIZE.top - 4, y2: base, class: "cursor", visibility: "hidden"}, svg);
    if (state.cursor !== null) point(state.cursor, true);
    else if (state.nothing) dim(true);
  }

  // Labels along the bottom never sit on each other: one that would is left out, the reader's own and the stretch first.
  function placed(labels) {
    const rank = kind => kind === "holds-label" ? 0 : 1;
    const order = labels.map((one, i) => [one, i]).sort((a, b) => rank(a[0].kind) - rank(b[0].kind) || a[1] - b[1]).map(([one]) => one);
    const kept = [];
    for (const one of order) if (kept.every(other => Math.abs(other.at - one.at) > 6 * Math.max(one.text.length, other.text.length) + 8)) kept.push(one);
    return kept;
  }

  function point(i, quiet = false) {
    const r = row();
    if (i < 0 || i >= r.bars.length) return;
    state.cursor = i;
    dim(false);
    const line = state.svg?.querySelector(".cursor");
    if (line) {
      const cx = state.geometry.xAt(i);
      line.setAttribute("x1", cx);
      line.setAttribute("x2", cx);
      line.setAttribute("visibility", "visible");
    }
    state.svg?.querySelectorAll(".bar").forEach(group => group.classList.toggle("at", Number(group.dataset.i) === i));
    if (!quiet || !reading.textContent) reading.textContent = (state.pulled || "") + barWords(form, r, i);
  }

  function dim(on) {
    place.classList.toggle("nothing", on);
    if (on) {
      state.svg?.querySelector(".cursor")?.setAttribute("visibility", "hidden");
      state.svg?.querySelectorAll(".bar.at").forEach(group => group.classList.remove("at"));
    }
  }

  function fill() {
    table.replaceChildren();
    const r = row(), grid = el("table", "", "", table);
    const headRow = el("tr", "", "", el("thead", "", "", grid));
    for (const text of [`${label(r.name)}${r.unit && !r.options ? " (" + r.unit + ")" : ""}`, "best found", "worst found", `worst ${claimWords(form)}?`])
      el("th", "", text, headRow).scope = "col";
    const body = el("tbody", "", "", grid);
    r.bars.forEach(bar => {
      const line = el("tr", bar.meets ? "meets" : "misses", "", body);
      el("th", "", setting(r, bar.at), line).scope = "row";
      el("td", "", num(bar.best), line);
      el("td", "", num(bar.worst) + (bar.worstBroken.length ? " (breaks a need)" : ""), line);
      el("td", "", bar.meets ? "yes" : "no", line);
    });
  }

  more.addEventListener("click", () => {
    table.hidden = !table.hidden;
    more.textContent = table.hidden ? "Show the numbers" : "Hide the numbers";
    more.setAttribute("aria-expanded", String(!table.hidden));
  });

  chart.addEventListener("keydown", event => {
    const r = row(), at = state.cursor ?? Math.max(0, nearest(r, r.own));
    const go = {ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: r.bars.length - 1}[event.key];
    if (go === undefined) return;
    event.preventDefault();
    stop();
    state.pulled = null;
    point(Math.min(r.bars.length - 1, Math.max(0, go)));
  });

  // The move: from the reader's own setting to the nearest one where even the worst found will do.
  function stop() {
    clearTimeout(state.timer);
    state.timer = null;
  }

  function target(r) {
    const own = r.options ? r.bars.findIndex(bar => String(bar.at) === String(r.own)) : nearest(r, r.own);
    const good = r.bars.map((bar, i) => bar.meets ? i : -1).filter(i => i >= 0);
    if (!good.length) return {from: own, to: own};
    return {from: own, to: good.reduce((a, b) => Math.abs(b - own) < Math.abs(a - own) ? b : a)};
  }

  function walk(from, to, done) {
    stop();
    if (still() || from === to) { point(to); done?.(); return; }
    let i = from;
    point(i);
    const step = () => {
      i += Math.sign(to - i);
      point(i);
      state.timer = i === to ? null : setTimeout(step, 170);
      if (i === to) done?.();
    };
    state.timer = setTimeout(step, 450);
  }

  function move() {
    state.pulled = null;
    state.nothing = null;
    const {from, to} = target(row());
    walk(Math.max(0, from), Math.max(0, to));
  }

  // The thread: what the reader moved, apart from what the claim already has.
  function moved(world) {
    if (!world || typeof world !== "object") return [];
    return Object.entries(world).filter(([name, value]) => {
      if (value === null || value === undefined) return false;
      const r = form.rows.find(one => one.name === name);
      return !(r && String(r.own) === String(value));
    });
  }

  function pull(world) {
    stop();
    const pulls = moved(world);
    if (!world || !pulls.length) {
      state.pulled = null;
      state.nothing = null;
      dim(false);
      choose(state.row);
      point(Math.max(0, target(row()).from));
      return;
    }
    const nothing = text => {
      state.nothing = text;
      state.pulled = null;
      state.cursor = null;
      dim(true);
      reading.textContent = text;
    };
    if (pulls.length > 1) return nothing(`SciPy held one quantity at a time, so it has nothing for a world where ${pulls.map(([n]) => label(n)).join(" and ")} all moved.`);
    const [name, value] = pulls[0];
    const i = form.rows.findIndex(one => one.name === name);
    if (i < 0) return nothing(`SciPy did not hold ${label(name)}, so it has nothing for that world.`);
    if (i !== state.row) choose(i);
    const r = row();
    if (r.options ? !r.options.map(String).includes(String(value)) : typeof value !== "number" || value < r.low || value > r.high) {
      return nothing(`SciPy searched ${label(name)} ${r.options ? "among " + r.options.join(", ") : "from " + setting(r, r.low) + " to " + setting(r, r.high)}. It has nothing for ${typeof value === "number" && !r.options ? setting(r, value) : String(value)}.`);
    }
    const to = nearest(r, value);
    const exact = r.options || Math.abs(r.bars[to].at - value) <= 1e-9 * Math.max(1, Math.abs(value));
    const words = stretchWords(form, r);
    const lead = exact ? "" : inside(r, value)
      ? `${cap(label(name))} ${setting(r, value)} lies in the stretch SciPy found by halving: ${words ? words.replace(/^With /, "with ") : "the whole range"}. `
      : `SciPy did not search ${setting(r, value)} itself${words ? ", and it lies outside the stretch where even the worst found will do" : ""}. `;
    state.nothing = null;
    const from = state.cursor ?? Math.max(0, target(r).from);
    state.pulled = null;
    walk(from, to, () => { reading.textContent = lead + barWords(form, r, to, !exact); });
  }

  const made = {move, pull, replay: move};
  forms.set(check, made);
  choose(0);
  point(Math.max(0, target(row()).from), true);
  reading.textContent = barWords(form, row(), state.cursor);
  if (typeof ResizeObserver === "function") {
    let width = chart.clientWidth;
    new ResizeObserver(() => { if (Math.abs(chart.clientWidth - width) > 2) { width = chart.clientWidth; paint(); } }).observe(chart);
  }
  return made;
}
