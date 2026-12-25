// Z3's living form: the ranges it proved around the answer, hatched, and the nearest exception it found past them.
//
// The page may turn, look up, count, weigh and replay what a solver returned. It may never search, prove, draw anything
// new or invent. Every hatched box here is one Z3 proved when it ran, and every exception is a case it found then. The
// jaws only choose how far to look: the form looks up which proved box holds them and which case lies nearest. It never
// works out the formula. Only proof is hatched. On the claim's thread it marks the same two things for the world on show.

const motionOK = () => !globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches &&
  document.documentElement?.dataset?.motion !== "reduced";
const EPS = 1e-9, FAR = 2;
let made = 0;  // Each glyph's hatching needs a name of its own on the page.

function shown(check) {
  const shows = check?.details?.shows;
  return shows && typeof shows === "object" && (shows.kind === "proof" || shows.kind === "statements") ? shows : null;
}

function el(tag, className, text, parent) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  parent?.append(node);
  return node;
}

function draw(tag, attributes, parent) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  parent?.append(node);
  return node;
}

// Numbers as the sentence writes them: a result to four significant digits, a quantity to six.
const digits = (value, n) => Number(Number(value).toPrecision(n)).toLocaleString("en-GB", {maximumFractionDigits: 12});
const label = name => String(name).replaceAll("_", " ");
const quote = words => `“${words}”`;
const listed = (items, last = "and") => items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} ${last} ${items.at(-1)}`;
const percent = share => `${Math.floor(share * 100 + 1e-7)}%`;
const after = unit => unit && unit.length <= 24 ? ` ${unit}` : "";
const COMPARE = {"<": (a, b) => a < b, "<=": (a, b) => a <= b, ">": (a, b) => a > b, ">=": (a, b) => a >= b, "==": (a, b) => a === b,
  "!=": (a, b) => a !== b};

// A result with its unit and enough digits to tell it from the claimed limit, as the sentence gives one.
function reading(shows, value) {
  const holds = COMPARE[shows.op], limit = Number(shows.limit);
  let n = 4;
  if (holds && Number.isFinite(limit)) while (n < 12 && holds(Number(Number(value).toPrecision(n)), limit) !== holds(value, limit)) n++;
  return digits(value, n) + after(shows.unit);
}

// Everything the drawing needs from one answer, looked up once.
function read(shows) {
  const rows = Object.entries(shows.ranges ?? {}).filter(([, row]) => Array.isArray(row) && row.length === 3)
    .map(([name, [low, best, high]]) => ({name, low, best, high, unit: shows.units?.[name] ?? ""}));
  const best = Object.fromEntries(rows.map(row => [row.name, row.best]));
  const point = at => ({...best, ...at});
  // A start's box and case list their values in the order of the ranges. Answers saved before name each one.
  const names = Object.keys(shows.ranges ?? {});
  const named = values => Array.isArray(values) ? Object.fromEntries(names.map((name, k) => [name, values[k]])) : values;
  // unwritten: Z3 found the answer's own case, but no copy of it six digits can hold fails, so only the sentence names it.
  const starts = (shows.starts ?? []).map(start => ({center: point(start.at), share: start.share ?? 0, box: start.box ? named(start.box) : null,
    case: start.case ? {at: point(named(start.case.at)), value: start.case.value} : null, unwritten: start.unwritten === true}));
  const beyond = shows.beyond;  // Past the ends: the box proved on the way out from the best guess, and the case past it.
  if (beyond && (beyond.box || beyond.at)) {
    starts.push({center: {...best}, share: beyond.box ? beyond.share : 1, box: beyond.box ?? null,
      case: beyond.at ? {at: point(beyond.at), value: beyond.value, past: true} : null});
  }
  const cases = [], seen = new Map(), key = at => rows.map(({name}) => at[name]).join(" ");
  for (const start of starts) {
    if (!start.case) continue;
    const found = seen.get(key(start.case.at));
    if (found) start.case = found;
    else { seen.set(key(start.case.at), start.case); cases.push(start.case); }
  }
  return {rows, best, starts, cases};
}

// The ranges shrunk towards a point, or stretched past their ends, as Z3 drew them. A range above zero stays above zero.
function around(rows, center, share) {
  return Object.fromEntries(rows.map(({name, low, high}) => {
    const c = center[name], lo = c - share * (c - low), hi = c + share * (high - c);
    return [name, [low >= 0 ? Math.max(lo, 0) : lo, hi]];
  }));
}

// How far a point lies from a starting point, as a share of the way to the limits.
function reach(rows, point, center) {
  let far = 0;
  for (const {name, low, high} of rows) {
    const value = point[name], start = center[name];
    if (value === undefined || Math.abs(value - start) <= EPS * Math.max(1, Math.abs(start))) continue;
    const end = value > start ? high : low;
    far = Math.max(far, end === start ? Infinity : (value - start) / (end - start));
  }
  return far;
}

// The largest share around a point whose jaws lie inside one proved box. 0 where the box does not hold the point.
function room(rows, box, center) {
  let share = FAR;
  for (const {name, low, high} of rows) {
    const [lo, hi] = box[name] ?? [-Infinity, Infinity], c = center[name];
    if (c < lo - EPS || c > hi + EPS) return 0;
    if (c > low && !(low >= 0 && lo <= EPS)) share = Math.min(share, (c - lo) / (c - low));
    if (c < high) share = Math.min(share, (hi - c) / (high - c));
  }
  return Math.max(0, share);
}

// A band along one scale of the claim's thread, from lo to hi and half wide on each side, bending where the scale bends.
// A box one value wide on that scale is still drawn, two pixels long.
function band(chart, name, lo, hi, half) {
  let marks = [];
  for (let i = 0; i <= 24; i++) {
    const value = lo + (hi - lo) * i / 24, p = chart.at(name, value);
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) marks.push({p, t: chart.along(name, value)});
  }
  if (!marks.length) return "";
  const {p, t} = marks[0], end = marks.at(-1).p;
  if (Math.hypot(end.x - p.x, end.y - p.y) < 2) marks = [-1, 1].map(k => ({p: {x: p.x + k * t.x, y: p.y + k * t.y}, t}));
  const side = k => marks.map(({p, t}) => [p.x - k * t.y * half, p.y + k * t.x * half]);
  return "M" + [...side(1), ...side(-1).reverse()].map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L") + "Z";
}

const inside = (box, point) => Object.entries(box).every(([name, [lo, hi]]) => point[name] >= lo - EPS && point[name] <= hi + EPS);
const same = (rows, a, b) => rows.every(({name}) => Math.abs(a[name] - b[name]) <= EPS * Math.max(1, Math.abs(a[name])));

// One case in words, as the sentence names one: the quantities, then the result there.
function caseWords(shows, rows, found) {
  const parts = rows.slice(0, 4).map(({name, unit}) => `${label(name)} ${digits(found.at[name], 6)}${after(unit)}`);
  return `${parts.join(", ")}${rows.length > 4 ? ` and ${rows.length - 4} more` : ""}, where ${label(shows.result)} is ${reading(shows, found.value)}`;
}

// The number in the sentence the glyph goes under, and where it stands in the sentence: the share proved, the smallest
// change, or the result in its case.
const SHARE = /(moves less than )(\d+%)/, CHANGE = /()(-?\d[\d,]*(?:\.\d+)?) in place of/, VALUE = /(, where [^.]*? is )(-?\d[\d,]*(?:\.\d+)?)/;
function token(check, shows) {
  const says = String(check?.details?.says ?? "");
  for (const pattern of shows.kind === "statements" ? [CHANGE, VALUE] : [SHARE, VALUE, CHANGE]) {
    const found = pattern.exec(says);
    if (found) return {says, text: found[2], at: found.index + found[1].length};
  }
  return null;
}

// Put the glyph under that number, in the sentence's own words: the words stay as they are.
function wrap(sentence, found, mark) {
  if (!found || typeof document.createTreeWalker !== "function") return false;
  const walk = document.createTreeWalker(sentence, NodeFilter.SHOW_TEXT), nodes = [];
  let full = "";
  for (let node = walk.nextNode(); node; node = walk.nextNode()) { nodes.push([node, full.length]); full += node.data; }
  const from = full.indexOf(found.says), start = from + found.at, end = start + found.text.length;
  if (from < 0 || full.slice(start, end) !== found.text) return false;
  const hit = nodes.find(([node, offset]) => offset <= start && end <= offset + node.data.length);
  if (!hit) return false;
  const rest = hit[0].splitText(start - hit[1]);
  rest.splitText(found.text.length);
  const holder = el("span", "z3-number");
  rest.replaceWith(holder);
  holder.append(rest, mark);
  return true;
}

// Ten pixels: your ranges as one line with your best guess in the middle, the share Z3 proved around it hatched, and a
// stroke as far out as the nearest exception it found. For statements, one square each: pink where it is part of the
// clash, ink where the answer rests on it.
export function glyph(sentence, check) {
  const shows = shown(check);
  if (!sentence || !shows) return null;
  const svg = draw("svg", {class: "z3-glyph", width: 36, height: 10, viewBox: "0 0 36 10", "aria-hidden": "true", focusable: "false"});
  const {rows, best, starts, cases} = read(shows);
  if (shows.kind === "proof" && rows.length && starts.length) {
    const id = `z3-g${++made}`;
    const pattern = draw("pattern", {id, width: 2.6, height: 2.6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"},
      draw("defs", {}, svg));
    draw("line", {x1: 0, y1: 0, x2: 0, y2: 2.6, class: "z3-g-hatch"}, pattern);
    const out = share => 14 * Math.min(share, 17 / 14);  // How far from the middle a share lies: 14 px to the ends.
    const proved = Math.max(0, ...starts.filter(start => same(rows, start.center, best)).map(start => start.share));
    draw("line", {x1: 4, y1: 9.3, x2: 32, y2: 9.3, class: "z3-g-track"}, svg);
    for (const end of [4, 32]) draw("line", {x1: end, y1: 7, x2: end, y2: 10, class: "z3-g-end"}, svg);
    if (proved > 0) draw("rect", {x: 18 - out(proved), y: 2, width: Math.max(1, 2 * out(proved)), height: 6.6, fill: `url(#${id})`, class: "z3-g-proved"}, svg);
    const nearest = cases.map(found => reach(rows, found.at, best)).filter(Number.isFinite).sort((a, b) => a - b)[0];
    if (nearest !== undefined) draw("line", {x1: 18 + out(nearest), y1: 0.5, x2: 18 + out(nearest), y2: 9.5, class: "z3-g-case"}, svg);
  } else {
    const clash = new Set((shows.clash ?? []).map(item => item.words).filter(Boolean));
    const rests = new Set([...(shows.said ?? []), ...(shows.needs ?? [])]);
    (shows.statements ?? []).slice(0, 7).forEach((row, i) =>
      draw("rect", {x: 1 + i * 5, y: 3, width: 4, height: 4, rx: .6, class: clash.has(row.words) ? "z3-g-clash" : rests.has(row.words) ? "z3-g-rests" : "z3-g-other"}, svg));
  }
  if (!wrap(sentence, token(check, shows), svg)) sentence.append(" ", svg);
  return svg;
}

export function show(place, check, context = {}) {
  const shows = shown(check);
  if (!place || !shows) return null;
  const {rows, best, starts, cases} = read(shows);
  const proof = shows.kind === "proof" && rows.length > 0 && starts.length > 0;
  const all = shows.proved === "all";
  const domain = context.claim?.domain ?? {};
  const reachBest = cases.map(found => reach(rows, found.at, best)).filter(far => far <= FAR);
  const most = Math.min(FAR, Math.max(1, ...reachBest.map(far => far * 1.06)));
  const first = 1;  // The jaws first stand on your ranges, as the question asked.
  let state = null, walking = null, held = null;  // held: what a pull of the thread set, or null for the answer given.

  const root = el("div", "z3-form", undefined, place);
  root.dataset.kind = proof ? "proof" : "statements";
  const line = el("p", "z3-line", "", root);
  line.setAttribute("aria-live", "polite");

  // One track for each quantity: its range, the box Z3 proved around the point, hatched, the jaws, and the exception.
  // With one quantity, every box it proved from its other starting points is drawn too, lighter: on one line each is
  // exactly what was proved.
  const base = rows.map(row => {
    let lo = row.low, hi = row.high;
    const widest = around(rows, best, most)[row.name];
    for (const value of [widest[0], widest[1], ...cases.map(found => found.at[row.name]),
      ...starts.flatMap(start => start.box?.[row.name] ?? [])]) {
      if (Number.isFinite(value)) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
    }
    return [lo, hi];
  });
  let span = base;
  const scaled = center => rows.map(({name}, k) => {  // The scale stretches to keep a pulled world on it.
    const value = center[name], lo = Math.min(base[k][0], value), hi = Math.max(base[k][1], value), pad = (hi - lo) * 0.03 || 1;
    return [lo - pad, hi + pad];
  });
  const x = (k, value) => 100 * (Math.min(Math.max(value, span[k][0]), span[k][1]) - span[k][0]) / (span[k][1] - span[k][0]);
  const put = (node, k, lo, hi) => {
    node.style.left = `${x(k, lo)}%`;
    if (hi !== undefined) node.style.width = `${Math.max(0, x(k, hi) - x(k, lo))}%`;
  };
  const boxes = starts.filter(start => start.box).map(start => start.box);
  const tracks = el("div", "z3-tracks", undefined, proof ? root : undefined);
  const drawn = rows.slice(0, 6).map((row, k) => {
    const item = el("div", "z3-track", undefined, tracks);
    const head = el("p", "z3-name", "", item);
    const bar = el("div", "z3-bar", undefined, item);
    bar.setAttribute("aria-hidden", "true");
    const range = el("span", "z3-range", undefined, bar);
    const elsewhere = rows.length === 1 ? boxes.map(() => el("span", "z3-proved z3-elsewhere", undefined, bar)) : [];
    const proved = el("span", "z3-proved", undefined, bar);
    const asked = el("span", "z3-asked", undefined, bar);
    const bestMark = el("span", "z3-best", undefined, bar);
    const here = el("span", "z3-here", undefined, bar);
    const exception = el("span", "z3-exception", undefined, bar);
    const walls = (shows.rests ?? []).filter(wall => wall.name === row.name && (wall.side === "low" || wall.side === "high"))
      .map(wall => [wall.side, el("span", `z3-rests z3-rests-${wall.side}`, undefined, bar)]);
    const ends = el("p", "z3-ends", undefined, item);
    ends.setAttribute("aria-hidden", "true");
    const low = el("span", "", `${digits(row.low, 6)}`, ends), high = el("span", "", `${digits(row.high, 6)}${after(row.unit)}`, ends);
    return {row, k, head, range, elsewhere, proved, asked, bestMark, here, exception, walls, low, high};
  });
  if (rows.length > drawn.length) el("p", "z3-note", `and ${rows.length - drawn.length} more quantities, not drawn`, tracks);

  // The jaws: how far around the point to look, as a share of the way to the limits.
  const jaws = el("label", "z3-jaws", undefined, proof ? root : undefined);
  el("span", "z3-jaws-words", "How far to look", jaws);
  const slider = el("input", "z3-slider", undefined, jaws);
  Object.assign(slider, {type: "range", min: "0", max: String(Math.ceil(most * 100)), step: "1", value: String(first * 100)});
  slider.setAttribute("aria-label", "How far to look around the point, as a share of the way to its limits");
  const share = el("span", "z3-jaws-share", "", jaws);
  slider.addEventListener("input", () => { stop(); state = {...state, asked: Number(slider.value) / 100}; paint(); });

  // What was said and the rules in force, from code beside the model. Press one to read what giving it up does.
  const key = item => item.words ?? `${item.name} ${item.side}`;
  const wall = item => {
    const row = rows.find(r => r.name === item.name);
    return row ? `${label(item.name)} ${item.side === "low" ? "at least" : "at most"} ${digits(row[item.side], 6)}${after(row.unit)}` : label(item.name);
  };
  const named = item => item.words ? quote(item.words) : wall(item);
  const clash = shows.clash ?? [], inClash = new Set(clash.map(key));
  const needs = shows.needs ?? [], rests = new Set([...(shows.said ?? []), ...needs]);
  const statements = (shows.statements ?? []).filter(row => typeof row?.words === "string");
  const list = el("div", "z3-statements", undefined, statements.length ? root : undefined);
  list.setAttribute("role", "group");
  list.setAttribute("aria-label", "What was said and the rules in force");
  const buttons = statements.map(item => {
    const button = el("button", "z3-statement", undefined, list);
    button.type = "button";
    button.dataset.kind = item.kind === "rule" ? "rule" : "said";
    button.setAttribute("aria-pressed", "false");
    el("span", "z3-kind", item.kind === "rule" ? "rule" : "said", button);
    el("span", "z3-words", quote(item.words), button);
    if (inClash.has(item.words)) button.classList.add("z3-in-clash");
    if (rests.has(item.words)) button.classList.add("z3-rested");
    button.addEventListener("click", () => { stop(); state = {...state, pressed: state.pressed === item ? null : item}; paint(); });
    return [item, button];
  });

  if (!proof && !buttons.length) {  // Nothing proved and no statements: the sentence says it all.
    root.remove();
    return null;
  }
  const note = el("p", "z3-note", "", root);
  let threaded = false;  // Whether the claim's thread carries the form's mark.
  const explained = () => proof ? `Hatched: proved by Z3${drawn.some(track => track.elsewhere.length) ? "; lighter, proved from its other starting points" : ""}. ` +
    "Dashed: how far you look. The pink stroke: the nearest case it found where the claim fails." +
    (threaded ? " The thread above marks the same for the world on show: the box proved that holds it, hatched, and the nearest failing case, in pink." : "") +
    (statements.length ? " Press a statement to read what it does." : "")
    : statements.length ? (clash.length || all ? "Press a statement to read what giving it up does." : "Press a statement to read what it does.") : "";
  const back = el("button", "z3-back", "Back to the answer given", root);
  back.type = "button";
  back.addEventListener("click", () => { stop(); held = null; state = start(); paint(); });

  function start() { return {center: {...best}, asked: first, pressed: null, away: []}; }
  const outside = center => rows.some(({name, low, high}) => center[name] < low - EPS || center[name] > high + EPS);

  // The share Z3 proved around a point: its own where it started from this very point, or else the largest share whose
  // jaws lie inside one box it proved.
  function proven(center) {
    let most = 0;
    for (const start of starts) {
      if (same(rows, start.center, center)) most = Math.max(most, start.share);
      if (start.box) most = Math.max(most, room(rows, start.box, center));
    }
    return most;
  }

  // The nearest exception Z3 found within the jaws around a point. One it found from this very point comes first. None
  // lies inside what Z3 proved around the point: where six digits put one there, as where a range shrinks to one value
  // in six digits, they cannot place it, so it is left out.
  function nearest(center, share) {
    let found = null, far = Infinity;
    const proved = proven(center);
    for (const start of starts) {
      if (!start.case || !same(rows, start.center, center)) continue;
      const own = reach(rows, start.case.at, center);
      if (own <= share + EPS && own < far && own >= proved - EPS) { found = start.case; far = own; }
    }
    if (found) return {found, far};
    for (const item of cases) {
      const there = reach(rows, item.at, center);
      if (there <= share + EPS && there < far - EPS && there >= proved - EPS) { found = item; far = there; }
    }
    return found ? {found, far} : null;
  }

  // What the line says for one state of the form. It only looks up what Z3 handed over.
  function say({center, asked, pressed, away}) {
    if (away.length) {
      return `Z3 worked with ${listed(away.map(([name, , fixed]) => fixed === undefined ? `${label(name)} as the claim has it` :
        `${label(name)} ${digits(fixed, 6)}`))}, so it has nothing for ${listed(away.map(([name, value]) => `${label(name)} ${typeof value === "number" ? digits(value, 6) : value}`))}.`;
    }
    if (!proof || pressed) return told(pressed);
    const where = same(rows, center, best) ? "" : " around these values";
    if (outside(center)) {
      if (starts.some(start => start.box && inside(start.box, center))) return "Proved: no exception here, past the ends of your ranges.";
      const past = cases.find(item => item.past);
      return "These values lie past the ends of your ranges, past what Z3 proved." + (past
        ? ` The first exception it found past them, going out from your best guess, is ${caseWords(shows, rows, past)}.`
        : " It found no exception out there either.");
    }
    const proved = proven(center), hit = nearest(center, asked);
    if (hit && hit.far <= EPS && proved <= EPS) return `It fails right here: ${caseWords(shows, rows, hit.found)}.`;
    const upTo = proved >= 1 && !where ? (proved > 1 + EPS ? `inside your ranges, nor ${percent(proved - 1)} further out` : "anywhere inside your ranges")
      : `while each quantity moves less than ${percent(proved)} of the way to its limits${where}`;
    if (proved <= EPS && !hit && asked <= EPS) return `Z3 proved nothing${where || " here"}.`;
    if (asked <= proved + EPS || (!hit && percent(asked) === percent(proved))) return `Proved: no exception ${upTo}.`;
    if (hit) {
      const past = hit.found.past ? "past your ranges" : `${percent(hit.far)} of the way out`;
      return (proved > 0 ? `Proved: no exception ${upTo}. Past that, the` : `Z3 proved nothing${where || " here"}. The`) +
        ` nearest exception it found is ${caseWords(shows, rows, hit.found)}, ${past}.`;
    }
    const head = proved > 0 ? `Proved: no exception ${upTo}.` : `Z3 proved nothing${where || " here"}.`;
    // Where Z3 found the answer's own case but no six-digit copy of it fails, only the sentence names it. The line then
    // never says that Z3 found no exception.
    const unwritten = starts.find(start => start.unwritten);
    if (unwritten && same(rows, unwritten.center, center)) {
      return `${head} ${proved > 0 ? "Past that, Z3" : "Z3"} found an exception that six digits cannot hold. The sentence names it.`;
    }
    if (unwritten) {
      return `${head} Out to ${percent(asked)} it proved nothing more. Z3 found an exception that six digits cannot hold, which the sentence names.`;
    }
    return `${head} Out to ${percent(asked)} it neither proved anything more nor found an exception.`;
  }

  // For statements: the clash, what the answer rests on, and what giving one up does.
  function told(pressed) {
    const proved = shows.kind === "proof", freed = proved ? "lets it fail" : shows.claimed ? "lets the claim stand" : "frees the rest";
    const given = needs.length ? `, given that ${listed(needs.map(quote))}` : "";
    if (!pressed) {
      if (clash.length) return shows.claimed ? `The claim cannot stand with ${listed(clash.map(named))}${given}.` :
        `These cannot all stand together: ${listed(clash.map(named))}${given}.`;
      if (proved && all && (shows.said ?? []).length) return `No case that fits what was said fails. It rests on ${listed(shows.said.map(quote))}${given}.`;
      return String(check.details?.says ?? "").split(/(?<=\.) /)[0];
    }
    const words = pressed.words, ways = (shows.frees ?? []).filter(row => row.give?.some(item => key(item) === words));
    const alone = ways.find(row => row.give.length === 1), pair = ways.find(row => row.give.length === 2);
    if (proved && !all) return `The case Z3 found keeps to ${quote(words)}.`;
    if (pressed.kind === "rule") {
      return `${quote(words)} is a rule in force. ` + (proved ? (rests.has(words) ? "The answer rests on it." : "The answer holds without it.")
        : "Z3 gives up only what was said, never a rule.");
    }
    if (alone && alone.new !== undefined) return `With ${digits(alone.new, 6)} in place of ${digits(alone.old, 6)}, ${quote(words)} ${freed}.`;
    if (alone) return `Giving up ${quote(words)} ${freed}.`;
    if (pair) return `Giving up ${quote(words)} together with ${named(pair.give.find(item => key(item) !== words))} ${freed}.`;
    if (proved) return rests.has(words) ? `The answer rests on ${quote(words)}.` : `The answer holds without ${quote(words)}.`;
    return inClash.has(words) ? `Giving up ${quote(words)} alone does not free the rest.` : `${quote(words)} is not part of this clash.`;
  }

  function paint() {
    const {center, asked, pressed, away} = state;
    const outer = outside(center), proved = proof && !outer ? proven(center) : 0;
    const hit = proof && !outer && !away.length ? nearest(center, asked) : null;
    const past = proof && outer ? cases.find(item => item.past) : null;
    // Past the ends: the box that holds these values, if one does, or else the widest Z3 proved around your best guess.
    const holder = proof && outer ? starts.find(start => start.box && inside(start.box, center)) ??
      starts.filter(start => start.box && same(rows, start.center, best)).sort((a, b) => b.share - a.share)[0] : null;
    const holds = !!holder && inside(holder.box, center);
    span = scaled(center);
    slider.max = String(Math.max(Math.ceil(most * 100), Math.ceil(asked * 100)));
    slider.value = String(Math.round(asked * 100));
    share.textContent = percent(asked);
    slider.disabled = outer || away.length > 0;
    for (const {row, k, head, range, elsewhere, proved: box, asked: jaws, bestMark, here, exception, walls, low, high} of drawn) {
      const value = center[row.name];
      head.textContent = `${label(row.name)} ${digits(value, 6)}${after(row.unit)}`;
      put(range, k, row.low, row.high);
      put(low, k, row.low);
      put(high, k, row.high);
      for (const [side, node] of walls) put(node, k, row[side]);
      elsewhere.forEach((node, i) => { put(node, k, ...boxes[i][row.name]); node.hidden = away.length > 0; });
      const [lo, hi] = holder ? holder.box[row.name] : around(rows, center, proved)[row.name];
      put(box, k, lo, hi);
      box.hidden = away.length > 0 || (!holder && !(proved > 0));
      put(jaws, k, ...around(rows, center, asked)[row.name]);
      jaws.hidden = outer || away.length > 0;
      put(bestMark, k, row.best);
      put(here, k, value);
      const mark = (hit?.found ?? (holds ? null : past))?.at?.[row.name];
      exception.hidden = mark === undefined || away.length > 0;
      if (mark !== undefined) put(exception, k, mark);
    }
    line.textContent = say(state);
    root.dataset.found = (hit && (asked > proved + EPS || hit.far <= EPS)) || (past && !holds) ? "exception" : "none";
    root.dataset.away = away.length ? "true" : "false";
    note.textContent = explained();
    for (const [item, button] of buttons) button.setAttribute("aria-pressed", String(pressed === item));
    const moved = !same(rows, center, best) || Math.abs(asked - first) > EPS || !!pressed || away.length > 0;
    root.classList.toggle("z3-moved", moved);
    back.hidden = !moved;
  }

  // The line keeps the height of its longest answer, so the drawing below it does not jump.
  function steady() {
    const kept = line.textContent, texts = new Set([kept, say(start())]);
    if (proof) for (const asked of [0, proven(best), most]) texts.add(say({...start(), asked}));
    for (const [item] of buttons) texts.add(say({...start(), pressed: item}));
    line.style.minHeight = "";
    let tallest = 0;
    for (const text of [...texts].sort((a, b) => b.length - a.length).slice(0, 8)) {
      line.textContent = text;
      tallest = Math.max(tallest, line.getBoundingClientRect?.().height || 0);
    }
    line.textContent = kept;
    line.style.minHeight = tallest ? `${Math.ceil(tallest)}px` : "";
  }
  let width = 0;
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => { if (root.clientWidth !== width) { width = root.clientWidth; steady(); } }).observe(root);
  }

  function stop() {
    if (walking) { clearTimeout(walking); walking = null; root.classList.remove("z3-walking"); }
  }

  // Its own move, once: the jaws open through what is proved, on to the nearest exception Z3 found past it, and settle
  // back on your ranges. For statements: each one the answer turns on, pressed in turn. Where the thread was pulled
  // before the sentence is read, the move plays around that world and settles back on its answer, and a world Z3 has
  // nothing for does not move at all.
  function move() {
    stop();
    if (!motionOK()) return;  // Asked for less motion: the finished drawing is already there.
    const base = held ?? start();
    if (base.away.length || outside(base.center)) return;
    const path = [];
    if (proof) {
      const proved = proven(base.center), hit = held ? null : nearest(best, most);
      const end = held ? Math.max(base.asked, proved) : hit && hit.far > proved ? Math.min(most, hit.far) : Math.max(first, proved);
      for (let k = 1; k <= 12; k++) path.push({...base, asked: proved * k / 12});
      for (let k = 1; k <= 8; k++) path.push({...base, asked: proved + (end - proved) * k / 8});
      for (let k = 0; k < 14; k++) path.push(path.at(-1));
    } else {
      for (const [item] of buttons) if (inClash.has(item.words) || rests.has(item.words)) for (let k = 0; k < 13; k++) path.push({...base, pressed: item});
    }
    if (!path.length) return;
    path.push(base);
    root.classList.add("z3-walking");
    let k = 0;
    const next = () => {
      state = path[k++];
      paint();
      walking = k < path.length ? setTimeout(next, 70) : (root.classList.remove("z3-walking"), null);
    };
    next();
  }

  // A pull of the claim's thread: quantities moved to another world, or null for the answer given. Past what is proved
  // the jaws stretch to the nearest exception Z3 found, and the line gives its numbers.
  function pull(world) {
    stop();
    state = start();
    if (world && typeof world === "object") {
      const center = {...best}, away = [];
      for (const [name, value] of Object.entries(world)) {
        const range = domain[name];
        if (name in best && proof) {
          if (typeof value === "number" && Number.isFinite(value)) center[name] = value;
        } else if (name in best || range) {
          const fixed = range && range.low === range.high ? range.low : undefined;
          if (fixed === undefined || fixed !== value) away.push([name, value, fixed]);
        }
      }
      state = {center, asked: first, pressed: null, away};
      // The claim's own world, pulled there, reads as the answer given.
      if (proof && !away.length && !outside(center) && !same(rows, center, best)) {
        const proved = proven(center), hit = nearest(center, FAR);
        state.asked = hit && hit.far > proved + EPS ? hit.far : Math.max(proved, hit?.far ?? 0);
      }
    }
    held = state.away.length || !same(rows, state.center, best) ? state : null;
    paint();
    return {asked: state.asked};
  }

  // The box Z3 proved that holds a point, the one with the most room around it, or null where none does.
  function holding(center) {
    let found = null, most = -1;
    for (const start of starts) {
      if (!start.box || !inside(start.box, center)) continue;
      const share = room(rows, start.box, center);
      if (share > most + EPS) { found = start.box; most = share; }
    }
    return found;
  }

  // Its mark on the claim's thread, drawn again on every pull: the box Z3 proved that holds the world on show, hatched
  // across each scale, and the nearest case it found where the claim fails, a pink stroke on each scale with that case's
  // own thread through them. Both are looked up as the line looks them up. A world Z3 did not work with gets no mark.
  function mark(layer, chart) {
    const names = (chart?.names ?? []).filter(name => Array.isArray(chart.ranges?.[name]));
    const known = new Set(rows.map(row => row.name)), center = {...best};
    for (const name of names) {
      const value = chart.world?.[name], own = chart.saved?.[name], [low, high] = chart.ranges[name];
      if (!Number.isFinite(value) || Math.abs(value - own) <= 1e-9 * (Math.abs(high - low) + Math.abs(own))) continue;
      if (!known.has(name)) return;
      center[name] = value;
    }
    if (outside(center)) return;
    if (!threaded) { threaded = true; note.textContent = explained(); }
    const box = holding(center), hit = nearest(center, 1), half = chart.small ? 4 : 5, across = chart.small ? 7 : 8;
    const ours = names.filter(name => known.has(name));
    // Only a case on the scales: one past the ends of the ranges lies off the thread.
    const off = ([name, value]) => {
      const [low, high] = chart.ranges[name], slack = 1e-6 * (high - low);
      return !(value >= low - slack && value <= high + slack);
    };
    const places = hit && !hit.found.past ? ours.map(name => [name, hit.found.at[name]]) : [];
    if (places.some(off)) places.length = 0;
    if (places.length && chart.result && chart.result === shows.result && Number.isFinite(hit.found.value)) places.push([chart.result, hit.found.value]);
    // The case's own thread, where Z3 gave a value for every scale on it.
    if (places.length && ours.length === names.length && (!chart.result || places.some(([name]) => name === chart.result))) {
      const d = chart.line(Object.fromEntries(places));
      if (d) draw("path", {d, class: "z3-thread-case"}, layer);
    }
    if (box) {
      const id = `z3-t${++made}`;
      const pattern = draw("pattern", {id, width: 4.5, height: 4.5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"},
        draw("defs", {}, layer));
      draw("line", {x1: 1, y1: 0, x2: 1, y2: 4.5, class: "z3-thread-hatch"}, pattern);
      for (const name of ours) {
        const [low, high] = chart.ranges[name], [a, b] = box[name] ?? [low, high], lo = Math.max(a, low), hi = Math.min(b, high);
        const d = lo <= hi ? band(chart, name, lo, hi, half) : "";
        if (d) draw("path", {d, fill: `url(#${id})`, class: "z3-thread-proved", "data-name": name, "data-low": lo, "data-high": hi}, layer);
      }
    }
    for (const [name, value] of places) {
      const p = chart.at(name, value);
      if (!p) continue;
      const t = chart.along(name, value), n = {x: -t.y * across, y: t.x * across};
      draw("line", {x1: (p.x - n.x).toFixed(1), y1: (p.y - n.y).toFixed(1), x2: (p.x + n.x).toFixed(1), y2: (p.y + n.y).toFixed(1),
        class: "z3-thread-at", "data-name": name, "data-value": value}, layer);
    }
  }

  state = start();
  paint();
  return proof ? {move, pull, mark} : {move, pull};
}
