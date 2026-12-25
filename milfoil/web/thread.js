// The thread: the figure of a claim's shared small model. It draws one possible world across a scale for each quantity
// and one for the result. Where a solver returned the claim's rule with the scales of an alignment chart, every true case
// is one straight line, so the line is the calculation itself. With three or more quantities the thread bends from scale
// to scale: it still shows one world, but no longer works it out. Without a rule the thread stops at the last quantity,
// because the page cannot say what that world gives.
//
//   The page may turn, look up, count, weigh and replay what a solver returned.
//   It may never search, prove, draw anything new or invent.
//
// It is the desk's what-if. The Assuming line, Keep, Reset and Ask are the rerun's own, so pulling the thread is a rerun
// that the page works out from the returned rule instead of asking the engine. Every pull passes to the forms drawn for
// the claim, and each form may put its own mark on the thread (milfoil/web/solvers/README.md, "The thread"). The figure
// inks only the mark of the solver whose sentence is being read. Its size, scales and place never change.
import {compare, isComparison, isTree, work} from "./rule.js";
import {compact, rerun} from "./rerun.js";

const NS = "http://www.w3.org/2000/svg";
const finite = Number.isFinite;
const words = name => name.replaceAll("_", " ");
// Whether an object the data gives has a name of its own. A quantity may be named as an object's own members are, such as
// toString or constructor, and a lookup by such a name must not find what every object has.
const owns = (object, name) => object != null && Object.hasOwn(object, name);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const f = v => (Math.round(v * 100) / 100).toString();
const near = (a, b, width) => Math.abs(a - b) <= 1e-9 * (Math.abs(width) + Math.abs(a) + Math.abs(b));

function svg(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  parent?.append(node);
  return node;
}

function nice(v) {
  const k = 10 ** Math.floor(Math.log10(v)), m = v / k;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * k;
}

// Whether the segment from p to q passes through a box {x0, x1, y0, y1}.
export function cuts(p, q, box) {
  let t0 = 0, t1 = 1;
  const dx = q.x - p.x, dy = q.y - p.y;
  for (const [step, room] of [[-dx, p.x - box.x0], [dx, box.x1 - p.x], [-dy, p.y - box.y0], [dy, box.y1 - p.y]]) {
    if (step === 0) { if (room < 0) return false; continue; }
    const t = room / step;
    if (step < 0) t0 = Math.max(t0, t); else t1 = Math.min(t1, t);
    if (t0 > t1) return false;
  }
  return true;
}

// A number with just enough digits for steps of this size.
export function shown(v, step) {
  const digits = clamp(Math.ceil(-Math.log10(step) - 1e-9), 0, 8);
  const text = Math.abs(v) >= 1e4 ? Math.round(v).toLocaleString("en") : (Math.round(v / step) * step).toFixed(digits);
  return /[1-9]/.test(text) ? text.replace("-", "−") : text.replace("-", "");
}

// The rule a check returned in details.shows.rule, if it is one the thread can draw for this claim.
export function ruleOf(checks, domain) {
  for (const check of checks ?? []) {
    const rule = check?.details?.shows?.rule;
    if (!rule || typeof rule !== "object" || typeof rule.result !== "string" || !Array.isArray(rule.names) || !rule.names.length) continue;
    const {result, names, gives, reach, scales, order} = rule;
    if (!names.every(name => typeof name === "string" && owns(domain, name) && domain[name].high > domain[name].low)) continue;
    if (!gives || typeof gives !== "object" || !Array.isArray(gives[result]) || !isTree(gives[result][0])) continue;
    if (!Object.entries(gives).every(([k, ways]) => (k === result || names.includes(k)) && Array.isArray(ways) && ways.every(t => isTree(t)))) continue;
    if (!Array.isArray(reach) || reach.length !== 2 || !reach.every(finite) || !(reach[0] < reach[1])) continue;
    if (rule.while && !(Array.isArray(rule.while) &&
      rule.while.every(c => Array.isArray(c) && c.length === 3 && isTree(c[0]) && isComparison(c[1]) && isTree(c[2])))) continue;
    const drawn = scales && Array.isArray(order) && order.length === names.length + 1 && new Set(order).size === order.length &&
      order.every(name => name === result || names.includes(name)) &&
      order.every(name => Array.isArray(scales[name]) && scales[name].length === 2 && scales[name].every(t => isTree(t)));
    return {...rule, fixed:rule.fixed ?? {}, scales:drawn ? scales : null, order:drawn ? order : null, solver:check.solver};
  }
  return null;
}

// Whether two pulls are the same: the same names with the same values, in whatever order the names come. The desk sends
// a pull back with its names in an order of its own, so a thread drawn from the canvas view holds them in that order.
const pullKey = pull => JSON.stringify(pull && Object.keys(pull).sort().map(name => [name, pull[name]]));
const samePull = (a, b) => pullKey(a ?? null) === pullKey(b ?? null);

// Whether the canvas view changed only to the claim's pull that this page settled itself, asked: what it settled into.
// The thread shows that world already, and has told the claim's forms, so the page need not be drawn again: its forms
// keep what the reader did in them, and the focus stays where it was. A view that came from elsewhere, or one a figure
// draws its choice from, still draws the page again. A view is a claim's when it names one, or is empty.
export function settledHere(was, now, asked) {
  const claimed = view => !view || typeof view === "object" && !Array.isArray(view) && (!Object.keys(view).length || "claim" in view);
  const text = view => JSON.stringify(view ?? {}, (_, v) => v && typeof v === "object" && !Array.isArray(v) ?
    Object.fromEntries(Object.entries(v).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)) : v);
  return asked != null && claimed(was) && claimed(now) && text(now) === text(asked);
}

// The views of what is inspected that a page settles into its canvas view itself: a claim's pull or its reset, a figure's
// case or rerun. The page sends one write at a time. A view asked for while one is in flight waits for it, the newest
// only, and goes next, so none is dropped and the view ends as the reader left it. Each view asked for is a token of its
// own, with the page it was asked on: a page drawn again since shows none of it. A view also belongs to what the page
// showed when it was asked, its inquiry, page and turn. The desk clears what is inspected wherever one of those changes,
// so a view still waiting when the page moves on never goes: it would land on whatever the page shows then.
export function settles() {
  let drawn = 0, flying = null, waiting = null, answering = null, at = null, unsaved = false;
  return {
    // A view asked for now. It goes at once, or waits where a write is in flight. thread is the claim's, for a claim's view.
    ask(inspect, thread = null, busy = false) {
      const asked = {inspect, thread, page:drawn, at};
      if (busy) {
        // A figure's view that waits, taken over by a view of something else, goes no more, though the page shows it. The
        // answer to the view that took its place is not the page's own, so the page is drawn from the canvas view. A claim's
        // thread taken over is put back instead (others).
        if (waiting) asked.over = waiting.over || !waiting.thread && (thread !== null || waiting.inspect?.element !== inspect?.element);
        waiting = asked;
      } else {
        // A view that goes at once takes the place of one still waiting, which would go after it.
        flying = asked;
        waiting = null;
      }
      return asked;
    },
    // Once the write in flight is done: the view that waited for it, which goes now, or null.
    next() {
      const asked = waiting;
      waiting = null;
      if (asked) flying = asked;
      return asked;
    },
    // What the canvas view holds once the views asked for have gone, now being what it holds now.
    will(now) { return (waiting ?? flying)?.inspect ?? now; },
    // The answer about to be drawn: to one of these views, or to another write (null).
    answer(asked) { answering = asked; },
    // That answer is drawn, or its write failed.
    done(asked) {
      if (answering === asked) answering = null;
      if (asked && flying === asked) flying = null;
    },
    // Whether the answer drawn is the page's own claim view, on show already, so the page is not drawn again: the answer to
    // a claim's view asked for on this page, or to any claim's view while a newer claim's view of this page waits. The page
    // shows that one already, and it goes next.
    own(was, now) {
      if (!answering || answering.over) return false;
      const ahead = waiting?.thread && waiting.page === drawn;
      return settledHere(was, now, ahead ? now : answering.page === drawn ? answering.inspect : null);
    },
    // Once the page's own claim view is drawn, each other claim's thread is put back: the canvas view no longer keeps its
    // pull. A thread whose own view waits to go is left as it is, since that view takes the canvas view's place next.
    others(threads, now) {
      for (const {ours, thread} of threads) if (!ours(now) && waiting?.thread !== thread) thread.reset();
    },
    // A view the server refused because the inquiry changed goes again only while it is the newest asked for, and the page
    // it was asked on is still the one drawn. Where the page was drawn anew for something else, as a Keep from elsewhere,
    // it goes again on the same inquiry, page and turn while the canvas view is as it was when it went (untouched).
    again(asked, untouched = false) { return flying === asked && !waiting && (asked.page === drawn || untouched && asked.at === at); },
    // A view of the page's own that the server did not save, as the page shows it: the page is drawn again from the canvas
    // view once the inquiry is read again.
    fail(asked) { if (asked && asked.page === drawn) unsaved = true; },
    // Whether the page shows a view the server did not save, asked as the page is about to be drawn.
    lost() { const was = unsaved; unsaved = false; return was; },
    // The page is drawn again: what it showed is gone.
    redrawn() { drawn++; unsaved = false; },
    // What the page shows now, as one key of its inquiry, page and turn. A view waiting that was asked while the page
    // showed something else does not belong to it, and never goes.
    shows(where) {
      if (waiting && waiting.at !== where) waiting = null;
      at = where;
    },
    // A write that waits for the one in flight, as a Keep, with the view of the page it was asked on: what it sends once
    // its turn comes. Where the page shows something else by then, it goes without that view, which would land there or
    // be refused, and the rest of it still goes.
    later(data) {
      const asked = at;
      return () => asked === at ? data : Object.fromEntries(Object.entries(data).filter(([key]) => key !== "layout"));
    },
  };
}

// The claim's world: what each quantity is, and what the rule says the result is there.
function worlds(rule, domain, names) {
  const saved = Object.fromEntries(names.map(name => [name, domain[name].best ?? (domain[name].low + domain[name].high) / 2]));
  const applies = values => (rule.while ?? []).every(([left, op, right]) => compare(work(left, values), op, work(right, values)));
  const result = values => {
    if (!rule) return NaN;
    const all = {...rule.fixed, ...values};
    return applies(all) ? work(rule.gives[rule.result][0], all) : NaN;
  };
  // The value of one quantity that gives this result with the others held, from the rule turned, if it has one there.
  function turn(name, target, values) {
    const ways = rule && owns(rule.gives, name) ? rule.gives[name] : null;
    if (!ways) return null;
    const {low, high} = domain[name], width = high - low;
    let best = null;
    for (const way of ways) {
      const v = work(way, {...rule.fixed, ...values, [rule.result]:target});
      if (!finite(v) || v < low - 1e-9 * width || v > high + 1e-9 * width) continue;
      const back = result({...values, [name]:v});
      if (!finite(back) || Math.abs(back - target) > 1e-6 * (Math.abs(target) + rule.reach[1] - rule.reach[0])) continue;
      if (best === null || Math.abs(v - values[name]) < Math.abs(best - values[name])) best = v;
    }
    return best === null ? null : clamp(best, low, high);
  }
  return {saved, result, turn};
}

/*
 * drawThread({holder, context, forms, add, button, icon, ask, kept, keep, unkeep, saved, settle})
 *   holder    where the figure goes
 *   context   {claim, checks, model}: the claim, its checks, and the small model it was asked with
 *   forms     the living forms, for their marks and to pass each pull on
 *   saved     {name: value}, a pull kept in the canvas view, to draw again
 *   settle    settle(fixed or null), keeps the pull in the canvas view once the reader lets go
 *   kept      pulls kept on the turn, each {name: value}, with keep(fixed) and unkeep(entry) to change them
 *   ask       ask(text), drafts a question about the pull
 * Returns {node, refresh(), reset(), flush(), dispose()}.
 */
export function drawThread({holder, context, forms = null, add, button, icon, ask = null, kept = [], keep = null, unkeep = null,
                        saved = null, settle = null, key = ""}) {
  const {claim, checks, model} = context;
  // Only a claim asked with the shared small model has a thread. A solver's own binding has its own form.
  if (!claim || !model || typeof model !== "object") return null;
  const domain = claim.domain ?? {};
  const rule = ruleOf(checks, domain);
  const names = rule ? rule.names : Object.keys(domain).filter(name => domain[name].high > domain[name].low);
  if (!names.length) return null;
  const units = claim.units ?? {};
  const unitOf = name => owns(units, name) ? units[name] : "";
  const result = rule?.result ?? null;
  const {saved: best, result: resultAt, turn} = worlds(rule, domain, names);
  const start = {...best, ...(result ? {[result]:resultAt(best)} : {})};
  if (result && !finite(start[result])) return null;
  const limit = Array.isArray(model?.claim) && model.claim.length === 2 && finite(model.claim[1]) ? {op:model.claim[0], at:model.claim[1]} : null;
  const ranges = Object.fromEntries([...names.map(name => [name, [domain[name].low, domain[name].high]]),
    ...(result ? [[result, rule.reach]] : [])]);
  const order = rule?.order ?? [...names, ...(result ? [result] : [])];
  const straight = !!rule?.scales;
  // Pulling the result holds the scale at the far end and moves the next one the rule can be turned to give, as a line
  // turned about its far end crosses it.
  const movers = order.filter(name => name !== result && rule && owns(rule.gives, name)).reverse();
  if (order[0] !== result && movers.length > 1) movers.push(movers.splice(movers.indexOf(order[0]), 1)[0]);
  const label = name => words(name) + (name === result && rule.occasions > 1 ? " each time" : "");
  const step = name => nice((ranges[name][1] - ranges[name][0]) / 100);
  // A value as the Assuming line says it.
  const say = (name, v) => compact(v, {scale:1, offset:0, unit:unitOf(name)});

  const figure = document.createElement("figure");
  figure.className = "thread";
  figure.dataset.element = key;
  holder.append(figure);
  const head = document.createElement("div");
  head.className = "thread-head";
  figure.append(head);
  const frame = document.createElement("div");
  frame.className = "thread-frame";
  figure.append(frame);
  const chart = svg("svg", {class:"thread-chart", role:"img"}, frame);
  const layer = name => svg("g", {class:"thread-" + name}, chart);
  const L = {scales:layer("scales"), limit:layer("limit"), was:layer("was"), marks:layer("marks"), line:layer("line"),
             labels:layer("labels"), knobs:layer("knobs")};
  const note = document.createElement("p");
  note.className = "thread-note";
  figure.append(note);

  // ---------------------------------------------------------------- Where each value lies

  // On the unit square: a solver's scales where it placed them, or evenly spaced upright scales.
  const unit = Object.fromEntries(order.map((name, i) => {
    const [lo, hi] = ranges[name];
    if (straight) {
      const [x, y] = rule.scales[name];
      return [name, v => ({x:work(x, {[name]:v}), y:work(y, {[name]:v})})];
    }
    const at = order.length > 1 ? i / (order.length - 1) : 0;
    return [name, v => ({x:at, y:(v - lo) / (hi - lo)})];
  }));
  // Each scale traced along its range, for the frame and for finding the value under a pointer.
  const traced = Object.fromEntries(order.map(name => {
    const [lo, hi] = ranges[name];
    return [name, Array.from({length:241}, (_, i) => { const v = lo + (hi - lo) * i / 240; return {v, ...unit[name](v)}; })
      .filter(p => finite(p.x) && finite(p.y))];
  }));
  // A scale with fewer than two places to draw draws no thread, and leaves nothing in the claim's item.
  if (order.some(name => traced[name].length < 2)) {
    figure.remove();
    return null;
  }
  let box = null, G = null;
  function frameBox() {
    const all = order.flatMap(name => traced[name]);
    const xs = all.map(p => p.x), ys = all.map(p => p.y);
    box = {x0:Math.min(...xs), x1:Math.max(...xs), y0:Math.min(...ys), y1:Math.max(...ys)};
    if (box.x1 - box.x0 < 1e-9) box.x1 = box.x0 + 1;
    if (box.y1 - box.y0 < 1e-9) box.y1 = box.y0 + 1;
  }
  frameBox();
  const px = p => ({x:G.left + (p.x - box.x0) / (box.x1 - box.x0) * (G.right - G.left),
                    y:G.bottom - (p.y - box.y0) / (box.y1 - box.y0) * (G.bottom - G.top)});
  // A form asks by name, so a name the thread has no scale for finds none.
  const at = (name, v) => {
    if (!owns(unit, name) || !finite(v)) return null;
    const p = unit[name](v);
    return finite(p.x) && finite(p.y) ? px(p) : null;
  };
  // The way along a scale at a value, on the page, as a unit step.
  function along(name, v) {
    if (!owns(ranges, name)) return {x:0, y:-1};
    const [lo, hi] = ranges[name], d = (hi - lo) / 2000;
    const p = at(name, clamp(v - d, lo, hi)), q = at(name, clamp(v + d, lo, hi));
    if (!p || !q) return {x:0, y:-1};
    const len = Math.hypot(q.x - p.x, q.y - p.y) || 1;
    return {x:(q.x - p.x) / len, y:(q.y - p.y) / len};
  }
  // The value of a scale nearest a point on the page, as a pointer finds it.
  function under(name, x, y) {
    let found = null, least = Infinity;
    for (const p of traced[name]) {
      const q = px(p), d = (q.x - x) ** 2 + (q.y - y) ** 2;
      if (d < least) { least = d; found = p.v; }
    }
    return found;
  }

  // ---------------------------------------------------------------- One world in the reader's hand

  const values = () => scene.values();
  let world = {...start}, pulled = null, pulledFor = "";
  // The world for the givens the reader moved. Pulling the result runs the rule backwards on one quantity.
  function complete(fixed, last) {
    const now = {...best};
    for (const name of names) if (owns(fixed, name)) now[name] = clamp(fixed[name], ...ranges[name]);
    if (!result) return now;
    if (last === result && owns(fixed, result)) {
      const target = fixed[result];
      let moved = false;
      for (const name of movers) {
        const v = turn(name, target, now);
        if (v !== null) { now[name] = v; moved = true; break; }
      }
      // Out of reach inside the ranges: the mover goes as far as its range lets it, toward the result asked for.
      if (!moved && movers.length) {
        const name = movers[0], ends = ranges[name].map(v => ({v, r:resultAt({...now, [name]:v})})).filter(e => finite(e.r));
        if (ends.length) now[name] = ends.reduce((a, b) => Math.abs(a.r - target) <= Math.abs(b.r - target) ? a : b).v;
      }
    }
    return {...now, [result]:resultAt(now)};
  }
  // What differs from the claim, as forms are told: null when nothing does.
  function moved(w) {
    const out = {};
    for (const name of order) {
      if (finite(w[name]) && finite(start[name]) && !near(w[name], start[name], ranges[name][1] - ranges[name][0])) out[name] = w[name];
      else if (name === result && !finite(w[name])) out[name] = null;
    }
    for (const name of Object.keys(out)) if (out[name] === null) delete out[name];
    return Object.keys(out).length ? out : null;
  }

  const givens = order.filter(name => name !== result || movers.length).map(name => ({
    key:name, label:label(name), value:start[name], step:step(name), min:ranges[name][0], max:ranges[name][1],
    shown:{scale:1, offset:0, unit:unitOf(name)}, unit:unitOf(name)}));
  let last = null, before = {};
  const parts = [];
  // The givens the reader has moved, as they settle into the canvas view, or null for the claim's own world.
  const fixedNow = () => parts.reduce((so, hooks) => ({...so, ...hooks.kept?.()}), {}).fixed ?? null;
  const scene = {
    values:() => ({}),
    add(nodes, hooks) { parts.push(hooks); head.append(...nodes); },
    paint() { draw(); for (const hooks of parts) hooks.after?.(figure); },
    later(delay = 900) {
      clearTimeout(scene.timer);
      scene.timer = setTimeout(() => {
        if (!figure.isConnected) return;
        if (pressed || parts.some(hooks => hooks.busy?.())) return scene.later(150);
        const now = fixedNow();
        if (!samePull(now, saved)) { saved = now; settle?.(now); }
      }, delay);
    },
    commit() { scene.later(0); },
  };
  const handle = rerun({
    key:"thread:" + key, stage:scene, givens, drawing:{rerun:saved ? {fixed:saved} : null}, saved:{}, purpose:claim.statement, title:"",
    add, button, icon, ask, kept, keep, unkeep, quiet:result ? [result] : [],
    words:{label:"Pulled", was:"was", hint:result ? "Drag a value or an end of the thread, or select a value to type one" :
      "Drag a value, or select it to type one"},
    question:(changed, now, from) => "I pulled the thread of “" + claim.statement.replace(/[\s.]+$/, "") + "” to " +
      changed.map(g => g.label + " " + say(g.key, now[g.key])).join(", ") + " instead of " +
      changed.map(g => say(g.key, from[g.key])).join(", ") + ". " + said() + " What does this change?",
    post:async asked => {
      const fixed = asked.fixed ?? {};
      last = Object.keys(fixed).find(k => !owns(before, k) || !near(fixed[k], before[k], 0)) ?? last;
      before = {...fixed};
      const w = complete(fixed, last);
      pulled = w;
      pulledFor = JSON.stringify(fixed);
      return {ok:true, values:Object.fromEntries(givens.map(g => [g.key, w[g.key]]).filter(([, v]) => finite(v)))};
    }});
  scene.values = handle.values;

  // The world on show: the claim's, a pull the page worked out, or a kept one drawn again.
  function current() {
    const fixed = fixedNow();
    if (!fixed) return {...start};
    if (pulled && pulledFor === JSON.stringify(fixed)) return pulled;
    before = {...fixed};
    return complete(fixed, result && owns(fixed, result) && !names.some(name => owns(fixed, name)) ? result : null);
  }
  function said() {
    if (!result) return "No rule was worked out for this claim.";
    const r = world[result];
    if (!finite(r)) return "The formula does not apply there.";
    return "There " + words(result) + " is " + say(result, r) + (limit ? ", so the claim " + (compare(r, limit.op, limit.at) ? "holds" : "fails") : "") + ".";
  }

  // ---------------------------------------------------------------- Drawing it

  let size = 0;
  function layout() {
    const width = frame.clientWidth || 640, small = width < 520;
    const height = small ? 220 : 264;
    const first = order[0], lastName = order.at(-1);
    G = {width, height, small, top:small ? 40 : 46, bottom:height - (small ? 16 : 18),
         left:small ? 38 : 50, right:width - (small ? 44 : 58), gap:small ? 21 : 25};
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.setAttribute("width", width);
    chart.setAttribute("height", height);
    size = width;
    drawScales(first, lastName);
  }

  // Labels at round values, coarse steps first. Each finer step divides the one before, and goes in between two labels
  // everywhere or nowhere, so a plain scale reads evenly and a stretched one grows finer only where it has room, as 0.9,
  // 1, 1.5, 2, 5, 10. The claim's limit has its own label, and no other stands on it.
  function ticks(name) {
    const [lo, hi] = ranges[name], span = hi - lo;
    const far = (p, q, gap) => !p || !q || Math.hypot(p.x - q.x, p.y - q.y) >= gap;
    const apart = (a, b) => !a.p || !b.p || Math.abs(a.p.x - b.p.x) >= (a.text.length + b.text.length) * 3.5 + 5 ||
      Math.abs(a.p.y - b.p.y) >= 15;
    const inside = v => v >= lo - 1e-9 * span && v <= hi + 1e-9 * span;
    const stops = [];
    if (name === result && limit && limit.at > lo && limit.at < hi && at(name, limit.at)) {
      stops.push({v:limit.at, p:at(name, limit.at), text:compact(limit.at, {scale:1, offset:0, unit:""})});
    }
    let step = 10 ** Math.floor(Math.log10(span));
    step *= 5 * step <= span ? 5 : 2 * step <= span ? 2 : 1;
    const steps = [step];
    while (steps.length < 12 && steps.at(-1) > span / 400) {
      const t = steps.at(-1), m = Math.round(t / 10 ** Math.floor(Math.log10(t) + 1e-9));
      steps.push(m === 1 ? t / 2 : t / m);
    }
    const labels = [];
    for (const t of steps) {
      const fresh = [];
      // Counted, not only compared: on a range very narrow for its size, i passes 2 to the 53rd, and i++ moves it no more.
      for (let i = Math.ceil(lo / t - 1e-9), n = Math.min(Math.ceil(span / t), 4096) + 2; n > 0 && i * t <= hi + 1e-9 * span; i++, n--) {
        const v = +(i * t).toPrecision(12);
        if ([...labels, ...stops].some(l => near(l.v, v, span))) continue;
        const c = {v, p:at(name, v), s:t, text:shown(v, t)};
        if (c.p && stops.every(stop => apart(stop, c))) fresh.push(c);
      }
      if (!fresh.length) continue;
      if (!labels.length) {
        for (const c of fresh) if (labels.every(l => apart(l, c))) labels.push(c);
        continue;
      }
      const bounds = [{v:-Infinity}, ...[...labels, ...stops].sort((a, b) => a.v - b.v), {v:Infinity}];
      for (let j = 0; j + 1 < bounds.length; j++) {
        const run = fresh.filter(c => c.v > bounds[j].v && c.v < bounds[j + 1].v);
        const line = [bounds[j], ...run, bounds[j + 1]].filter(b => b.p);
        if (run.length && line.every((b, k) => !k || apart(line[k - 1], b))) labels.push(...run);
      }
    }
    labels.sort((a, b) => a.v - b.v);
    // Small ticks split each space between two labels evenly, as finely as leaves them apart.
    const minors = [];
    let split = null;
    // Counted as the labels are, so that a step too small to move the value cannot hold the page.
    const fill = (a, b, size) => {
      for (let v = a + size, n = Math.min(Math.ceil((b - a) / size), 4096) + 1; n > 0 && v < b - size / 2; v += size, n--) {
        const p = at(name, v), q = at(name, Math.min(b, v + size));
        if (p && far(p, q, 4.5) && labels.every(l => far(l.p, p, 3))) minors.push({v, p});
      }
    };
    for (let j = 0; j + 1 < labels.length; j++) {
      const a = labels[j], b = labels[j + 1], width = b.v - a.v;
      const n = [10, 5, 2].find(n => {
        let prev = a.p;
        for (let i = 1; i <= n; i++) {
          const p = at(name, a.v + width * i / n);
          if (!far(prev, p, 4.5)) return false;
          prev = p;
        }
        return true;
      });
      if (n) { fill(a.v, b.v, width / n); split = split === null ? width / n : Math.min(split, width / n); }
    }
    if (split && labels.length) {
      fill(labels[0].v - Math.floor((labels[0].v - lo) / split + 1e-9) * split - split, labels[0].v, split);
      fill(labels.at(-1).v, hi + split / 2, split);
    }
    return {labels, minors:minors.filter(m => inside(m.v)), step:labels.length ? Math.min(...labels.map(l => l.s)) : nice(span / 5)};
  }

  // Every label, so those the thread crosses can step back.
  let labelled = [];
  function drawScales(first) {
    labelled = [];
    L.scales.replaceChildren();
    L.limit.replaceChildren();
    L.labels.replaceChildren();
    let major = "", minor = "";
    const titles = [];
    for (const name of order) {
      const line = traced[name].map(p => px(p)), side = name === first && order.length > 1 ? -1 : 1;
      major += "M" + line.map(p => f(p.x) + " " + f(p.y)).join("L");
      const {labels, minors} = ticks(name);
      const tick = (p, v, len) => {
        const t = along(name, v), n = {x:-t.y * side, y:t.x * side};
        // The normal that points away from the other scales.
        const out = n.x * side >= 0 ? n : {x:-n.x, y:-n.y};
        return {d:"M" + f(p.x) + " " + f(p.y) + "l" + f(out.x * len) + " " + f(out.y * len), out};
      };
      for (const {v, p} of minors) minor += tick(p, v, 3.5).d;
      for (const {v, p, s: own} of labels) {
        const {d, out} = tick(p, v, 6.5);
        major += d;
        const x = p.x + out.x * 10, y = p.y + out.y * 10 + 4, anchor = out.x < -.3 ? "end" : out.x > .3 ? "start" : "middle";
        const text = svg("text", {x:f(x), y:f(y), class:"thread-tick", "text-anchor":anchor}, L.labels);
        text.textContent = shown(v, own);
        const w = text.textContent.length * (G.small ? 6.2 : 6.8) + 2, x0 = anchor === "end" ? x - w : anchor === "middle" ? x - w / 2 : x;
        labelled.push({text, box:{x0, x1:x0 + w, y0:y - 10, y1:y + 2}});
      }
      const ends = [line[0], line.at(-1)];
      titles.push({name, high:ends[0].y < ends[1].y ? ends[0] : ends[1]});
    }
    svg("path", {d:minor, class:"thread-minor"}, L.scales);
    svg("path", {d:major, class:"thread-scale"}, L.scales);
    // Each scale's name over its upper end, in a second row where the first has no room. The scales' ends stand at heights
    // of their own, so a row is counted from each name's own end, and a name has room only where it meets no other name,
    // no value's label and no scale. A name with no room gives up its unit, then letters from its end. Where even that
    // leaves one without room, every name is cut shorter, so that each keeps a part of its own. Its whole name is its title.
    titles.sort((a, b) => a.high.x - b.high.x);
    const width = text => text.length * (G.small ? 6.4 : 7) + 6;
    const apart = (a, b) => a.x1 <= b.x0 || a.x0 >= b.x1 || a.y1 <= b.y0 || a.y0 >= b.y1;
    const scales = order.map(name => traced[name].map(p => px(p)));
    const named = name => label(name) + (unitOf(name) ? ", " + unitOf(name) : "");
    const texts = name => {
      const all = [named(name)], plain = label(name);
      if (unitOf(name)) all.push(plain);
      for (let n = plain.length - 3; n >= 5; n -= 3) all.push(plain.slice(0, n).trimEnd() + "…");
      return all;
    };
    const lay = (most, loose = false) => {
      const placed = [];
      const room = b => loose || placed.every(o => apart(b, o)) && labelled.every(({box}) => apart(b, box)) &&
        scales.every(line => line.every((p, k) => !k || !cuts(line[k - 1], p, b)));
      for (const {name, high} of titles) {
        let found = null;
        for (const whole of texts(name)) {
          const text = whole.length <= most ? whole : whole.slice(0, most - 1).trimEnd() + "…";
          const w = width(text), x = clamp(high.x, w / 2 + 2, G.width - w / 2 - 2);
          for (const row of loose ? [0] : [0, 1]) {
            const y = Math.max(12, high.y - 14 - row * 17), b = {x0:x - w / 2, x1:x + w / 2, y0:y - 11, y1:y + 3, x, y, text, name};
            if (room(b)) { found = b; break; }
          }
          if (found) break;
        }
        if (!found) return null;
        placed.push(found);
      }
      return placed;
    };
    let laid = null;
    for (const most of [Infinity, 40, 32, 26, 21, 17, 14, 11, 8, 6]) if ((laid = lay(most))) break;
    for (const {x, y, text, name} of laid ?? lay(6, true)) {
      const title = svg("text", {x:f(x), y:f(y), class:"thread-name" + (name === result ? " thread-answer" : ""),
        "text-anchor":"middle"}, L.labels);
      title.textContent = text;
      svg("title", {}, title).textContent = named(name);
    }
    // The claim's own limit on the result's scale.
    if (result && limit) {
      const [lo, hi] = ranges[result];
      if (limit.at > lo && limit.at < hi) {
        const p = at(result, limit.at), t = along(result, limit.at), n = {x:-t.y, y:t.x};
        svg("path", {d:"M" + f(p.x - n.x * 9) + " " + f(p.y - n.y * 9) + "L" + f(p.x + n.x * 9) + " " + f(p.y + n.y * 9), class:"thread-limit"}, L.limit);
        const text = svg("text", {x:f(p.x + 12), y:f(p.y - 6), class:"thread-limit-text"}, L.labels);
        text.textContent = compact(limit.at, {scale:1, offset:0, unit:""});
      }
    }
  }

  const path = points => points.length > 1 ? "M" + points.map(p => f(p.x) + " " + f(p.y)).join("L") : "";
  // The thread of a whole world on the page: one straight line where every true case is one, else from scale to scale.
  function threadOf(w) {
    const points = order.map(name => at(name, w[name]));
    if (points.some(p => !p)) {
      const shown = order.map(name => at(name, w[name])).filter(Boolean);
      return {d:path(shown), points};
    }
    if (straight) {
      const sorted = [...points].sort((a, b) => a.x - b.x);
      return {d:path([sorted[0], sorted.at(-1)]), points};
    }
    return {d:path(points), points};
  }

  const knobs = {};
  for (const name of order) {
    const g = svg("g", {class:"thread-knob" + (name === result ? " thread-answer" : ""), "data-name":name, "aria-hidden":"true"}, L.knobs);
    svg("circle", {r:13, class:"halo"}, g);
    svg("circle", {r:5.5, class:"ring"}, g);
    svg("circle", {r:20, class:"hit"}, g);
    knobs[name] = g;
    if (name === result && !movers.length) g.classList.add("still");
    else pull(g, name);
  }
  let pressed = false;
  function pull(g, name) {
    // A finger on a knob drags it and never scrolls the page. Everywhere else on the chart, the page scrolls as usual.
    g.addEventListener("touchstart", e => e.preventDefault(), {passive:false});
    g.addEventListener("pointerdown", e => {
      if (e.button) return;
      e.preventDefault();
      g.setPointerCapture?.(e.pointerId);
      pressed = true;
      g.classList.add("held");
    });
    g.addEventListener("pointermove", e => {
      if (!g.hasPointerCapture?.(e.pointerId)) return;
      const box = chart.getBoundingClientRect(), v = under(name, e.clientX - box.left, e.clientY - box.top);
      if (v !== null) handle.set(name, v);
    });
    const done = () => {
      if (!pressed) return;
      pressed = false;
      g.classList.remove("held");
      scene.later(0);
    };
    g.addEventListener("pointerup", done);
    g.addEventListener("pointercancel", done);
  }

  const marked = new Map();
  let reading = null;
  function draw() {
    if (!G || frame.clientWidth && Math.abs(frame.clientWidth - size) > 1) layout();
    world = current();
    const {d, points} = threadOf(world);
    const on = points.filter(Boolean), across = [...on].sort((a, b) => a.x - b.x);
    const drawn = straight && on.length > 1 ? [across[0], across.at(-1)] : on;
    for (const {text, box} of labelled) text.classList.toggle("crossed", drawn.some((p, k) => k && cuts(drawn[k - 1], p, box)));
    L.line.replaceChildren();
    L.was.replaceChildren();
    const was = moved(world) ? threadOf(start).d : "";
    if (was) svg("path", {d:was, class:"thread-was"}, L.was);
    svg("path", {d, class:"thread-line" + (result && !finite(world[result]) ? " broken" : "")}, L.line);
    order.forEach((name, i) => {
      const p = points[i];
      knobs[name].setAttribute("visibility", p ? "visible" : "hidden");
      if (p) knobs[name].setAttribute("transform", `translate(${f(p.x)} ${f(p.y)})`);
      knobs[name].classList.toggle("moved", owns(moved(world), name));
    });
    note.textContent = !rule ? "No solver worked out a rule for this claim, so the thread ends at the last quantity. The page cannot say what this world gives." :
      !finite(world[result]) ? "The formula does not apply in this world." :
      [straight || order.length < 3 ? "" : "This rule came without a straight-line chart, so the thread bends from scale to scale.",
        movers.length ? "" : `The rule works ${label(result)} out but cannot be turned back, so the ${label(result)} knob stays still.`]
        .filter(Boolean).join(" ");
    note.hidden = !note.textContent;
    chart.setAttribute("aria-label", "The thread: " + order.filter(name => finite(world[name])).map(name =>
      label(name) + " " + say(name, world[name])).join(", ") + ".");
    tell();
    marks();
  }

  // Every form drawn for the claim answers the same pull.
  let told = "null";
  function tell() {
    const now = moved(world), text = JSON.stringify(now);
    if (text === told) return;
    told = text;
    forms?.pull?.(claim, now);
  }

  // Each form's own mark, in a layer of its own. Only the mark of the solver being read is inked. The rest is gone.
  const api = {
    names, result, order, straight, ranges, units,
    get world() { return {...world}; },
    get saved() { return {...start}; },
    get width() { return G.width; },
    get height() { return G.height; },
    get small() { return G.small; },
    at, along,
    line:values => threadOf({...world, ...values}).d,
    work:values => resultAt({...world, ...values}),
    turn:(name, values) => result && finite(values?.[result]) ? turn(name, values[result], {...world, ...values}) : null,
    holds:r => limit ? compare(r, limit.op, limit.at) : null,
    limit:limit ? {...limit} : null,
  };
  function marks() {
    const found = forms?.marks?.(claim) ?? [];
    for (const [solver, g] of marked) if (!found.some(entry => entry.solver === solver)) { g.remove(); marked.delete(solver); }
    for (const entry of found) {
      let g = marked.get(entry.solver);
      if (!g) {
        g = svg("g", {class:"thread-mark", "data-solver":entry.solver}, L.marks);
        marked.set(entry.solver, g);
      }
      g.replaceChildren();
      try { entry.mark(g, api); } catch { g.replaceChildren(); }
    }
    ink();
  }
  function ink() {
    for (const [solver, g] of marked) g.style.display = solver === reading ? "" : "none";
    figure.dataset.reading = reading ?? "";
  }

  // The solver being read: the one whose sentence is nearest the line the reader's eye is on, just under the figure.
  let hovering = null, frameRequest = 0;
  function look() {
    frameRequest = 0;
    if (!figure.isConnected) return;
    const found = forms?.marks?.(claim) ?? [], view = innerHeight || 800;
    const rect = figure.getBoundingClientRect();
    const eye = rect.bottom > 0 && rect.bottom < view * .75 ? rect.bottom + 28 : view * .42;
    let best = null, least = Infinity;
    for (const entry of found) {
      const a = entry.sentence?.getBoundingClientRect?.(), b = entry.place?.getBoundingClientRect?.();
      if (!a) continue;
      const top = a.top, bottom = Math.max(a.bottom, b?.bottom ?? a.bottom);
      if (bottom < 0 || top > view) continue;
      const d = eye < top ? top - eye : eye > bottom ? eye - bottom : 0;
      if (d < least) { least = d; best = entry.solver; }
    }
    // A pointer or the focus on a solver's sentence or form inks that solver's mark, or none where it has no mark.
    const now = hovering !== null ? (found.some(entry => entry.solver === hovering) ? hovering : null) : least < view * .45 ? best : null;
    if (now !== reading) { reading = now; ink(); }
  }
  const watch = () => { if (!frameRequest) frameRequest = requestAnimationFrame(look); };
  addEventListener("scroll", watch, {capture:true, passive:true});
  addEventListener("resize", watch, {passive:true});
  // Every solver sentence on the claim, with a mark or without, so that one without a mark is told from none at all.
  const hover = e => {
    const found = forms?.sentences?.(claim) ?? forms?.marks?.(claim) ?? [];
    const entry = found.find(entry => entry.sentence?.contains?.(e.target) || entry.place?.contains?.(e.target));
    hovering = e.type === "pointerleave" || e.type === "focusout" ? null : entry?.solver ?? null;
    watch();
  };
  const scope = holder;
  for (const type of ["pointerover", "focusin"]) scope.addEventListener(type, hover);
  scope.addEventListener("pointerleave", hover);
  // The focus that leaves the claim's item leaves its sentences too. Within the item, the focus that arrives says where.
  scope.addEventListener("focusout", e => { if (!scope.contains(e.relatedTarget ?? null)) hover(e); });
  // Where the figure stays at the top while its claim is read, it covers what scrolls under it. A control the keyboard
  // reaches there is scrolled out below the figure, so the reader sees where the focus is. That waits a frame, for the
  // browser to bring the control into view first.
  // Only the keyboard's focus is scrolled. A pointer press focuses a control where the pointer is, and a scroll then
  // would take the control from under it: a button would miss its click, and a slider's drag would move with the page.
  // So a press, anywhere, holds the scroll back until the next key.
  let byPointer = false;
  const pointerNote = () => { byPointer = true; }, keyNote = () => { byPointer = false; };
  addEventListener("pointerdown", pointerNote, {capture:true, passive:true});
  addEventListener("keydown", keyNote, {capture:true, passive:true});
  function scroller() {
    for (let node = figure.parentNode; node && node.nodeType === 1; node = node.parentNode) {
      const overflow = globalThis.getComputedStyle?.(node)?.overflowY ?? "";
      if (/auto|scroll/.test(overflow) && node.scrollHeight > node.clientHeight) return node;
    }
    return document.scrollingElement ?? null;
  }
  scope.addEventListener("focusin", e => {
    const target = e.target;
    if (byPointer || !target || figure.contains(target) || typeof target.getBoundingClientRect !== "function") return;
    requestAnimationFrame(() => {
      if (byPointer || !figure.isConnected || document.activeElement !== target) return;
      const t = target.getBoundingClientRect(), f = figure.getBoundingClientRect();
      if (t.top >= f.bottom || t.bottom <= f.top || t.left >= f.right || t.right <= f.left) return;
      scroller()?.scrollBy?.({top:t.top - f.bottom - 12});
    });
  });
  const resize = typeof ResizeObserver === "function" ? new ResizeObserver(() => {
    if (figure.isConnected && Math.abs(frame.clientWidth - size) > 1) scene.paint();
  }) : null;
  resize?.observe(frame);

  scene.paint();
  watch();
  return {
    node:figure,
    // A form arrived or left: draw the marks again and pass it the pull on show.
    refresh() { told = "null"; tell(); marks(); watch(); },
    // The page is about to be drawn anew. A change the reader made that has not settled yet settles now, so its view goes
    // next and is not lost with this thread.
    flush() {
      if (!figure.isConnected) return;
      const now = fixedNow();
      if (samePull(now, saved)) return;
      clearTimeout(scene.timer);
      saved = now;
      settle?.(now);
    },
    // The canvas view keeps one claim's pull. Once another claim's pull takes its place there, this thread's pull is no
    // longer saved, and the thread goes back to the claim's own world and tells its forms, as Reset does, but leaves the
    // focus where it is and settles nothing. A thread the reader has moved since it last settled, or holds by a knob, is
    // newer than that pull: it keeps its world, and settles it into the view once let go.
    reset() {
      if (!figure.isConnected) return;
      const idle = !pressed && !parts.some(hooks => hooks.busy?.()) && samePull(fixedNow(), saved);
      saved = null;
      if (idle && moved(world)) handle.reset();
    },
    dispose() {
      removeEventListener("scroll", watch, {capture:true});
      removeEventListener("resize", watch);
      removeEventListener("pointerdown", pointerNote, {capture:true});
      removeEventListener("keydown", keyNote, {capture:true});
      resize?.disconnect();
      clearTimeout(scene.timer);
      if (frameRequest) cancelAnimationFrame(frameRequest);
    },
    get reading() { return reading; },
    get world() { return {...world}; },
  };
}
