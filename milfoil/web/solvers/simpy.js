// SimPy's living form: one day, person by person, among the days at your best guess.
//
// The page may turn, look up, count, weigh and replay what a solver returned. It may never search, prove, draw anything
// new or invent. SimPy returned each person's luck: the gap before them and their time at each step, as multiples of the
// average. The page replays every day from that luck by the rule SimPy follows, which SimPy checked on every run: first
// come, first served at each step, the events of one moment in the order they were made. A pull of the claim's thread
// lives the same days again, with the same people and the same luck, in the pulled world. Where the luck cannot cover
// that world, the form says so and shows no other world's days.

const svgNS = "http://www.w3.org/2000/svg";
const PEOPLE = 3000;
const motionOK = () => !matchMedia("(prefers-reduced-motion: reduce)").matches && document.documentElement.dataset.motion !== "reduced";

function shown(check) {
  const shows = check?.details?.shows;
  if (!shows || typeof shows !== "object") return null;
  if (shows.kind === "steps" && shows.rule && shows.luck && Array.isArray(shows.days)) return exactly(shows);
  if ((shows.kind === "code" || shows.kind === "formula") && Array.isArray(shows.runs)) return exactly(shows);
  return null;
}

// The claim's own numbers come as text, which the rounding of details leaves exact: its limit, the time a share or count is
// over or within, p, and each run of code or draw of the formula. A record from before gives them as numbers.
function exactly(shows) {
  const read = value => (value === null || value === undefined ? value : Number(value));
  const measure = shows.measure && Object.fromEntries(Object.entries(shows.measure).map(([key, value]) => [key, key === "than" || key === "p" ? read(value) : value]));
  return {...shows, ...(measure ? {measure} : {}), ...(Array.isArray(shows.claim) ? {claim: [shows.claim[0], read(shows.claim[1]), read(shows.claim[2] ?? 0)]} : {}),
    ...(Array.isArray(shows.runs) ? {runs: shows.runs.map(read)} : {})};
}

// ---- The rule, as SimPy plays it. Each function mirrors one in formalgen/solvers/_simpy_steps.py, operation for operation,
// so a day replayed here gives the very times SimPy gave where the steps' formulas use only + - * and /. Where they use exp,
// log, **, sin or cos, the browser's own arithmetic can differ from Python's in the last bit, so the page checks each day
// against SimPy's own number to one part in 100,000.

const OPS = {"+": (a, b) => a + b, "-": (a, b) => a - b, "*": (a, b) => a * b, "/": (a, b) => a / b, neg: a => -a,
  log: Math.log, sqrt: Math.sqrt, exp: Math.exp, abs: Math.abs, sin: Math.sin, cos: Math.cos, floor: Math.floor, min: Math.min, max: Math.max};

function evaluate(node, values) {
  const [kind, ...rest] = node;
  // Numbers come as text, so that the rounding of details leaves them exactly as SimPy played them.
  if (kind === "num") return Number(rest[0]);
  if (kind === "name") return Number(values[rest[0]]);
  if (kind === "pi") return Math.PI;
  if (kind === "**") return Math.pow(evaluate(rest[0], values), evaluate(rest[1], values));
  return OPS[kind](...rest.map(part => evaluate(part, values)));
}

class Nothing extends Error {}

export function numbersAt(rule, values) {
  const value = (tree, what) => {
    const found = evaluate(tree, values);
    if (!Number.isFinite(found)) throw new Nothing(`${what} has no value in this world`);
    return found;
  };
  const whole = (found, what, low, high) => {
    const near = Math.round(found);
    if (Math.abs(found - near) > 1e-9 || near < low || near > high) throw new Nothing(`${what} must come to a whole number from ${low} to ${high}`);
    return near;
  };
  const come = rule.come, world = {};
  if ("together" in come) world.together = whole(value(come.together, "How many come"), "How many come", 1, PEOPLE);
  else {
    world.every = value(come.every, "The time between comings");
    world.uneven = value(come.uneven, "How uneven the comings are");
    if (!(world.every > 0) || !(world.uneven >= 0 && world.uneven <= 2)) throw new Nothing("The time between comings must stay above 0");
    if ("until" in come) {
      world.until = value(come.until, "The time when no one else comes");
      if (!(world.until > 0)) throw new Nothing("The time when no one else comes must stay above 0");
    } else world.count = whole(value(come.count, "How many come"), "How many come", 1, PEOPLE);
    const stretches = (come.busier ?? []).map(stretch => stretch.map(part => value(part, "A busier stretch")))
      .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    stretches.forEach(([start, end, times], k) => {
      const after = stretches[k + 1];
      if (!(start >= 0 && start < end) || !(times > 0) || after && after[0] < end) throw new Nothing("The busier stretches overlap in this world");
    });
    world.busier = stretches;
  }
  world.steps = rule.steps.map(step => {
    const one = {takes: value(step.takes, `The time at the ${step.name}`), places: whole(value(step.places, `Places at the ${step.name}`), `Places at the ${step.name}`, 0, 100),
      uneven: value(step.uneven, `How uneven the ${step.name} is`)};
    if (!(one.takes >= 0) || !(one.uneven >= 0 && one.uneven <= 2)) throw new Nothing(`The time at the ${step.name} must stay 0 or more`);
    if (step.share) {
      one.share = value(step.share, `The share who need the ${step.name}`);
      if (!(one.share >= 0 && one.share <= 1)) throw new Nothing(`The share who need the ${step.name} must stay from 0 to 1`);
    }
    return one;
  });
  return world;
}

// Every world a pull can bring lies within the ranges, so a number that grows with each quantity is largest at a corner of
// them. One world for each corner of the ranges these names have, or, past 2^8 corners, each range's two ends on their own.
function corners(names, ranges) {
  const ends = names.flatMap(name => {
    const both = (ranges?.[name] ?? []).map(Number);
    return both.length === 2 && both.every(Number.isFinite) ? [[name, both]] : [];
  });
  if (ends.length > 8) return ends.flatMap(([name, both]) => both.map(value => ({[name]: value})));
  return Array.from({length: 2 ** ends.length}, (_, k) => Object.fromEntries(ends.map(([name, both], j) => [name, both[(k >> j) & 1]])));
}

function clock(world) {
  const pieces = [];
  let at = 0, steady = 0;
  for (const [start, end, times] of world.busier ?? []) {
    if (start > at) { pieces.push([at, steady, 1]); steady = steady + (start - at); }
    pieces.push([start, steady, times]);
    steady = steady + (end - start) * times;
    at = end;
  }
  pieces.push([at, steady, 1]);
  return pieces;
}

function dayTime(pieces, steady) {
  let piece = pieces[0];
  for (const one of pieces) if (one[1] <= steady) piece = one;
  return piece[0] + (steady - piece[1]) / piece[2];
}

// Events wait in time order; at one moment a person's start goes first, then the rest in the order they were made.
function heap() {
  const items = [];
  const less = (a, b) => a[0] < b[0] || a[0] === b[0] && (a[1] < b[1] || a[1] === b[1] && a[2] < b[2]);
  return {
    get size() { return items.length; },
    push(item) {
      items.push(item);
      let k = items.length - 1;
      while (k) { const up = (k - 1) >> 1; if (!less(items[k], items[up])) break; [items[k], items[up]] = [items[up], items[k]]; k = up; }
    },
    pop() {
      const top = items[0], last = items.pop();
      if (items.length) {
        items[0] = last;
        let k = 0;
        for (;;) {
          const l = 2 * k + 1, r = l + 1;
          let m = k;
          if (l < items.length && less(items[l], items[m])) m = l;
          if (r < items.length && less(items[r], items[m])) m = r;
          if (m === k) break;
          [items[k], items[m]] = [items[m], items[k]];
          k = m;
        }
      }
      return top;
    },
  };
}

export function columns(rule) {
  const found = "together" in rule.come ? [] : ["gap"];
  rule.steps.forEach((step, k) => { found.push(`takes ${k}`); if (step.share) found.push(`needs ${k}`); });
  return found;
}

// One day again from its luck: luck[c][i] is column c of person i. Returns when each came, and [reach, start, finish] at
// each step, or null where they did not need it. Throws Nothing where the day needs more people than the luck holds.
export function replay(rule, world, luck, grain) {
  const cols = columns(rule), steps = world.steps;
  const takes = steps.map((_, k) => luck[cols.indexOf(`takes ${k}`)]);
  const needs = steps.map((_, k) => cols.includes(`needs ${k}`) ? luck[cols.indexOf(`needs ${k}`)] : null);
  const cut = steps.map(step => Math.floor((step.share ?? 1) * 65536 + 0.5));
  const events = heap();
  let made = 0, now = 0;
  const users = steps.map(() => 0), lines = steps.map(() => []), heads = steps.map(() => 0);
  const came = [], times = steps.map(() => []), reach = new Map(), start = new Map();
  const later = (delay, first, what, i, k) => events.push([now + delay, first ? 0 : 1, made++, what, i, k]);
  const ask = k => {
    if (heads[k] < lines[k].length && users[k] < steps[k].places) {
      users[k] += 1;
      later(0, false, "granted", lines[k][heads[k]++], k);
    }
  };
  const go = (i, k) => {
    while (k < steps.length && needs[k] !== null && !(needs[k][i] < cut[k])) k += 1;
    if (k === steps.length) return;
    reach.set(i * 8 + k, now);
    if (steps[k].places) { lines[k].push(i); ask(k); }
    else { start.set(i * 8 + k, now); later(takes[k][i] / grain * steps[k].takes, false, "done", i, k); }
  };
  let knock = () => {};
  if ("together" in world) {
    if (world.together > (luck[0]?.length ?? 0)) throw new Nothing("This world brings more people than the luck holds");
    for (let i = 0; i < world.together; i++) later(0, true, "comes", i);
  } else {
    const gaps = luck[0], pieces = clock(world), count = world.count ?? PEOPLE + 1;
    let steady = 0, next = 0;
    knock = () => {
      const i = next++;
      if (i >= gaps.length) {
        if ("until" in world || i < count) throw new Nothing("This world brings more people than the luck holds");
        return;
      }
      if (i === count) return;
      steady = steady + gaps[i] / grain * world.every;
      const at = dayTime(pieces, steady);
      // As SimPy's door waits: never back in time, where a busier stretch's clock lands a time one rounding step past the next.
      if (!("until" in world) || at < world.until) later(Math.max(0, at - now), false, "door", i);
    };
    later(0, true, "open");
  }
  while (events.size) {
    const [time, , , what, i, k] = events.pop();
    now = time;
    if (what === "open") knock();
    else if (what === "door") { later(0, true, "comes", i); knock(); }
    else if (what === "comes") { came[i] = now; go(i, 0); }
    else if (what === "granted") { start.set(i * 8 + k, now); later(takes[k][i] / grain * steps[k].takes, false, "done", i, k); }
    else if (what === "done") {
      times[k][i] = [reach.get(i * 8 + k), start.get(i * 8 + k), now];
      if (steps[k].places) { users[k] -= 1; later(0, false, "freed", k, k); }
      go(i, k + 1);
    } else ask(i);
  }
  return {came, steps: times.map(step => came.map((_, i) => step[i] ?? null))};
}

// What the measure reads for each person, or each gap between comings.
export function each(measure, world, record) {
  const came = record.came;
  if (measure.of === "gap") {
    const marks = "until" in world ? [0, ...came, world.until] : [0, ...came];
    return marks.slice(1).map((mark, k) => mark - marks[k]);
  }
  const found = [];
  for (let i = 0; i < came.length; i++) {
    const rows = record.steps.map(step => step[i]).filter(row => row);
    if (measure.of === "wait") {
      if ("at" in measure) {
        const row = record.steps[measure.at][i];
        if (row) found.push(row[1] - row[0]);
        continue;
      }
      let total = 0;
      for (const row of rows) total = total + (row[1] - row[0]);
      found.push(total);
    } else {
      const done = rows.length ? rows[rows.length - 1][2] : came[i];
      found.push(measure.of === "time in" ? done - came[i] : done);
    }
  }
  return found;
}

export function taken(measure, values, whole = 1) {
  const n = values.length;
  // Where nobody came, or nobody reached the step, a count is 0, and nothing else has a value.
  if (!n) return measure.take.startsWith("count") ? 0 : NaN;
  if (measure.take === "average") { let total = 0; for (const value of values) total = total + value; return total / n; }
  if (measure.take === "longest") return Math.max(...values);
  if (measure.take === "shortest") return Math.min(...values);
  if (measure.take === "percentile") return [...values].sort((a, b) => a - b)[Math.max(0, Math.ceil(measure.p / 100 * n) - 1)];
  const over = values.filter(value => value > measure.than).length, count = measure.take.endsWith("over") ? over : n - over;
  return measure.take.startsWith("count") ? count : count / n * whole;
}

// The luck as SimPy kept it: little-endian 16-bit whole numbers, day by day and person by person.
export function decode(luck) {
  const raw = atob(luck.data), bytes = new Uint8Array(raw.length);
  for (let k = 0; k < raw.length; k++) bytes[k] = raw.charCodeAt(k);
  const view = new DataView(bytes.buffer), width = luck.columns.length, people = luck.people, days = [];
  for (let d = 0; d < luck.days; d++) {
    const day = luck.columns.map(() => new Uint16Array(people));
    for (let i = 0; i < people; i++) for (let c = 0; c < width; c++) day[c][i] = view.getUint16(2 * ((d * people + i) * width + c), true);
    days.push(day);
  }
  return days;
}

// The claim's own test, as SimPy's sentence makes it: a gap from the limit below a billionth of the claim's scale is
// rounding, so it counts as the limit. 7 of 100 is 7.000000000000001, which is at most 7%.
export function holds(claim, value) {
  const [op, limit, scale = 0] = claim;
  if (Math.abs(value - limit) <= 1e-9 * scale) return op === "<=" || op === ">=";
  return op === "<" ? value < limit : op === "<=" ? value <= limit : op === ">" ? value > limit : value >= limit;
}

// ---- Words and drawing.

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Two lines that change together, shown in one place over unseen copies of the longest they can say, so that the place
// keeps the room of the tallest. Each copy keeps its line's class, for its type, and comes after the line itself.
function slot(className, first, second) {
  const room = make("div", `simpy-room ${className}`), shown = make("div", "simpy-pair"), unseen = make("div", "simpy-unseen");
  unseen.setAttribute("aria-hidden", "true");
  shown.append(first, second);
  room.append(shown, unseen);
  const pair = ([a, b]) => {
    const one = make("div", "simpy-pair");
    one.append(make("p", first.className, a), make("p", second.className, b));
    return one;
  };
  return {room, hold: pairs => unseen.replaceChildren(...pairs.map(pair))};
}
function draw(tag, attrs, parent) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  parent?.append(node);
  return node;
}
const f = value => (Math.round(value * 10) / 10).toString();
const plain = name => name.replaceAll("_", " ");
const nth = n => n + (n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th");
const count = (n, one, many = `${one}s`) => `${n.toLocaleString("en-GB")} ${n === 1 ? one : many}`;

function number(value) {
  if (!Number.isFinite(value)) return "none";
  const size = Math.abs(value);
  const digits = size >= 100 ? 0 : size >= 10 ? 1 : 2;
  return value.toLocaleString("en-GB", {maximumFractionDigits: digits, minimumFractionDigits: 0});
}

// A number the claim itself gives, such as its limit, with the digits it needs, as SimPy's sentence writes it.
const exact = value => value.toLocaleString("en-GB", {maximumSignificantDigits: 12});

// The words for what a day's number is and for the claim, from the record alone. A day's number is rounded to read; the
// claim's own numbers, and p, are written in full, so that the claim reads as the one tested.
function wording(shows) {
  const {measure, unit} = shows, whole = shows.whole ?? 1;
  const what = measure.of === "gap" ? "gap" : measure.of === "time in" ? "time in" : measure.of === "done" ? "time done" : "wait";
  const at = "at" in measure ? ` at the ${shows.rule.steps[measure.at].name}` : "";
  const share = measure.take.startsWith("share"), counted = measure.take.startsWith("count");
  const day = measure.take === "average" ? `average ${what}${at}` : measure.take === "longest" ? (measure.of === "done" ? "last one done" : `longest ${what}${at}`)
    : measure.take === "shortest" ? `shortest ${what}${at}` : measure.take === "percentile" ? `${nth(measure.p)} percentile of ${what}${at}`
    : `${share ? "share" : "number"} with ${what}${at} ${measure.take.endsWith("over") ? "over" : "within"} ${exact(measure.than)} ${unit}`;
  const suffix = share ? (whole === 100 ? "%" : "") : counted ? "" : ` ${unit}`;
  const said = value => share && whole !== 100 ? `${Math.round(value * 100)}%` : `${number(value)}${suffix}`;
  const limit = shows.claim[1], stated = share && whole !== 100 ? `${exact(limit * 100)}%` : `${exact(limit)}${suffix}`;
  const words = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}[shows.claim[0]];
  return {what, day, said, claim: `${words} ${stated}`, sameScale: !share && !counted && measure.of !== "done"};
}

function steps(place, check, shows, context) {
  const luck = decode(shows.luck), grain = shows.luck.grain, rule = shows.rule, measure = shows.measure, whole = shows.whole ?? 1;
  const names = Object.keys(shows.world), words = wording(shows), total = luck.length, unit = shows.unit;
  const best = numbersAt(rule, shows.world);
  // A day ends at its set length, or else when the last of them left, as the steps engine counts a run's length. Nobody
  // is drawn past its end.
  const ended = (world, record, xs) => xs.reduce((end, x) => Math.max(end, x ?? 0), world.until ??
    record.steps.reduce((last, step) => step.reduce((at, row) => (row && Number.isFinite(row[2]) ? Math.max(at, row[2]) : at), last),
      record.came.reduce((at, came) => Math.max(at, came), 0)));
  // Each person's own number on the strip as well. A wait at one step is someone's only where they reached it.
  const live = world => luck.map(day => {
    const record = replay(rule, world, day, grain), values = each(measure, world, record);
    const mine = "at" in measure ? record.steps[measure.at].map(row => (row ? row[1] - row[0] : null)) : values;
    // Each one along the strip: where they came, or where everyone is there from the start, where they started.
    const xs = "together" in world ? record.came.map((came, i) => {
      const rows = record.steps.map(step => step[i]).filter(row => row);
      return rows.length ? rows[0][1] : 0;
    }) : record.came;
    return {record, values, mine, value: taken(measure, values, whole), xs, end: ended(world, record, xs)};
  });
  let days = live(best);
  const signed = Boolean(shows.sign && "level" in shows.sign);
  // One clock under every day, as long as the longest day among the runs played, and as far as the early sign where it is
  // read past every day's end, so that the strip, the hours under it and the early sign keep their place as the day
  // changes and the clock runs. Only the days and the sign say how long it is: the marks come in six digits. A pulled
  // world keeps that clock, so days it shortens are seen ending early, and lengthens it only where its days do not fit.
  // So a pull looks the same whatever pull came before it, and letting it go gives back the figure it began from.
  const longest = (list, from) => list.reduce((most, one) => Math.max(most, one.end), from);
  const givenSpan = longest(days, Math.max(signed ? shows.sign.at : 0, 1e-9));
  let clockSpan = givenSpan;
  const fit = () => { clockSpan = longest(days, givenSpan); };
  const given = days.map(day => day.value);
  const off = given.filter((value, d) => Math.abs(value - shows.days[d]) > 1e-5 * Math.max(1, Math.abs(shows.days[d]))).length;
  // The ordinary run and the biggest miss are among the runs that gave a number. Where none did, there is neither.
  const ordinary = shows.ordinary ?? 0, worst = shows.worst ?? null;
  // chosen: the reader has picked a run, someone on it, or the play button. The page's one move is for a reader who has
  // not picked yet, so it leaves what they picked as it is.
  let world = best, pulled = null, day = ordinary, person = null, clockAt = 1, playing = null, nothing = null, chosen = false;
  const run = shows.run ?? "day", runs = shows.plural ?? `${run}s`, who = shows.who ?? "people", Run = run[0].toUpperCase() + run.slice(1);
  // A run gives no number where nobody came, or nobody reached the step whose wait is measured.
  const nobody = "at" in measure ? `nobody reached the ${rule.steps[measure.at].name}` : "nobody came";
  // The claim's result is what each run gives, not a setting, so a pull of the thread that moves it moves nothing here.
  const resultName = context?.model?.result ?? null;

  const root = make("div", "simpy-form");
  const title = make("p", "simpy-title");
  const readout = make("p", "simpy-readout");
  // Where the page draws the sentence a second time, as the full record does, the copy speaks only while the reader works
  // in it, so that a pull both forms answer is read out once, by the reading's. The page's voice also keeps the reading's
  // readout to the claim's item: a claim put back for another claim's pull says nothing, a day the page plays by itself
  // plays quietly, and a drag on the thread, or a pick in the strip, is read out once, when the pointer lets go.
  readout.setAttribute("aria-live", context?.copy ? "off" : "polite");
  const speak = context?.voice?.(readout, () => context.copy ? root : root.closest?.("li") ?? root) ?? (text => { readout.textContent = text; });
  if (context?.copy && !context.voice) {
    // Without the page's voice, the copy speaks from the press that picks in its strip, which comes before the focus does,
    // until the focus leaves it.
    root.addEventListener("pointerdown", () => readout.setAttribute("aria-live", "polite"), true);
    root.addEventListener("focusin", () => readout.setAttribute("aria-live", "polite"));
    root.addEventListener("focusout", event => { if (!root.contains(event.relatedTarget ?? null)) readout.setAttribute("aria-live", "off"); });
  }
  // The readout's room: the longest words it can say, laid under it unseen, so that the buttons below keep their place from
  // one day, one moment of the clock, one person picked and one pull to the next, at any width.
  const room = make("div", "simpy-room simpy-spoken"), unseen = make("div", "simpy-unseen");
  unseen.setAttribute("aria-hidden", "true");
  room.append(readout, unseen);
  const tally = make("p", "simpy-tally");
  const figure = make("div", "simpy-figure");
  const svg = draw("svg", {class: "simpy-svg", role: "img"});
  // Where nothing was played for a pulled world, the strip's own place says why, so that the form keeps its size.
  const why = make("p", "simpy-why");
  figure.append(svg, why);
  svg.tabIndex = 0;
  // Each control has its own name, so that the one that had the focus gets it back when the page draws the claim again.
  svg.dataset.figureControl = "simpy-strip";
  const legend = make("p", "simpy-legend");
  const tools = make("div", "simpy-tools");
  const button = (name, text, act, label) => {
    const one = make("button", "simpy-button", text);
    one.type = "button";
    one.dataset.figureControl = `simpy-${name}`;
    if (label) one.setAttribute("aria-label", label);
    one.addEventListener("click", act);
    tools.append(one);
    return one;
  };
  button("before", "‹", () => { stop(); turn(-1); }, `The ${run} before`);
  const play = button("play", "", () => { chosen = true; playing ? stop() : start(true); });
  // The play button holds both its words in one place and shows one, so that it keeps the width of the longer and the row
  // of buttons wraps the same way while the day plays.
  const playWords = [`Play the ${run}`, "Stop"].map(text => make("span", "", text));
  play.classList.add("simpy-two");
  play.append(...playWords);
  const says = stopping => playWords.forEach((words, k) => {
    words.classList.toggle("simpy-on", k === Number(stopping));
    if (k === Number(stopping)) words.removeAttribute("aria-hidden"); else words.setAttribute("aria-hidden", "true");
  });
  says(false);
  button("after", "›", () => { stop(); turn(1); }, `The ${run} after`);
  button("ordinary", `An ordinary ${run}`, () => { stop(); chosen = true; day = ordinary; person = null; paint(); });
  // As the page replays it, to the last digit: shows.days come in six.
  const missed = worst !== null && !holds(shows.claim, given[worst]);
  if (worst !== null) button("worst", missed ? "The biggest miss" : "The closest call", () => { stop(); chosen = true; day = worst; person = null; paint(); });
  const note = make("p", "simpy-note");
  // Every line the form can show has its place from the start: the title and the tally above the strip, and the legend
  // and the note under the buttons, each hold the room of the longest they can say, so that a pull never moves the strip
  // and never changes the form's size.
  const head = slot("simpy-head", title, tally), foot = slot("simpy-foot", legend, note);
  root.append(head.room, figure, room, tools, foot.room);
  place.append(root);

  const allThere = "together" in best;
  const kept = [allThere ? "" : "the gap before them", shows.names?.length ? "their time at each step" : ""].filter(Boolean).join(" and ");
  // What the drawing shows. A pulled world draws no early sign, so its words go with it.
  const describe = (none, away = Boolean(pulled), faint = days.some(one => one.end > 0 && one.end < clockSpan * (1 - 1e-9))) =>
    (words.what === "gap" ? `Each stroke is one of the ${who}: where along the ${run} it came, and how high, the gap before it. `
    : `Each stroke is one of the ${who}: where along the ${run} they ${allThere ? "started" : "came"}, and how high, their ${words.what}. `) +
    `On the right, each of the ${total} ${runs} leaves one stroke at its ${words.day}` + (none ? `, but for the ${none} on which ${nobody}.` : ".") +
    (words.sameScale ? " The pink line is the claim." : "") +
    (signed && !away ? " The dotted line is when the early sign is read." : "") +
    (faint ? ` The strip keeps one length for all the ${runs}. A faint line marks where a shorter one ended.` : "") +
    ` The same ${total} ${runs} are replayed from the luck SimPy kept for each of the ${who}: ${kept}, as multiples of the average.`;
  const givenNote = off ? `The replay here differs from SimPy's on ${count(off, run, runs)}.` : "";
  // The tally's words: the runs that hold, of those that gave a number, and the runs with none. In a pulled world the
  // tally keeps the shape it has at the best guess, so that the lines above the strip never change their length, and the
  // rest goes to the note under the buttons: the runs with no number, and the tally at the best guess.
  const claimed = `${words.claim[0].toUpperCase()}${words.claim.slice(1)}`;
  const tallied = (fine, numbered, unnumbered) => `${claimed} on ${fine} of ${numbered} ${runs}` + (unnumbered ? `; on ${unnumbered} more, ${nobody}.` : ".");
  const named = `One ${run}, one by one, among ${total} ${runs}`, emptied = "Nothing was played for this world.";
  const givenFine = given.filter(value => holds(shows.claim, value)).length, givenNumbered = given.filter(Number.isFinite).length;
  const elsewhere = (unnumbered, aside) => ["In the world you pulled.", unnumbered ? `On ${unnumbered} more, ${nobody}.` : "",
    `At your best guess, ${words.claim} on ${givenFine} of ${givenNumbered} ${runs}.`, aside].filter(Boolean).join(" ");
  // What a pulled world can say, with every count as wide as it can come. It can leave runs with no number where people
  // come until a time, or where some never reach the step measured. A pull can name any quantity the steps do not use.
  const widest = String(total).replace(/\d/g, "8"), gaps = "until" in best || "at" in measure || givenNumbered < total;
  const unusedAll = Object.keys(context?.model?.quantities ?? {}).filter(name => name !== resultName && !names.includes(name)).map(plain).join(" or ");
  let aside = "";
  head.hold([[named, tallied(givenFine, givenNumbered, total - givenNumbered)], [named, tallied(widest, widest, 0)], [emptied, ""]]);
  foot.hold([[describe(total - givenNumbered, false), givenNote],
             [describe(gaps ? widest : 0, true, true), elsewhere(gaps ? widest : 0, unusedAll ? `The steps do not use ${unusedAll}.` : "")],
             ...(unusedAll ? [[describe(total - givenNumbered, false), `The steps do not use ${unusedAll}, so the days stay as they were.`]] : [])]);

  // The readout's words, piece by piece: for paint(), and for its room, from the widest each number can come to.
  const reached = "at" in measure ? rule.steps[measure.at].name : "";
  const opening = (no, kind) => `${Run} ${no} of ${total}${kind}: `;
  const from = n => (words.what === "gap" ? `${n.toLocaleString("en-GB")} ${n === 1 ? "gap" : "gaps"}`
    : reached ? `${n === 1 ? "the only one" : `the ${n.toLocaleString("en-GB")}`} who reached the ${reached}`
    : n === 1 ? "the only one who came" : `${n.toLocaleString("en-GB")} ${who}`);
  const someone = (ordinal, at, rest) => ` The ${ordinal} ${allThere ? "started" : "came"} ${at} ${unit} in; ${rest}`;
  const bar = " The bar under the strip marks where it began.";
  const longer = (a, b) => (b.length > a.length ? b : a);
  // Every digit as wide as it can come. Below 1,000, a time reads in four characters at most, as 999, 99.9 or 9.99 does,
  // and from where it rounds to 1,000, in as many as it shows.
  const wide = most => { const shown = number(most); return (shown.length > 4 ? shown : "88.8").replace(/\d/g, "8"); };
  // Where people come until a time, nobody comes after it, and the day ends there. In any world a pull can bring, the
  // latest that time can be is at a corner of the ranges the steps use, read from the rule alone, with no replay. No time
  // the readout gives for a coming, or for the clock, is later.
  const latest = "until" in rule.come ? corners(names, shows.ranges).reduce((most, corner) => {
    const at = evaluate(rule.come.until, {...shows.world, ...corner});
    return Number.isFinite(at) ? Math.max(most, at) : most;
  }, 0) : 0;
  const lines = list => {
    // No run of any world the luck can replay has more people than the luck holds, and below 1,000 a run's number reads
    // in four characters at most, as 8.88 does.
    const people = list.reduce((most, one) => Math.max(most, one.xs.length), Math.max(1, shows.luck?.people ?? 1)), end = list.reduce((most, one) => Math.max(most, one.end), latest);
    const waited = list.reduce((most, one) => one.mine.reduce((top, value) => (value !== null && value > top ? value : top), most), 0);
    const no = String(total).replace(/\d/g, "8"), kind = [`, an ordinary ${run}`, ", the biggest miss", ", the closest call"].reduce(longer);
    const said = [...list.map(one => one.value).filter(Number.isFinite), 8.88].map(value => words.said(value)).reduce(longer, "");
    const tail = someone(`${String(people).replace(/\d/g, "8")}th`, wide(end),
      [`${words.what} ${wide(waited)} ${unit}.`, ...(reached ? [`they did not reach the ${reached}.`] : [])].reduce(longer));
    return [opening(no, kind) + `${words.day} ${said}, ${[`from ${from(people)}`, `from ${from(1)}`, `as ${nobody}`].reduce(longer)}.` +
              (shows.began && "until" in shows.began ? bar : "") + tail,
            opening(no, kind) + `${wide(end)} ${unit} in, ${people.toLocaleString("en-GB").replace(/\d/g, "8")} of the ${who} have come.` + tail,
            opening(no, "") + `${nobody}, so it gives no number.` + (reached ? tail : "")];
  };
  // The room is laid once, from the days at the best guess and the latest anyone can come in any world a pull can bring,
  // so that no pull changes it. Each line on its own, so that the page's spacing between one paragraph and the next never
  // comes between them.
  unseen.replaceChildren(...lines(days).map(text => { const one = make("div", ""); one.append(make("p", "", text)); return one; }));
  legend.textContent = describe(given.filter(value => !Number.isFinite(value)).length);
  note.textContent = givenNote;

  function turn(step) { chosen = true; day = (day + step + total) % total; person = null; clockAt = 1; paint(); }
  function stop() { if (playing) cancelAnimationFrame(playing); playing = null; says(false); clockAt = 1; paint(); }
  function start(asked) {
    if (!asked && !motionOK()) { paint(); return; }
    const begun = performance.now(), length = 2600;
    says(true);
    const tick = time => {
      // The clock keeps one pace on every day, the whole strip in 2600 ms, and stops when the day is over.
      clockAt = Math.min(1, (time - begun) / Math.max(1, length * days[day].end / clockSpan));
      paint();
      playing = clockAt < 1 ? requestAnimationFrame(tick) : null;
      if (!playing) says(false);
    };
    playing = requestAnimationFrame(tick);
  }

  svg.addEventListener("keydown", event => {
    // Up and down go to the next run and the one before, also from a run in which nobody came. The other keys go along
    // the people of this run, where there are any.
    if (event.key === "ArrowUp" || event.key === "ArrowDown") { event.preventDefault(); stop(); turn(event.key === "ArrowUp" ? 1 : -1); return; }
    const n = days[day]?.record.came.length ?? 0;
    if (!n) return;
    const at = person ?? -1;
    const step = {ArrowRight: 1, ArrowLeft: -1, Home: -at, End: n - 1 - at, PageUp: 10, PageDown: -10}[event.key];
    if (step === undefined) return;
    event.preventDefault();
    stop();
    chosen = true;
    person = Math.max(0, Math.min(n - 1, at + step));
    paint();
  });
  svg.addEventListener("pointerdown", event => {
    const box = svg.getBoundingClientRect(), x = event.clientX - box.left;
    const hit = layout.hit?.(x);
    if (hit !== undefined && hit !== null) { stop(); chosen = true; person = hit; paint(); }
  });

  let layout = {};
  function paint() {
    const width = Math.max(260, Math.round(root.clientWidth || place.clientWidth || 640)), small = width < 520;
    // A form with an early sign gives its words a row of their own above the strip, where no stroke reaches. The row is
    // there for the form's whole life, under a pull too, so the figure never changes its height.
    const raised = signed ? 16 : 0;
    const height = (small ? 200 : 230) + raised, top = 26 + raised, bottom = height - 24, column = Math.round(width * (small ? .28 : .24));
    const left = 4, right = width - column - 14, days_x = right + 14;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", width);
    svg.setAttribute("height", height);
    svg.replaceChildren();
    if (nothing) {
      title.textContent = emptied;
      tally.textContent = "";
      why.textContent = nothing;
      speak("");
      svg.setAttribute("aria-label", nothing);
      root.dataset.state = "nothing";
      return;
    }
    why.textContent = "";
    root.dataset.state = pulled ? "pulled" : "given";
    const marks = days.map(one => one.value), numbered = marks.flatMap((value, d) => (Number.isFinite(value) ? [{value, d}] : []));
    legend.textContent = describe(total - numbered.length);
    const today = days[day], values = today.values, mine = today.mine, xs = today.xs;
    const span = clockSpan;
    const scaleTop = (() => {
      const all = days.flatMap(one => one.values).sort((a, b) => a - b);
      const high = all[Math.floor(all.length * .98)] ?? 1;
      return Math.max(high, words.sameScale ? shows.claim[1] * 1.15 : 0, ...(words.sameScale ? numbered.map(one => one.value) : []), 1e-9);
    })();
    const y = value => bottom - (bottom - top) * Math.min(1, Math.max(0, value) / scaleTop);
    const x = time => left + (right - left) * time / span;
    // The clock: a played day shows only those who have come by now. It runs to the day's own end.
    const until = clockAt * today.end;
    let strokes = "", none = "", capped = "";
    const growing = clockAt < 1 && measure.of !== "gap";
    xs.forEach((at, i) => {
      if (at > until + 1e-9 || mine[i] === null) return;
      // While the day plays, a wait or a time in grows as it happens.
      const value = growing ? Math.min(mine[i] ?? 0, until - at) : mine[i] ?? 0, px = f(x(at));
      if (value <= 0) none += `M${px} ${bottom + 1}v3`;
      else strokes += `M${px} ${bottom}V${f(y(value))}`;
      if (value > scaleTop) capped += `M${px} ${f(top - 1)}l-2.5 4h5z`;
    });
    // The biggest miss began somewhere: its stretch is shaded, how it began is in the sentence.
    if (day === worst && shows.began && "until" in shows.began && !pulled) {
      draw("rect", {x: f(x(shows.began.at)), y: bottom - 3, width: f(Math.max(3, x(shows.began.until) - x(shows.began.at))), height: 6, rx: 1.5, class: "simpy-began"}, svg);
    }
    draw("path", {d: `M${left} ${bottom}H${right}`, class: "simpy-axis"}, svg);
    // Hours or other steps of the clock under the strip.
    const stepOf = [1, 2, 5, 10, 15, 30, 60, 120, 240, 480, 1000, 2000, 5000].find(s => span / s <= (small ? 4 : 8)) ?? span;
    for (let t = 0; t <= span + 1e-9; t += stepOf) {
      draw("path", {d: `M${f(x(t))} ${bottom}v4`, class: "simpy-axis"}, svg);
      draw("text", {x: f(x(t)), y: bottom + 16, class: "simpy-small", "text-anchor": t === 0 ? "start" : "middle"}, svg).textContent = t === 0 ? `0 ${unit}` : number(t);
    }
    // A day that ended before the strip does has a faint line where it ended, so that it reads as short, not squeezed.
    if (today.end > 0 && today.end < span * (1 - 1e-9)) draw("path", {d: `M${f(x(today.end))} ${top}V${bottom}`, class: "simpy-end"}, svg);
    const sign = signed && !pulled ? x(shows.sign.at) : null;
    if (sign !== null) draw("path", {d: `M${f(sign)} ${top - 20}V${bottom}`, class: "simpy-sign"}, svg);
    draw("path", {d: strokes, class: "simpy-strokes"}, svg);
    draw("path", {d: none, class: "simpy-none"}, svg);
    draw("path", {d: capped, class: "simpy-capped"}, svg);
    // The line sits behind the strokes and runs up into the row above the strip. Its words sit there beside it, clear of
    // every stroke, so they read on a crowded day. As the day changes and the clock runs, they keep their height and their
    // place by the line.
    if (sign !== null) draw("text", {x: f(sign + 3), y: top - 10, class: "simpy-small simpy-label"}, svg).textContent = "early sign";
    if (words.sameScale) {
      draw("path", {d: `M${left} ${f(y(shows.claim[1]))}H${width - 2}`, class: "simpy-limit"}, svg);
    }
    const held = person ?? null;
    if (held !== null && xs[held] <= until + 1e-9) {
      const value = mine[held] ?? 0;
      draw("path", {d: `M${f(x(xs[held]))} ${bottom + 4}V${f(value > 0 ? y(value) : bottom - 2)}`, class: "simpy-who"}, svg);
    }
    // The day's own number runs across the strip once the day is over, and on to its stroke among the days.
    // A run with no number leaves no stroke.
    const over = clockAt >= 1, highest = Math.max(...numbered.map(one => one.value), shows.claim[1] * 1.15, 1e-9);
    const ink = draw("g", {class: "simpy-days"}, svg);
    const lane = column - 4, rows = new Map();
    const placed = numbered.map(({value, d}) => {
      const level = words.sameScale ? y(value) : bottom - (bottom - top) * Math.min(1, Math.max(0, value) / highest);
      const key = Math.round(level / 3);
      const k = rows.get(key) ?? 0;
      rows.set(key, k + 1);
      return {d, level, k};
    });
    const most = Math.max(1, ...rows.values()), wide = Math.min(14, (lane - 2) / most - 1.5);
    for (const {d, level, k} of placed) {
      const shownHere = d !== day || over;
      if (!shownHere) continue;
      const fine = holds(shows.claim, marks[d]);
      draw("path", {d: `M${f(days_x + k * (wide + 1.5))} ${f(level)}h${f(wide)}`, class: `simpy-day${fine ? "" : " simpy-miss"}${d === day ? " simpy-today" : ""}`}, ink);
    }
    if (!words.sameScale) {
      const limit = bottom - (bottom - top) * Math.min(1, shows.claim[1] / highest);
      draw("path", {d: `M${days_x - 4} ${f(limit)}H${width - 2}`, class: "simpy-limit"}, svg);
    }
    if (over && words.sameScale && measure.take !== "percentile" && Number.isFinite(today.value)) {
      const mine = placed.find(one => one.d === day);
      draw("path", {d: `M${left} ${f(y(today.value))}H${f(days_x + mine.k * (wide + 1.5))}`, class: "simpy-mean"}, svg);
    }
    draw("text", {x: days_x, y: bottom + 16, class: "simpy-small"}, svg).textContent = `${total} ${runs}`;
    const axis = {gap: "the gap before each one", "time in": "each one's time from coming to leaving", "time done": "when each one was done"}[words.what] ?? `each one's ${words.what}`;
    draw("text", {x: left, y: 14, class: "simpy-small"}, svg).textContent = `${axis}, ${unit}, up to ${number(scaleTop)}`;
    if (words.sameScale) {
      draw("text", {x: width - 2, y: f(y(shows.claim[1]) - 4), class: "simpy-small simpy-claimed", "text-anchor": "end"}, svg).textContent = words.claim;
    }
    layout.hit = px => {
      if (px > right + 6) return null;
      let bestAt = null, gap = Infinity;
      xs.forEach((at, i) => { const d = Math.abs(x(at) - px); if (d < gap && at <= until + 1e-9) { gap = d; bestAt = i; } });
      return gap < 12 ? bestAt : null;
    };
    const fine = numbered.filter(one => holds(shows.claim, one.value)).length, unnumbered = total - numbered.length;
    title.textContent = named;
    tally.textContent = tallied(fine, numbered.length, pulled ? 0 : unnumbered);
    if (pulled) note.textContent = elsewhere(unnumbered, aside);
    const kind = day === shows.ordinary ? `, an ordinary ${run}` : day === worst ? (missed ? ", the biggest miss" : ", the closest call") : "";
    const come = xs.filter(at => at <= until + 1e-9).length, n = values.length;
    // Whom the day's number is drawn from, in words that read right for one as for many.
    let said = !over ? opening(day + 1, pulled ? "" : kind) + `${number(until)} ${unit} in, ${come.toLocaleString("en-GB")} of the ${who} have come.`
      : Number.isFinite(today.value) ? opening(day + 1, pulled ? "" : kind) + `${words.day} ${words.said(today.value)}, ${n ? `from ${from(n)}` : `as ${nobody}`}.`
      : opening(day + 1, "") + `${nobody}, so it gives no number.`;
    if (over && day === worst && shows.began && "until" in shows.began && !pulled) said += bar;
    if (held !== null && held < xs.length) {
      said += someone(nth(held + 1), number(xs[held]), mine[held] === null ? `they did not reach the ${reached}.` : `${words.what} ${number(mine[held])} ${unit}.`);
    }
    speak(said);
    svg.setAttribute("aria-label", `${said} ${tally.textContent}`);
  }

  // Measured again whenever the width changes.
  let seen = 0;
  new ResizeObserver(() => { if (root.clientWidth !== seen) { seen = root.clientWidth; paint(); } }).observe(root);
  paint();

  return {
    // The one move, when the sentence is read: the ordinary run, played out. Where the reader picked something before it,
    // the move leaves it, and the focus, where they are.
    move() { if (chosen) return; day = ordinary; person = null; start(false); },
    pull(next) {
      stop();
      if (next === null || next === undefined) {
        world = best; pulled = null; nothing = null; days = live(best); fit(); aside = "";
        note.textContent = givenNote;
        paint();
        return;
      }
      const asked = Object.keys(next).filter(name => name !== resultName);
      const moved = Object.fromEntries(asked.filter(name => names.includes(name)).map(name => [name, next[name]]));
      const unused = asked.filter(name => !names.includes(name));
      if (!Object.keys(moved).length) {
        world = best; days = live(best); fit(); pulled = null;
        nothing = null;
        note.textContent = unused.length ? `The steps do not use ${unused.map(plain).join(" or ")}, so the days stay as they were.` : givenNote;
        paint();
        return;
      }
      const values = {...shows.world, ...moved};
      try {
        const here = numbersAt(rule, values);
        const uneven = [here.uneven ?? null, ...here.steps.map(step => step.uneven)], was = [best.uneven ?? null, ...best.steps.map(step => step.uneven)];
        if (uneven.some((value, k) => value !== was[k])) throw new Nothing("The luck was kept for the unevenness at your best guess, so another unevenness needs a new run.");
        days = live(here);
        fit();
        world = here;
        pulled = moved;
        nothing = null;
      } catch (error) {
        if (!(error instanceof Nothing)) throw error;
        nothing = `${error.message.replace(/\.$/, "").replace("more people", `more ${who}`)}. The page replays only what SimPy kept.`;
        pulled = moved;
      }
      aside = unused.length ? `The steps do not use ${unused.map(plain).join(" or ")}.` : "";
      note.textContent = aside;
      paint();
    },
    // Its mark on the claim's thread is the luck in the world on show. Each kept run leaves one stroke on the result's
    // scale at what it gave, on the side away from the scale's numbers, stacked outward where strokes meet, as in the
    // form's column, muted where it misses the claim. Runs past an end of the scale stack just beyond it, under a small
    // arrow. Where nothing was played for this world, there is no mark. The thread draws it again on every pull.
    mark(layer, chart) {
      const name = chart.result, range = chart.ranges?.[name];
      if (nothing || !name || (resultName && name !== resultName) || !range || !(range[1] > range[0])) return;
      const [lo, hi] = range, side = chart.order[0] === name && chart.order.length > 1 ? 1 : -1;
      const inward = v => {
        const t = chart.along(name, v), n = {x: -t.y, y: t.x};
        return n.x * side >= 0 ? n : {x: -n.x, y: -n.y};
      };
      const placed = [], past = {[hi]: [], [lo]: []};
      for (const {value} of days) {
        if (!Number.isFinite(value)) continue;
        if (value > hi || value < lo) { past[value > hi ? hi : lo].push(value); continue; }
        const p = chart.at(name, value);
        if (p) placed.push({value, p});
      }
      placed.sort((a, b) => a.value - b.value);
      const rows = new Map();
      let along = 0, before = null;
      for (const one of placed) {
        if (before) along += Math.hypot(one.p.x - before.x, one.p.y - before.y);
        before = one.p;
        const key = Math.round(along / 3);
        one.k = rows.get(key) ?? 0;
        rows.set(key, one.k + 1);
      }
      // Each run has the same room in a stack, so a stack's length counts its runs. Where many meet, the strokes close
      // into one bar that still ends inside the lane.
      const lane = Math.min(chart.small ? 34 : 52, chart.width * .1), most = Math.max(1, ...rows.values());
      const room = Math.min(9.5, lane / most);
      const stroke = (p, n, k, gap, value) => {
        const from = 3 + k * gap, wide = Math.max(2, gap - 1.5);
        draw("path", {d: `M${f(p.x + n.x * from)} ${f(p.y + n.y * from)}l${f(n.x * wide)} ${f(n.y * wide)}`,
          class: holds(shows.claim, value) ? "simpy-mark" : "simpy-mark simpy-mark-miss"}, layer);
      };
      for (const {value, p, k} of placed) stroke(p, inward(value), k, room, value);
      for (const end of [hi, lo]) {
        const p = past[end].length && chart.at(name, end);
        if (!p) continue;
        const t = chart.along(name, end), way = end === hi ? 1 : -1, n = inward(end), gap = Math.min(room, lane / past[end].length);
        const beyond = {x: p.x + t.x * way * 4, y: p.y + t.y * way * 4};
        past[end].forEach((value, k) => stroke(beyond, n, k, gap, value));
        const tip = {x: p.x + t.x * way * 13, y: p.y + t.y * way * 13}, base = {x: p.x + t.x * way * 8, y: p.y + t.y * way * 8};
        draw("path", {d: `M${f(tip.x)} ${f(tip.y)}L${f(base.x + n.x * 3)} ${f(base.y + n.y * 3)}L${f(base.x - n.x * 3)} ${f(base.y - n.y * 3)}Z`,
          class: "simpy-mark-past"}, layer);
      }
    },
  };
}

// Code beside the model and the formula alone: the runs as SimPy returned them. No day can be replayed here.
function runs(place, check, shows) {
  const root = make("div", "simpy-form");
  const title = make("p", "simpy-title", shows.kind === "code" ? "The runs of the code, as SimPy played them" : "Draws of the formula, with no steps in time");
  const svg = draw("svg", {class: "simpy-svg", role: "img"});
  const legend = make("p", "simpy-legend", shows.kind === "code"
    ? "Each stroke is one run's result. The page cannot replay code, so a pulled world needs the code run again."
    : "Each stroke is one draw of the formula. With no steps, nothing here plays out in time. Give steps beside the model to see days person by person.");
  const note = make("p", "simpy-note");
  // The note a pull brings has its place from the start, so that the form keeps its size.
  const away = shows.kind === "code" ? "This answer came from code beside the model, which the page cannot replay. Nothing was played for this world."
    : "Without steps there is no day to replay. Nothing was played for this world.";
  const foot = slot("simpy-foot", legend, note);
  foot.hold([[legend.textContent, away]]);
  root.append(title, svg, foot.room);
  place.append(root);
  const values = shows.runs.filter(Number.isFinite);
  const paint = () => {
    const width = Math.max(260, Math.round(root.clientWidth || 640)), height = 70;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", width);
    svg.setAttribute("height", height);
    svg.replaceChildren();
    const low = Math.min(...values, shows.claim[1]), high = Math.max(...values, shows.claim[1]);
    const x = value => 6 + (width - 12) * (value - low) / Math.max(high - low, 1e-12);
    let d = "", miss = "";
    for (const value of values) (holds(shows.claim, value) ? (d += `M${f(x(value))} 18v26`) : (miss += `M${f(x(value))} 18v26`));
    draw("path", {d, class: "simpy-run"}, svg);
    draw("path", {d: miss, class: "simpy-run simpy-miss"}, svg);
    draw("path", {d: `M${f(x(shows.claim[1]))} 10V52`, class: "simpy-limit"}, svg);
    draw("text", {x: 6, y: 64, class: "simpy-small"}, svg).textContent = number(low);
    draw("text", {x: width - 6, y: 64, class: "simpy-small", "text-anchor": "end"}, svg).textContent = number(high);
    svg.setAttribute("aria-label", `${values.length} runs from ${number(low)} to ${number(high)}`);
  };
  new ResizeObserver(paint).observe(root);
  paint();
  return {
    move() {},
    pull(world) { note.textContent = world ? away : ""; },
  };
}

export function glyph(sentence, check) {
  const shows = shown(check);
  if (!shows || shows.kind !== "steps") return null;
  let values;
  try {
    const luck = decode(shows.luck), world = numbersAt(shows.rule, shows.world);
    values = each(shows.measure, world, replay(shows.rule, world, luck[shows.ordinary ?? 0], shows.luck.grain));
  } catch { return null; }
  const width = 48, svg = document.createElementNS(svgNS, "svg");
  svg.classList.add("simpy-glyph");
  svg.setAttribute("width", width);
  svg.setAttribute("height", "10");
  svg.setAttribute("viewBox", `0 0 ${width} 10`);
  svg.setAttribute("aria-hidden", "true");
  const most = Math.max(...values, 1e-9);
  let d = "";
  values.forEach((value, i) => { if (value > 0) d += `M${f(1 + (width - 2) * i / Math.max(1, values.length - 1))} 9.5v-${f(Math.max(.8, 8.5 * value / most))}`; });
  draw("path", {d: `M0 9.5H${width}`, class: "simpy-g-base"}, svg);
  draw("path", {d, class: "simpy-g-strokes"}, svg);
  // Under the runs at the best guess that the sentence counts, else at its end. The words stay as they are.
  const counts = new RegExp(`(?<= on )\\d[\\d,]* of \\d[\\d,]* ${(shows.plural ?? "days").replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`);
  const found = [...sentence.childNodes].find(node => node.nodeType === 3 && counts.test(node.textContent));
  if (found) {
    const text = found.textContent, match = counts.exec(text);
    const counted = make("span", "simpy-counted");
    counted.append(match[0], svg);
    found.replaceWith(...[text.slice(0, match.index), counted, text.slice(match.index + match[0].length)].filter(part => part !== ""));
  } else sentence.append(svg);
  return svg;
}

export function show(place, check, context = {}) {
  const shows = shown(check);
  if (!shows) return null;
  return shows.kind === "steps" ? steps(place, check, shows, context) : runs(place, check, shows);
}
