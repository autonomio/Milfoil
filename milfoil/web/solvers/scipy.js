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
// Its own move, once, when its sentence is read, for a reader who has not picked a setting yet: the cursor walks from
// the reader's own setting to the nearest setting where even the worst found will do. Choosing which quantity is held,
// stepping along the bars and showing the numbers as a table are its own controls, inside it, each named in
// data-figure-control. A copy, where the page draws the sentence a second time, keeps its words to itself until the
// reader works in it, and its glyph plays the copy's own move. pull(world) follows the claim's thread: world is
// {name: value}, only what the reader moved. One moved quantity that SciPy held walks the cursor to the nearest setting
// it searched, and says what it found there. For any other world it says it has nothing, and shows no other world's
// answer. null goes back.
// mark(layer, chart) puts SciPy's mark on that thread: along each quantity's own scale, the stretch where even the worst
// found will do, as SciPy returned it.

const NS = "http://www.w3.org/2000/svg";
const forms = new WeakMap();  // The form last drawn for a check.
const byPlace = new WeakMap();  // Each form by the place the page drew it in.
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
// A setting the page hands over as text, so that the rounding of details leaves it whole, as a number; any other as it is.
const number = value => typeof value === "string" ? (value.trim() ? Number(value) : NaN) : value;

// A result in a few digits, as the sentence reads it. Below a thousandth it is written with a power of ten and three
// significant digits, as 2.07e-11, so that a small number never reads as 0, and 0 is never written -0.
// A number below a thousandth, in exponent form, as 2.07e-11: never 0, never -0. With places, rounded to them; without,
// every digit it has, to six.
function tiny(value, places) {
  const [digits, power] = (places === undefined ? Number(value.toPrecision(6)).toExponential() : value.toExponential(places)).split("e");
  const exponent = Number(power);
  return `${digits.includes(".") ? digits.replace(/\.?0+$/, "") : digits}e${exponent < 0 ? "-" : "+"}${String(Math.abs(exponent)).padStart(2, "0")}`;
}

export function num(value) {
  if (!finite(value)) return "no number";
  if (value === 0) return "0";
  if (Math.abs(value) < 1e-3) return tiny(value, 2);
  const rounded = Math.abs(value) >= 1000 ? Math.round(value) : Number(value.toPrecision(Math.abs(value) >= 100 ? 4 : 3));
  return (rounded + 0).toLocaleString("en-US", {maximumFractionDigits: 6});
}

// A setting rounded as the sentence rounds a quantity: to between a hundredth and a thousandth of its range. Towards
// the side where the claim still holds, where that side is known.
export function snap(value, width, toward = 0, extra = 0) {
  if (typeof value !== "number") return String(value);
  // A plan the words name with every digit is shown with every digit too.
  if (extra === null) return (+value.toPrecision(12) + 0).toLocaleString("en-US", {maximumSignificantDigits: 12});
  const digits = (width > 0 ? 2 - Math.floor(Math.log10(width)) : 3) + extra, scale = 10 ** digits;
  const scaled = value * scale;
  const shown = (toward > 0 ? Math.ceil(scaled - 1e-6) : toward < 0 ? Math.floor(scaled + 1e-6) : Math.round(scaled)) / scale;
  if (shown !== 0 && Math.abs(shown) < 1e-3) return tiny(shown);  // Rounded already, towards the side that holds.
  return (shown + 0).toLocaleString("en-US", {maximumFractionDigits: Math.max(0, digits)});
}

// A number as SciPy's sentence writes a setting, Python's format(value, ",.12g"): 12 significant digits, the thousands
// apart, and a power of ten below 1e-4 or from 1e12.
function written(value) {
  if (!finite(value)) return String(value);
  if (value === 0) return "0";
  const [mantissa, power] = value.toExponential(11).split("e"), exponent = Number(power);
  if (exponent < -4 || exponent >= 12)
    return `${mantissa.replace(/\.?0+$/, "")}e${exponent < 0 ? "-" : "+"}${String(Math.abs(exponent)).padStart(2, "0")}`;
  let fixed = Math.abs(value).toFixed(11 - exponent);
  if (fixed.includes(".")) fixed = fixed.replace(/\.?0+$/, "");
  const [whole, part] = fixed.split(".");
  return `${value < 0 ? "-" : ""}${whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",")}${part ? "." + part : ""}`;
}

// A stretch's ends rounded inwards by the sentence's steps (_ends in scipy.py): at the step its range is shown at, or
// with up to three digits more where a narrow stretch needs them to keep its ends apart. Narrower than that, the
// settings themselves. So the words never reach past the stretch, and two labels of one stretch never cross.
function inward(row, value, up, extra) {
  if (row.whole) return (up ? Math.ceil(value - 1e-9) : Math.floor(value + 1e-9)) + 0;
  // "1e-4" and not 10 ** -4: JavaScript's power misses Python's 10.0 ** -4 by its last bit.
  const digits = 2 + extra - Math.floor(Math.log10(row.high - row.low));
  // An edge that sits on the step, or on one a tenth as fine, as 6,250 does in a range of 10,000, is shown as it is.
  for (const more of [0, 1]) {
    const scale = Number(`1e${digits + more}`);
    if (Math.abs(value * scale - Math.round(value * scale)) < 1e-3) return Math.round(value * scale) / scale + 0;
  }
  const scale = Number(`1e${digits}`);
  return (up ? Math.ceil(value * scale - 1e-6) : Math.floor(value * scale + 1e-6)) / scale + 0;
}

function ends(row, low, high) {
  const first = low <= row.low, last = high >= row.high;
  for (let extra = 0; extra < 4; extra++) {
    const up = inward(row, low, true, extra), down = inward(row, high, false, extra);
    if (first ? down > row.low : last ? up < row.high : up < down) return [up, down];
  }
  return [low, high];
}

// The k-th stretch of a quantity where even the worst found will do, as SciPy's words say it: "at every a SciPy tried
// from 0.474 to 0.479", or for the one setting tried there, "at a 0.821274, the only a SciPy tried there that holds".
// Again, for a second stretch of the same quantity, only where: "from 0.61 on". null: the whole range.
export function stretchSaid(row, k, again = false) {
  const name = label(row.name), where = row.said ? row.said[k] : whereOf(row, ...row.holds[k]);
  if (typeof where !== "string") return null;
  if (where.startsWith("at ")) return `at ${name} ${where.slice(3)}, the only ${name} SciPy tried there that holds`;
  return again ? where : `at every ${name} SciPy tried ${where}`;
}

// Where one stretch lies, as the words write it: up to, from … on, from … to, or at the one setting tried there. The
// shared model hands this over with the page (_where in scipy.py), since the page's numbers are cut to six digits:
// worded again from them, an end could round past the stretch, or a setting lose its digits. A plan written as code
// has no room for it on a page bounded before it runs, so here it is worded from the page's numbers by the same rules:
// a choice as _held_scope says it, its unit after each number; an unknown as _where does.
function whereOf(row, low, high) {
  if (low <= row.low && high >= row.high) return null;
  // A unit after the number, as _after in small_model.py writes it: up to 24 characters, counted as Python counts them.
  const [up, down] = ends(row, low, high), unit = row.unit && [...row.unit].length <= 24 ? ` ${row.unit}` : "";
  if (row.decision) {
    const shown = [written(up) + unit, written(down) + unit], tol = 1e-9 * (1 + Math.abs(row.high - row.low));
    return shown[0] === shown[1] ? `at ${shown[0]}` : up >= down ? `from ${shown[0]} to ${shown[1]}` : low <= row.low + tol ? `up to ${shown[1]}`
      : high >= row.high - tol ? `from ${shown[0]} on` : `from ${shown[0]} to ${shown[1]}`;
  }
  const first = low <= row.low, last = high >= row.high;
  return !first && !last && written(up) === written(down) ? `at ${written(up)}${unit}` : first ? `up to ${written(down)}${unit}`
    : last ? `from ${written(up)}${unit} on` : `from ${written(up)} to ${written(down)}${unit}`;
}

// What SciPy handed over, the same for the shared model and for a plan written as code.
function read(check) {
  const shows = check?.details?.shows;
  if (!shows?.reach || !shows?.result) return null;
  // The limit comes as text, which the page's six digits leave as the claim gives it; a check stored before, as a number.
  const [op, given] = shows.result.claim || [], limit = number(given);
  if (!OPS[op] || !finite(limit)) return null;
  const code = !!shows.decide;
  const rows = [];
  for (const name of shows.order || Object.keys(shows.reach)) {
    const reach = shows.reach[name];
    if (!Array.isArray(reach) || !reach.length) continue;
    const decide = shows.decide?.[name], known = shows.quantities?.[name];
    if (!decide && !known) continue;
    const options = decide?.options || null, at = value => options ? value : number(value);
    // Each stretch's ends as SciPy found them, to 12 digits, as text. A check stored before they came had them only in
    // holds, cut to six digits; the options that hold come there still.
    const ends = shows.holds_at?.[name];
    const exact = !options && Array.isArray(ends) && ends.every(pair => Array.isArray(pair) && pair.length === 2 && pair.every(end => finite(number(end))));
    const holds = exact ? ends.map(pair => pair.map(number)) : shows.holds?.[name] || [];
    // Each stretch of a range in SciPy's own words, where the page has them.
    const given = shows.holds_said?.[name], said = !options && Array.isArray(given) && given.length === holds.length ? given : null;
    // A bar of the code names at most two of the needs its worst breaks, beside how many it breaks.
    // A result beside the limit that six digits would carry across it comes as text, with the digits that keep it on its side.
    const cell = (row, i, meets) => ({at: at(row[0]), best: number(row[1]), worst: number(row[2]), worstBroken: code ? row[3] || [] : [],
                                      brokenCount: code ? row[4] ?? (row[3] || []).length : 0, meets: !!meets?.[i]});
    const bars = reach.map((row, i) => cell(row, i, shows.meets?.[name]));
    const low = options ? 0 : number((decide || known).low), high = options ? options.length - 1 : number((decide || known).high);
    rows.push({
      name, options, bars, low, high, width: options ? 0 : high - low,
      unit: (decide || known).unit || "", choice: !!decide || !!known?.choice, decision: !!decide, whole: !!decide?.whole,
      own: at(decide ? decide.anyway : known.best), best: decide ? at(decide.best) : null, holds, said,
      anyway: !decide && Array.isArray(shows.anyway_reach?.[name])
        ? shows.anyway_reach[name].map((row, i) => cell(row, i, shows.anyway_meets?.[name])) : null,
    });
  }
  if (!rows.length) return null;
  const values = rows.flatMap(row => row.bars.flatMap(bar => [bar.best, bar.worst])).filter(finite);
  // Each choice by name, in the plan's own order: a desk that stores the check may have sorted the keys of decide.
  // The plan's results as numbers: one that six digits would carry across the limit comes as text.
  const plan = shows.plan ? {...shows.plan, value: number(shows.plan.value), mine: number(shows.plan.mine)} : {};
  const order = (shows.order || Object.keys(shows.decide || {})).filter(name => shows.decide && name in shows.decide);
  // Each plan with the digits its words take: as many as it needs to give what is said of it.
  const digits = plan.digits || {}, extra = key => key in digits ? digits[key] : 0;
  const chosen = (row, key) => row.options ? row[key] : number(row[key]);
  const anyway = code ? {
    best: shows.best?.anyway?.[0], worst: shows.worst?.anyway?.[0], value: plan.mine,
    plan: Object.fromEntries(order.map(name => [name, chosen(shows.decide[name], "anyway")])),
    bestPlan: Object.fromEntries(order.map(name => [name, chosen(shows.decide[name], "best")])),
    extra: {plan: extra("anyway"), bestPlan: extra("plan")},
    // Each choice as the words write it: the number above is tidied, and rounded again it could break a need.
    said: {plan: plan.said?.anyway || {}, bestPlan: plan.said?.plan || {}},
  } : null;
  // Only trying every plan, or milp's proof, makes a plan the best: one a search found is said to be found. Where it breaks
  // a need, no plan keeps every need, and it is the closest, as the words call it.
  const best = (code && (plan.broken || []).length ? "closest plan" : "best plan") + (code && !["every", "proved"].includes(plan.how) ? " found" : "");
  return {shows: shows.plan ? {...shows, plan} : shows, rows, op, limit, code, best, result: shows.result, needs: (shows.needs || []).map(need => need.text), rough: new Set(shows.rough || []),
          bad: op === "<" || op === "<=" ? 1 : -1, span: values.length ? Math.max(...values) - Math.min(...values) : 0, anyway};
}

// What the reader's own setting is called.
function ownWords(form, row) {
  if (row.decision) return "you would";
  return row.choice ? "you lean to" : "best guess";
}

// The rest of a plan, in words: every choice but one, as the plan has it.
function planWords(form, which, but) {
  return Object.entries(form.anyway?.[which] || {}).filter(([name]) => name !== but)
    .map(([name, value]) => `${label(name)} ${planSetting(form, form.rows.find(row => row.name === name) || {name, options: true}, which, value)}`).join(" and ");
}

// One choice of a plan, as the words write it where they do.
function planSetting(form, row, which, value) {
  const said = form.anyway?.said?.[which]?.[row.name];
  return said !== undefined ? said + (row.unit ? " " + row.unit : "") : setting(row, value, 0, form.anyway?.extra?.[which] ?? 0);
}

// The needs a bar's worst breaks: the first two by name, and how many more.
function brokenWords(form, bar) {
  const names = bar.worstBroken.map(n => form.needs[n] || "a need"), more = bar.brokenCount - names.length;
  return more > 0 ? `${names.join(", ")} and ${more} more` : names.join(" and ");
}

// A whole range that holds, and one that nowhere does, rest on the settings SciPy tried as a stretch does: they come first.
const everywhere = form => `At every setting SciPy tried, even the worst it found was ${claimWords(form)}`;
const nowhere = form => `At no setting SciPy tried was even the worst it found ${claimWords(form)}`;

// The claim as the sentence words it: the limit with every digit it has, to twelve, so that it reads as the claim tested.
function claimWords(form) {
  return `${OPS[form.op]} ${written(form.limit)}${form.result.unit ? " " + form.result.unit : ""}`;
}

const COMPARE = {"<": (a, b) => a < b, "<=": (a, b) => a <= b, ">": (a, b) => a > b, ">=": (a, b) => a >= b};

// Whether a result keeps the claim. Within a billionth of the limit it counts as the limit, as the sentence counts it.
function keeps(form, value) {
  if (Math.abs(value - form.limit) <= 1e-9 * Math.max(1, Math.abs(form.limit))) return form.op === "<=" || form.op === ">=";
  return COMPARE[form.op](value, form.limit);
}

// A result set beside the claim's limit, as the sentence reads one out: four significant digits, or every whole digit
// from a thousand, and more until it falls on the same side of the limit as its value does.
function beside(form, value) {
  if (!finite(value) || value === 0 || !finite(form.limit)) return num(value);
  const side = keeps(form, value);
  let n = Math.abs(value) >= 1000 ? Math.floor(Math.log10(Math.abs(value))) + 1 : 4;
  while (n < 12 && keeps(form, Number(value.toPrecision(n))) !== side) n++;
  const shown = Number(value.toPrecision(n)) + 0;
  return Math.abs(shown) < 1e-3 ? tiny(shown, n - 1) : shown.toLocaleString("en-US", {maximumSignificantDigits: n});
}

function setting(row, value, toward = 0, extra = 0) {
  if (row.options) return String(value);
  // A whole choice is said whole: 136 chairs stay 136, whatever the width of their range.
  const shown = row.whole ? (toward > 0 ? Math.ceil(value - 1e-9) : toward < 0 ? Math.floor(value + 1e-9) : Math.round(value)).toLocaleString("en-US")
    : snap(value, row.width, toward, extra);
  return shown + (row.unit ? " " + row.unit : "");
}

// The setting a quantity's stretches are named nearest: the best plan's for a choice of a plan, as its words name the
// stretch there; else the reader's own.
function reference(form, row) {
  return form.code && row.decision && row.best !== null && row.best !== undefined ? row.best : row.own;
}

// Where even the worst found will do, for one quantity, in words: the stretches nearest a setting, the reader's own unless
// another is given, each as the sentence says it, and how many more there are.
function stretchWords(form, row, at = reference(form, row)) {
  if (row.options) {
    if (!row.holds.length) return null;
    return row.holds.length === row.options.length ? null : `With ${label(row.name)} ${row.holds.join(" or ")}, even the worst SciPy found was ${claimWords(form)}`;
  }
  const parts = stretchParts(form, row, at);
  if (!parts?.named.length) return null;
  const more = parts.count - parts.named.length;
  return `${cap(parts.named.join(", and "))}${more ? `, and in ${more} more stretch${more > 1 ? "es" : ""}` : ""}, ` +
    `even the worst it found was ${claimWords(form)}`;
}

const NAMED = 2;  // Stretches one line names, as the sentence names at most two. It counts the rest.

// The stretches of a range where even the worst found will do, nearest a setting first. For what a choice of the shared
// model is leant to, by their middles, as its sentence picks them; for any other setting, a pulled one too, by the nearer
// end, 0 inside: so a pulled setting's own stretch comes first. Of two as near as a millionth of the range can tell,
// the first, as the sentence keeps them. The first NAMED in words, and how many there are. null: the whole range.
function stretchParts(form, row, at) {
  if (row.holds.some((_, k) => stretchSaid(row, k) === null)) return null;
  const middle = !form.code && row.choice && at === reference(form, row);
  const away = ([low, high]) => middle ? Math.abs(low + high - 2 * at)
    : low <= at && at <= high ? 0 : Math.min(Math.abs(at - low), Math.abs(at - high));
  const tie = 1e-6 * Math.max(Math.abs(row.low), Math.abs(row.high), row.high - row.low);
  const sorted = row.holds.map((pair, k) => [away(pair), k]).sort((p, q) => Math.abs(p[0] - q[0]) > tie ? p[0] - q[0] : p[1] - q[1])
    .map(([, k]) => k);
  return {named: sorted.slice(0, NAMED).map((k, i) => stretchSaid(row, k, i > 0)), count: sorted.length};
}

function nearest(row, value) {
  if (row.options) return row.bars.findIndex(bar => String(bar.at) === String(value));
  let best = 0;
  row.bars.forEach((bar, i) => { if (Math.abs(bar.at - value) < Math.abs(row.bars[best].at - value)) best = i; });
  return best;
}

// Where a pulled setting lies against the stretches: inside one as its words write it, or outside every one SciPy found.
// Between the two, it lies at a stretch's edge: inside where SciPy found it ends, past where its words round that end in.
function lying(row, value) {
  const near = 1e-12 * Math.max(1, Math.abs(value));
  for (const [low, high] of row.holds) {
    if (value < low - near || value > high + near) continue;
    const first = low <= row.low, last = high >= row.high, [up, down] = ends(row, low, high);
    if (!first && value < up - near) return {edge: "start", words: up, found: low};
    if (!last && value > down + near) return {edge: "end", words: down, found: high};
    return {inside: true};
  }
  return {inside: false};
}

// A pulled setting and the bars either side, written with the digits that tell the three apart, the setting on its own
// side of each end the page names, SciPy's and the words'. A whole choice pulled to a whole number is said whole.
function pulledSettings(row, value, near) {
  const unit = row.unit ? " " + row.unit : "", whole = row.whole && Number.isInteger(value);
  near = near.filter(Boolean);
  const marks = row.holds.flatMap(([low, high]) => {
    const first = low <= row.low, last = high >= row.high, [up, down] = first && last ? [] : ends(row, low, high);
    return first && last ? [] : [...(first ? [] : [low, up]), ...(last ? [] : [high, down])];
  });
  const at = extra => whole && extra === 0 ? setting(row, value) : snap(value, row.width, 0, extra) + unit;
  for (const extra of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) {
    const text = at(extra), bars = near.map(bar => setting(row, bar.at, 0, extra));
    const shown = Number(text.slice(0, text.length - unit.length).replaceAll(",", ""));
    if (new Set([text, ...bars]).size === bars.length + 1 && marks.every(end => Math.sign(shown - end) === Math.sign(value - end))) return [text, bars];
  }
  return [snap(value, row.width, 0, null) + unit, near.map(bar => setting(row, bar.at, 0, null))];
}

// The words for one bar: what the search found with the quantity held there.
function barWords(form, row, i, nearestBar = false) {
  const bar = row.bars[i];
  const broken = bar.worstBroken.length ? `, where it breaks ${brokenWords(form, bar)}` : "";
  const range = finite(bar.best) && finite(bar.worst) && Math.abs(bar.best - bar.worst) > 1e-9 * Math.max(1, Math.abs(bar.worst))
    ? `the best a search found is ${beside(form, bar.best)} and the worst ${beside(form, bar.worst)}` : `a search found ${beside(form, bar.worst)}`;
  const verdict = verdictWords(form, bar);
  if (nearestBar) return `The nearest bar, ${setting(row, bar.at)}: ${range}${broken}, so ${verdict}.`;
  return `${cap(label(row.name))} ${setting(row, bar.at)}: ${range}${broken}. ${cap(verdict)}.`;
}

// Whether even the worst found at one bar will do, and by how little it misses when it misses by little.
function verdictWords(form, bar) {
  if (bar.meets) return "even the worst found is " + claimWords(form);
  if (bar.worstBroken.length) return "a plan that breaks a need does not count";
  const gap = Math.abs(bar.worst - form.limit), unit = form.result.unit ? " " + form.result.unit : "";
  if (finite(bar.worst) && gap <= 1e-9 * Math.max(1, Math.abs(form.limit))) return `the worst found sits on your limit, so it is not ${claimWords(form)}`;
  if (finite(bar.worst) && gap <= 0.02 * Math.max(Math.abs(form.limit), form.span)) return `the worst found is just ${form.bad > 0 ? "over" : "under"} ${written(form.limit)}${unit}`;
  return "the worst found is not " + claimWords(form);
}

function shortVerdict(form, bar) {
  if (bar.meets) return claimWords(form);
  if (bar.worstBroken.length) return "breaks a need";
  const gap = Math.abs(bar.worst - form.limit), unit = form.result.unit ? " " + form.result.unit : "";
  if (finite(bar.worst) && gap <= 1e-9 * Math.max(1, Math.abs(form.limit))) return "on your limit";
  if (finite(bar.worst) && gap <= 0.02 * Math.max(Math.abs(form.limit), form.span)) return `just ${form.bad > 0 ? "over" : "under"} ${written(form.limit)}${unit}`;
  return "not " + claimWords(form);
}

// ------------------------------------------------------------------ the glyph under the sentence's number

function wrap(sentence, text, mark) {
  if (!text || typeof document.createTreeWalker !== "function") return false;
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
                  class: bar.worstBroken.length ? "broken" : bar.meets ? "inside" : "beyond"}, svg);  // As the form colours it.
  });
  draw("line", {x1: 0, x2: 36, y1: y(form.limit), y2: y(form.limit), class: "limit"}, svg);
  const shows = check.details.shows;
  if (!wrap(sentence, shows.token ? String(shows.token).split(" ")[0] : "", mark)) sentence.append(" ", mark);
  // The page draws each sentence's form right after it. A sentence drawn twice, as the full record repeats the reading's,
  // has a form of its own each time, so each glyph plays the move of the form after its own sentence. A press on it counts
  // as working in that form.
  mark.addEventListener("click", () => {
    const siblings = [...(sentence.parentNode?.children ?? [])], at = siblings.indexOf(sentence);
    (at >= 0 && byPlace.get(siblings[at + 1]) || forms.get(check))?.replay(mark);
  });
}

// ------------------------------------------------------------------ the form beside the sentence

const SIZE = {top: 28, right: 18, bottom: 58, left: 50};

// The ticks on the result's scale, each with the places its step needs, so that no two read alike.
function tickTexts(values) {
  let places = 0;
  while (places < 12 && values.some(t => Math.abs(Number(t.toFixed(places)) - t) > 1e-9 * Math.max(1, Math.abs(t)))) places++;
  return values.map(t => t === 0 ? "0" : Math.abs(t) < 1e-3 ? tiny(t) : (t + 0).toLocaleString("en-US", {maximumFractionDigits: places}));
}

// How wide a text is drawn: as the page lays it out, or, where it is not laid out, 7.5 px a character, as a digit is.
function drawnWidth(svg, text, kind) {
  const probe = draw("text", {x: 0, y: -40, visibility: "hidden", "aria-hidden": "true", class: kind}, svg, text);
  let drawn = 0;
  try { drawn = probe.getComputedTextLength(); } catch { drawn = 0; }
  probe.remove();
  return drawn > 0 ? drawn : 7.5 * text.length;
}

function ticks(lo, hi, count = 4, whole = false) {
  const raw = (hi - lo) / count, power = 10 ** Math.floor(Math.log10(raw || 1));
  // Where every value is whole, so is every step: a rank has no 2.5.
  const step = [1, 2, 2.5, 5, 10].map(f => f * power).filter(f => !whole || (f >= 1 && Number.isInteger(f))).find(f => f >= raw)
    || (whole ? Math.max(1, Math.ceil(raw)) : raw);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) out.push(Number(t.toPrecision(12)));
  return out;
}

// The scale for the result: every best and worst found and the limit, without letting one far bar flatten the rest.
function scale(form, row, extra = []) {
  const ends = [...row.bars.flatMap(bar => [bar.best, bar.worst]), ...extra].filter(finite);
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
  if (tabs) {
    tabs.setAttribute("role", "group");
    tabs.setAttribute("aria-label", "Which quantity runs along the bottom");
    el("span", "scipy-tabs-label", "Along the bottom:", tabs).setAttribute("aria-hidden", "true");
  }
  // Each control has a name of its own, so that the one that had the focus gets it back when the page draws the claim again.
  const chart = el("div", "scipy-chart", "", place);
  chart.tabIndex = 0;
  chart.dataset.figureControl = "scipy-chart";
  const legend = el("ul", "scipy-key", "", place);
  legend.setAttribute("aria-label", "What the marks mean");
  const caption = el("p", "scipy-caption", "", place);
  const reading = el("p", "scipy-reading", "", place);
  // Where the page draws the sentence a second time, as the full record does, the copy speaks only while the reader works
  // in it, so that a pull both forms answer is read out once, by the reading's.
  // A press on the copy's glyph counts as working in it too, until the focus leaves the glyph or the page pulls a thread.
  reading.setAttribute("aria-live", context?.copy ? "off" : "polite");
  // The page's voice keeps the reading's words to the claim's item, and a copy's to the copy and the sentence it is drawn
  // after, which holds its glyph: a claim the page puts back for another claim's pull says nothing, and a drag is read out
  // once, when it ends. Without it, the form keeps its own live region as below.
  const voiced = typeof context?.voice === "function", siblings = [...(place.parentNode?.children ?? [])];
  const sentence = siblings[siblings.indexOf(place) - 1] ?? null;
  const say = voiced ? context.voice(reading, () => context.copy ? [place, sentence] : place.closest?.("li") ?? place)
    : text => { reading.textContent = text; };
  const quiet = event => {
    if (!place.contains(event?.relatedTarget ?? null)) reading.setAttribute("aria-live", "off");
  };
  function asked(glyph) {
    if (voiced || !context?.copy || !glyph) return;
    reading.setAttribute("aria-live", "polite");
    glyph.addEventListener("focusout", quiet, {once: true});
  }
  if (context?.copy && !voiced) {
    place.addEventListener("focusin", () => reading.setAttribute("aria-live", "polite"));
    place.addEventListener("focusout", quiet);
  }
  const more = el("button", "scipy-more", "Show the numbers", place);
  more.type = "button";
  more.dataset.figureControl = "scipy-numbers";
  more.setAttribute("aria-expanded", "false");
  const table = el("div", "scipy-table", "", place);
  table.hidden = true;
  // chosen: the reader has picked a setting, with the keys or on a bar. The page's one move is for a reader who has not
  // picked one yet, so it leaves what they picked as it is. A tab only changes which quantity is held, so after one the
  // move still plays, along that quantity.
  const state = {row: 0, cursor: null, exact: null, pulled: null, timer: null, nothing: null, world: null, chosen: false};

  const buttons = form.rows.map((row, i) => {
    if (!tabs) return null;
    const button = el("button", "scipy-tab", label(row.name), tabs);
    button.type = "button";
    button.dataset.figureControl = `scipy-tab-${row.name}`;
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
      parts.push(`${cap(form.best)}: ${label(r.name)} ${planSetting(form, r, "bestPlan", r.best)}. ` +
        `What you would do anyway: ${planSetting(form, r, "plan", r.own)}.`);
      const at = r.bars.find(bar => r.options ? String(bar.at) === String(r.best) : Math.abs(bar.at - r.best) <= 1e-9 * Math.max(1, Math.abs(r.best)));
      if (at?.worstBroken.length) {
        const needs = brokenWords(form, at);
        parts.push((form.shows.plan?.broken || []).length ? `The worst found there breaks ${needs}.`
          : `As you expect, the ${form.best} keeps every need, but the worst found there breaks ${needs}.`);
      }
    }
    if (words) parts.push(words + ".");
    else if (r.holds.length) parts.push(`${everywhere(form)}.`);
    else parts.push(`${nowhere(form)}.`);
    if (ownBar && !form.code) {
      // The bar nearest the reader's own setting, called that setting only where it stands there: between two bars the
      // worst found at the setting itself can differ, as the sentence gives it.
      const own = r.choice ? "what you lean to" : "the best guess";
      const there = r.options || Math.abs(ownBar.at - r.own) <= 1e-9 * Math.max(1, Math.abs(r.own));
      // Off it, the bar is written with every digit the page holds, as no pulled value between two bars is.
      parts.push(`At ${there ? own : "the bar nearest " + own}, ${there ? setting(r, ownBar.at) : setting(r, ownBar.at, 0, null)}, ` +
        `the worst found is ${beside(form, ownBar.worst)}: ` +
        `${ownBar.meets ? claimWords(form) : "not " + claimWords(form)}.`);
    }
    return parts.join(" ");
  }

  function choose(i) {
    state.row = i;
    state.exact = null;
    buttons.forEach((button, j) => button?.setAttribute("aria-pressed", String(j === i)));
    const r = row();
    state.cursor = null;
    head.textContent = headline();
    const flat = r.bars.every(bar => !finite(bar.best) || !finite(bar.worst) || Math.abs(bar.best - bar.worst) <= 1e-9 * Math.max(1, Math.abs(bar.worst)));
    const broken = [...new Set(r.bars.flatMap(bar => bar.worstBroken))].map(n => form.needs[n] || "a need");
    if (r.bars.some(bar => bar.brokenCount > bar.worstBroken.length)) broken.push("another need");
    const kept = form.code ? planWords(form, "bestPlan", r.decision ? r.name : null) : "";
    const held = kept ? `, with ${r.decision ? "the rest of the " + form.best : "the " + form.best} (${kept})` : "";
    caption.textContent = `${r.bars.length} ${r.options ? "options" : "settings"} of ${label(r.name)}, a bar each${held}: from the best to the worst a ` +
      `search found with every ${r.decision ? "" : "other "}unknown anywhere in its range. ` +
      (flat ? "Here the best and the worst found are the same, so each bar is a dash. " : "") +
      (broken.length ? `Grey bars break ${broken.join(" or ")}. ` : "") +
      (r.holds.length && !r.options ? (form.code ? "SciPy found the strip's edges by halving between bars. "
        : "Between two bars that both do, SciPy searched the middle too, and it found the strip's edges by halving, to a thousandth of the range. ") : "") +
      (form.rough.has(r.name) ? `It ran out of searches before it had searched every point it would between the bars of ${label(r.name)}. ` : "") +
      "The worst is the worst a search found, not a proof.";
    paint();
    fill();
    // Said aloud as the tab changes: the quantity now held, at the reader's own setting.
    point(Math.max(0, target(r).from));
  }

  function paint() {
    chart.replaceChildren();
    const r = row(), width = Math.max(260, Math.round(chart.clientWidth || place.clientWidth || 640));
    const bottom = form.code ? 78 : SIZE.bottom, height = (width < 420 ? 230 : 250) + bottom - SIZE.bottom;
    // What they would do anyway, as a whole plan, where the bar at its setting keeps the rest of the best plan instead.
    const whole = form.code && r.decision && planWords(form, "plan", r.name) !== planWords(form, "bestPlan", r.name) &&
      finite(form.anyway.best) && finite(form.anyway.worst);
    const plan = form.code ? form.shows.plan || {} : {};
    const alone = form.code && r.decision && r.best !== null && r.best !== undefined && !r.options &&
      !r.bars.some(bar => Math.abs(bar.at - r.best) <= 1e-9 * Math.max(1, Math.abs(r.best))) &&
      finite(form.shows.best?.plan?.[0]) && finite(form.shows.worst?.plan?.[0]);
    const extra = [...(whole ? [form.anyway.best, form.anyway.worst] : []), ...(alone ? [form.shows.best.plan[0], form.shows.worst.plan[0]] : []),
                   ...(r.anyway || []).flatMap(bar => [bar.best, bar.worst])];
    const {lo, hi, clipLo, clipHi} = scale(form, r, extra);
    const clip = value => Math.min(Math.max(value, clipLo), clipHi);
    const plotH = height - SIZE.top - bottom;
    const y = value => SIZE.top + plotH * (hi - value) / (hi - lo);
    const svg = draw("svg", {viewBox: `0 0 ${width} ${height}`, width, height, role: "img",
      "aria-label": `${cap(label(form.result.name))} with ${label(r.name)} held at ${r.bars.length} settings: the best and the worst a search found at each.`}, chart);
    // The result's scale: its ticks, each with the places its step needs, and the limit as the claim gives it. The margin
    // on the left fits the widest of them.
    const integral = [...r.bars.flatMap(bar => [bar.best, bar.worst]), ...extra, form.limit].filter(finite).every(Number.isInteger);
    const steps = ticks(Math.max(lo, clipLo), Math.min(hi, clipHi), 4, integral), stepTexts = tickTexts(steps), limitText = written(form.limit);
    const apart = t => Math.abs(y(t) - y(form.limit)) > 14;
    const left = Math.max(SIZE.left, Math.ceil(Math.max(...[limitText, ...stepTexts.filter((_, k) => apart(steps[k]))]
      .map((text, k) => drawnWidth(svg, text, k ? "tick" : "limit-tick")))) + 10);
    const plotW = width - left - SIZE.right;
    const n = r.bars.length, pad = r.options ? 0 : Math.min(18, plotW / n / 2);
    const x = r.options ? i => left + plotW * (i + .5) / n : value => left + pad + (plotW - 2 * pad) * (value - r.low) / (r.high - r.low || 1);
    const xAt = i => r.options ? x(i) : x(r.bars[i].at);
    steps.forEach((t, k) => {
      draw("line", {x1: left, x2: width - SIZE.right, y1: y(t), y2: y(t), class: "grid"}, svg);
      if (apart(t)) draw("text", {x: left - 6, y: y(t) + 4, class: "tick", "text-anchor": "end"}, svg, stepTexts[k]);
    });
    draw("text", {x: left - 6, y: y(form.limit) + 4, class: "limit-tick", "text-anchor": "end"}, svg, limitText);
    draw("text", {x: left - 6, y: 14, class: "axis", "text-anchor": "start"}, svg,
      `${label(form.result.name)}${form.result.unit ? " (" + form.result.unit + ")" : ""}`).setAttribute("x", 4);
    // The limit.
    draw("line", {x1: left, x2: width - SIZE.right, y1: y(form.limit), y2: y(form.limit), class: "limit"}, svg);

    // Where even the worst found will do, along the bottom.
    const base = SIZE.top + plotH;
    draw("line", {x1: left, x2: width - SIZE.right, y1: base, y2: base, class: "axis-line"}, svg);
    if (r.options) {
      r.bars.forEach((bar, i) => { if (bar.meets) draw("rect", {x: x(i) - plotW / n / 2 + 2, y: base + 3, width: plotW / n - 4, height: 5, class: "holds"}, svg); });
    } else {
      for (const [low, high] of r.holds) {
        draw("rect", {x: x(low), y: base + 3, width: Math.max(2, x(high) - x(low)), height: 5, class: "holds"}, svg);
        for (const end of [low, high]) {
          if (end > r.low + 1e-12 * Math.max(1, Math.abs(r.low)) && end < r.high - 1e-12 * Math.max(1, Math.abs(r.high))) {
            draw("line", {x1: x(end), x2: x(end), y1: SIZE.top, y2: base + 3, class: "holds-edge"}, svg);
          }
        }
      }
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
      else if (!bar.meets && beyondBottom - beyondTop < 3) {
        draw("rect", {x: cx - barW / 2, y: form.bad > 0 ? edge - 3 : edge, width: barW, height: 3, rx: 1.5, class: "beyond"}, group);
      }
      if (bar.worst > clipHi || bar.worst < clipLo) {
        const tip = bar.worst > clipHi ? y(clipHi) : y(clipLo), dir = bar.worst > clipHi ? -1 : 1;
        draw("path", {d: `M${cx - barW / 2} ${tip} L${cx} ${tip + dir * 6} L${cx + barW / 2} ${tip} Z`, class: "beyond"}, group);
        clipped.push({at: cx, y: tip + dir * 9 + (dir > 0 ? 9 : 0), text: beside(form, bar.worst), group});
      }
      if (bar.worstBroken.length) draw("text", {x: cx, y: (top + bottom) / 2 + 4, class: "broken-mark", "text-anchor": "middle"}, group, "✕");
      const hit = draw("rect", {x: cx - Math.max(barW, plotW / n) / 2, y: SIZE.top, width: Math.max(barW, plotW / n), height: plotH, class: "hit"}, group);
      hit.addEventListener("click", () => { stop(); state.chosen = true; state.pulled = null; state.nothing = null; point(i); });
    });
    const boxes = [];
    const capsule = (cx, best, worst, value, kind) => {
      const a = Math.min(Math.max(best, clipLo), clipHi), b = Math.min(Math.max(worst, clipLo), clipHi);
      const top = Math.min(y(a), y(b)), height = Math.max(3, Math.abs(y(a) - y(b)));
      draw("rect", {x: cx - barW / 2 + .75, y: top, width: barW - 1.5, height, rx: barW / 2, class: kind}, svg);
      if (finite(value)) draw("circle", {cx, cy: y(Math.min(Math.max(value, clipLo), clipHi)), r: 2.2, class: kind + "-dot"}, svg);
      boxes.push([cx - barW / 2 - 2, cx + barW / 2 + 2, top - 2, top + height + 2]);
    };
    if (alone) capsule(x(r.best), form.shows.best.plan[0], form.shows.worst.plan[0], plan.value, "best-plan");
    (r.anyway || []).forEach((bar, i) => {
      if (finite(bar.best) && finite(bar.worst)) capsule(xAt(i) + barW * 1.15, bar.best, bar.worst, null, "anyway");
    });
    if (whole) {
      const own = r.options ? r.options.findIndex(o => String(o) === String(r.own)) : -1;
      const at = (r.options ? x(own) : x(r.own)), side = at + barW * 1.6 > width - SIZE.right ? -1 : 1;
      const a = Math.min(Math.max(form.anyway.best, clipLo), clipHi), b = Math.min(Math.max(form.anyway.worst, clipLo), clipHi);
      const top = Math.min(y(a), y(b)), height = Math.max(3, Math.abs(y(a) - y(b)));
      // Over its own triangle, unless the bar at that setting is in the way: then just beside it.
      const there = r.bars.find(bar => r.options ? String(bar.at) === String(r.own) : Math.abs(bar.at - r.own) <= 1e-9 * Math.max(1, Math.abs(r.own)));
      const covers = there && finite(there.best) && finite(there.worst) &&
        Math.min(y(clip(there.best)), y(clip(there.worst))) - 6 < top + height && Math.max(y(clip(there.best)), y(clip(there.worst))) + 6 > top;
      const cx = covers ? at + side * barW * 1.15 : at;
      draw("rect", {x: cx - barW / 2 + .75, y: top, width: barW - 1.5, height, rx: barW / 2, class: "anyway"}, svg);
      boxes.push([cx - barW / 2 - 2, cx + barW / 2 + 2, top - 2, top + height + 2]);
      if (finite(form.anyway.value)) draw("circle", {cx, cy: y(Math.min(Math.max(form.anyway.value, clipLo), clipHi)), r: 2.2, class: "anyway-dot"}, svg);
    }
    // Far values past the scale's end, named where there is room: the farthest first.
    const named = [];
    for (const one of [...clipped].sort((a, b) => Number(b.text.replace(/,/g, "")) - Number(a.text.replace(/,/g, "")))) {
      if (named.every(other => Math.abs(other.at - one.at) > 7 * Math.max(one.text.length, other.text.length) + 4)) named.push(one);
    }
    for (const one of named) draw("text", {x: one.at, y: one.y, class: "clip", "text-anchor": "middle"}, one.group, one.text);
    if (clipped.length) {
      const cut = form.bad > 0 ? y(clipHi) : y(clipLo);
      draw("line", {x1: left, x2: width - SIZE.right, y1: cut, y2: cut, class: "cut"}, svg);
    }
    // The limit's words, where they cover the fewest bars: above the line or below it, at one end or the other.
    r.bars.forEach((bar, i) => {
      if (finite(bar.best) && finite(bar.worst)) boxes.push([xAt(i) - barW / 2 - 2, xAt(i) + barW / 2 + 2,
        Math.min(y(clip(bar.best)), y(clip(bar.worst))) - 15, Math.max(y(clip(bar.best)), y(clip(bar.worst))) + 2]);
    });
    const words = `your limit: ${claimWords(form)}`, wide = words.length * 6.6 + 6, spots = [];
    for (const drop of [-7, 16]) for (const right of [false, true]) {
      const x0 = right ? width - SIZE.right - 4 - wide : left + 4, line = y(form.limit) + drop;
      if (line - 12 < SIZE.top - 12 || line + 3 > base) continue;
      spots.push({right, drop, hits: boxes.filter(([a, b, c, d]) => a < x0 + wide && b > x0 && c < line + 3 && d > line - 12).length});
    }
    const spot = spots.sort((p, q) => p.hits - q.hits)[0];
    if (spot && !spot.hits) {
      const limitBox = draw("rect", {class: "limit-box", rx: 3}, svg);
      const limitText = draw("text", {x: spot.right ? width - SIZE.right - 4 : left + 4, y: y(form.limit) + spot.drop,
        class: "limit-label", "text-anchor": spot.right ? "end" : "start"}, svg, words);
      try {
        const box = limitText.getBBox();
        for (const [key, value] of Object.entries({x: box.x - 3, y: box.y - 1, width: box.width + 6, height: box.height + 2})) limitBox.setAttribute(key, value);
      } catch { limitBox.remove(); }
    }
    // The settings along the bottom: the ends, a few between, the reader's own, and where the stretch starts.
    const labels = [];
    const mark = (value, text, kind, i) => labels.push({at: r.options ? x(i) : x(value), text, kind});
    if (r.options) r.options.forEach((option, i) => mark(option, String(option), "tick", i));
    else {
      mark(r.low, snap(r.low, r.width), "tick");
      mark(r.high, snap(r.high, r.width), "tick");
      for (const t of ticks(r.low, r.high, width < 420 ? 3 : 6, r.whole)) if (t > r.low && t < r.high) mark(t, snap(t, r.width), "tick");
      // Each stretch's ends rounded inwards as its words round them, so that no two cross, and one setting once.
      for (const [low, high] of r.holds) {
        const first = low <= r.low, last = high >= r.high;
        if (first && last) continue;
        const [up, down] = ends(r, low, high);
        if (!first && !last && written(up) === written(down)) { mark(low, written(up), "holds-label"); continue; }
        if (!first) mark(low, written(up), "holds-label");
        if (!last) mark(high, written(down), "holds-label");
      }
    }
    for (const {at, text, kind} of placed(labels, svg)) draw("text", {x: at, y: base + 21, class: kind, "text-anchor": "middle"}, svg, text);
    const own = r.options ? r.options.findIndex(o => String(o) === String(r.own)) : -1;
    const ownX = r.options ? x(own) : x(r.own);
    draw("path", {d: `M${ownX - 5} ${base + 34} L${ownX} ${base + 27} L${ownX + 5} ${base + 34} Z`, class: "you"}, svg);
    const unit = form.result.unit ? " " + form.result.unit : "";
    const youText = `${ownWords(form, r)}: ${r.decision ? planSetting(form, r, "plan", r.own) : setting(r, r.own)}` +
      (r.decision && finite(plan.mine) ? `, ${beside(form, plan.mine)}${unit}` : "");
    const youX = Math.min(Math.max(ownX, left + youText.length * 3.3), width - SIZE.right - youText.length * 3.3);
    draw("text", {x: youX, y: base + 46, class: "you-label", "text-anchor": "middle"}, svg, youText);
    if (form.code && r.best !== null && r.best !== undefined && String(r.best) !== String(r.own)) {
      const bestX = r.options ? x(r.options.findIndex(o => String(o) === String(r.best))) : x(r.best);
      draw("circle", {cx: bestX, cy: base + 30, r: 4, class: "plan"}, svg);
      const planText = `${form.best}: ${planSetting(form, r, "bestPlan", r.best)}` + (finite(plan.value) ? `, ${beside(form, plan.value)}${unit}` : "");
      const planX = Math.min(Math.max(bestX, left + planText.length * 3.3), width - SIZE.right - planText.length * 3.3);
      const room = Math.abs(planX - youX) > (planText.length + youText.length) * 3.3 + 10;
      draw("text", {x: planX, y: room ? base + 46 : base + 60, class: "plan-label", "text-anchor": "middle"}, svg, planText);
    }
    draw("text", {x: width - SIZE.right, y: height - 2, class: "axis", "text-anchor": "end"}, svg,
      `${label(r.name)}${r.unit && !r.options ? " (" + r.unit + ")" : ""}`);
    key(r, whole, alone, clipped.length > 0);
    // The cursor.
    state.svg = svg;
    state.geometry = {xAt, x, y, top: SIZE.top, base};
    draw("line", {x1: 0, x2: 0, y1: SIZE.top - 4, y2: base, class: "cursor", visibility: "hidden"}, svg);
    if (state.exact !== null && state.exact !== undefined) rest(state.exact);
    else if (state.cursor !== null) point(state.cursor, true);
    else if (state.nothing) dim(true);
  }

  function key(r, whole, alone, cut) {
    legend.replaceChildren();
    const flat = r.bars.every(bar => !finite(bar.best) || !finite(bar.worst) || Math.abs(bar.best - bar.worst) <= 1e-9 * Math.max(1, Math.abs(bar.worst)));
    const swatch = kind => svg => flat ? draw("rect", {x: 2, y: 4.5, width: 12, height: 3, rx: 1.5, class: kind}, svg)
      : draw("rect", {x: 5, y: 0, width: 6, height: 12, rx: 3, class: kind}, svg);
    const item = (paint, words) => {
      const li = el("li", "", "", legend);
      const svg = draw("svg", {viewBox: "0 0 16 12", width: 16, height: 12, "aria-hidden": "true", focusable: "false"}, li);
      paint(svg);
      el("span", "", words, li);
    };
    item(svg => draw("line", {x1: 0, x2: 16, y1: 6, y2: 6, class: "limit"}, svg), `your limit: ${claimWords(form)}`);
    item(swatch("inside"), "inside your limit");
    item(swatch("beyond"), "beyond it");
    if (r.holds.length) item(svg => draw("rect", {x: 0, y: 4, width: 16, height: 4, class: "holds"}, svg),
                             `where, at every setting SciPy tried, even the worst it found was ${claimWords(form)}`);
    item(svg => draw("path", {d: "M3 11 L8 3 L13 11 Z", class: "you"}, svg), ownWords(form, r));
    if (form.code && r.best !== null && r.best !== undefined && String(r.best) !== String(r.own)) {
      item(svg => draw("circle", {cx: 8, cy: 6, r: 4, class: "plan"}, svg), `${form.best}, as you expect`);
    }
    if (alone) item(svg => draw("rect", {x: 5.5, y: .5, width: 5, height: 11, rx: 2.5, class: "best-plan"}, svg),
                    `the ${form.best} (${planWords(form, "bestPlan", null)})`);
    if (whole || r.anyway) item(svg => draw("rect", {x: 5.5, y: .5, width: 5, height: 11, rx: 2.5, class: "anyway"}, svg),
                    `what you would do anyway (${planWords(form, "plan", null)})`);
    if (cut) item(svg => draw("line", {x1: 0, x2: 16, y1: 6, y2: 6, class: "cut"}, svg), "bars cut off here, their worst written beside them");
    if (r.bars.some(bar => bar.worstBroken.length)) item(svg => {
      swatch("broken-swatch")(svg);
      draw("text", {x: 8, y: 10, "text-anchor": "middle", class: "broken-mark"}, svg, "✕");
    }, "grey with ✕: the worst found breaks a need, so it does not count");
    item(svg => draw("line", {x1: 8, x2: 8, y1: 0, y2: 12, class: "cursor"}, svg), "the bar read below");
  }

  // The cursor at a value between two bars: both bars are marked, and the line stands at the value itself.
  function rest(value) {
    const r = row(), line = state.svg?.querySelector(".cursor");
    const after = r.bars.findIndex(bar => bar.at > value), before = after - 1;
    state.exact = value;
    dim(false);
    if (line) {
      const cx = state.geometry.x(value);
      line.setAttribute("x1", cx);
      line.setAttribute("x2", cx);
      line.setAttribute("visibility", "visible");
    }
    state.svg?.querySelectorAll(".bar").forEach(group => group.classList.toggle("at", [before, after].includes(Number(group.dataset.i))));
    return [r.bars[before], r.bars[after]];
  }

  // Labels along the bottom never sit on each other: one that would is left out, the stretch's first. Each is as wide as
  // the page draws it, or, where it is not laid out, 7.5 px a character, as wide as a digit is drawn.
  function placed(labels, svg) {
    const probe = draw("text", {x: 0, y: -40, visibility: "hidden", "aria-hidden": "true"}, svg);
    const wide = ({text, kind}) => {
      probe.setAttribute("class", kind);
      probe.textContent = text;
      let drawn = 0;
      try { drawn = probe.getComputedTextLength(); } catch { drawn = 0; }
      return drawn > 0 ? drawn : 7.5 * text.length;
    };
    const rank = kind => kind === "holds-label" ? 0 : 1;
    const order = labels.map((one, i) => [one, i]).sort((a, b) => rank(a[0].kind) - rank(b[0].kind) || a[1] - b[1]).map(([one]) => ({...one, wide: wide(one)}));
    probe.remove();
    const kept = [];
    for (const one of order) if (kept.every(other => Math.abs(other.at - one.at) >= (other.wide + one.wide) / 2 + 6)) kept.push(one);
    return kept;
  }

  function point(i, quiet = false) {
    const r = row();
    if (i < 0 || i >= r.bars.length) return;
    state.cursor = i;
    state.exact = null;
    dim(false);
    const line = state.svg?.querySelector(".cursor");
    if (line) {
      const cx = state.geometry.xAt(i);
      line.setAttribute("x1", cx);
      line.setAttribute("x2", cx);
      line.setAttribute("visibility", "visible");
    }
    state.svg?.querySelectorAll(".bar").forEach(group => group.classList.toggle("at", Number(group.dataset.i) === i));
    if (!quiet || !reading.textContent) say((state.pulled || "") + barWords(form, r, i));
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
      el("td", "", beside(form, bar.best), line);
      el("td", "", beside(form, bar.worst) + (bar.worstBroken.length ? " (breaks a need)" : ""), line);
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
    state.chosen = true;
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
    const r = row(), {from, to} = target(r);
    walk(Math.max(0, from), Math.max(0, to), () => {
      const bar = r.bars[Math.max(0, to)];
      const start = r.decision ? "what you would do anyway" : r.choice ? "what you lean to" : "the best guess";
      say((bar.meets ? (from === to ? "" : `The nearest setting to ${start} where even the worst found is ${claimWords(form)}. `)
        : `${nowhere(form)}. `) + barWords(form, r, Math.max(0, to)));
    });
  }

  // The thread: what the reader moved, apart from what the claim already has. The thread adds the result it works out
  // for that world, which is not a quantity anyone moved.
  function moved(world) {
    if (!world || typeof world !== "object") return [];
    return Object.entries(world).filter(([name, value]) => {
      if (value === null || value === undefined || name === form.result.name) return false;
      const r = form.rows.find(one => one.name === name);
      return !(r && String(r.own) === String(value));
    });
  }

  function pull(world) {
    stop();
    if (context?.copy && !voiced && !place.contains(document.activeElement)) reading.setAttribute("aria-live", "off");
    const pulls = moved(world);
    state.world = pulls.length ? world : null;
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
      say(text);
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
    let lead = "", pulled = null, sides = [];
    if (!exact) {
      // The stretches nearest where the thread moved it, so that the one it lies in, if any, is named first.
      const after = r.bars.findIndex(bar => bar.at > value);
      [pulled, sides] = pulledSettings(r, value, [r.bars[after - 1], r.bars[after]]);
      const parts = stretchParts(form, r, value), here = `${cap(label(name))} ${pulled}`, place = lying(r, value);
      const unit = r.unit ? " " + r.unit : "", those = parts?.count > 1 ? "those stretches" : "that stretch";
      if (!r.holds.length) lead = `${nowhere(form)}.`;
      else if (parts === null) lead = `${everywhere(form)}.`;
      else if (place.edge) {
        // Past where the words round an end in, but inside where SciPy found it: the stretch is named by that end.
        lead = `${stretchWords(form, r, value)}. ${here} lies inside ${parts.count > 1 ? "the stretch" : "that stretch, which"} SciPy found to ` +
          `${place.edge} at ${written(place.found)}${unit}: the words round that ${place.edge} ${place.edge === "end" ? "down" : "up"} to ` +
          `${written(place.words)}${unit}.`;
      } else lead = `${stretchWords(form, r, value)}. ${here} lies ${place.inside ? "inside" : "outside"} ${those}.`;
      lead += ` No bar stands at ${pulled}.`;
    }
    state.nothing = null;
    const from = state.cursor ?? Math.max(0, target(r).from);
    state.pulled = null;
    walk(from, to, () => {
      if (exact) { say(barWords(form, r, to)); return; }
      const [a, b] = rest(value);
      const side = (bar, at) => `${at}, worst found ${beside(form, bar.worst)}: ${shortVerdict(form, bar)}`;
      say(`${lead} The bars either side: ${side(a, sides[0])}; ${side(b, sides[1])}.`);
    });
  }

  // Its mark on the claim's thread: along each quantity's own scale, the stretch where even the worst found is within the
  // limit, as SciPy returned it. A pull does not move it, since the worst found already ranges over every other quantity.
  function mark(layer, chart) {
    if (!layer || typeof chart?.at !== "function") return;
    const scales = new Set((chart.order || chart.names || []).filter(name => name !== chart.result));
    for (const r of form.rows) {
      if (r.options || !scales.has(r.name)) continue;
      const [lo, hi] = chart.ranges?.[r.name] || [r.low, r.high];
      for (const [low, high] of r.holds) {
        const a = Math.max(low, Math.min(lo, hi)), b = Math.min(high, Math.max(lo, hi));
        if (!(b >= a)) continue;
        // Traced along the scale, so a scale that bends keeps the stretch on it.
        const points = Array.from({length: 25}, (_, i) => chart.at(r.name, a + (b - a) * i / 24)).filter(p => p && finite(p.x) && finite(p.y));
        if (!points.length) continue;
        const first = points[0], last = points[points.length - 1];
        if (Math.hypot(last.x - first.x, last.y - first.y) < 1) draw("circle", {cx: first.x, cy: first.y, r: 3.5, class: "holds-dot"}, layer);
        else draw("path", {d: "M" + points.map(p => `${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join("L"), class: "holds-run"}, layer);
      }
    }
  }

  // The page asks for the one move when the sentence is read. A form drawn again under a pulled thread has been told that
  // world by then, and the move would put back the claim's own, so it leaves the pull on show. Where the reader picked a
  // setting before it, the move leaves it, and the focus, where they are. A press on the glyph plays it.
  const made = {move: () => { if (!state.world && !state.chosen) move(); }, pull, replay: glyph => { asked(glyph); move(); }, mark};
  forms.set(check, made);
  byPlace.set(place, made);
  choose(0);
  point(Math.max(0, target(row()).from), true);
  reading.textContent = barWords(form, row(), state.cursor);
  if (typeof ResizeObserver === "function") {
    let width = chart.clientWidth;
    new ResizeObserver(() => { if (Math.abs(chart.clientWidth - width) > 2) { width = chart.clientWidth; paint(); } }).observe(chart);
  }
  return made;
}
