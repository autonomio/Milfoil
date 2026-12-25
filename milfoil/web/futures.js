import {SAVED} from "./figures.js";
import {axis, name, shown, toShown} from "./plot.js";

// Futures: an experiment with several cases shows one at a time, framed so every case fits. The
// reader steps through the others, shows them all, or adds what they know: a reading rules out the
// futures whose engine values disagree with it. Nothing here computes. Every value is the engine's.
// A typed number, or NaN for anything else: "20.3" and "20,3" read, "20.3.1" and "" do not.
const decimal = text => (text = text.trim().replace("−", "-").replace(",", ".")) ? Number(text) : NaN;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const motion = () => !reduced.matches && document.documentElement.dataset.motion !== "reduced";
const list = (items, word = "and") => items.length < 3 ? items.join(" " + word + " ") :
  items.slice(0, -1).join(", ") + " " + word + " " + items.at(-1);
const round = (n, digits) => Number(n.toPrecision(digits));
// The futures a reader has seen on each figure, whether they show them all, and an open reading form.
// What they see is their own view, so it lives only in this page.
const views = new Map();

function nice(v) {
  const k = 10 ** Math.floor(Math.log10(v)), m = v / k;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * k;
}

// Draw a future in, as a pen would.
function ink(node, keys) {
  if (!motion()) return;
  keys.forEach((k, i) => {
    for (const mark of node.querySelectorAll(".mf-chart [data-case]")) {
      if (mark.dataset.case !== k) continue;
      const length = mark.tagName === "path" ? mark.getTotalLength() : 0;
      const timing = {duration:length ? Math.min(900, 260 + length * 1.2) : 360, delay:i * 140,
                      easing:"cubic-bezier(.45,.05,.3,1)", fill:"backwards"};
      mark.animate(length && !mark.getAttribute("stroke-dasharray") ?
        [{strokeDasharray:length + " " + length, strokeDashoffset:length}, {strokeDasharray:length + " " + length, strokeDashoffset:0}] :
        [{opacity:0}, {opacity:1}], timing);
    }
  });
}

// compare says that the text beside the figure weighs its cases, so all of them are in view from the start.
export function futures({key, stage, drawing, saved, reading, compare, ask, add, button, icon}) {
  const {rows} = saved.result;
  const {x, y, display, cases:names = {}} = drawing.figure;
  // Futures step in the order of where they end, so the curve moves one way as the reader steps.
  const cases = Object.keys(saved.result.surfaces).sort((a, b) =>
    rows.at(-1).predictions[a][y] - rows.at(-1).predictions[b][y] || a.localeCompare(b));
  const current = drawing.case, unit = display.y.unit;
  const seen = all => new Set(all || compare ? cases : [current]);
  const view = views.get(key) ?? {all:false, seen:seen(false), open:false};
  views.set(key, view);
  // A future the reader steps to draws itself in. One they have seen before is simply there.
  let inking = view.seen.has(current) ? [] : [current], shownReceipt = saved, assumed = null;
  view.seen.add(current);
  // A kept reading is counted on the futures line, and its verdict opens from there.
  const label = k => names[k] ?? k;
  const say = v => shown(v, display.y);
  const predicted = (k, i) => shownReceipt.result.rows[i]?.predictions[k]?.[y];
  const fits = k => {
    const v = reading && predicted(k, reading.index);
    return v == null || Math.abs(v - reading.value) <= reading.tolerance * (1 + 1e-9);
  };
  const pool = () => cases.filter(fits);
  const where = i => x === null ? "row " + (i+1) : display.x ? shown(axis(rows[i], x), display.x) : String(axis(rows[i], x));

  // Points where a reading can tell the futures apart, thinned to a list the reader can scan.
  const apart = rows.map((_, i) => i).filter(i => {
    const values = cases.map(k => rows[i].predictions[k][y]);
    return Math.max(...values) - Math.min(...values) > 1e-9 * Math.max(1, ...values.map(Math.abs));
  });
  const stride = Math.ceil(apart.length / 24);
  const points = [...new Set([...apart.filter((_, j) => j % stride === stride - 1),
    ...[drawing.index].filter(i => apart.includes(i)), ...reading ? [reading.index] : []])].sort((a, b) => a - b);
  // The experiment's own probe noise, where it declares one, else a fiftieth of what the futures span.
  function margin() {
    const sigma = saved.plan.manifest.design?.probes?.[y]?.sigma;
    if (sigma > 0) return sigma;
    let lo = Infinity, hi = -Infinity;
    for (const r of rows) for (const k of cases) {
      lo = Math.min(lo, r.predictions[k][y]);
      hi = Math.max(hi, r.predictions[k][y]);
    }
    const scale = Math.abs(display.y.scale);
    return nice((hi - lo) * scale / 50) / scale;
  }

  const line = document.createElement("div");
  line.className = "futures-line";
  const which = add(line, "span", "future-which");
  const count = add(which, "span", "future-count");
  const title = add(which, "span", "future-name");
  const tools = add(line, "span", "future-tools");
  const steps = [[-1, "back", "Previous future", "previous"], [1, "arrow", "Next future", "next"]].map(([by, glyph, text, control]) => {
    const b = button(tools, "", () => step(by), "future-step");
    b.append(icon(glyph));
    b.ariaLabel = b.title = text;
    b.dataset.figureControl = "future-" + control;
    return b;
  });
  const every = button(tools, "", showAll, "future-all");
  every.dataset.figureControl = "future-all";
  const opener = button(tools, "Add what you know", openForm, "know-open");
  opener.prepend(icon("plus"));
  opener.title = "A reading rules out the futures that disagree with it";
  opener.dataset.figureControl = "know-open";
  // The reading opens over the figure, so writing one never moves the chart it rules futures out of.
  const know = document.createElement("div");
  know.className = "know";
  know.onkeydown = e => {
    if (e.key !== "Escape") return;
    e.preventDefault();
    closeForm();
  };
  const verdict = document.createElement("p");
  verdict.className = "verdict";
  verdict.role = "status";

  stage.add([line, know], {
    look,
    after: node => {
      state();
      ink(node, inking);
      inking = [];
    },
    // A reading that rules out the future on show moves the figure to one it leaves.
    kept: () => {
      if (!reading) return {};
      const some = pool();
      return some.length && !some.includes(current) ? {reading, case:some[0]} : {reading};
    }
  });

  // One future by default. The frame still fits them all, so stepping never rescales the chart.
  function look(extra) {
    // A rerun's givens decide what the reading leaves, so the verdict names them.
    [shownReceipt, assumed] = [extra.receipt ?? saved, extra.assumed ?? null];
    const figure = extra.figure ?? drawing.figure, marks = [];
    for (const mark of figure.marks) {
      if (mark.case == null) { marks.push(mark); continue; }
      const ghost = mark.case.startsWith(SAVED), k = ghost ? mark.case.slice(SAVED.length) : mark.case;
      // The saved curve stays behind the future on show, so a rerun reads as a change to it.
      if (ghost) { if (k === current) marks.push(mark); continue; }
      const focus = k === current || view.all;
      if (!focus && !view.seen.has(k)) continue;
      // A future the reading rules out stays in view, faint and dashed, so the reader sees what it predicted.
      if (!fits(k)) { if (mark.kind === "path") marks.push({...mark, pen:4, dashed:true}); continue; }
      if (focus) marks.push(mark);
      // Futures seen on the way stay as faint traces.
      else if (mark.kind === "path") marks.push({...mark, pen:4, dashed:true});
    }
    if (reading) {
      const {index, value, tolerance} = reading, at = {case:null, at:index, dashed:false, text:""};
      marks.push({...at, kind:"path", pen:6, points:[["x", value - tolerance], ["x", value + tolerance]]},
                 {...at, kind:"points", pen:6, points:[["x", value]]},
                 {...at, kind:"label", pen:2, text:"your reading", points:[["x", value]]});
    }
    return {...extra, figure:{...figure, marks}};
  }

  function step(by) {
    const some = pool();
    const i = some.indexOf(current);
    const next = i < 0 ? some[by > 0 ? 0 : some.length-1] : some[(i + by + some.length) % some.length];
    if (next !== undefined && next !== current) stage.commit({case:next});
  }

  function showAll() {
    view.all = !view.all;
    if (view.all) inking = cases.filter(k => !view.seen.has(k));
    view.seen = seen(view.all);
    stage.paint();
  }

  function state() {
    const some = pool();
    count.textContent = reading ? some.length + " of " + cases.length + " futures fit" :
      view.all ? "All " + cases.length + " futures" : "Future " + (cases.indexOf(current) + 1) + " of " + cases.length;
    title.textContent = label(current);
    title.classList.toggle("out", !fits(current));
    for (const b of steps) b.disabled = !some.length || some.length === 1 && some[0] === current;
    every.textContent = view.all ? "Show one" : "Show all " + cases.length;
    opener.hidden = view.open || !points.length;
    // A kept reading reopens with its verdict.
    opener.replaceChildren(icon(reading ? "check" : "plus"), reading ? "Your reading" : "Add what you know");
    know.hidden = !view.open;
    if (!reading) { verdict.textContent = ""; return; }
    const out = cases.filter(k => !some.includes(k));
    const at = (k, i = reading.index) => label(k) + " at " + say(predicted(k, i));
    const given = assumed ? "With " + assumed + ", y" : "Y";
    verdict.textContent = !some.length ?
      (assumed ? "With " + assumed + ", no" : "No") + " future fits this reading within ± " + spread() +
        ". The engine predicts " + list(cases.map(k => at(k))) + "." :
      !out.length ? given + "our reading fits all " + cases.length + " futures, so it cannot tell them apart. A reading " +
        (display.x?.duration ? "later" : "elsewhere") + " may." :
      given + "our reading fits " + list(some.map(label)) + ". The engine predicts " + list(out.map(k => at(k))) + ", so " +
        (out.length > 1 ? "those are" : "that is") + " ruled out.";
    if (ask) {
      const b = button(verdict, "Ask about this", () => ask(
        "My reading " + (display.x?.duration ? "after " : "at ") + where(reading.index) + " was " + say(reading.value) + " (± " + spread() + "). " +
        (assumed ? "With " + assumed + ", it" : "It") + " fits " +
        (some.length ? list(some.map(label)) + (out.length ? ", not " + list(out.map(label), "or") : "") + "." : "none of the futures.") +
        " What does this change?"), "link ask");
      b.append(icon("arrow"));
    }
  }
  const spread = () => round(reading.tolerance * Math.abs(display.y.scale), 3) + (unit ? " " + unit : "");

  function openForm() {
    view.open = true;
    form();
    state();
    know.querySelector("input")?.focus();
  }

  function form() {
    know.replaceChildren();
    const row = add(know, "div", "know-form");
    add(row, "span", "", display.x?.duration ? "After" : x === null ? "At" : "At " + name(x));
    const when = add(row, "select");
    when.ariaLabel = "Where the reading was taken";
    when.dataset.figureControl = "reading-at";
    for (const i of points) when.add(new Option(where(i), i));
    when.value = String(reading?.index ?? (points.includes(drawing.index) ? drawing.index : points[0]));
    add(row, "span", "", "it read");
    const value = add(row, "input");
    value.inputMode = "decimal";
    value.ariaLabel = "Reading" + (unit ? " in " + unit : "");
    value.dataset.figureControl = "reading-value";
    if (reading) value.value = String(round(toShown(reading.value, display.y), 6));
    add(row, "span", "know-unit", (unit ? unit + " " : "") + "±");
    const width = add(row, "input");
    width.inputMode = "decimal";
    width.value = String(round((reading?.tolerance ?? margin()) * Math.abs(display.y.scale), 3));
    width.ariaLabel = "Margin" + (unit ? " in " + unit : "");
    width.dataset.figureControl = "reading-margin";
    const clear = button(row, "Clear", clearReading, "know-clear");
    clear.dataset.figureControl = "reading-clear";
    const done = button(row, "Done", closeForm, "know-done");
    done.dataset.figureControl = "reading-done";
    know.append(verdict);

    // A reading is kept in engine units, as the receipt is. The reader types it in their own.
    const read = () => {
      const n = decimal(value.value), m = Math.abs(decimal(width.value));
      return isFinite(n) && m > 0 ?
        {index:+when.value, value:(n - display.y.offset) / display.y.scale, tolerance:m / Math.abs(display.y.scale)} : null;
    };
    // The figure answers as the reader types. A half-typed number leaves the last reading, so only
    // Clear removes one. The canvas keeps the reading once they move on.
    for (const input of [value, width]) {
      input.oninput = () => { reading = read() ?? reading; stage.paint(); };
      input.onkeydown = e => { if (e.key === "Enter" && reading) stage.commit(); };
    }
    when.onchange = () => { reading = read() ?? reading; stage.paint(); stage.later(0); };
  }

  // The reading stays and the futures line still counts what fits.
  function closeForm() {
    view.open = false;
    know.replaceChildren();
    stage.paint();
    opener.focus();
    stage.later(0);
  }

  function clearReading() {
    reading = null;
    view.open = false;
    know.replaceChildren();
    stage.paint();
    opener.focus();
    stage.later(0);
  }

  if (view.open) form();
}
