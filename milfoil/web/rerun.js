import {SAVED} from "./figures.js";
import {shown, toShown} from "./plot.js";
import {voice} from "./solver-forms.js";

// Rerun: change what an experiment held fixed and the engine answers at once. The turn's
// written answer, receipts and replay stay as they were. Only the figure follows the givens.
// While the reader adjusts, reruns go straight to the engine. When they let go, the givens
// settle into the canvas view, so a reload or the next question sees the same rerun.
const close = (a, b) => Math.abs(a-b) <= 1e-9*Math.max(1, Math.abs(a), Math.abs(b));

export function compact(v, a) {
  if (a.duration) return shown(v, a);
  const n = toShown(v, a);
  let text = Math.abs(n) >= 1e4 ? Math.round(n).toLocaleString("en") : String(Number(n.toPrecision(4)));
  if (!/[1-9]/.test(text)) text = text.replace("-","");
  text = text.replace("-","−");
  return a.unit ? text+" "+a.unit : text;
}

// The saved curves stay in the figure as faint dots, so the change reads against the answer.
// A given held as a one-value control changes in every row, so rows match on the other controls.
function ghosted(latest, saved, drawing, changed = []) {
  const receipt = structuredClone(latest.receipt), was = saved.result;
  const id = row => JSON.stringify(Object.entries(row.controls).filter(([k]) => !changed.includes(k)));
  const at = new Map(was.rows.map(row => [id(row), row.predictions]));
  const rows = receipt.result.rows;
  // A sweep that kept other settings has nothing to set beside the rerun.
  if (!rows.every(row => at.has(id(row)))) return {receipt, figure:latest.figure};
  for (const [k, s] of Object.entries(was.surfaces)) receipt.result.surfaces[SAVED+k] = s;
  for (const row of rows) {
    for (const [k, v] of Object.entries(at.get(id(row)))) row.predictions[SAVED+k] = v;
  }
  const ghosts = drawing.figure.marks.filter(m => m.kind==="path" && m.at==="series")
    .map(m => ({...m, case:SAVED+(m.case ?? drawing.case), pen:4, dashed:"2 4"}));
  return {receipt, figure:{...latest.figure, marks:[...ghosts, ...latest.figure.marks]}};
}

// How many reruns each figure had kept when it was last drawn, so a newly kept one can ease in.
const shelves = new Map();
const KEPT = 8;

// Words for a figure that answers without the engine, such as a claim's thread.
const WORDS = {label:"Rerun", hint:"Drag a value, or select it to type one, and the engine reruns", was:"written for"};

// post answers for the givens moved. Its answer may carry values, worked out for other givens, which then show too.
// question, if given, writes what Ask drafts: question(changed, values, start, latest). quiet lists givens the bar leaves
// out of what it lists, as a figure's own result, which its Assuming line already shows.
export function rerun({key, stage, givens, drawing, saved, purpose, title, add, button, icon, post, ask,
                       kept = [], keep = null, unkeep = null, words = {}, question = null, quiet = []}) {
  words = {...WORDS, ...words};
  const start = Object.fromEntries(givens.map(g => [g.key, g.value]));
  let values = {...start, ...drawing.rerun?.fixed}, latest = drawing.rerun ?? null;
  let busy = false, queued = false, ready = false;
  const sentence = document.createElement("div");
  sentence.className = "givens";
  // One line under the givens says what the engine is showing. It is always there, empty or not,
  // so a rerun that starts or ends never moves the chart.
  const bar = document.createElement("div");
  bar.className = "rerun-bar";
  bar.onanimationend = () => bar.classList.remove("fresh");
  const status = add(bar, "span", "rerun-status");
  status.role = "status";
  // What the bar says is read out where the reader works on this figure, when it changes: not when the page puts the
  // givens back for another claim, and once at the end of a drag.
  const speak = voice(status, () => bar.closest("figure") ?? bar);
  const tools = add(bar, "span", "rerun-tools");
  // Reruns kept on this turn, on the same line. Each brings its givens back, and the figure reruns at once.
  const shelf = add(bar, "span", "kept");
  shelf.hidden = !kept.length;
  let sending = false;
  const moved = () => givens.filter(g => !close(values[g.key], start[g.key]));
  const fixed = () => moved().length ? Object.fromEntries(moved().map(g => [g.key, values[g.key]])) : null;
  const say = (g, v) => compact(v, g.shown);
  const list = (some, from) => some.map(g => g.label+" "+say(g, from[g.key])).join(" · ");
  const token = g => sentence.querySelector('[data-figure-control="given-'+g.key+'"]');

  const active = () => latest && !latest.error;
  // The kept rerun these givens match, if any.
  const matches = entry => {
    const now = moved();
    return now.length === Object.keys(entry).length && now.every(g => Object.hasOwn(entry, g.key) && close(values[g.key], entry[g.key]));
  };
  stage.add([sentence, bar], {
    look: extra => active() ?
      {...extra, ...ghosted(latest, saved, drawing, moved().map(g => g.key)), case:latest.case, rerun:true,
        assumed:list(moved(), values)} : extra,
    after: drawn,
    kept: () => fixed() ? {fixed:fixed()} : {},
    // The canvas keeps a rerun once the engine has answered for the newest givens.
    busy: () => busy || queued
  });
  // Once the reader lets go, the canvas keeps the rerun.
  const later = delay => stage.later(delay);

  function drawn() {
    state();
    ready = true;
  }

  function line() {
    sentence.replaceChildren();
    add(sentence, "span", "givens-lead", "Assuming");
    givens.forEach((g, i) => {
      const part = add(sentence, "span", "given-part");
      add(part, "span", "given-name", g.label);
      const b = button(part, say(g, values[g.key]), null, "given");
      // Each value keeps a width of its own, so a longer one never pushes the givens onto another line.
      b.style.minWidth = Math.max(4, say(g, start[g.key]).length+1)+"ch";
      b.dataset.figureControl = "given-"+g.key;
      b.title = (g.unit ? g.unit+". " : "")+"Drag or use the arrow keys to rerun. Select to type a value.";
      mark(b, g);
      scrub(b, g);
      if (i < givens.length-1) add(sentence, "span", "given-sep", "·");
    });
    shelf.replaceChildren();
    const fresh = kept.length > (shelves.get(key) ?? kept.length);
    shelves.set(key, kept.length);
    if (!kept.length) return;
    add(shelf, "span", "kept-lead", "Kept");
    kept.forEach((entry, n) => {
      const some = givens.filter(g => Object.hasOwn(entry, g.key));
      const chip = button(shelf, list(some, {...start, ...entry}), () => matches(entry) ? reset(false) : restore(entry), "kept-chip");
      chip.dataset.figureControl = "kept-"+n;
      chip.ariaLabel = "Rerun with "+chip.textContent;
      if (fresh && n === kept.length-1) chip.classList.add("fresh");
    });
  }

  function restore(entry) {
    values = {...start, ...entry};
    for (const g of givens) if (token(g)) mark(token(g), g);
    run();
    later(0);
  }

  function mark(b, g) {
    const v = values[g.key];
    b.textContent = say(g, v);
    b.classList.toggle("moved", !close(v, start[g.key]));
    b.ariaLabel = g.label+" "+say(g, v)+(close(v, start[g.key]) ? "" : ", was "+say(g, start[g.key]));
  }

  function set(g, value, exact = false) {
    // Steps count from the saved value, so 46.85 °C steps to 47.85 °C, not to a rounded kelvin.
    if (!exact) value = start[g.key] + Math.round((value-start[g.key])/g.step)*g.step;
    if (g.min != null) value = Math.max(g.min, value);
    if (g.max != null) value = Math.min(g.max, value);
    if (g.whole) value = Math.round(value);
    value = +value.toPrecision(12);
    if (close(value, values[g.key])) return;
    values = {...values, [g.key]:value};
    if (token(g)) mark(token(g), g);
    run();
  }

  function scrub(b, g) {
    let x0 = 0, v0 = 0, dragged = false;
    b.onpointerdown = e => {
      if (e.button) return;
      b.setPointerCapture(e.pointerId);
      [x0, v0, dragged] = [e.clientX, values[g.key], false];
      b.classList.add("scrubbing");
    };
    b.onpointermove = e => {
      if (!b.hasPointerCapture(e.pointerId)) return;
      const steps = Math.round((e.clientX-x0)/(e.shiftKey ? 24 : 9));
      if (!steps && !dragged) return;
      dragged = true;
      set(g, v0+steps*g.step);
    };
    b.onpointerup = b.onpointercancel = () => {
      b.classList.remove("scrubbing");
      if (dragged) later(0);
    };
    b.onclick = e => { if (!dragged || e.detail === 0) type(b, g); };
    b.onkeydown = e => {
      const step = {ArrowRight:1, ArrowUp:1, ArrowLeft:-1, ArrowDown:-1}[e.key];
      if (!step) return;
      e.preventDefault();
      set(g, values[g.key]+step*g.step*(e.shiftKey ? 10 : 1));
      later(900);
    };
  }

  function type(b, g) {
    const input = document.createElement("input");
    input.className = "given-input";
    input.value = String(Number(toShown(values[g.key], g.shown).toPrecision(6)));
    input.inputMode = "decimal";
    // Typing happens in the value's own place, at its width.
    input.style.width = b.offsetWidth+"px";
    input.style.height = b.offsetHeight+"px";
    input.ariaLabel = g.label+(g.shown.unit ? " in "+g.shown.unit : "");
    input.dataset.figureControl = "given-"+g.key;
    b.replaceWith(input);
    input.focus();
    input.select();
    let finished = false;
    const done = keep => {
      if (finished) return;
      finished = true;
      const text = input.value.trim().replace("−","-").replace(",",".");
      const n = text ? Number(text) : NaN;
      input.replaceWith(b);
      if (keep && isFinite(n)) set(g, (n-g.shown.offset)/g.shown.scale, true);
      b.focus();
      if (keep) later(0);
    };
    input.onkeydown = e => {
      if (e.key === "Enter") done(true);
      if (e.key === "Escape") done(false);
    };
    input.onblur = () => done(true);
  }

  // One rerun in flight. The newest givens go next.
  async function run() {
    if (busy) { queued = true; return; }
    busy = true;
    const asked = fixed();
    try {
      latest = asked ? await post({fixed:asked, case:latest?.case ?? drawing.case, index:drawing.index}) : null;
      if (latest && !latest.ok) latest = {fixed:asked, error:latest.message || "The engine could not run these givens."};
    } catch {
      latest = {fixed:asked, error:"The rerun did not reach the engine. Check your connection."};
    }
    // Values the figure worked out for other givens show too, unless the reader has moved that given since.
    for (const [k, v] of Object.entries(latest?.values ?? {})) {
      const g = givens.find(g => g.key === k);
      if (!g || asked && Object.hasOwn(asked, k) && !close(values[k], asked[k])) continue;
      values = {...values, [k]:v};
      if (token(g)) mark(token(g), g);
    }
    busy = false;
    if (queued) { queued = false; return run(); }
    stage.paint();
  }

  function reset(focus = true) {
    values = {...start};
    for (const g of givens) if (token(g)) mark(token(g), g);
    // A rerun still in flight answers for givens the reader has left. Its answer is followed by the saved ones.
    if (busy) queued = true;
    latest = null;
    stage.paint();
    if (focus) sentence.querySelector(".given")?.focus();
    later(0);
  }

  function state() {
    const changed = moved(), current = kept.findIndex(matches);
    for (const [n, chip] of [...shelf.querySelectorAll(".kept-chip")].entries()) {
      chip.ariaPressed = n === current;
      chip.title = n === current ? "Showing this rerun. Select to return to the saved figure." : "Rerun with these givens";
    }
    // The bar eases in when a change starts a rerun, not when a settled rerun is redrawn.
    if (ready && !bar.classList.contains("active") && changed.length) bar.classList.add("fresh");
    bar.classList.toggle("active", !!changed.length);
    tools.replaceChildren();
    const wording = document.createElement("span");
    if (!changed.length) {
      if (!kept.length) add(wording, "span", "rerun-hint", words.hint);
      speak(...wording.childNodes);
      return;
    }
    add(wording, "span", "rerun-label").append(icon("rerun"), words.label);
    const listed = changed.some(g => !quiet.includes(g.key)) ? changed.filter(g => !quiet.includes(g.key)) : changed;
    add(wording, "span", "rerun-what", list(listed, values));
    if (active()) add(wording, "span", "rerun-was", words.was+" "+list(listed, start));
    if (latest?.error) add(wording, "span", "rerun-error", latest.error);
    else if (latest?.ms != null) add(wording, "span", "rerun-time", "engine "+Math.max(1, Math.round(latest.ms))+" ms");
    speak(...wording.childNodes);
    // A rerun can be kept once the engine has answered for exactly these givens.
    if (keep && active()) {
      const on = current >= 0, full = !on && kept.length >= KEPT;
      // The button stays enabled while it sends, so it keeps focus through the redraw.
      const b = button(tools, on ? "Kept" : "Keep", async () => {
        if (sending || busy || queued) return;
        sending = true;
        try { await (on ? unkeep(kept[current]) : keep(fixed())); }
        finally { sending = false; }
      }, on ? "keep on" : "keep");
      b.prepend(icon(on ? "check" : "keep"));
      b.dataset.figureControl = "keep";
      b.disabled = full;
      b.title = on ? "Kept on this turn. Select to remove it." :
        full ? "Eight reruns are kept here. Remove one to keep another." : "Keep this rerun on the turn";
      if (on) b.ariaLabel = "Kept on this turn. Remove it";
    }
    button(tools, "Reset", () => reset()).prepend(icon("close"));
    // The question names the figure as the reader saw it, and the case it shows when there are several.
    if (ask && latest && !latest.error) button(tools, "Ask about this", () => {
      if (question) return ask(question(changed, values, start, latest), bar);
      const cases = latest.figure.cases || {}, which = Object.keys(cases).length > 1 && cases[latest.case];
      const named = (title || purpose).replace(/[\s.!?:;,]+$/, "");
      ask("I reran “"+named+"”"+(which ? " for "+which : "")+" with "+list(changed, values)+" instead of "+list(changed, start)+
        ". The engine says: "+latest.figure.note.split(/(?<=[.!?])\s/)[0]+" What does this change?", bar);
    }, "ask").append(icon("arrow"));
  }

  line();
  // A figure that can be pulled directly sets a given as the reader would. Its page can put the givens back, as Reset does,
  // without moving the focus.
  return {set:(k, value, exact = false) => { const g = givens.find(g => g.key === k); if (g) set(g, value, exact); },
          values:() => ({...values}), reset:() => reset(false)};
}
