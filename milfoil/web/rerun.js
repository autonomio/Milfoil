import {SAVED, release} from "./figures.js";
import {shown, toShown} from "./plot.js";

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

// The saved curves stay in the figure as faint dashes, so the change reads against the answer.
function ghosted(latest, saved, drawing) {
  const receipt = structuredClone(latest.receipt), was = saved.result;
  const at = new Map(was.rows.map(row => [JSON.stringify(row.controls), row.predictions]));
  const rows = receipt.result.rows;
  // A sweep that kept other settings has nothing to set beside the rerun.
  if (!rows.every(row => at.has(JSON.stringify(row.controls)))) return {receipt, figure:latest.figure};
  for (const [k, s] of Object.entries(was.surfaces)) receipt.result.surfaces[SAVED+k] = s;
  for (const row of rows) {
    for (const [k, v] of Object.entries(at.get(JSON.stringify(row.controls)))) row.predictions[SAVED+k] = v;
  }
  const ghosts = drawing.figure.marks.filter(m => m.kind==="path" && m.at==="series")
    .map(m => ({...m, case:SAVED+(m.case ?? drawing.case), pen:4, dashed:true}));
  return {receipt, figure:{...latest.figure, marks:[...ghosts, ...latest.figure.marks]}};
}

export function rerun({frame, note, givens, drawing, saved, purpose, make, add, button, icon, post, commit, ask}) {
  const start = Object.fromEntries(givens.map(g => [g.key, g.value]));
  let values = {...start, ...drawing.rerun?.fixed}, latest = drawing.rerun ?? null;
  let busy = false, queued = false, settle = 0, node = null, ready = false;
  const sentence = document.createElement("div");
  sentence.className = "givens";
  const bar = document.createElement("div");
  bar.className = "rerun-bar";
  bar.hidden = true;
  bar.onanimationend = () => bar.classList.remove("fresh");
  const status = add(bar, "span", "rerun-status");
  status.role = "status";
  const tools = add(bar, "span", "rerun-tools");
  const moved = () => givens.filter(g => !close(values[g.key], start[g.key]));
  const fixed = () => moved().length ? Object.fromEntries(moved().map(g => [g.key, values[g.key]])) : null;
  const say = (g, v) => compact(v, g.shown);
  const list = (some, from) => some.map(g => g.label+" "+say(g, from[g.key])).join(" · ");
  const token = g => sentence.querySelector('[data-figure-control="given-'+g.key+'"]');

  function paint() {
    const active = latest && !latest.error;
    const next = make(active ? {...ghosted(latest, saved, drawing), case:latest.case, rerun:true} : {});
    const parts = [...next.children], head = Math.max(0, parts.findIndex(p => p.classList.contains("mf-stamp")));
    if (!node) {
      node = next;
      frame.append(node);
      parts[head].after(sentence, bar);
    } else {
      // The givens stay in the page, so a drag keeps hold of its value while the figure redraws.
      for (const part of [...node.children]) {
        if (part === sentence || part === bar) continue;
        release(part);
        part.remove();
      }
      sentence.before(...parts.slice(0, head+1));
      bar.after(...parts.slice(head+1));
    }
    note.textContent = active ? "Written for "+list(moved(), start)+". The figure shows your rerun." : "";
    note.hidden = !active;
    // The words were written for the saved givens. They step back while the figure shows others.
    note.closest(".story-copy")?.classList.toggle("rerun-active", !!active);
    state();
  }

  function line() {
    sentence.replaceChildren();
    add(sentence, "span", "givens-lead", "Assuming");
    givens.forEach((g, i) => {
      const part = add(sentence, "span", "given-part");
      add(part, "span", "given-name", g.label);
      const b = button(part, say(g, values[g.key]), null, "given");
      b.dataset.figureControl = "given-"+g.key;
      b.title = (g.unit ? g.unit+". " : "")+"Drag or use the arrow keys to rerun. Select to type a value.";
      mark(b, g);
      scrub(b, g);
      if (i < givens.length-1) add(sentence, "span", "given-sep", "·");
    });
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
    input.size = Math.max(3, input.value.length+1);
    input.ariaLabel = g.label+(g.shown.unit ? " in "+g.shown.unit : "");
    input.dataset.figureControl = "given-"+g.key;
    b.replaceWith(input);
    input.focus();
    input.select();
    let finished = false;
    const done = keep => {
      if (finished) return;
      finished = true;
      const n = parseFloat(input.value.trim().replace("−","-").replace(",","."));
      input.replaceWith(b);
      if (keep && isFinite(n)) set(g, (n-g.shown.offset)/g.shown.scale, true);
      b.focus();
      if (keep) later(0);
    };
    input.oninput = () => { input.size = Math.max(3, input.value.length+1); };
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
    busy = false;
    if (queued) { queued = false; return run(); }
    paint();
  }

  // Once the reader lets go, the canvas keeps the rerun.
  function later(delay) {
    clearTimeout(settle);
    settle = setTimeout(() => {
      if (busy || queued) return later(120);
      // A redraw replaced this figure, and the new one holds the settled givens.
      if (!node?.isConnected) return;
      const now = fixed();
      if (JSON.stringify(now) !== JSON.stringify(drawing.rerun?.fixed ?? null)) commit(now);
    }, delay);
  }

  function reset() {
    values = {...start};
    for (const g of givens) if (token(g)) mark(token(g), g);
    latest = null;
    paint();
    sentence.querySelector(".given")?.focus();
    later(0);
  }

  function state() {
    const changed = moved();
    // The bar eases in when a change starts a rerun, not when a settled rerun is redrawn.
    if (ready && bar.hidden && changed.length) bar.classList.add("fresh");
    bar.hidden = !changed.length;
    status.replaceChildren();
    tools.replaceChildren();
    if (!changed.length) return;
    add(status, "span", "rerun-label").append(icon("rerun"), "Rerun");
    add(status, "span", "rerun-what", list(changed, values));
    if (latest?.error) add(status, "span", "rerun-error", latest.error);
    else if (latest?.ms != null) add(status, "span", "rerun-time", "engine "+Math.max(1, Math.round(latest.ms))+" ms");
    button(tools, "Reset", reset).prepend(icon("close"));
    if (ask && latest && !latest.error) button(tools, "Ask about this", () => ask(
      "I reran “"+purpose+"” with "+list(changed, values)+" instead of "+list(changed, start)+
      ". The engine says: "+latest.figure.note.split(/(?<=[.!?])\s/)[0]+" What does this change?"), "ask").append(icon("arrow"));
  }

  line();
  paint();
  ready = true;
  return {fixed};
}
