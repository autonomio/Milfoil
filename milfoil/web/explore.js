import {release} from "./figures.js";

// A computed figure the reader explores: a rerun's givens, which future is on show, a reading.
// The figure redraws in place while the controls above the chart stay in the page, so a drag, a
// typed value or a focused button survives every redraw. What the reader settles on is kept in
// one canvas view, which waits while they still hold a control.
const sorted = v => v && typeof v === "object" && !Array.isArray(v) ?
  Object.fromEntries(Object.keys(v).sort().map(k => [k, sorted(v[k])])) : v;
const same = (a, b) => JSON.stringify(sorted(a)) === JSON.stringify(sorted(b));

export function stage(frame, make, {saved = {}, keep, notes = []}) {
  const parts = [];
  let node = null, settle = 0, pressed = false;
  const kept = () => parts.reduce((so, part) => ({...so, ...part.kept()}), {});
  // A pointer still down, or a value still being typed, keeps the figure as it is.
  const holding = () => pressed || node.contains(document.activeElement) && document.activeElement.tagName === "INPUT";
  const press = () => {
    pressed = true;
    const lift = () => { pressed = false; removeEventListener("pointerup", lift, true); removeEventListener("pointercancel", lift, true); };
    addEventListener("pointerup", lift, true);
    addEventListener("pointercancel", lift, true);
  };

  function paint() {
    const extra = parts.reduce((so, part) => part.look(so), {});
    const next = make(extra);
    const drawn = [...next.children], head = Math.max(0, drawn.findIndex(p => p.classList.contains("mf-stamp")));
    const controls = parts.flatMap(part => part.nodes);
    if (!node) {
      node = next;
      frame.append(node);
      drawn[head].after(...controls);
      node.addEventListener("pointerdown", press, true);
      // Leaving a typed value settles it.
      node.addEventListener("focusout", e => { if (e.target.tagName === "INPUT") later(300); });
    } else {
      for (const part of [...node.children]) {
        if (controls.includes(part)) continue;
        release(part);
        part.remove();
      }
      controls[0].before(...drawn.slice(0, head+1));
      controls.at(-1).after(...drawn.slice(head+1));
    }
    for (const part of parts) part.after(node);
    hold();
  }

  // The note under the chart is the engine's, and a rerun or another future says it at another length.
  // It keeps the room the longest saved note takes at this width, with a line to spare, so the figure
  // keeps its size whichever future is on show and however often the page redraws. A longer note is cut
  // there and says the rest when pointed at.
  let held = null, watch = null;
  function hold() {
    const note = node.querySelector(":scope > .mf-note");
    if (!note) return;
    const chart = node.querySelector(":scope > .mf-chart");
    // On a slide the chart takes what the rest of the figure leaves of the screen, once, and keeps it.
    const surface = node.closest("#surface.reading"), slide = surface && !node.closest("#page.doc") && node.closest(".story-section");
    const room = slide ? surface.clientHeight : 0;
    if (!held || held.width !== node.clientWidth || held.room !== room) {
      note.classList.remove("mf-held");
      note.style.height = "";
      if (chart) chart.style.height = "";
      const shown = note.textContent, line = parseFloat(getComputedStyle(note).lineHeight) || 23;
      let lines = 0;
      for (const text of [shown, ...notes.filter(Boolean)]) {
        note.textContent = text;
        lines = Math.max(lines, Math.round(note.offsetHeight/line));
      }
      note.textContent = shown;
      held = {width:node.clientWidth, room, line, lines:lines+1, chart:0};
      note.style.height = held.lines*held.line+"px";
      if (slide && chart) {
        const pad = getComputedStyle(slide), inner = room-parseFloat(pad.paddingTop)-parseFloat(pad.paddingBottom);
        held.chart = Math.round(Math.min(470, Math.max(150, inner-(node.offsetHeight-chart.getBoundingClientRect().height))));
      }
    }
    if (chart && held.chart) chart.style.height = held.chart+"px";
    note.classList.add("mf-held");
    note.style.setProperty("--lines", held.lines);
    note.style.height = held.lines*held.line+"px";
    note.title = note.scrollHeight > note.clientHeight+1 ? note.textContent : "";
    watch ??= new ResizeObserver(() => {
      const surface = node.closest("#surface.reading"), room = surface && !node.closest("#page.doc") ? surface.clientHeight : 0;
      if (node.isConnected && (node.clientWidth !== held?.width || room !== held?.room)) hold();
    });
    watch.observe(node);
  }

  // Keep what the reader explored now, with any change to the view itself.
  function commit(change = {}) {
    clearTimeout(settle);
    if (node?.isConnected) keep({...kept(), ...change});
  }

  // Keep it once the reader lets go and the engine has answered.
  function later(delay = 900) {
    clearTimeout(settle);
    settle = setTimeout(() => {
      // A redraw replaced this figure, and the new one holds what was kept.
      if (!node?.isConnected) return;
      if (holding() || parts.some(part => part.busy())) return later(150);
      const now = kept();
      if (!same(now, saved)) keep(now);
    }, delay);
  }

  return {
    paint, commit, later,
    node: () => node,
    explored: kept,
    add(nodes, {look = extra => extra, after = () => {}, kept = () => ({}), busy = () => false} = {}) {
      parts.push({nodes, look, after, kept, busy});
    }
  };
}
