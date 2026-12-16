import {axis, caption, draw, lettering, name, number, shown, svg} from "./plot.js";
import {visual} from "./visuals.js";

// Each observer with the node it watches.
const observers = new Map();
// A rerun keeps the saved results under cases that start with this mark. They are drawn, never chosen.
export const SAVED = "\u0001";

export function disposeFigures() {
  for (const observer of observers.keys()) observer.disconnect();
  observers.clear();
}

// Stop watching the parts of a figure that a redraw replaces.
export function release(root) {
  for (const [observer, node] of observers) {
    if (!root.contains(node)) continue;
    observer.disconnect();
    observers.delete(observer);
  }
}

function add(parent, tag, className = "", text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  parent.append(node);
  return node;
}

function observe(node, render) {
  const observer = new ResizeObserver(() => {
    if (node.isConnected && node.clientWidth) render();
  });
  observer.observe(node);
  observers.set(observer, node);
}

// One bundle per relationship. Reciprocal references describe the same link.
function network(root, {nodes}, selection, inspect) {
  if (nodes.length === 1) {
    add(root, "strong", "mf-single", nodes[0].name);
    add(root, "p", "", nodes[0].detail);
    return;
  }
  const graph = add(root, "div", "mf-network");
  const left = add(graph, "div", "mf-bank");
  const field = add(graph, "div", "mf-field");
  const right = add(graph, "div", "mf-bank");
  const sheet = svg("svg", {"aria-hidden":true}, field);
  const links = nodes.map(() => new Set());
  nodes.forEach(({related}, i) => {
    for (const j of related) if (i !== j) {
      links[i].add(j);
      links[j].add(i);
    }
  });
  const selected = Number.isInteger(selection.node) && nodes[selection.node] ? selection.node : 0;
  const buttons = nodes.map(({name}, i) => {
    const bank = i < Math.ceil(nodes.length / 2) ? left : right;
    const button = add(bank, "button", "", name);
    button.type = "button";
    button.dataset.figureControl = "node-" + i;
    button.setAttribute("aria-pressed", i === selected);
    const related = [...links[i]].map(j => nodes[j].name).join(", ");
    button.setAttribute("aria-description", nodes[i].detail + (related ? " Linked to " + related : ""));
    button.onclick = () => inspect({node:i});
    // A view update can replace the diagram beneath a stationary pointer.
    // Only actual movement may preview a different node than the saved one.
    button.onpointermove = e => { if (e.pointerType === "mouse" && active !== i) reveal(i); };
    button.onfocus = e => { if (e.relatedTarget) reveal(i); };
    button.onkeydown = e => {
      const delta = {ArrowDown:1, ArrowRight:1, ArrowUp:-1, ArrowLeft:-1}[e.key];
      if (!delta) return;
      e.preventDefault();
      buttons[(i + delta + nodes.length) % nodes.length].focus();
    };
    return button;
  });
  const detail = add(root, "div", "mf-detail");
  const counter = add(detail, "span");
  const note = add(detail, "div");
  const title = add(note, "strong");
  const text = add(note, "p");
  let active, edges = [], marks = [];

  function reveal(i) {
    active = i;
    for (const {a,b,bundle} of edges) bundle.classList.toggle("linked", a === i || b === i);
    buttons.forEach((button, j) => {
      for (const item of [button, marks[j]]) {
        item?.classList.toggle("inspecting", j === i);
        item?.classList.toggle("linked", links[i].has(j));
      }
    });
    const padded = v => String(v).padStart(2, "0");
    caption(counter, padded(i + 1) + " / " + padded(nodes.length));
    title.textContent = nodes[i].name;
    text.textContent = nodes[i].detail;
  }
  graph.onpointerleave = () => reveal(selected);
  graph.onfocusout = e => { if (!graph.contains(e.relatedTarget)) reveal(selected); };
  reveal(selected);

  // The text sets the geometry, so long names, narrow screens and font changes
  // move the corresponding endpoints without overlapping or abbreviating labels.
  function trace() {
    const box = field.getBoundingClientRect();
    const w = box.width, h = box.height;
    const points = buttons.map(button => {
      const label = button.getBoundingClientRect();
      const y = label.y + label.height / 2 - box.y;
      const side = label.x < box.x ? 1 : -1;
      const inset = 22 + w * .32 * (1 - Math.sqrt(Math.max(0, 1 - (2*y/h - 1)**2)));
      return {x: side === 1 ? inset : w - inset, y, side};
    });
    sheet.replaceChildren();
    edges = [];
    points.forEach(({x,y,side}, i) => {
      for (const j of links[i]) {
        if (j < i) continue;
        const b = points[j];
        const span = Math.abs(b.y-y) / h;
        const same = side === b.side;
        const space = side === 1 ? w - Math.max(x,b.x) : Math.min(x,b.x);
        const depth = same ? Math.min(w * (.12 + span * .58), space - 2) : w * .46;
        const bend = same ? 0 : Math.min(42, h * .16);
        const bundle = svg("g", {class:"mf-link"}, sheet);
        for (let k = -4; k <= 4; k++) {
          const dx = depth * (1 + k * .044);
          const dy = bend * (1 + k * .21);
          const d = 'M' + x + ' ' + y + ' C' + (x + side*dx) + ' ' + (y + side*dy)
            + ' ' + (b.x + b.side*dx) + ' ' + (b.y + b.side*dy) + ' ' + b.x + ' ' + b.y;
          svg("path", {d, class:(k ? "mf-strand" : "mf-spine") + " mf-mark", pathLength:1}, bundle);
        }
        edges.push({a:i,b:j,bundle});
      }
    });
    marks = points.map(({x,y,side}, i) => {
      const mark = svg("g", {class:"mf-anchor", transform:'translate(' + x + ' ' + y + ')'}, sheet);
      svg("path", {d:'M0 0H' + (side === 1 ? -x : w-x)}, mark);
      svg("circle", {r:6, fill:"var(--paper)"}, mark);
      svg("circle", {r:12, class:"mf-ring"}, mark);
      for (let j = 0; j < links[i].size; j++) {
        const angle = 360 * j / links[i].size;
        svg("path", {d:"M0 -15v-3", transform:"rotate(" + angle + ")"}, mark);
      }
      svg("circle", {r:18, stroke:"none", fill:"transparent"}, mark);
      mark.onclick = () => buttons[i].click();
      mark.onpointermove = () => { if (active !== i) reveal(i); };
      return mark;
    });
    reveal(active);
  }
  observe(field, trace);
}

// A common clock moves every mark in the same authored coordinate system.
function drawing(root, {marks, description}, selection, inspect) {
  const sheet = svg("svg", {class:"mf-drawing", viewBox:"0 0 800 440", role:"img", "aria-label":description}, root);
  const ink = svg("g", {class:selection.progress == null ? "mf-enter" : ""}, sheet);
  const layers = marks.map(({pen,path,label,x,y,dx,dy}) => ({
    x,y,dx,dy,
    line:path && svg("path", {class:"p" + pen + " mf-mark", d:path, pathLength:1}, ink),
    text:label && svg("text", {"data-pen":pen, lengthAdjust:"spacingAndGlyphs"}, sheet, label)
  }));
  function frame(progress) {
    for (const {x,y,dx,dy,line,text} of layers) {
      const move = 'translate(' + (x + dx*progress/100) + ' ' + (y + dy*progress/100) + ')';
      if (line) line.setAttribute("transform", move);
      if (text) text.setAttribute("transform", move);
    }
  }
  // Place labels once per size. Fixed offsets keep them with their marks during playback.
  observe(sheet, () => {
    const size = (sheet.clientWidth < 520 ? 12.5 : 14) * 800 / sheet.clientWidth;
    sheet.setAttribute("font-size", size);
    const used = [], step = size * 1.35;
    function fit(value, delta, pad, limit) {
      const end = Math.max(pad, Math.min(limit-pad, value+delta));
      return Math.max(pad, Math.min(limit-pad, end-delta));
    }
    for (const {x,y,dx,dy,text} of layers) if (text) {
      text.removeAttribute("textLength");
      const width = text.getComputedTextLength();
      if (width > 780) text.setAttribute("textLength", 780);
      const half = Math.min(780,width)/2 + 8;
      const cx = fit(x,dx,half,800), cy = fit(y,dy,size,440);
      let row = cy;
      for (let i=0; i*step < 880; i++) {
        const test = cy + (i%2 ? 1 : -1)*Math.ceil(i/2)*step;
        if (test >= size && test <= 440-size && test+dy >= size && test+dy <= 440-size &&
            used.every(p => Math.abs(p.x-cx) >= half+p.half || Math.abs(p.y-test) >= step-.01)) {
          row = test;
          break;
        }
      }
      used.push({x:cx,y:row,half});
      text.setAttribute("x", cx-x);
      text.setAttribute("y", row-y);
    }
  });
  if (layers.some(m => m.dx || m.dy)) {
    const controls = add(root, "div", "mf-timeline");
    const play = add(controls, "button", "", "Play");
    const seek = add(controls, "input");
    const percent = add(controls, "span");
    play.type = "button";
    play.dataset.figureControl = "play";
    Object.assign(seek, {type:"range", min:0, max:100, value:selection.progress ?? 0});
    seek.dataset.figureControl = "progress";
    seek.setAttribute("aria-label", "Illustration progress");
    let task;
    function stop() {
      cancelAnimationFrame(task);
      task = null;
      play.textContent = seek.valueAsNumber === 100 ? "Replay" : "Play";
    }
    function show(progress) {
      seek.value = progress;
      percent.textContent = progress + "%";
      seek.setAttribute("aria-valuetext", percent.textContent);
      frame(progress);
    }
    function commit() {
      stop();
      inspect({progress:seek.valueAsNumber});
    }
    show(seek.valueAsNumber);
    stop();
    seek.oninput = () => { stop(); show(seek.valueAsNumber); };
    seek.onchange = commit;
    play.onclick = () => {
      if (task) return commit();
      inspect({progress:seek.valueAsNumber % 100, started:Date.now()/1000});
    };
    if (selection.started != null) {
      play.textContent = "Pause";
      function tick() {
        if (!sheet.isConnected) return;
        const elapsed = Math.max(0, Date.now() - selection.started*1000);
        const p = Math.min(100, selection.progress + Math.floor(elapsed/40));
        if (p !== seek.valueAsNumber) show(p);
        if (p === 100) stop();
        else task = requestAnimationFrame(tick);
      }
      task = requestAnimationFrame(tick);
    }
  } else frame(0);
  // The stamp names the basis.
  add(root, "p", "mf-note", description);
}

function experiment(root, element, turn, inspect) {
  const {figure, index, case:key} = element;
  const receipt = element.receipt ?? turn.checks[element.check].response.result;
  const {plan, result} = receipt;
  const {rows, surfaces} = result;
  const readout = add(root, "div", "mf-readout");
  if (Object.keys(surfaces).filter(k => !k.startsWith(SAVED)).length > 1) {
    const cases = add(readout, "select");
    cases.setAttribute("aria-label", "Experiment case");
    cases.dataset.figureControl = "case";
    for (const value of Object.keys(surfaces)) {
      if (!value.startsWith(SAVED)) cases.add(new Option(figure.cases?.[value] ?? value, value));
    }
    cases.value = key;
    cases.onchange = () => inspect({index, case:cases.value});
  }
  const position = add(readout, "span");
  const value = add(readout, "output");
  const chart = svg("svg", {class:"mf-chart", role:"img"}, root);
  let ruler, cursor;
  function show(i) {
    const row = rows[i], {x,y} = figure;
    ruler?.select(i);
    const {x:sx, y:sy} = figure.display || {};
    position.textContent = x === null ? "Row " + (i+1) : sx ? name(x) + " " + shown(axis(row,x), sx) :
      name(x) + " " + number(axis(row,x)) + " " + (plan.inputs[x] || "");
    const say = v => sy ? shown(v, sy) : number(v) + " " + plan.displays[y];
    const was = row.predictions[SAVED + key]?.[y];
    value.textContent = say(row.predictions[key][y]) + (was === undefined ? "" : " · was " + say(was));
    if (cursor) {
      cursor.value = i;
      cursor.setAttribute("aria-valuetext", position.textContent + ", " + value.textContent);
    }
  }
  if (rows.length > 1) {
    cursor = add(root, "input");
    Object.assign(cursor, {type:"range", min:0, max:rows.length - 1});
    cursor.setAttribute("aria-label", "Inspect retained setting");
    cursor.dataset.figureControl = "index";
    cursor.oninput = () => show(cursor.valueAsNumber);
    cursor.onchange = () => inspect({index:cursor.valueAsNumber, case:key});
    const nearest = e => ruler.nearest(new DOMPoint(e.clientX, e.clientY).matrixTransform(chart.getScreenCTM().inverse()).x);
    chart.onpointermove = e => { if (ruler && e.pointerType === "mouse") show(nearest(e)); };
    chart.onpointerleave = () => show(index);
    chart.onclick = e => { if (ruler) inspect({index:nearest(e), case:key}); };
  }
  const coverage = plan.profile.coverage === "exact" ? "Exact sweep" : "Sampled sweep";
  add(root, "p", "mf-scope", coverage + " · " + result.covered_points + " of " + plan.profile.logical_points
    + " settings covered · " + rows.length + (rows.length === 1 ? " row shown" : " rows shown"));
  const near = surfaces[key].near_target?.[figure.y];
  const limit = v => figure.display ? shown(v, figure.display.y) : v;
  const warning = near ? " Rounding may affect the target count. The model returned " +
    limit(near.value) + " at a limit of " + limit(near.bound) + "." : "";
  add(root, "p", "mf-note", figure.note + warning);
  observe(chart, () => {
    // The live readout carries the cursor value. Keep the target labels clear.
    const marks = figure.marks.filter(m => m.kind !== "label" || !m.text.includes("{y}"));
    ruler = draw(chart, {receipt, figure:{...figure, marks}, view:{case:key}});
    // Automatic drawings have no hatch marks. Keep fragment IDs out of other figures.
    chart.querySelector("defs")?.remove();
    show(index);
    // Keep long ticks and units in the frame, including on narrow screens.
    const box = chart.getBBox();
    const left = Math.min(0, box.x - 1);
    const right = Math.max(chart.clientWidth, box.x + box.width + 1);
    chart.setAttribute("preserveAspectRatio", "none");
    chart.setAttribute("viewBox", [left,0,right-left,chart.clientHeight].join(" "));
  });
}

// One certainty convention for every figure. How a figure was made sets its pen and its stamp.
const certainties = {
  computed: ["Computed", "Calculated by the engine from this turn's experiment."],
  derived: ["Derived", "Calculated from this turn's experiment results."],
  reported: ["Reported", "Values reported by the sources this turn cites."],
  illustrative: ["Illustration", "Shapes or values chosen to explain an idea. Not measured or computed."],
  conceptual: ["Concept", "Relationships only. Nothing here is measured or computed."]
};
export const certaintyWord = basis => certainties[basis]?.[0];
export function certainty(element, catalog = {}) {
  if (element.kind === "plot") return element.error ? null : "computed";
  if (element.kind === "visual") return catalog[element.form]?.group === "model" ? "illustrative" : element.basis;
  return element.kind === "map" ? "conceptual" : "illustrative";
}
// A derived figure names the checks it reads, and a reported one the sources
// read this turn; Milfoil matched every value to their results or text. One
// that names none, or was saved before figures named them, was never matched.
export function stamp(root, basis, replayed = false, rerun = false, read) {
  let [word, help] = certainties[basis] ?? [];
  if (!word) return;
  root.dataset.basis = basis;
  const mark = add(root, "div", "mf-stamp");
  if (basis === "computed" && rerun) help = "Calculated by the engine just now from your givens. Not part of the saved turn.";
  if (basis === "derived" && read) help = read.length ? "Every value matches the results of " + read.join("; ") + "."
    : "Every value matches this turn's experiment results.";
  if (basis === "derived" && read === null) help = "From this turn's experiment results as the agent read them. Not matched to them.";
  if (basis === "reported" && read) help = read.length ? "Every value matches " + read.join("; ") + ", as read this turn."
    : "Every value matches the sources read this turn.";
  if (basis === "reported" && read === null) {
    help = "Values the agent reports from the researcher or a named source. Not matched to a source read this turn.";
  }
  mark.title = help;
  const swatch = svg("svg", {class:"mf-swatch", viewBox:"0 0 24 4", "aria-hidden":true}, mark);
  svg("path", {d:"M1 2H23"}, swatch);
  const text = word + (basis !== "computed" ? "" : rerun ? " · Rerun" : replayed ? " · Replayed" : "");
  lettering(mark, text.toUpperCase(), "mf-word");
  add(mark, "span", "mf-alt", text + ". " + help);
}

export function figure(element, turn, selection = {}, onInspect = () => {}, catalog = {}) {
  const root = document.createElement("figure");
  root.className = "mf-figure";
  add(root, "figcaption", "", element.title);
  const host = url => { try { return new URL(url).host; } catch { return ""; } };
  const read = element.kind !== "visual" ? undefined
    : element.basis === "derived" ? element.checks?.length
      ? element.checks.map(i => turn?.checks?.[i]?.purpose).filter(Boolean) : null
    : element.basis === "reported" ? element.sources?.length
      ? [...new Set(element.sources.map(i => host(turn?.sources?.[i]?.url)).filter(Boolean))] : null
    : undefined;
  stamp(root, certainty(element, catalog), turn?.replayed, element.rerun === true, read);
  if (element.kind === "visual") observers.set(visual(root,element,selection,onInspect,catalog[element.form]), root);
  else if (element.kind === "map") network(root, element, selection, onInspect);
  else if (element.kind === "drawing") drawing(root, element, selection, onInspect);
  else if (element.error) add(root, "p", "mf-note", "Plot unavailable. " + element.error);
  else experiment(root, element, turn, onInspect);
  return root;
}
