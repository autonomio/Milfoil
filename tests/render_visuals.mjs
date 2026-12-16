// Renders every built-in figure at phone, tablet, desk and wide widths in a
// small DOM stand-in, and fails on what a reader would miss: a dropped label,
// lettering that overlaps or leaves the frame, and a number the kit did not
// format. Run by tests/test_visuals.py, which sends {catalog, cases} on stdin.
import {readFileSync} from "node:fs";

const SVG = "http://www.w3.org/2000/svg";

class Text {
  constructor(value) { this.nodeType = 3; this.textContent = String(value); }
}
class Element {
  constructor(tag, ns = "") {
    this.nodeType = 1;
    this.tagName = tag;
    this.namespaceURI = ns;
    this.attributes = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.style = {};
    this.options = [];
    this.listeners = {};
    const own = this;
    this.dataset = new Proxy({}, {
      get: (_, k) => own.getAttribute("data-" + String(k).replace(/[A-Z]/g, c => "-" + c.toLowerCase())) ?? undefined,
      set: (_, k, v) => (own.setAttribute("data-" + String(k).replace(/[A-Z]/g, c => "-" + c.toLowerCase()), v), true),
    });
    this.classList = {
      add: (...names) => own.setAttribute("class", [...new Set([...own.classes(), ...names])].join(" ")),
      remove: (...names) => own.setAttribute("class", own.classes().filter(c => !names.includes(c)).join(" ")),
      contains: name => own.classes().includes(name),
    };
  }
  classes() { return (this.getAttribute("class") ?? "").split(/\s+/).filter(Boolean); }
  get className() { return this.getAttribute("class") ?? ""; }
  set className(v) { this.setAttribute("class", v); }
  setAttribute(k, v) { this.attributes.set(k, String(v)); }
  getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
  hasAttribute(k) { return this.attributes.has(k); }
  removeAttribute(k) { this.attributes.delete(k); }
  get children() { return this.childNodes.filter(n => n.nodeType === 1); }
  append(...nodes) {
    for (let node of nodes) {
      if (!(node instanceof Element) && !(node instanceof Text)) node = new Text(node);
      node.parentNode?.childNodes.splice(node.parentNode.childNodes.indexOf(node), 1);
      node.parentNode = this;
      this.childNodes.push(node);
    }
  }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) {
    for (const node of this.childNodes) node.parentNode = null;
    this.childNodes = [];
    this.append(...nodes);
  }
  get textContent() { return this.childNodes.map(n => n.textContent).join(""); }
  set textContent(v) { this.replaceChildren(...(v === "" || v == null ? [] : [String(v)])); }
  get isConnected() { return this.connected || !!this.parentNode?.isConnected; }
  add(option) { this.options.push(option); }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  focus() { document.activeElement = this; }
  contains(node) {
    for (let n = node; n; n = n.parentNode) if (n === this) return true;
    return false;
  }
  closest() { return null; }
  getBoundingClientRect() { return {left: 0, top: 0, width: this.clientWidth ?? 0, height: 0}; }
  *descendants() {
    for (const child of this.children) {
      yield child;
      yield* child.descendants();
    }
  }
  matches(selector) {
    return selector.match(/[.#]?[\w-]+|\[[^\]]+\]/g).every(part => {
      if (part.startsWith(".")) return this.classes().includes(part.slice(1));
      if (part.startsWith("[")) {
        const [, name, op, value] = part.match(/^\[([\w-]+)(?:([\^]?=)"([^"]*)")?\]$/);
        const own = this.getAttribute(name);
        return op === "^=" ? own?.startsWith(value) : op ? own === value : own !== null;
      }
      return this.tagName === part;
    });
  }
  querySelectorAll(selector) { return [...this.descendants()].filter(n => n.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
}
// Lettering outside the kit's glyph table is measured as an average glyph.
const canvas = {font: "", measureText(s) { return {width: [...String(s)].length * .55 * parseFloat(this.font)}; }};
globalThis.document = {
  createElementNS: (ns, tag) => new Element(tag, ns),
  createElement: tag => Object.assign(new Element(tag), tag === "canvas" ? {getContext: () => canvas} : {}),
  fonts: {ready: Promise.resolve()},
  activeElement: null,
};
globalThis.Option = class { constructor(text, value) { this.text = text; this.value = String(value); } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.requestAnimationFrame = () => 0;
globalThis.cancelAnimationFrame = () => {};

const {visual} = await import("../milfoil/web/visuals.js");
const {BOX, measure, number} = await import("../milfoil/web/visual-kit.js");

const failures = [];
const fail = message => failures.push(message);

// The number policy: four significant figures, groups from 10 000, a real
// minus sign, compact words from a million, and an exponent only at extremes.
const NUMBERS = [[0, "0"], [-12.5, "−12.5"], [25.746, "25.75"], [2009, "2009"], [12345.67, "12 346"],
  [999999.6, "1 M"], [1234567890, "1.235 B"], [0.000123, "0.000123"], [0.0000456, "4.56e−5"],
  [0.1 + 0.2, "0.3"], [1 / 3, "0.3333"], [1e16, "1e16"], [NaN, "—"]];
for (const [v, want] of NUMBERS) if (number(v) !== want) fail(`number(${v}) gives ${JSON.stringify(number(v))}, not ${JSON.stringify(want)}`);

// A token the kit did not format: a hyphen for minus, an ungrouped long
// integer, more than four significant figures, or a raw exponent.
function badNumber(token) {
  if (token.startsWith("-")) return "hyphen for minus";
  const [mantissa, exponent] = token.replace(/^−/, "").split("e");
  if (exponent !== undefined && !/^−?\d+$/.test(exponent)) return "raw exponent";
  const groups = mantissa.split(" ");
  if (groups.length > 1) return groups.slice(1).every(g => /^\d{3}$/.test(g)) && /^\d{1,3}$/.test(groups[0]) ? "" : "bad grouping";
  const [whole, fraction] = mantissa.split(".");
  if (fraction === undefined) return whole.length > 6 ? "integer past a million" : whole.length > 4 ? "ungrouped" : "";
  return (whole + fraction).replace(/^0+/, "").length > 4 ? "over four significant figures" : "";
}

const parts = label => {
  const at = String(label ?? "").lastIndexOf(" · ");
  return at < 0 ? [String(label ?? "")] : [label.slice(0, at), label.slice(at + 3)];
};
const known = element => [element.title, element.description, element.unit, element.x_label, element.y_label,
  ...parts(element.x_label), ...parts(element.y_label), ...element.labels,
  ...element.items.flatMap(it => [it.label, it.detail]), ...(element.references ?? []).map(r => r.label)]
  .filter(Boolean).sort((a, b) => b.length - a.length);
function numbers(element, value, where) {
  if (/NaN|undefined|Infinity|null|\[object/.test(value)) return fail(`${where}: raw value in "${value}"`);
  let rest = value;
  for (const s of known(element)) rest = rest.split(s).join(" ");
  for (const token of rest.match(/[-−]?\d[\d .]*(?:e[-−+]?\d+)?/g) ?? []) {
    const problem = badNumber(token.replace(/\.$/, ""));
    if (problem) fail(`${where}: ${problem} in "${value}"`);
  }
}

// The straight runs of a content mark, from its path, rect, ring or loop.
// Curves are flattened; filled dots are kept as discs.
const ring = (cx, cy, rx, ry) => Array.from({length: 48}, (_, k) => {
  const a = k * Math.PI / 24, b = (k + 1) * Math.PI / 24;
  return [cx + rx * Math.cos(a), cy + ry * Math.sin(a), cx + rx * Math.cos(b), cy + ry * Math.sin(b)];
});
function shapes(node) {
  const n = name => Number(node.getAttribute(name));
  const filled = !["none", "transparent", null].includes(node.getAttribute("fill"));
  if (node.tagName === "circle") return filled ? [{circle: [n("cx"), n("cy"), n("r")]}] : ring(n("cx"), n("cy"), n("r"), n("r"));
  if (node.tagName === "ellipse") return ring(n("cx"), n("cy"), n("rx"), n("ry"));
  if (node.tagName === "rect") {
    const [x, y, w, h] = [n("x"), n("y"), n("width"), n("height")];
    return [[x, y, x + w, y], [x + w, y, x + w, y + h], [x + w, y + h, x, y + h], [x, y + h, x, y]];
  }
  if (node.tagName !== "path") return [];
  const runs = [];
  let x = 0, y = 0, sx = 0, sy = 0;
  for (const [, op, args] of (node.getAttribute("d") ?? "").matchAll(/([MLHVZCQmlhvzcq])([^MLHVZCQmlhvzcq]*)/g)) {
    const v = (args.match(/-?\d*\.?\d+(?:e[-+]?\d+)?/g) ?? []).map(Number);
    const to = (nx, ny) => (runs.push([x, y, nx, ny]), [x, y] = [nx, ny]);
    const rel = op === op.toLowerCase() && op !== "z";
    if (/[Mm]/.test(op)) { [x, y] = rel ? [x + v[0], y + v[1]] : [v[0], v[1]]; [sx, sy] = [x, y];
      for (let i = 2; i < v.length; i += 2) to(rel ? x + v[i] : v[i], rel ? y + v[i + 1] : v[i + 1]); }
    else if (/[Ll]/.test(op)) for (let i = 0; i < v.length; i += 2) to(rel ? x + v[i] : v[i], rel ? y + v[i + 1] : v[i + 1]);
    else if (/[Hh]/.test(op)) for (const a of v) to(rel ? x + a : a, y);
    else if (/[Vv]/.test(op)) for (const a of v) to(x, rel ? y + a : a);
    else if (/[CcQq]/.test(op)) { const k = /[Cc]/.test(op) ? 6 : 4;
      for (let i = 0; i + k <= v.length; i += k) {
        const p = [[x, y]];
        for (let j = 0; j < k; j += 2) p.push(rel ? [x + v[i + j], y + v[i + j + 1]] : [v[i + j], v[i + j + 1]]);
        const at = t => k === 6
          ? [0, 1].map(c => (1-t)**3*p[0][c] + 3*(1-t)**2*t*p[1][c] + 3*(1-t)*t*t*p[2][c] + t**3*p[3][c])
          : [0, 1].map(c => (1-t)**2*p[0][c] + 2*(1-t)*t*p[1][c] + t*t*p[2][c]);
        for (let s = 1; s <= 16; s++) to(...at(s / 16));
      } }
    else if (/[Zz]/.test(op)) to(sx, sy);
  }
  return runs;
}
// Does a run or dot cross the box, shrunk by a pixel so a touch is no clash?
function crosses(shape, b) {
  const [x0, y0, x1, y1] = [b.x0 + 1, b.y0 + 1, b.x1 - 1, b.y1 - 1];
  if (x1 <= x0 || y1 <= y0) return false;
  if (shape.circle) {
    const [cx, cy, r] = shape.circle;
    return Math.hypot(Math.max(x0, Math.min(cx, x1)) - cx, Math.max(y0, Math.min(cy, y1)) - cy) < r;
  }
  let [ax, ay, bx, by] = shape, t0 = 0, t1 = 1;
  const dx = bx - ax, dy = by - ay;
  for (const [p, q] of [[-dx, ax - x0], [dx, x1 - ax], [-dy, ay - y0], [dy, y1 - ay]]) {
    if (p === 0) { if (q < 0) return false; continue; }
    const t = q / p;
    if (p < 0) t0 = Math.max(t0, t); else t1 = Math.min(t1, t);
    if (t0 > t1) return false;
  }
  return true;
}

// The whole text of a lettering: its title when it was cut.
function full(t) {
  const title = t.children.find(c => c.tagName === "title");
  if (title) return title.textContent;
  const spans = t.children.filter(c => c.tagName === "tspan");
  return spans.length ? spans.map(c => c.textContent).join(" ") : t.textContent;
}
// Each line of lettering as the box its glyphs take, measured here from the
// rendered tspans: the em box on the baseline, as wide as the glyph table says.
function rows(t) {
  const size = Number(t.getAttribute("font-size") ?? 14), anchor = t.getAttribute("text-anchor") ?? "start";
  const spans = t.children.filter(c => c.tagName === "tspan");
  return (spans.length ? spans : [t]).map(line => {
    const s = line === t ? t.childNodes.filter(c => c.nodeType === 3).map(c => c.textContent).join("") : line.textContent;
    const x = Number(line.getAttribute("x") ?? t.getAttribute("x") ?? 0), y = Number(line.getAttribute("y") ?? t.getAttribute("y") ?? 0);
    const width = measure(s, size), x0 = anchor === "start" ? x : anchor === "end" ? x - width : x - width / 2;
    return {node: t, text: s, x0, x1: x0 + width, y0: y - .8 * size, y1: y + .2 * size};
  });
}

// Items whose names a chart letters at the data. Bins and categories are
// named by their axis instead, and a lone dot grid is named beside its readout.
function promised(element, selected) {
  const {form, items} = element;
  if (["band", "histogram", "dots"].includes(form)) return [];
  if (form === "line") return items.length === 1 ? [] : items.length <= 10 ? items : [items[selected]];
  return items;
}

const {catalog, cases} = JSON.parse(readFileSync(0, "utf8"));
const WIDTHS = [343, 420, 600, 920];
const flush = () => new Promise(resolve => setTimeout(resolve));

for (const element of cases) {
  const info = catalog[element.form];
  // A figure that plays is checked on its way, not only where it ends.
  const moments = info.motion ? [undefined, 0, 40] : [undefined];
  for (const width of WIDTHS) for (const progress of moments) {
    const where = `${element.form} "${element.title}" at ${width}px` + (progress === undefined ? "" : ` at ${progress}%`);
    const root = Object.assign(new Element("figure"), {connected: true, clientWidth: width, offsetHeight: 0});
    root.className = "mf-figure";
    let view;
    try {
      view = visual(root, element, progress === undefined ? {} : {progress}, () => {}, info);
      await flush();
    } catch (error) {
      fail(`${where}: ${error.stack}`);
      continue;
    }
    const chart = root.querySelector("svg");
    const [, , w, h] = (chart.getAttribute("viewBox") ?? "").split(" ").map(Number);
    if (!(w === width && h > 0 && Number.isFinite(h))) fail(`${where}: viewBox ${chart.getAttribute("viewBox")}`);
    for (const node of chart.descendants()) {
      for (const [name, value] of node.attributes) {
        if (/NaN|undefined|Infinity/.test(value)) fail(`${where}: ${node.tagName} ${name}="${value.slice(0, 60)}"`);
      }
    }
    const texts = [...chart.descendants()].filter(n => n.tagName === "text"), boxes = texts.flatMap(rows);
    for (const t of texts) numbers(element, full(t), where);
    const readout = root.querySelector("output");
    if (readout) numbers(element, readout.textContent, where + " readout");
    if (texts.some(t => !t[BOX])) fail(`${where}: lettering outside the kit`);
    for (const b of boxes) {
      if (b.x0 < -.5 || b.x1 > w + .5 || b.y0 < -.5 || b.y1 > h + .5) {
        fail(`${where}: "${b.text}" leaves the frame (${b.x0.toFixed(1)}, ${b.y0.toFixed(1)}, ${b.x1.toFixed(1)}, ${b.y1.toFixed(1)})`);
      }
      if (b.text.endsWith("…") && !b.node.querySelector("title")) fail(`${where}: "${b.text}" is cut with no title`);
    }
    boxes.forEach((a, i) => boxes.slice(i + 1).forEach(b => {
      const across = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), down = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
      if (across > .5 && down > .5) fail(`${where}: "${a.text}" overlaps "${b.text}"`);
    }));
    // Lettering never crosses what a figure says.
    const marks = chart.querySelectorAll(".mf-mark").flatMap(shapes);
    for (const b of boxes) {
      if (marks.some(m => crosses(m, b))) fail(`${where}: "${b.text}" crosses a mark`);
    }
    // Lettering wraps on spaces, so a label is compared word by word.
    const words = s => String(s).trim().split(/\s+/u).join(" "), shown = texts.map(t => words(full(t)));
    for (const it of promised(element, 0)) {
      if (!shown.some(s => s.includes(words(it.label)))) fail(`${where}: label "${it.label}" is dropped`);
    }
    // Every reference is named, beside its line or in the key, whole or cut with a title.
    for (const r of element.references ?? []) {
      if (!texts.some(t => words(full(t)).includes(words(r.label)))) fail(`${where}: reference "${r.label}" is dropped`);
    }
    // Set and criterion names are lettered whole, or cut with a title.
    if (["venn", "tradeoff", "scorecard"].includes(element.form)) for (const name of element.labels) {
      if (!shown.includes(words(name))) fail(`${where}: name "${name}" is dropped`);
    }
    // Every item is a button, one tab stop, and the arrow keys move between them.
    const buttons = chart.querySelectorAll(".mf-item");
    if (buttons.length !== element.items.length) fail(`${where}: ${buttons.length} buttons for ${element.items.length} items`);
    if (element.items.length && buttons.filter(b => b.getAttribute("tabindex") === "0").length !== 1) {
      fail(`${where}: not one tab stop`);
    }
    if (element.items.length > 1) {
      const first = chart.querySelector('[data-figure-control="item-0"]');
      first.focus();
      first.onkeydown({key: "ArrowRight", preventDefault() {}});
      const next = chart.querySelector('[data-figure-control="item-1"]');
      if (next?.getAttribute("aria-pressed") !== "true") fail(`${where}: ArrowRight does not select the next item`);
      if (document.activeElement !== next) fail(`${where}: focus does not follow the selection`);
    }
    view.disconnect();
  }
}

const unique = [...new Set(failures)];
for (const message of unique.slice(0, 80)) console.log(message);
if (unique.length > 80) console.log(`… and ${unique.length - 80} more`);
console.log(`${cases.length} figures at ${WIDTHS.length} widths: ${unique.length} problems`);
process.exitCode = unique.length ? 1 : 0;
