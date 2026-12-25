// AEON's living form: the arrows as told, the loops that keep the trouble going, and what holding one thing does.
// The page may turn, look up, count, weigh and replay what a solver returned. It may never search, prove, draw anything
// new or invent. Every count here was worked out by AEON and sent in details.shows; this page only looks them up.

const SVG = "http://www.w3.org/2000/svg";
const NUMBERS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const BASIS = {told: "told", read: "read in a source", usual: "usual, not told"};

function make(ns, tag, attrs = {}, ...children) {
  const node = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) if (value !== null && value !== undefined) node.setAttribute(key, value);
  node.append(...children);
  return node;
}
const html = (tag, attrs, ...children) => make(null, tag, attrs, ...children);
const svg = (tag, attrs, ...children) => make(SVG, tag, attrs, ...children);

const big = n => n.toLocaleString("en");
const count = (n, word) => `${n < NUMBERS.length ? NUMBERS[n] : big(n)} ${word}${n === 1 ? "" : "s"}`;
const capital = text => text.charAt(0).toUpperCase() + text.slice(1);
const fixed = n => n.toFixed(1);

// In how many of the ways: "in 12 of 16 ways", "in all 16 ways", "in both ways", "in none of the 16 ways".
function inWays(k, n) {
  if (n === 1) return "";
  if (k === n) return n === 2 ? " in both ways" : ` in all ${big(n)} ways`;
  if (k === 0) return n === 2 ? " in neither way" : ` in none of the ${big(n)} ways`;
  return ` in ${big(k)} of ${big(n)} ways`;
}
function ofWays(k, n) {
  if (k === n) return n === 2 ? "both ways" : `all ${big(n)} ways`;
  if (k === 0) return n === 2 ? "neither way" : `none of the ${big(n)} ways`;
  return `${big(k)} of the ${big(n)} ways`;
}
const held = (label, on) => `${label} ${on ? "on" : "off"}`;
const listed = (items, joint) => items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} ${joint} ${items.at(-1)}`;
// A value the thread may carry for a thing that is only on or off.
const truth = value => value === true || value === "on" ? true : value === false || value === "off" ? false : null;

export function shows(check) {
  const found = check?.details?.shows ?? check?.shows ?? null;
  return found && Array.isArray(found.things) && Array.isArray(found.arrows) ? found : null;
}

// About ten pixels high: one loop, a bead for each thing on the main loop, the trouble's things in pink.
export function glyph(sentence, check) {
  const s = shows(check);
  const loop = s && s.main !== null && s.main !== undefined ? s.loops[s.main] : null;
  const beads = loop ? loop.things : [];
  const trouble = new Set((s?.things ?? []).filter(t => t.trouble !== null && t.trouble !== undefined).map(t => t.name));
  const mark = svg("svg", {class: "aeon-glyph", viewBox: "0 0 14 10", width: 14, height: 10, "aria-hidden": "true"},
    svg("circle", {cx: 5, cy: 5, r: 4, class: "aeon-glyph-ring"}),
    svg("path", {d: "M7.6 4.2 L9 6.2 L10.4 4.2", class: "aeon-glyph-head"}));
  beads.forEach((name, i) => {
    const angle = -Math.PI / 2 + 2 * Math.PI * i / beads.length;
    mark.append(svg("circle", {cx: (5 + 4 * Math.cos(angle)).toFixed(2), cy: (5 + 4 * Math.sin(angle)).toFixed(2), r: 1.15,
                               class: trouble.has(name) ? "aeon-glyph-bead aeon-glyph-trouble" : "aeon-glyph-bead"}));
  });
  sentence.append(mark);
  return mark;
}

function wrap(text, width) {
  const lines = [];
  for (const word of text.split(/\s+/)) {
    if (lines.length && `${lines.at(-1)} ${word}`.length <= width) lines[lines.length - 1] += ` ${word}`;
    else lines.push(word);
  }
  return lines.length > 3 ? [...lines.slice(0, 2), `${lines.slice(2).join(" ").slice(0, width - 1)}…`] : lines;
}

function geometry(width) {
  return width && width < 520
    ? {w: 360, h: 370, r: 118, node: 9, font: 13, wrap: 12, below: true}
    : {w: 560, h: 360, r: 140, node: 10, font: 14, wrap: 16, below: false};
}

export function show(parent, check, context = {}) {
  const s = shows(check);
  const root = html("div", {class: "aeon"});
  parent.append(root);
  if (!s) {
    root.append(html("p", {class: "aeon-line"}, "The drawing was too big to send whole. The sentence above has the answer."));
    return {move() { return false; }, pull() { return false; }};
  }
  const n = s.ways, trouble = s.called.trouble, calm = s.called.calm;
  const things = new Map(s.things.map(t => [t.name, t]));
  const loops = s.loops, through = loops.filter(l => l.feeds || l.returns);
  const main = s.main === null || s.main === undefined ? null : loops[s.main];
  const holds = new Map(s.holds.map(h => [`${h.thing}=${h.on}`, h]));
  const drops = new Map((s.drops ?? []).map(d => [d.arrow, d]));
  // What is held: things one by one, or one of the pairs AEON returned. away: what the form says for a world of the
  // claim's thread that AEON did not work out, in place of any counts.
  let hold = new Map(), pair = null, away = null, way = 0, picture = null, lit = false;

  const figure = html("div", {class: "aeon-figure"});
  const line = html("p", {class: "aeon-line", "aria-live": "polite"});
  // The line speaks only where the reader works: in the reading while the reader works in the claim's item, and in a
  // copy the page draws a second time, as the record does, while the reader works in that copy. A claim the page puts
  // back for another claim's pull says nothing.
  const speak = context.voice?.(line, () => context.copy ? root : root.closest("li") ?? root) ?? (text => { line.textContent = text; });
  const controls = html("div", {class: "aeon-controls"});
  const release = html("button", {type: "button", class: "aeon-release"}, "Let go");
  release.addEventListener("click", () => set(new Map(), null));
  const pairButtons = (s.pairs ?? []).map(p => {
    const button = html("button", {type: "button", class: "aeon-pair"},
      p.things.map((t, i) => held(things.get(t).label, p.on[i])).join(" and "));
    button.addEventListener("click", () => set(new Map(), pair === p ? null : p));
    return {p, button};
  });
  // The pairs AEON returned, under one label, so that each button can stay short.
  const pairGroup = pairButtons.length ? html("div", {class: "aeon-pairs", role: "group", "aria-label": "Two things held together"},
    html("span", {class: "aeon-pairs-label"}, "Two held together:"), ...pairButtons.map(b => b.button)) : null;
  controls.append(...(pairGroup ? [pairGroup] : []), release);
  const cells = s.now.marks ? [...s.now.marks.keeps].map((_, i) => {
    const cell = html("span", {class: "aeon-way", role: "button"});
    cell.addEventListener("click", () => { way = i; update(); });
    cell.addEventListener("focus", () => { if (way !== i) { way = i; update(); } });
    cell.addEventListener("keydown", event => {
      const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1, Home: -n, End: n}[event.key];
      if (step) {
        event.preventDefault?.();
        way = Math.max(0, Math.min(n - 1, i + step));
        update();
        cells[way].focus?.();
      }
    });
    return cell;
  }) : null;
  const grid = cells ? html("div", {class: "aeon-ways", role: "group", "aria-label": "Each square is one way the arrows could combine"},
                            ...cells) : null;
  const note = html("p", {class: "aeon-note"});
  const list = html("ul", {class: "aeon-arrow-list"});
  const told = html("details", {class: "aeon-told"},
                    html("summary", {}, `The ${count(s.arrows.length, "arrow")}, and who drew each`), list);
  root.append(figure, line, controls, ...(grid ? [grid] : []), note, told, html("p", {class: "aeon-risk"}, s.risk));

  // The drawing: things on the circle AEON's run laid out, the main loop first, and every arrow as told.
  function draw() {
    const g = geometry(context.width ?? parent.clientWidth);
    const place = name => {
      const t = things.get(name);
      return [g.w / 2 + (t.x - .5) / .42 * g.r, g.h / 2 + (t.y - .5) / .42 * g.r];
    };
    const drawing = svg("svg", {class: "aeon-drawing", viewBox: `0 0 ${g.w} ${g.h}`, role: "group",
                                "aria-label": `The arrows as told: ${count(s.things.length, "thing")} and ` +
                                              `${count(s.arrows.length, "arrow")}`});
    const arrowLayer = svg("g", {class: "aeon-arrows"}), thingLayer = svg("g", {class: "aeon-things"});
    drawing.append(arrowLayer, thingLayer);
    const both = new Set(s.arrows.map(a => `${a.source}>${a.target}`));
    const paths = [];
    s.arrows.forEach((a, i) => {
      const [x0, y0] = place(a.source), [x2, y2] = place(a.target);
      let d, ex, ey, ux, uy, mx, my;
      if (a.source === a.target) {
        const angle = Math.atan2(y0 - g.h / 2, x0 - g.w / 2), out = g.node * 4.2;
        const at = (turn, far) => [x0 + Math.cos(angle + turn) * far, y0 + Math.sin(angle + turn) * far];
        const [sx, sy] = at(-.55, g.node + 1), [c1x, c1y] = at(-.55, out), [c2x, c2y] = at(.55, out);
        [ex, ey] = at(.55, g.node + 3);
        [mx, my] = at(0, out * .8);
        d = `M${fixed(sx)} ${fixed(sy)} C${fixed(c1x)} ${fixed(c1y)} ${fixed(c2x)} ${fixed(c2y)} ${fixed(ex)} ${fixed(ey)}`;
        const k = Math.hypot(ex - c2x, ey - c2y);
        [ux, uy] = [(ex - c2x) / k, (ey - c2y) / k];
      } else {
        // Two things pushing each other get two arcs, one each way.
        const dist = Math.hypot(x2 - x0, y2 - y0), bend = both.has(`${a.target}>${a.source}`) ? .16 : 0;
        const cx = (x0 + x2) / 2 - (y2 - y0) * bend, cy = (y0 + y2) / 2 + (x2 - x0) * bend;
        const from = Math.hypot(cx - x0, cy - y0) || dist, to = Math.hypot(x2 - cx, y2 - cy) || dist;
        const sx = x0 + (cx - x0) / from * (g.node + 2), sy = y0 + (cy - y0) / from * (g.node + 2);
        [ux, uy] = [(x2 - cx) / to, (y2 - cy) / to];
        [ex, ey] = [x2 - ux * (g.node + 3), y2 - uy * (g.node + 3)];
        [mx, my] = [(x0 + 2 * cx + x2) / 4, (y0 + 2 * cy + y2) / 4];
        d = `M${fixed(sx)} ${fixed(sy)} Q${fixed(cx)} ${fixed(cy)} ${fixed(ex)} ${fixed(ey)}`;
      }
      const head = a.sign > 0
        ? `M${fixed(ex - ux * 9 - uy * 4.5)} ${fixed(ey - uy * 9 + ux * 4.5)} L${fixed(ex)} ${fixed(ey)} ` +
          `L${fixed(ex - ux * 9 + uy * 4.5)} ${fixed(ey - uy * 9 - ux * 4.5)}`
        : `M${fixed(ex - uy * 6)} ${fixed(ey + ux * 6)} L${fixed(ex + uy * 6)} ${fixed(ey - ux * 6)}`;
      paths[i] = d;
      const words = `${things.get(a.source).label} ${a.sign > 0 ? "pushes up" : "holds down"} ${things.get(a.target).label}` +
        `${a.doubted ? ", and may not matter" : ""} (${BASIS[a.basis] ?? a.basis}): ${a.said}`;
      const group = svg("g", {class: ["aeon-arrow", a.sign > 0 ? "aeon-up" : "aeon-down", a.doubted ? "aeon-doubted" : "",
                                      a.basis === "usual" ? "aeon-usual" : ""].filter(Boolean).join(" "), "data-arrow": i},
        svg("title", {}, words), svg("path", {d, class: "aeon-stroke"}), svg("path", {d: head, class: "aeon-head"}));
      if (a.doubted) group.append(svg("text", {x: fixed(mx), y: fixed(my - 5), "text-anchor": "middle", class: "aeon-query"}, "?"));
      arrowLayer.append(group);
    });
    s.things.forEach(t => {
      const [x, y] = place(t.name);
      const angle = Math.atan2(y - g.h / 2, x - g.w / 2), cos = Math.cos(angle), sin = Math.sin(angle);
      const lines = wrap(t.label, g.wrap);
      // On a narrow screen a label sits under its thing, or over it in the top half, where arrows leave downwards.
      let lx = x, ly = sin < -.3 ? y - g.node - 6 - (lines.length - 1) * g.font : y + g.node + g.font + 2, anchor = "middle";
      if (!g.below) {
        anchor = cos > .3 ? "start" : cos < -.3 ? "end" : "middle";
        lx = x + cos * (g.node + 7);
        ly = y + sin * (g.node + 7) + (sin > .3 ? g.font : sin < -.3 ? -(lines.length - 1) * g.font - 4
                                                                       : 4 - (lines.length - 1) * g.font / 2);
      }
      const label = svg("text", {x: fixed(lx), y: fixed(ly), "text-anchor": anchor, class: "aeon-label"},
        ...lines.map((text, i) => svg("tspan", {x: fixed(lx), dy: i ? g.font : 0}, text)));
      const shape = t.outside
        ? svg("rect", {x: fixed(x - g.node), y: fixed(y - g.node), width: 2 * g.node, height: 2 * g.node, rx: 3, class: "aeon-dot"})
        : svg("circle", {cx: fixed(x), cy: fixed(y), r: g.node, class: "aeon-dot"});
      const node = svg("g", {class: ["aeon-thing", t.trouble !== null && t.trouble !== undefined ? "aeon-trouble" : "",
                                     t.trouble === true ? "aeon-trouble-on" : ""].filter(Boolean).join(" "),
                             "data-thing": t.name, role: "button", tabindex: 0},
        svg("circle", {cx: fixed(x), cy: fixed(y), r: g.node + 5, class: "aeon-ring"}), shape, label,
        svg("text", {x: fixed(x), y: fixed(y + 4), "text-anchor": "middle", class: "aeon-state"}));
      node.addEventListener("click", () => cycle(t.name));
      node.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault?.();
          cycle(t.name);
        }
        if (event.key === "Escape") set(new Map(), null);
      });
      thingLayer.append(node);
    });
    figure.replaceChildren(drawing);
    return {drawing, paths};
  }

  // Holding: one thing at a time, or one of the pairs AEON found. Each press goes free, held off, held on, free.
  function cycle(name) {
    const now = !pair && !away && hold.size === 1 && hold.has(name) ? hold.get(name) : null;
    set(new Map(now === null ? [[name, false]] : now === false ? [[name, true]] : []), null);
  }
  function set(things, chosen, words = null) {
    hold = things;
    pair = chosen;
    away = words;
    update();
  }
  const holding = () => pair ? pair.things : [...hold.keys()];
  function valueOf(name) { return pair ? pair.on[pair.things.indexOf(name)] : hold.get(name); }

  // s.complete: every loop through the trouble is listed. The solver lists those loops first, so where none is listed
  // and the list is not whole, the search for loops stopped before it found one.
  function fall() {
    if (!through.length) {
      return s.complete ? `No loop runs through ${trouble}.` : `The search for loops stopped before it found one through ${trouble}.`;
    }
    const fallen = through.filter(l => l.things.some(t => holding().includes(t))), left = through.length - fallen.length;
    const some = s.complete ? "" : "Of the loops listed, ";
    const all = through.length === 1 ? "the one loop" : through.length === 2 ? "both loops" : `all ${count(through.length, "loop")}`;
    if (!fallen.length) return capital(`${some}${all} through ${trouble} ${through.length === 1 ? "stays" : "stay"}.`);
    if (!left) return capital(`${some}${all} through ${trouble} ${through.length === 1 ? "falls" : "fall"}.`);
    return capital(`${some}${count(fallen.length, "loop")} through ${trouble} ${fallen.length === 1 ? "falls" : "fall"}, ` +
                   `and ${count(left, "loop")} ${left === 1 ? "is" : "are"} left.`);
  }
  function sentence() {
    if (away) return away;
    if (pair) {
      const words = pair.things.map((t, i) => held(things.get(t).label, pair.on[i])).join(" and ");
      return `Holding ${words} together ends ${trouble} from anywhere${inWays(pair.ends, n)}. ${fall()}`;
    }
    if (!hold.size) {
      const now = n === 1
        ? `These arrows combine in one way only. In it ${trouble} ${s.now.keeps ? "can" : "cannot"} keep going, and ${calm} ` +
          `${s.now.calm_lasts ? "can" : "cannot"} last.`
        : `Nothing held, ${trouble} can keep going in ${ofWays(s.now.keeps, n)} the arrows could combine, and ${calm} can last ` +
          `in ${ofWays(s.now.calm_lasts, n)}.`;
      return `${now} Press a thing to hold it off, and again to hold it on.`;
    }
    const [[name, on]] = [...hold], words = held(things.get(name).label, on), row = holds.get(`${name}=${on}`);
    if (row.by_definition) return `Holding ${words} is what ${calm} means, so it ends ${trouble} by definition, not as a change.`;
    if (row.as_given) return `${capital(things.get(name).label)} is ${on ? "on" : "off"} as the story has it, so holding it so changes nothing.`;
    const ends = row.ends ? `Holding ${words} for good ends ${trouble} from anywhere${inWays(row.ends, n)}.`
      : `Holding ${words} for good does not end ${trouble} from anywhere${n > 1 ? `, in any of the ${big(n)} ways` : ""}.`;
    return `${ends} ${fall()}`;
  }
  function wayWords(index) {
    const parts = [];
    let left = index;
    for (const open of [...(s.grid ?? [])].reverse()) {
      parts.unshift(open.forms[left % open.forms.length]);
      left = Math.floor(left / open.forms.length);
    }
    return `Way ${index + 1} of ${n}: ${parts.length ? parts.join("; ") : "every rule as told"}.`;
  }
  function shown() {
    if (pair || away) return {marks: null, legend: ""};
    if (!hold.size) return {marks: s.now.marks?.keeps ?? null, legend: `Filled squares: the ways in which ${trouble} can keep going.`};
    const [[name, on]] = [...hold];
    return {marks: holds.get(`${name}=${on}`).marks,
            legend: `Filled squares: the ways in which holding ${held(things.get(name).label, on)} ends it from anywhere.`};
  }

  function update() {
    const on = new Set(holding());
    for (const node of picture.drawing.querySelectorAll("g")) {
      const name = node.getAttribute("data-thing"), arrow = node.getAttribute("data-arrow");
      if (name !== null) {
        const state = on.has(name) ? (valueOf(name) ? "on" : "off") : null;
        if (state) node.setAttribute("data-held", state);
        else node.removeAttribute("data-held");
        node.setAttribute("aria-label", `${things.get(name).label}, ${state ? `held ${state}` : "free"}. Press to ${
          state === null ? "hold it off" : state === "off" ? "hold it on" : "let it go"}.`);
        node.querySelector("text.aeon-state").textContent = state ?? "";
        node.classList.toggle("aeon-lit", lit && !!main && main.things.includes(name));
      }
      if (arrow !== null) {
        node.classList.toggle("aeon-cut", on.has(s.arrows[+arrow].target));
        node.classList.toggle("aeon-lit", lit && !!main && main.arrows.includes(+arrow));
      }
    }
    speak(sentence());
    release.hidden = !on.size && !away;
    for (const {p, button} of pairButtons) button.setAttribute("aria-pressed", pair === p ? "true" : "false");
    const {marks, legend} = shown();
    if (grid) {
      grid.hidden = marks === null;
      cells.forEach((cell, i) => {
        const filled = marks?.[i] === "1";
        cell.className = filled ? "aeon-way aeon-filled" : "aeon-way";
        cell.setAttribute("tabindex", i === way ? 0 : -1);
        cell.setAttribute("aria-label", `${wayWords(i)} ${filled ? "Filled." : "Empty."}`);
        cell.setAttribute("aria-current", i === way ? "true" : "false");
      });
    }
    note.textContent = marks === null ? "" : `${legend} ${wayWords(way)}`;
    const [name, value] = hold.size === 1 && !pair && !away ? [...hold][0] : [null, null];
    list.replaceChildren(...s.arrows.map((a, i) => {
      const drop = drops.get(i), key = name === null ? null : `${name}=${value ? "on" : "off"}`;
      const without = !drop ? "" : ` Without it, ${trouble} can keep going in ${ofWays(drop.keeps, drop.ways)}` +
        (key && drop.ends[key] !== undefined ? `, and holding ${held(things.get(name).label, value)} ends it from anywhere` +
          `${inWays(drop.ends[key], drop.ways)}.` : ".");
      const source = things.get(a.source).label, target = things.get(a.target).label;
      const decides = a.decides === "start" ? ` ${capital(source)} on its own starts ${target}.`
        : a.decides === "stop" && a.sign < 0 ? ` ${capital(source)} on its own stops ${target}.`
        : a.decides === "stop" ? ` ${capital(target)} can be on only while ${source} is.` : "";
      return html("li", {}, html("b", {}, `${things.get(a.source).label} ${a.sign > 0 ? "→" : "⊣"}${a.doubted ? "?" : ""} ` +
                                          `${things.get(a.target).label}`),
                  ` · ${BASIS[a.basis] ?? a.basis} · “${a.said}”.${decides}${without}`);
    }));
  }

  function elsewhere(known, words) {
    set(known, null, words);
    return false;
  }

  picture = draw();
  update();
  if (typeof ResizeObserver === "function" && context.width === undefined) {
    let narrow = geometry(parent.clientWidth).below;
    new ResizeObserver(() => {
      const now = geometry(parent.clientWidth).below;
      if (now !== narrow) {
        narrow = now;
        picture = draw();
        update();
      }
    }).observe(parent);
  }

  return {
    // Its own move: the main loop lights up, and a mark goes round it once.
    move() {
      if (!main) return false;
      lit = true;
      update();
      picture.drawing.querySelector("circle.aeon-pulse")?.remove();
      if (globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) return true;
      const path = main.arrows.map((i, k) => k ? picture.paths[i].replace(/^M/, "L") : picture.paths[i]).join(" ");
      const seconds = Math.max(1.6, .45 * main.arrows.length);
      const motion = svg("animateMotion", {dur: `${seconds.toFixed(1)}s`, path, fill: "freeze", begin: "indefinite"});
      const pulse = svg("circle", {r: 5, class: "aeon-pulse"}, motion);
      picture.drawing.append(pulse);
      if (motion.beginElement) {
        motion.beginElement();
        setTimeout(() => pulse.remove(), seconds * 1000 + 150);
      }
      return true;
    },
    // A pull of the claim's thread: {thing: true or false, ...}, what the reader moved, each thing held so for good.
    // AEON worked out each thing held alone, and the pairs it returned. For any other world the form says it has
    // nothing, and shows no counts from another world. null, or nothing moved, goes back to what AEON returned.
    pull(world) {
      const moved = world && typeof world === "object" && !Array.isArray(world) ? Object.entries(world) : null;
      if (world === null || world === undefined || moved?.length === 0) {
        set(new Map(), null);
        return true;
      }
      if (!moved) return elsewhere(new Map(), "AEON has nothing for this world.");
      const known = new Map(moved.filter(([t, v]) => things.has(t) && truth(v) !== null).map(([t, v]) => [t, truth(v)]));
      const missing = moved.filter(([t]) => !things.has(t)).map(([t]) => String(t).slice(0, 40));
      const odd = moved.filter(([t, v]) => things.has(t) && truth(v) === null).map(([t]) => things.get(t).label);
      if (missing.length) return elsewhere(known, `These arrows have no ${listed(missing, "or")}, so AEON has nothing for this world.`);
      if (odd.length) {
        return elsewhere(known, `${capital(listed(odd, "and"))} ${odd.length === 1 ? "is" : "are"} only on or off here, so AEON ` +
                                "has nothing for this world.");
      }
      if (known.size === 1) {
        set(known, null);
        return true;
      }
      const found = known.size === 2 && (s.pairs ?? []).find(p => p.things.every((t, i) => known.get(t) === p.on[i]));
      if (found) {
        set(new Map(), found);
        return true;
      }
      const pairs = s.pairs?.length ? `, and the ${count(s.pairs.length, "pair")} below` : "";
      const words = listed([...known].map(([t, on]) => held(things.get(t).label, on)), "and");
      return elsewhere(known, `AEON did not work out holding ${words} together. It worked out each thing held alone${pairs}.`);
    },
  };
}
