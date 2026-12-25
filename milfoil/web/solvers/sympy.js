// SymPy's living form: the law in one line, what it comes down to, and where it tips on every scale.
//
// The page may turn, look up, count, weigh and replay what a solver returned. It may never search, prove, draw anything
// new or invent. SymPy returned its rule turned every way, in details.shows.rule. This form only looks up what SymPy
// found at the best guess, and works that rule out with milfoil/web/rule.js for any other world: where a scale tips is
// the value the rule turned gives at the claim's limit, the others as they stand, and one step more is the rule worked out
// a step further. It never derives a rule, never solves, and draws nothing SymPy did not return.

import {compare, isTree, work} from "../rule.js";

const SVG = "http://www.w3.org/2000/svg";
const STEP = 420;  // How long each scale waits for the one before it as the question runs backwards, in ms.
const WORDS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"};
const finite = Number.isFinite;
const label = name => String(name).replaceAll("_", " ");
const motionOK = () => !globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches &&
  document.documentElement?.dataset?.motion !== "reduced";

function el(tag, className, text, parent) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  parent?.append(node);
  return node;
}

function draw(tag, attributes, parent) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  parent?.append(node);
  return node;
}

// A number as the sentences write one, with three significant digits.
const digits = (value, n = 3) => finite(value) ?
  Number(Number(value).toPrecision(n)).toLocaleString("en-GB", {maximumFractionDigits: 12}).replace("-", "−") : "–";
const after = unit => unit && unit.length <= 24 ? ` ${unit}` : "";
// A unit after one of it: 1 second, 0.1 seconds.
function one(unit) {
  const [first, ...rest] = unit.split(" ");
  return [first.length > 3 && first.endsWith("s") && !first.endsWith("ss") ? first.slice(0, -1) : first, ...rest].join(" ");
}

// Everything the form needs from one check, looked up once. null where SymPy returned nothing to draw.
function read(check) {
  const shows = check?.details?.shows;
  if (!shows || typeof shows !== "object" || !shows.at || typeof shows.at !== "object") return null;
  const names = Object.keys(shows.at).filter(name => Array.isArray(shows.at[name]) && shows.at[name].length === 3 &&
    shows.at[name].every(finite) && shows.at[name][0] < shows.at[name][2]);
  const rule = shows.rule && typeof shows.rule === "object" && typeof shows.rule.result === "string" &&
    Array.isArray(shows.rule.gives?.[shows.rule.result]) && isTree(shows.rule.gives[shows.rule.result][0]) ? shows.rule : null;
  const [op, limit] = Array.isArray(shows.claim) && shows.claim.length === 2 && finite(shows.claim[1]) ? shows.claim : [null, NaN];
  const result = typeof shows.result === "string" ? shows.result : rule?.result ?? "";
  const moves = (Array.isArray(shows.moves) ? shows.moves : names).filter(name => names.includes(name));
  const saved = Object.fromEntries(names.map(name => [name, shows.at[name][1]]));
  const fixed = rule?.fixed && typeof rule.fixed === "object" ? rule.fixed : {};
  const unit = name => (name === result ? shows.unit : shows.units?.[name]) || "";
  const applies = values => (rule?.while ?? []).every(c => Array.isArray(c) && compare(work(c[0], values), c[1], work(c[2], values)));
  const worked = values => {
    if (!rule) return NaN;
    const all = {...fixed, ...values};
    return applies(all) ? work(rule.gives[rule.result][0], all) : NaN;
  };
  const same = world => names.every(name => Math.abs(world[name] - saved[name]) <= 1e-12 * (Math.abs(saved[name]) + 1));
  // Every value of one scale that gives the claim's limit with the others as this world has them. At the best guess, what
  // SymPy found; elsewhere, the rule turned and worked out, each value checked by working the rule out again. null where
  // SymPy did not turn the rule for that scale.
  function tips(name, world) {
    if ((shows.absent ?? []).includes(name)) return [];  // SymPy found the law does not depend on it: it tips in no world.
    if (same(world)) return (shows.flips?.[name] ?? []).filter(finite);
    const ways = rule?.gives?.[name];
    if (!Array.isArray(ways) || !finite(limit)) return null;
    const [low, , high] = shows.at[name], width = high - low, found = [];
    const span = Math.abs(limit) + Math.abs((rule.reach?.[1] ?? 0) - (rule.reach?.[0] ?? 0)) || 1;
    for (const way of ways) {
      if (!isTree(way)) continue;
      const value = work(way, {...fixed, ...world, [rule.result]: limit});
      if (!finite(value) || value <= low || value >= high) continue;
      const back = worked({...world, [name]: value});
      if (!finite(back) || Math.abs(back - limit) > 1e-6 * span) continue;
      if (!found.some(other => Math.abs(other - value) <= 1e-9 * width)) found.push(value);
    }
    return found.sort((a, b) => a - b);
  }
  // What one step more of each quantity adds, at this world: looked up at the best guess, worked out elsewhere.
  function steps(world) {
    return moves.filter(name => !(shows.absent ?? []).includes(name)).map(name => {
      const entry = shows.cost?.[name];
      if (!entry || !finite(entry.step)) return null;
      const adds = same(world) ? entry.adds : worked({...world, [name]: world[name] + entry.step}) - worked(world);
      return {name, step: entry.step, adds};
    }).filter(Boolean);
  }
  return {shows, rule, names, moves, op, limit, result, saved, unit, worked, same, tips, steps};
}

// A capital to start, except on a symbol such as t or pH, as SymPy's own sentences do: a short or mixed-case first word
// is a name, and its case is part of it.
function sentence(text) {
  const first = text.split(" ")[0];
  return first === first.toLowerCase() && first !== first.toUpperCase() && first.length > 2 ? text[0].toUpperCase() + text.slice(1) : text;
}

// One step more of a quantity, in words: seconds to serve, one second more; gas price, 0.01 euros per kWh more.
function stepWords(found, name, step) {
  const unit = found.unit(name), named = sentence(label(name));
  if (!unit) return `${named}, a step of ${digits(step)}`;
  return `${named}, ${step === 1 && unit.split(" ")[0].length > 3 ? `one ${one(unit)}` : `${digits(step)} ${step === 1 ? one(unit) : unit}`} more,`;
}

// The world on show from a pull: what the reader moved over the claim's own. null where SymPy has nothing for it.
function worldOf(found, pulled) {
  if (pulled === null || pulled === undefined) return {...found.saved};
  if (typeof pulled !== "object") return null;
  const world = {...found.saved};
  for (const [name, value] of Object.entries(pulled)) {
    if (name === found.result) continue;  // The result follows from the rest.
    if (!found.names.includes(name) || typeof value !== "number" || !finite(value)) return null;
    world[name] = value;
  }
  return world;
}

// The number in the sentence the glyph sits under: where the answer flips along the quantity that moves it most, as what
// it comes down to names it or else as the first place in the line of flips, else the answer at the best guess.
function token(check, found) {
  const says = String(check?.details?.says ?? "");
  const escape = text => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const number = "(−?-?[\\d,]*\\.?\\d+)";
  const top = found.moves[0];
  const patterns = [top && new RegExp(`(comes down to ${escape(label(top))} (?:at most|at least|below|above|<=|>=|<|>) )${number}`),
    top && new RegExp(`(flips at (?:[^.]*?, at )?${escape(label(top))} )${number}`),
    new RegExp(`(${escape(label(found.result))} is )${number}`)].filter(Boolean);
  for (const pattern of patterns) {
    const hit = pattern.exec(says);
    if (hit) return {says, text: hit[2], at: hit.index + hit[1].length};
  }
  return null;
}

// Put the glyph under that number, in the sentence's own words: the words stay as they are.
function wrap(sentence, found, mark) {
  if (!found || typeof document.createTreeWalker !== "function") return false;
  const walk = document.createTreeWalker(sentence, NodeFilter.SHOW_TEXT), nodes = [];
  let full = "";
  for (let node = walk.nextNode(); node; node = walk.nextNode()) { nodes.push([node, full.length]); full += node.data; }
  const from = full.indexOf(found.says), start = from + found.at, end = start + found.text.length;
  if (from < 0 || full.slice(start, end) !== found.text) return false;
  const hit = nodes.find(([node, offset]) => offset <= start && end <= offset + node.data.length);
  if (!hit) return false;
  const rest = hit[0].splitText(start - hit[1]);
  rest.splitText(found.text.length);
  const holder = el("span", "sympy-number");
  rest.replaceWith(holder);
  holder.append(rest, mark);
  return true;
}

// Ten pixels: the answer along the quantity that moves it most, the others at the best guess, worked out from SymPy's
// rule; the claim's limit dotted across, and pink where the answer tips.
export function glyph(sentence, check) {
  const found = read(check);
  if (!sentence || !found || !found.moves.length) return null;
  const top = found.moves[0], [low, , high] = found.shows.at[top];
  const svg = draw("svg", {class: "sympy-glyph", width: 40, height: 10, viewBox: "0 0 40 10", "aria-hidden": "true", focusable: "false"});
  const xs = Array.from({length: 33}, (_, i) => low + (high - low) * i / 32);
  const ys = xs.map(x => found.worked({...found.saved, [top]: x}));
  const known = ys.filter(finite), x = v => 1 + 38 * (v - low) / (high - low);
  const tips = found.tips(top, found.saved);
  if (known.length > 1) {
    const span = [...known, ...(finite(found.limit) ? [found.limit] : [])];
    const bottom = Math.min(...span), topmost = Math.max(...span), y = v => topmost > bottom ? 8.5 - 7 * (v - bottom) / (topmost - bottom) : 5;
    if (finite(found.limit)) draw("line", {x1: 1, y1: y(found.limit), x2: 39, y2: y(found.limit), class: "sympy-g-limit"}, svg);
    let path = "";
    ys.forEach((v, i) => { if (finite(v)) path += `${path && finite(ys[i - 1]) ? "L" : "M"}${x(xs[i]).toFixed(2)} ${y(v).toFixed(2)}`; });
    draw("path", {d: path, class: "sympy-g-line"}, svg);
    for (const tip of tips) draw("circle", {cx: x(tip), cy: y(found.limit), r: 1.9, class: "sympy-g-tip"}, svg);
  } else {
    draw("line", {x1: 1, y1: 7, x2: 39, y2: 7, class: "sympy-g-limit"}, svg);
    for (const tip of tips) draw("line", {x1: x(tip), y1: 2, x2: x(tip), y2: 9.5, class: "sympy-g-tick"}, svg);
  }
  if (!wrap(sentence, token(check, found), svg)) sentence.append(" ", svg);
  return svg;
}

export function show(place, check) {
  const found = read(check);
  if (!place || !found) return null;
  const {shows, result} = found;
  const root = el("div", "sympy-form", undefined, place);
  if (shows.law) {
    const law = el("p", "sympy-law", undefined, root);
    el("span", "sympy-k", shows.from_code ? "The law SymPy worked out from the code" : "The law", law);
    el("code", "sympy-line", `${label(result)} = ${shows.law}`, law);
  }
  const core = shows.comes_down_to;
  if (core && typeof core.text === "string") {
    const line = el("p", "sympy-core", undefined, root);
    el("span", "sympy-k", "It comes down to", line);
    el("code", "sympy-line", core.text, line);
  }
  const absent = (shows.absent ?? []).filter(name => typeof name === "string");
  const sizing = (core?.drops ?? []).filter(name => typeof name === "string" && !absent.includes(name));
  if (absent.length || sizing.length) {
    const drops = el("p", "sympy-drops", undefined, root);
    if (absent.length) el("span", "", `${absent.map(label).join(" and ")} ${absent.length > 1 ? "drop" : "drops"} out altogether. `, drops);
    if (sizing.length) el("span", "", `${sizing.map(label).join(" and ")} ${sizing.length > 1 ? "change" : "changes"} how big ` +
      `${label(result)} is, never whether it is ${WORDS[found.op] ?? ""} ${digits(found.limit, 6)}${after(found.unit(result))}.`, drops);
  }

  // The question run backwards: the claim's limit, and the value on each scale that gives it.
  const chain = el("div", "sympy-chain", undefined, root);
  chain.setAttribute("role", "group");
  chain.setAttribute("aria-label", "Where it tips on every scale");
  const head = el("p", "sympy-k sympy-chain-k", "Where it tips, the others as they stand", chain);
  head.id = `sympy-tips-${Math.random().toString(36).slice(2, 8)}`;
  const links = el("div", "sympy-links", undefined, chain);
  const limitLink = el("span", "sympy-link sympy-limit", undefined, links);
  el("b", "sympy-value", `${digits(found.limit, 6)}${after(found.unit(result))}`, limitLink);
  el("span", "sympy-name", `${label(result)} ${WORDS[found.op] ?? ""}`.trim(), limitLink);
  const rows = found.moves.map(name => {
    el("span", "sympy-is", "is", links);
    const link = el("span", "sympy-link", undefined, links);
    link.dataset.name = name;
    return {name, value: el("b", "sympy-value", "", link), caption: el("span", "sympy-name", label(name), link), link};
  });
  const here = el("p", "sympy-here", "", root);
  const list = el("ul", "sympy-steps", undefined, root);
  if (shows.leans?.held && typeof shows.leans.held === "object") {
    // Up to three, then a count of the rest, as SymPy's sentence names them.
    const held = Object.values(shows.leans.held).filter(finite).map(value => digits(value, 6));
    const named = held.length > 3 ? [...held.slice(0, 3), `${held.length - 3} more`] : held;
    if (held.length) el("p", "sympy-leans", `It takes ${named.length > 1 ? `${named.slice(0, -1).join(", ")} and ${named.at(-1)}` : named[0]} ` +
      "as given. A doubt about one changes the law only there.", root);
  }
  const again = el("button", "sympy-again", "Run it backwards", root);
  again.type = "button";
  again.setAttribute("aria-describedby", head.id);

  let timers = [];
  function render(world) {
    root.dataset.away = world ? "false" : "true";
    for (const row of rows) {
      const tips = world ? found.tips(row.name, world) : null;
      const unit = found.unit(row.name);
      // At the best guess, each flip with the number SymPy's sentences give it, so that one flip has one number.
      const told = world && found.same(world) && Array.isArray(shows.told?.[row.name]) && shows.told[row.name].length ? shows.told[row.name] : null;
      row.link.dataset.state = tips === null ? "none" : tips.length ? "tips" : "never";
      row.value.textContent = tips === null ? "–" : tips.length ? (told ?? tips.map(v => digits(v))).slice(0, 2).join(" or ") + after(unit) : "—";
      row.caption.textContent = tips === null ? `${label(row.name)}: nothing for this world` : tips.length ? label(row.name) :
        `${label(row.name)}, nowhere on its range`;
    }
    if (!world) {
      here.textContent = "SymPy has nothing for this world.";
    } else if (found.same(world)) {
      here.textContent = "";
    } else if (!found.rule) {
      here.textContent = "SymPy returned no rule to work this world out, so it has nothing for it.";
    } else {
      const value = found.worked(world);
      here.textContent = finite(value) ? `In the world on the thread, ${label(result)} is ${digits(value, 4)}${after(found.unit(result))}` +
        (found.op ? `, ${compare(value, found.op, found.limit) ? "so the claim holds" : "so the claim fails"}.` : ".") :
        "In the world on the thread, the rule gives no value.";
    }
    const items = world ? found.steps(world).slice(0, 4) : [];
    list.replaceChildren(...items.map(({name, step, adds}) => {
      const item = el("li", "sympy-step");
      item.textContent = finite(adds) ? `${stepWords(found, name, step)} ${adds >= 0 ? "adds" : "takes off"} ${digits(Math.abs(adds))}` +
        `${after(found.unit(result))}.` : `${stepWords(found, name, step)} the rule gives no value.`;
      return item;
    }));
  }
  // The one move: the limit lights, then each scale's tip in turn, as if the question ran from its answer back.
  function backwards() {
    timers.forEach(clearTimeout);
    timers = [];
    const all = [limitLink, ...rows.map(row => row.link)];
    if (!motionOK()) {
      all.forEach(link => link.classList.add("lit"));
      return;
    }
    all.forEach(link => link.classList.remove("lit"));
    all.forEach((link, i) => timers.push(setTimeout(() => link.classList.add("lit"), 60 + i * STEP)));
  }
  again.onclick = backwards;
  render({...found.saved});
  return {
    move: backwards,
    pull(world) { render(worldOf(found, world)); },
    mark(layer, chart) {
      if (!chart?.limit || !finite(chart.limit.at)) return;
      for (const name of chart.order ?? chart.names ?? []) {
        if (name === chart.result || !found.names.includes(name)) continue;
        const value = chart.turn(name, {[chart.result]: chart.limit.at});
        const p = finite(value) ? chart.at(name, value) : null;
        if (!p) continue;
        const d = chart.along(name, value) ?? {x: 0, y: 1}, r = 7;
        draw("line", {x1: p.x + d.y * r, y1: p.y - d.x * r, x2: p.x - d.y * r, y2: p.y + d.x * r, class: "sympy-tip"}, layer);
      }
    },
  };
}
