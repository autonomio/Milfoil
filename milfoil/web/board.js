// Board: every inquiry is a lane, every turn a station, every fork a branch.
// Zooming changes what a station says: a dot, then a card, then a card with its choices.
// Nothing is invented: titles, choices, replies and thumbnails come from the saved turns.
import {svg} from "./plot.js";
import {certainty, certaintyWord, figure, release} from "./figures.js";

const COL = 520, HEAD = 48, FOOT = 18, MARGIN = 48, ROOM = 300;
const LEVELS = {overview:{band:24, size:[12, 12]}, cards:{band:110, size:[176, 104]}, detail:{band:236, size:[364, 232]}};
const CLOSER = {cards:.55, detail:.95};
const levelOf = z => z < .4 ? "overview" : z < .78 ? "cards" : "detail";
const laneHeight = level => HEAD + LEVELS[level].band + FOOT;
const letter = k => "ABCDEFGH"[k] ?? String(k + 1);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const at = t => new Date(t * 1000);
const day = t => at(t).toLocaleDateString(undefined, {day:"numeric", month:"short"});
const hour = t => at(t).toLocaleTimeString(undefined, {hour:"2-digit", minute:"2-digit"});
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");
const WORKING = ["thinking", "checking", "waiting"];
const SHAPES = {
  zoomin:"M11 18a7 7 0 1 1 0-14 7 7 0 0 1 0 14M21 21l-5-5M8 11h6M11 8v6",
  zoomout:"M11 18a7 7 0 1 1 0-14 7 7 0 0 1 0 14M21 21l-5-5M8 11h6",
  fit:"M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
  futures:"M3 12h5M8 12C12 12 14 6 21 5M8 12h13M8 12c4 0 6 6 13 7"
};

// Where the reader left the board, so coming back from the canvas finds it as it was.
let memory = null;
// Once the reader has moved the board, the hint on how to move it stays away.
let taught = false;

export function board(host, {load, loadTurn, catalog, add, button, icon, act}) {
  const glyph = key => {
    if (!SHAPES[key]) return icon(key);
    const shape = svg("svg", {viewBox:"0 0 24 24", width:19, height:19, "aria-hidden":true, class:"icon"});
    svg("path", {d:SHAPES[key]}, shape);
    return shape;
  };
  const tool = (parent, label, run, key) => {
    const b = button(parent, "", run, "round");
    b.append(glyph(key));
    b.ariaLabel = b.title = label;
    return b;
  };

  /* Frame: tools over the board, the board, the opened turn beside it. */
  const tools = add(host, "div", "board-tools");
  const count = add(tools, "span", "board-count");
  add(tools, "span", "gap");
  tool(tools, "Zoom out", () => zoomBy(1 / 1.5), "zoomout");
  const seg = add(tools, "div", "board-seg");
  seg.role = "group";
  seg.ariaLabel = "Zoom level";
  const levelButtons = {};
  for (const [key, name] of [["overview", "Overview"], ["cards", "Cards"], ["detail", "Detail"]]) {
    levelButtons[key] = button(seg, name, () => go(key));
  }
  tool(tools, "Zoom in", () => zoomBy(1.5), "zoomin");
  tool(tools, "Show everything (0)", () => animateTo(fitTarget()), "fit");

  const area = add(host, "div", "board");
  area.tabIndex = 0;
  area.ariaLabel = "Board of inquiries. Drag or scroll to move, pinch or hold Command and scroll to zoom.";
  const wires = svg("svg", {class:"board-wires", "aria-hidden":true}, area);
  const rules = svg("g", {}, wires), lines = svg("g", {}, wires), badges = svg("g", {}, wires);
  const heads = add(area, "div", "board-layer");
  const layer = add(area, "div", "board-layer");
  const tip = add(area, "div", "board-tip");
  tip.hidden = true;
  const quiet = add(area, "p", "board-empty");
  quiet.hidden = true;
  const hint = add(host, "p", "board-hint" + (taught ? " used" : ""), "Drag or scroll to move · pinch or ⌘ scroll to zoom · select a turn");
  hint.ariaHidden = "true";
  const moved = () => {
    if (taught) return;
    taught = true;
    hint.classList.add("used");
  };
  const panel = add(host, "aside", "board-panel");
  panel.ariaLabel = "Turn";
  panel.hidden = true;

  let lanes = [], stations = [], links = [], ruled = [], latest = null, open = null, columns = 0;
  let zMin = .02;
  const zMax = 1.25;
  let view = {z:.05, cc:0, cl:0}, level = "", selected = null, onPath = new Set(), frame = 0;
  let disposed = false, data = null;
  // Until the first load is laid out, the view is a placeholder: it is never remembered,
  // and a refresh that arrives meanwhile waits for it.
  let placed = false, stale = false;
  // Tab reaches one turn. The arrow keys move between turns from there.
  let rover = null;
  function rove(s) {
    if (rover === s) return;
    if (rover) rover.node.tabIndex = -1;
    rover = s;
    if (s) s.node.tabIndex = 0;
  }

  /* Lanes: each inquiry in order of its family's latest activity, each fork right under the turn it left from. */
  function build(next) {
    const roved = rover && {thread:rover.lane.thread.id, turn:rover.i};
    rover = null;
    data = next;
    for (const g of [rules, lines, badges, heads, layer]) g.replaceChildren();
    const threads = data.inquiries;
    const known = Object.fromEntries(threads.map(t => [t.id, t]));
    const forkOf = t => t.origin?.kind === "fork" && known[t.origin.thread] ? t.origin : null;
    const family = {};
    for (const t of threads) if (forkOf(t)) (family[t.origin.thread] ??= []).push(t);
    const newest = t => Math.max(t.updated, ...(family[t.id] || []).map(newest));
    const placed = new Set();
    lanes = [];
    function place(t) {
      if (placed.has(t.id)) return;
      placed.add(t.id);
      const origin = forkOf(t);
      const start = origin ? origin.turn : 0;
      if (t.turns.length > start) lanes.push({thread:t, start, parent:origin?.thread ?? null, index:lanes.length, stations:[]});
      for (const child of (family[t.id] || []).sort((a, b) => a.origin.turn - b.origin.turn || a.updated - b.updated)) place(child);
    }
    threads.filter(t => !forkOf(t)).sort((a, b) => newest(b) - newest(a)).forEach(place);
    const laneOf = Object.fromEntries(lanes.map(l => [l.thread.id, l]));

    // A fork shares its parent's earlier turns, so it draws only its own.
    stations = [];
    for (const lane of lanes) lane.thread.turns.forEach((turn, i) => {
      if (i < lane.start) return;
      const s = {lane, i, col:i, turn, out:[], in:null};
      lane.stations.push(s);
      stations.push(s);
    });
    const stationAt = (id, i) => {
      const lane = laneOf[id];
      if (!lane) return null;
      return i >= lane.start ? lane.stations[i - lane.start] : stationAt(lane.parent, i);
    };
    links = [];
    for (const lane of lanes) lane.stations.forEach((b, k) => {
      const a = k ? lane.stations[k - 1] : lane.parent && stationAt(lane.parent, lane.start - 1);
      if (!a) return;
      const link = {a, b, fork:a.lane !== b.lane, choice:b.turn.selected ? (a.turn.answer?.choices || []).indexOf(b.turn.selected) : -1};
      links.push(link);
      a.out.push(link);
      b.in = link;
    });
    latest = stations.reduce((m, s) => !m || s.turn.at > m.turn.at ? s : m, null);
    open = laneOf[data.open] ?? null;
    columns = Math.max(0, ...stations.map(s => s.col));

    const forks = lanes.filter(l => l.parent).length;
    const own = lanes.length - forks;
    count.textContent = [own + (own === 1 ? " inquiry" : " inquiries"), plural(forks, "fork"), plural(stations.length, "turn")].join(" · ");
    quiet.hidden = stations.length > 0;
    quiet.textContent = "Every inquiry, turn and fork appears here once a question is answered.";

    for (const s of stations) station(s);
    for (const l of links) {
      l.path = svg("path", {class:"wire" + (l.fork ? " fork" : "")}, lines);
      l.badge = svg("g", {class:"badge"}, badges);
      svg("circle", {r:9}, l.badge);
      if (l.choice >= 0) svg("text", {dy:3.7}, l.badge).textContent = letter(l.choice);
      else svg("path", {d:"M15 5l4 4M4 20l5-1L21 7a2.8 2.8 0 0 0-4-4L5 15z", transform:"translate(-5.5 -5.5) scale(.46)"}, l.badge);
    }
    // Roads not taken: a short dotted stub for each choice nobody followed, on detail cards.
    for (const s of stations) {
      const taken = new Set(s.out.map(l => l.choice));
      s.stubs = (s.turn.answer?.choices || []).map((_, k) => taken.has(k) ? null : svg("path", {class:"stub"}, lines));
    }
    ruled = lanes.slice(1).map(() => svg("path", {class:"rule"}, rules));
    for (const lane of lanes) laneHead(lane);
    rove(roved && stations.find(t => t.lane.thread.id === roved.thread && t.i === roved.turn)
      || open?.stations.at(-1) || latest);
  }

  // The same certainty words the figures use.
  const basisOf = turn => turn.lead ? certainty(turn.lead, catalog.visuals ?? {}) ?? "text" : "text";
  const wordOf = basis => certaintyWord(basis) ?? "Text";
  function stateOf(s) {
    if (s.turn.answer) return "answered";
    const phase = s.lane.thread.id === data.open ? data.phase : s.lane.thread.phase;
    return s === s.lane.stations.at(-1) && WORKING.includes(phase) ? "working" : "stopped";
  }

  function stamp(basis) {
    const g = document.createElement("span");
    g.className = "glyph";
    if (basis !== "text") svg("path", {d:"M1 2H17"}, svg("svg", {class:"swatch", viewBox:"0 0 18 4", "aria-hidden":true}, g));
    add(g, "span", "", wordOf(basis));
    return g;
  }

  /* Thumbnails, drawn from what each turn saved. */
  function thumb(parent, lead) {
    const t = svg("svg", {class:"thumb", viewBox:"0 0 112 64", "aria-hidden":true}, parent);
    if (lead?.series?.length) {
      const xs = lead.series.flat().map(p => p[0]), ys = lead.series.flat().map(p => p[1]);
      const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      const X = v => 3 + 106 * (x1 === x0 ? .5 : (v - x0) / (x1 - x0));
      const Y = v => 60 - 56 * (y1 === y0 ? .5 : (v - y0) / (y1 - y0));
      const path = line => line.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join("") +
        (line.length === 1 ? "h.01" : "");
      // The lead case is drawn last, over the futures around it.
      for (const line of lead.series.slice(1)) svg("path", {d:path(line), class:"other-case"}, t);
      svg("path", {d:path(lead.series[0]), class:"lead-case"}, t);
    } else if (lead?.kind === "map") {
      const n = lead.nodes.length;
      const points = lead.nodes.map((_, i) => {
        const a = -Math.PI / 2 + i * 2 * Math.PI / n;
        return [56 + 44 * Math.cos(a), 32 + 25 * Math.sin(a)];
      });
      lead.nodes.forEach((related, i) => related.forEach(j => {
        if (points[j]) svg("path", {d:`M${points[i]}L${points[j]}`, class:"link"}, t);
      }));
      for (const [cx, cy] of points) svg("circle", {cx, cy, r:3.2, class:"node"}, t);
    } else if (lead) {
      svg("rect", {x:4, y:4, width:104, height:56, rx:6, class:"frame"}, t);
      svg("path", {d:"M16 46C30 18 46 18 58 34S86 50 96 18", class:"stroke"}, t);
    } else {
      svg("path", {d:"M10 18H102M10 30H96M10 42H74", class:"text-line"}, t);
    }
  }

  /* Stations: every level's content is built once; the level decides what shows. */
  function station(s) {
    const basis = basisOf(s.turn), condition = stateOf(s);
    const answer = s.turn.answer || {};
    const title = answer.title || s.turn.input || s.turn.selected || "Turn " + (s.i + 1);
    const node = add(layer, "div", "station" + (s === latest ? " latest" : "") + (condition !== "answered" ? " " + condition : ""));
    node.dataset.basis = basis;
    node.tabIndex = -1;
    node.role = "button";
    node.ariaLabel = `${s.lane.parent ? "Fork" : s.lane.thread.title}, turn ${s.i + 1}: ${title}`;
    const inner = add(node, "div", "station-inner");
    add(inner, "span", "dot");
    const card = add(inner, "div", "card");
    const head = add(card, "div", "card-head");
    add(head, "span", "turn-no", `Turn ${s.i + 1}`);
    if (s === latest) add(head, "span", "latest-mark", "Latest");
    if (s.out.some(l => l.choice < 0)) add(head, "span", "own", "Own reply");
    if (s.turn.kept) {
      const kept = add(head, "span", "kept-mark");
      kept.title = plural(s.turn.kept, "kept rerun");
      kept.append(icon("keep"), String(s.turn.kept));
    }
    if (condition === "answered") head.append(stamp(basis));
    else add(head, "span", "status", condition === "working" ? "Working" : "Unanswered");
    const body = add(card, "div", "card-body");
    add(body, "h3", "card-title", title);
    thumb(body, s.turn.lead);
    const list = add(card, "ol", "card-choices");
    const taken = new Map(s.out.map(l => [l.choice, l]));
    (answer.choices || []).forEach((text, k) => {
      const link = taken.get(k);
      const row = add(list, "li", "choice" + (link ? " taken" : ""));
      add(row, "span", "key", letter(k));
      add(row, "span", "text", text);
      add(row, "span", "where", link ? (link.fork ? "Fork" : "Turn " + (link.b.i + 1)) : "");
      row.onclick = e => { e.stopPropagation(); if (!dragged) show(s, {choice:k}); };
    });
    node.onclick = () => { if (!dragged) show(s); };
    node.ondblclick = e => { e.stopPropagation(); focusOn(s, CLOSER.detail); };
    node.onkeydown = e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(s); return; }
      const next = {ArrowRight:s.out.find(l => !l.fork)?.b ?? s.out[0]?.b, ArrowLeft:s.in?.a,
        ArrowDown:s.out.find(l => l.fork)?.b ?? below(s, 1), ArrowUp:s.in?.fork ? s.in.a : below(s, -1)}[e.key];
      if (!next) return;
      e.preventDefault();
      e.stopPropagation();
      next.node.focus({preventScroll:true});
      keepInView(next);
    };
    node.onfocus = () => rove(s);
    node.onpointerenter = () => hover(s);
    node.onpointerleave = () => tip.hidden = true;
    Object.assign(s, {node, list, rows:null});
  }
  // The nearest turn in the lane above or below, so the keyboard can cross between inquiries.
  function below(s, by) {
    const lane = lanes[s.lane.index + by];
    return lane?.stations.reduce((m, t) => Math.abs(t.col - s.col) < Math.abs(m.col - s.col) ? t : m);
  }

  function laneHead(lane) {
    const head = add(heads, "div", "lane-head" + (lane.parent ? " fork" : "") + (lane === open ? " open" : ""));
    add(head, "span", "away-arrow left").append(icon("back"));
    if (lane.parent) {
      head.append(icon("fork"));
      add(head, "span", "name", `Fork after turn ${lane.start}`);
    } else add(head, "span", "name", lane.thread.title);
    const n = lane.stations.length;
    add(head, "span", "meta", `${n} ${lane.parent ? "new " : ""}turn${n === 1 ? "" : "s"} · ${day(lane.stations[0].turn.at)}`);
    if (lane === open) add(head, "span", "open-mark", "Open");
    add(head, "span", "away-arrow right").append(icon("arrow"));
    // A lane whose turns are all out of sight keeps its name at the edge, pointing the way back.
    head.onclick = () => {
      const away = head.dataset.away;
      if (away && !dragged) focusOn(away === "left" ? lane.stations.at(-1) : lane.stations[0], view.z);
    };
    lane.head = head;
    lane.widths = {};
    lane.end = add(heads, "div", "lane-end", lane.stations.at(-1).turn.answer?.title || "");
  }

  /* Layout, run on every frame of a pan or zoom. */
  function render() {
    const W = area.clientWidth, H = area.clientHeight;
    if (!W || disposed) return;
    const next = levelOf(view.z);
    if (next !== level) {
      level = next;
      area.dataset.level = level;
      for (const [key, b] of Object.entries(levelButtons)) b.ariaPressed = String(key === level);
      tip.hidden = true;
    }
    const lh = laneHeight(level), {band, size:[w, h]} = LEVELS[level];
    const px = W / 2 - view.cc * COL * view.z, py = top(level, view.cl);
    for (const s of stations) {
      s.x = px + s.col * COL * view.z;
      s.y = py + s.lane.index * lh + HEAD + band / 2;
      s.node.style.transform = `translate(${s.x.toFixed(1)}px,${s.y.toFixed(1)}px)`;
    }
    const detail = level === "detail";
    if (detail) for (const s of stations) s.rows ??= [...s.list.children].map(r => r.offsetTop + r.offsetHeight / 2);
    for (const l of links) {
      const {a, b} = l;
      const x1 = a.x + w / 2, x2 = b.x - w / 2;
      const y1 = detail && l.choice >= 0 && a.rows[l.choice] != null ? a.y - h / 2 + a.rows[l.choice] : a.y;
      const y2 = detail ? b.y - h / 2 + 21 : b.y;
      const dx = Math.max(14, (x2 - x1) / 2);
      l.path.setAttribute("d", Math.abs(y1 - y2) < .5 ? `M${x1} ${y1}H${x2}` : `M${x1} ${y1}C${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}`);
      const lit = onPath.has(a) && onPath.has(b);
      l.path.classList.toggle("on-path", lit);
      l.badge.classList.toggle("on-path", lit);
      l.badge.style.display = level === "cards" ? "" : "none";
      l.badge.setAttribute("transform", `translate(${(x1 + x2) / 2} ${(y1 + y2) / 2})`);
    }
    for (const s of stations) s.stubs.forEach((stub, k) => {
      if (!stub) return;
      stub.style.display = detail ? "" : "none";
      if (detail) stub.setAttribute("d", `M${s.x + w / 2} ${s.y - h / 2 + s.rows[k]}h24`);
    });
    ruled.forEach((r, k) => r.setAttribute("d", `M0 ${py + (k + 1) * lh}H${W}`));
    for (const lane of lanes) {
      const first = lane.stations[0], last = lane.stations.at(-1);
      const start = first.x - w / 2, end = last.x + w / 2;
      const away = end < 24 ? "left" : start > free() - 24 ? "right" : "";
      if ((lane.head.dataset.away ?? "") !== away) lane.head.dataset.away = away;
      const width = lane.widths[away] ??= lane.head.offsetWidth;
      const x = away === "left" ? 24 : away === "right" ? free() - 24 - width : Math.max(start, Math.min(24, end - width));
      lane.head.style.transform = `translate(${x}px,${py + lane.index * lh + 17}px)`;
      lane.end.style.transform = `translate(${last.x + 16}px,${last.y}px) translateY(-50%)`;
    }
    if (placed) memory = {view, selected:selected && {thread:selected.lane.thread.id, turn:selected.i}};
  }

  /* Moving around */
  const top = (lvl, cl) => area.clientHeight / 2 - cl * laneHeight(lvl);
  // Sideways, content can travel to the edge of the board. Up and down, lanes that fit stay inside it,
  // and lanes that do not never leave a gap above the first or below the last.
  function bounded(v) {
    const z = clamp(v.z, zMin, zMax), lh = laneHeight(levelOf(z)), H = area.clientHeight;
    const wide = area.clientWidth / 2 / (COL * z);
    const a = (H / 2 - 70) / lh, b = lanes.length - (H / 2 - 24) / lh;
    return {z, cc:clamp(v.cc, .5 - wide, columns + wide - .5), cl:clamp(v.cl, Math.min(a, b), Math.max(a, b))};
  }
  // While a gesture is under way the board follows the hand, keeping at least half a lane in sight.
  // When it stops, the lanes settle back inside the bounds.
  function loose(v) {
    const z = clamp(v.z, zMin, zMax), lh = laneHeight(levelOf(z)), H = area.clientHeight;
    const wide = area.clientWidth / 2 / (COL * z);
    return {z, cc:clamp(v.cc, .5 - wide, columns + wide - .5), cl:clamp(v.cl, .5 - H / 2 / lh, lanes.length - .5 + H / 2 / lh)};
  }
  let settling = 0;
  function settle(delay = 160) {
    clearTimeout(settling);
    settling = setTimeout(() => animateTo(view, 380), delay);
  }
  function pan(dx, dy) {
    moved();
    view.cc -= dx / (COL * view.z);
    view.cl -= dy / laneHeight(level);
    view = loose(view);
    render();
  }
  function zoomAt(factor, cx, cy) {
    moved();
    const W = area.clientWidth, H = area.clientHeight;
    const z = clamp(view.z * factor, zMin, zMax), from = levelOf(view.z), to = levelOf(z);
    const col = view.cc + (cx - W / 2) / (COL * view.z);
    // The lane under the pointer stays under the pointer when lanes grow or shrink.
    const lane = (cy - top(from, view.cl)) / laneHeight(from);
    view = loose({z, cc:col - (cx - W / 2) / (COL * z), cl:(H / 2 - cy) / laneHeight(to) + lane});
    render();
  }
  function animateTo(to, duration = 520) {
    cancelAnimationFrame(frame);
    to = bounded(to);
    if (Math.abs(to.z - view.z) < 1e-6 && Math.abs(to.cc - view.cc) < 1e-4 && Math.abs(to.cl - view.cl) < 1e-4) return;
    if (reduced()) { view = to; return render(); }
    const from = {...view}, t0 = performance.now();
    const step = now => {
      const t = Math.min(1, (now - t0) / duration);
      const e = t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      view = {z:from.z * Math.pow(to.z / from.z, e), cc:from.cc + (to.cc - from.cc) * e, cl:from.cl + (to.cl - from.cl) * e};
      render();
      if (t < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  }
  // The part of the board the opened turn leaves uncovered. On a narrow screen the turn covers it all.
  const covered = () => !panel.hidden && panel.offsetWidth < area.clientWidth;
  const free = () => area.clientWidth - (covered() ? panel.offsetWidth : 0);
  function fitTarget() {
    const W = area.clientWidth, width = free();
    const z = clamp(columns ? (width - MARGIN - Math.min(ROOM, width * .35)) / (columns * COL) : .3, .02, .39);
    zMin = Math.min(.03, z * .8);
    // Lanes start under the tools, as a list does; the room is left below.
    return {z, cc:(W / 2 - MARGIN) / (COL * z), cl:(area.clientHeight / 2 - 70) / laneHeight(levelOf(z))};
  }
  // Centre a station in the free part of the board at zoom z.
  function centred(s, z) {
    const lvl = levelOf(z), lh = laneHeight(lvl);
    const shift = (area.clientWidth - free()) / 2;
    return {z, cc:s.col + shift / (COL * z), cl:s.lane.index + (HEAD + LEVELS[lvl].band / 2) / lh};
  }
  const focusOn = (s, z) => animateTo(centred(s, z));
  const zoomBy = f => animateTo({...view, z:view.z * f}, 360);
  function nearest() {
    const W = free(), H = area.clientHeight;
    return stations.reduce((m, s) => Math.hypot(s.x - W / 2, s.y - H / 2) < Math.hypot(m.x - W / 2, m.y - H / 2) ? s : m);
  }
  function go(key) {
    if (!stations.length) return;
    if (key === "overview") return animateTo(fitTarget());
    // From the overview, go to where the work is newest; from closer in, stay where the reader is.
    focusOn(selected ?? (level === "overview" ? (open?.stations.at(-1) ?? latest) : nearest()), CLOSER[key]);
  }
  function keepInView(s) {
    const [w, h] = LEVELS[level].size;
    if (s.x - w / 2 < 16 || s.x + w / 2 > free() - 16 || s.y - h / 2 < 0 || s.y + h / 2 > area.clientHeight) focusOn(s, view.z);
  }

  // One finger or the mouse moves the board; two fingers zoom it.
  const fingers = new Map();
  let drag = null, dragged = false, pinch = null;
  const spread = () => {
    const [a, b] = [...fingers.values()];
    return {d:Math.hypot(a.x - b.x, a.y - b.y), x:(a.x + b.x) / 2, y:(a.y + b.y) / 2};
  };
  area.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    fingers.set(e.pointerId, {x:e.clientX, y:e.clientY});
    if (fingers.size === 2) {
      pinch = spread();
      drag = null;
      dragged = true;
      for (const id of fingers.keys()) if (!area.hasPointerCapture(id)) area.setPointerCapture(id);
      cancelAnimationFrame(frame);
    } else if (fingers.size === 1) drag = {x:e.clientX, y:e.clientY, id:e.pointerId, moved:false};
  });
  area.addEventListener("pointermove", e => {
    if (!fingers.has(e.pointerId)) return;
    fingers.set(e.pointerId, {x:e.clientX, y:e.clientY});
    if (pinch && fingers.size === 2) {
      const now = spread(), r = area.getBoundingClientRect();
      pan(now.x - pinch.x, now.y - pinch.y);
      if (pinch.d > 0) zoomAt(now.d / pinch.d, now.x - r.left, now.y - r.top);
      pinch = now;
      return;
    }
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved) {
      if (Math.hypot(dx, dy) < 4) return;
      drag.moved = dragged = true;
      area.setPointerCapture(e.pointerId);
      area.classList.add("panning");
      tip.hidden = true;
      cancelAnimationFrame(frame);
    }
    drag.x = e.clientX;
    drag.y = e.clientY;
    pan(dx, dy);
  });
  const lift = e => {
    if (!fingers.delete(e.pointerId)) return;
    if (fingers.size < 2) pinch = null;
    if (fingers.size) return;
    const moved = drag?.moved || dragged;
    drag = null;
    area.classList.remove("panning");
    setTimeout(() => dragged = false);
    if (moved) settle(0);
  };
  area.addEventListener("pointerup", lift);
  area.addEventListener("pointercancel", lift);
  area.addEventListener("click", e => {
    if (!dragged && (e.target === area || e.target === wires || wires.contains(e.target))) close();
  });
  area.addEventListener("wheel", e => {
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? area.clientHeight : 1;
    const dx = e.deltaX * unit, dy = e.deltaY * unit;
    cancelAnimationFrame(frame);
    settle();
    if (e.ctrlKey || e.metaKey) {
      const r = area.getBoundingClientRect();
      return zoomAt(clamp(Math.exp(-dy * .01), .7, 1.4), e.clientX - r.left, e.clientY - r.top);
    }
    tip.hidden = true;
    // With every lane in view, a plain vertical scroll travels along the lanes.
    const tall = lanes.length * laneHeight(level) > area.clientHeight;
    if (!tall && Math.abs(dy) > Math.abs(dx)) pan(-dy, 0);
    else pan(-dx, -dy);
  }, {passive:false});
  area.addEventListener("keydown", e => {
    const k = e.key;
    if (k === "+" || k === "=") zoomBy(1.5);
    else if (k === "-" || k === "_") zoomBy(1 / 1.5);
    else if (k === "0") animateTo(fitTarget());
    else if (e.target === area && k.startsWith("Arrow")) {
      const by = e.shiftKey ? 240 : 80;
      pan({ArrowLeft:by, ArrowRight:-by}[k] || 0, {ArrowUp:by, ArrowDown:-by}[k] || 0);
      settle();
    } else if (e.target === area && (k === "Enter" || k === " ") && stations.length) {
      const s = selected ?? nearest();
      s.node.focus({preventScroll:true});
      keepInView(s);
    } else return;
    e.preventDefault();
  });
  host.addEventListener("keydown", e => {
    if (e.key !== "Escape" || panel.hidden) return;
    e.stopPropagation();
    const back = selected;
    close();
    back?.node.focus({preventScroll:true});
  });
  const watch = new ResizeObserver(() => {
    for (const s of stations) s.rows = null;
    for (const lane of lanes) lane.widths = {};
    render();
  });
  watch.observe(area);

  function hover(s) {
    if (level !== "overview" || drag?.moved) return;
    tip.replaceChildren();
    const condition = stateOf(s);
    add(tip, "span", "tip-turn", `Turn ${s.i + 1} · ${condition === "answered" ? wordOf(basisOf(s.turn)) : condition === "working" ? "Working" : "Unanswered"}`);
    add(tip, "span", "tip-title", s.turn.answer?.title || s.turn.input || s.turn.selected);
    tip.hidden = false;
    const x = clamp(s.x - tip.offsetWidth / 2, 8, area.clientWidth - tip.offsetWidth - 8);
    tip.style.transform = `translate(${x}px,${s.y - tip.offsetHeight - 16}px)`;
  }

  /* The turn, opened beside the board. The way it was reached stays lit. */
  const figures = new Map();
  function pathTo(s) {
    const found = new Set();
    for (let cur = s; cur; cur = cur.in?.a) found.add(cur);
    return found;
  }
  function show(s, {choice = null, keep = false} = {}) {
    selected = s;
    rove(s);
    onPath = pathTo(s);
    for (const t of stations) {
      t.node.classList.toggle("selected", t === s);
      t.node.classList.toggle("on-path", onPath.has(t) && t !== s);
    }
    const fresh = panel.hidden;
    const scroll = keep ? panel.scrollTop : 0;
    panel.hidden = false;
    host.classList.add("has-panel");
    panel.classList.toggle("enter", fresh && !keep);
    release(panel);
    panel.replaceChildren();
    const {lane} = s, {thread} = lane, answer = s.turn.answer || {}, condition = stateOf(s);
    const last = s === lane.stations.at(-1);
    const busy = act.busy();
    const head = add(panel, "div", "panel-top");
    const where = add(head, "div", "panel-where");
    if (lane.parent) {
      where.append(icon("fork"));
      add(where, "span", "", `Fork after turn ${lane.start}`);
    } else add(where, "span", "", thread.title);
    const shut = button(head, "", () => { close(); s.node.focus({preventScroll:true}); }, "panel-close");
    shut.append(icon("close"));
    shut.ariaLabel = shut.title = "Close";
    const over = add(panel, "div", "overline");
    add(over, "span", "", `Turn ${s.i + 1} of ${thread.turns.length}`);
    add(over, "span", "when", `${day(s.turn.at)} · ${hour(s.turn.at)}`);
    const how = add(panel, "p", "panel-how");
    if (s.in?.choice >= 0) {
      // A reply that begins with the choice it answers says it once.
      const {selected:picked, input:said} = s.turn;
      add(how, "span", "key", letter(s.in.choice));
      add(how, "span", "", said.startsWith(picked) ? said : picked + (said ? " · " + said : ""));
    } else add(how, "span", "", (s.in ? "Own reply · " : "Asked · ") + (s.turn.input || s.turn.selected));
    const heading = add(panel, "h2", "panel-title", answer.title || (condition === "working" ? "Being answered" : "Not answered"));
    heading.id = "board-turn-title";
    panel.setAttribute("aria-labelledby", heading.id);
    if (answer.insight) add(panel, "p", "panel-insight", answer.insight);
    else if (condition !== "answered") add(panel, "p", "panel-insight", condition === "working"
      ? "The agent is still working on this turn. Open it on the canvas to follow along."
      : "This turn stopped before an answer. Open it on the canvas to retry.");
    const host_ = add(panel, "div", "panel-figure");
    if (answer.choices?.length) {
      add(panel, "h4", "panel-question", answer.question || "Next");
      const list = add(panel, "ol", "panel-choices");
      const taken = new Map(s.out.map(l => [l.choice, l]));
      // The newest turn of an inquiry that is ready goes on in place; any earlier turn forks.
      const carry = last && (thread.id === data.open ? data.phase : thread.phase) === "ready";
      answer.choices.forEach((text, k) => {
        const link = taken.get(k);
        const row = add(list, "li", "panel-choice" + (link ? " taken" : "") + (k === choice ? " focus" : ""));
        add(row, "span", "key", letter(k));
        add(row, "span", "text", text);
        if (link) {
          const b = button(row, link.fork ? "Fork" : "Turn " + (link.b.i + 1), () => show(link.b), "panel-go");
          b.append(icon("arrow"));
          b.ariaLabel = `${link.fork ? "Open the fork" : "Open turn " + (link.b.i + 1)} that followed ${text}`;
          return;
        }
        const b = carry
          ? button(row, "Continue with this", () => act.carry(thread.id, k), "panel-fork")
          : button(row, "Fork with this", () => act.fork(thread.id, s.i, k), "panel-fork");
        b.prepend(icon(carry ? "arrow" : "fork"));
        b.ariaLabel = (carry ? "Continue this inquiry with " : `Fork after turn ${s.i + 1} with `) + text;
        if (busy) {
          b.disabled = true;
          b.title = "Wait for the current turn to finish";
        } else b.title = carry ? "Ask the agent for the next turn with this choice"
          : `Start a new branch after turn ${s.i + 1} and ask the agent for a turn with this choice`;
        if (k === choice) queueMicrotask(() => b.focus({preventScroll:true}));
      });
      for (const link of s.out.filter(l => l.choice < 0)) {
        const row = add(list, "li", "panel-choice taken");
        add(row, "span", "key", "");
        add(row, "span", "text", "Own reply · " + link.b.turn.input);
        const b = button(row, link.fork ? "Fork" : "Turn " + (link.b.i + 1), () => show(link.b), "panel-go");
        b.append(icon("arrow"));
      }
    }
    const steps = add(panel, "div", "panel-steps");
    const prev = s.in?.a, next = s.out.find(l => !l.fork)?.b ?? s.out[0]?.b;
    const back = button(steps, "Previous turn", () => prev && show(prev), "");
    back.prepend(icon("back"));
    back.disabled = !prev;
    const fwd = button(steps, "Next turn", () => next && show(next));
    fwd.append(icon("arrow"));
    fwd.disabled = !next;
    const also = add(panel, "div", "panel-also");
    const away = busy && thread.id !== act.current();
    const link = (text, key, control) => {
      const b = button(also, text, () => act.open(thread.id, s.i, last, control), "");
      b.prepend(glyph(key));
      if (away) {
        b.disabled = true;
        b.title = "Wait for the current turn to finish";
      }
    };
    link("Open on canvas", "canvas", null);
    if (s.turn.lead?.givens) link("Rerun on canvas", "rerun", "rerun");
    if (s.turn.lead?.cases > 1) link("Explore futures", "futures", "futures");
    keepVisibleBesidePanel(s);
    render();
    panel.scrollTop = scroll;
    if (condition === "answered" && s.turn.lead) drawLead(host_, s, {});
  }
  // The lead figure, exactly as the canvas draws it. Choosing another case or point draws it again.
  async function drawLead(place, s, asked) {
    const key = [s.lane.thread.id, s.i, asked.case ?? "", asked.index ?? ""].join(":");
    if (!figures.has(key)) figures.set(key, loadTurn(s.lane.thread.id, s.i, asked).catch(error => {
      figures.delete(key);
      return {error:error.message};
    }));
    const shown = await figures.get(key);
    if (selected !== s || disposed || !place.isConnected) return;
    if (shown.error) return place.replaceChildren(Object.assign(document.createElement("p"), {className:"panel-note", textContent:shown.error}));
    if (!shown.element) return;
    let selection = {};
    const draw = () => {
      release(place);
      const element = {...shown.element, ...(shown.drawing ?? {}), ...(shown.receipt && {receipt:shown.receipt})};
      const inspect = shown.element.kind === "plot"
        ? v => drawLead(place, s, {case:v.case, index:v.index})
        : v => { selection = {...selection, ...v}; draw(); };
      place.replaceChildren(figure(element, {replayed:shown.replayed}, selection, inspect, catalog.visuals ?? {}));
    };
    draw();
  }
  function keepVisibleBesidePanel(s) {
    if (!s.x && !s.y) return;
    const [w, h] = LEVELS[level].size;
    if (s.x + w / 2 > free() - 16 || s.x - w / 2 < 16 || s.y - h / 2 < 0 || s.y + h / 2 > area.clientHeight) focusOn(s, view.z);
  }
  function close() {
    if (panel.hidden) return;
    selected = null;
    onPath = new Set();
    for (const t of stations) t.node.classList.remove("selected", "on-path");
    release(panel);
    panel.hidden = true;
    host.classList.remove("has-panel");
    render();
  }

  function restore(remembered, {keep = false} = {}) {
    const s = remembered && stations.find(t => t.lane.thread.id === remembered.thread && t.i === remembered.turn);
    if (s) show(s, {keep});
    else if (keep) close();
  }

  async function start() {
    let next;
    try {
      next = await load();
    } catch (error) {
      quiet.hidden = false;
      quiet.textContent = "Could not load the board. " + error.message;
      return;
    }
    await document.fonts.ready;
    if (disposed) return;
    build(next);
    const back = memory;
    view = fitTarget();
    if (back) view = bounded(back.view);
    placed = true;
    render();
    restore(back?.selected, {keep:true});
    if (!back && open && stations.length) {
      // The open inquiry is where the reader was; the overview starts with its newest turn in sight.
      keepInView(open.stations.at(-1));
    }
    if (stale) {
      stale = false;
      refresh();
    }
  }
  // New turns or forks redraw the board where it is, with the same turn open.
  async function refresh() {
    if (!placed) {
      stale = true;
      return;
    }
    let next;
    try { next = await load(); } catch { return; }
    if (disposed) return;
    const was = selected && {thread:selected.lane.thread.id, turn:selected.i};
    figures.clear();
    build(next);
    render();
    restore(was, {keep:true});
  }
  start();

  return {
    refresh,
    dispose() {
      disposed = true;
      cancelAnimationFrame(frame);
      clearTimeout(settling);
      watch.disconnect();
      release(panel);
    }
  };
}
