// clingo's living form: every case the rules leave open, each worked out when the rules ran.
//
// The page may turn, look up, count, weigh and replay what a solver returned. It may never search, prove, draw anything
// new or invent. Here the switches pick one combination of the declared unknowns, and its answer is looked up in
// details.shows, never worked out. Counting squares is the only arithmetic, and a count of cases is never a chance.
// A pull of the claim's thread names unknowns by their atoms, each true or false, or a fact nobody stated as true. Where
// nothing was worked out for that world, the form says so and shows no other world's answer.

const motionOK = () => !matchMedia("(prefers-reduced-motion: reduce)").matches && document.documentElement.dataset.motion !== "reduced";

function shown(check) {
  const shows = check?.details?.shows;
  return shows && Array.isArray(shows.combos) && Array.isArray(shows.answers) ? shows : null;
}

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const upper = text => text ? text[0].toUpperCase() + text.slice(1) : text;
const bits = mask => { let n = 0; for (let m = mask; m; m &= m - 1) n++; return n; };
const listed = (items, last = "and") => items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} ${last} ${items.at(-1)}`;
const plural = (n, one, many = `${one}s`) => `${n.toLocaleString("en-GB")} ${n === 1 ? one : many}`;
const plain = name => name.replace(/\s+/g, "");

// Everything a drawing needs from one result, looked up once.
function cases(shows) {
  const at = new Map(shows.combos.map(([mask, opened, index]) => [mask, {opened, index}]));
  const order = (shows.tour?.length ? shows.tour : shows.combos.map(([mask]) => mask)).filter(mask => at.has(mask));
  const answer = mask => { const row = at.get(mask); return row && row.index >= 0 ? shows.answers[row.index] : null; };
  const group = mask => { const found = answer(mask); return found ? found.same : -1; };
  const allowed = order.filter(mask => at.get(mask).index >= 0);
  return {at, order, answer, group, allowed, saved: at.has(shows.reference) ? shows.reference : order[0]};
}

// How one square is filled. With a claim: whether it holds there. Without: whether the answer there is the one beside it.
function fill(shows, look, mask, against) {
  const row = look.at.get(mask);
  if (!row || row.index < 0) return "out";
  if (shows.claim) return {yes: "full", open: "half", no: "empty"}[look.answer(mask).claim] ?? "empty";
  return look.group(mask) === look.group(against) ? "full" : "empty";
}

// The count of cases in the sentence's own words, which the drawing goes under: else where it says no case fits, else
// the end of the sentence. The words stay as they are.
const COUNTS = [/(?:(?:every one|none|\d[\d,]*) of )?the (?:one case|\d[\d,]* (?:cases|combinations))(?![\w-])/, /No case fits|cannot all hold/];

function hang(sentence, drawing, says) {
  const nodes = [...sentence.childNodes];
  for (const count of COUNTS) {
    for (const [k, node] of nodes.entries()) {
      if (node.nodeType !== 3) continue;
      const text = node.textContent, from = Math.max(0, says ? text.indexOf(says) : 0), found = count.exec(text.slice(from));
      if (!found) continue;
      const start = from + found.index, end = start + found[0].length;
      const counted = make("span", "clingo-counted");
      counted.append(text.slice(start, end), drawing);
      sentence.replaceChildren(...nodes.slice(0, k), ...[text.slice(0, start), counted, text.slice(end)].filter(part => part !== ""),
        ...nodes.slice(k + 1));
      return;
    }
  }
  sentence.append(drawing);
}

// A check's drawing, until its form takes it: pressing the drawing replays the form's move.
const drawings = new WeakMap();

export function glyph(sentence, check) {
  const shows = shown(check);
  if (!shows) return null;
  const look = cases(shows), n = look.order.length, svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.classList.add("clingo-glyph");
  svg.setAttribute("height", "10");
  svg.setAttribute("aria-hidden", "true");
  const square = (x, y, size, kind) => {
    const rect = document.createElementNS(svgNS, "rect");
    rect.setAttribute("x", x); rect.setAttribute("y", y); rect.setAttribute("width", size); rect.setAttribute("height", size);
    rect.setAttribute("class", `clingo-g-${kind}`);
    svg.append(rect);
    if (kind === "out") {
      const line = document.createElementNS(svgNS, "path");
      line.setAttribute("d", `M${x} ${y + size}L${x + size} ${y}`);
      line.setAttribute("class", "clingo-g-cross");
      svg.append(line);
    }
  };
  if (n <= 24) {  // One square for each combination, in two rows, as the living form lays them out.
    const columns = Math.max(1, Math.ceil(n / 2)), rows = n > 1 ? 2 : 1;
    svg.setAttribute("width", String(columns * 5));
    svg.setAttribute("viewBox", `0 0 ${columns * 5} 10`);
    look.order.forEach((mask, k) => square(0.5 + Math.floor(k / rows) * 5, (rows === 2 ? 0.5 + (k % 2) * 5 : 3), 4, fill(shows, look, mask, look.saved)));
  } else {  // Too many to draw one by one: the same kinds as shares of one bar.
    const counts = {full: 0, half: 0, empty: 0, out: 0};
    look.order.forEach(mask => counts[fill(shows, look, mask, look.saved)]++);
    const width = 48;
    svg.setAttribute("width", String(width));
    svg.setAttribute("viewBox", `0 0 ${width} 10`);
    let x = 0.5;
    for (const kind of ["full", "half", "empty", "out"]) {
      const share = (width - 1) * counts[kind] / n;
      if (!share) continue;
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", x); rect.setAttribute("y", 2.5); rect.setAttribute("width", share); rect.setAttribute("height", 5);
      rect.setAttribute("class", `clingo-g-${kind}`);
      svg.append(rect);
      x += share;
    }
  }
  hang(sentence, svg, check.details.says);
  drawings.set(check, svg);
  return svg;
}

export function show(place, check, context = {}) {
  const shows = shown(check);
  if (!shows) return null;
  const look = cases(shows), unknowns = shows.unknowns ?? [], n = unknowns.length, total = look.order.length;
  const hinge = new Set(shows.hinge ?? []);
  const rows = shows.silent ?? [];
  // What a pull may name: the unknowns and the facts nobody stated, by their atoms as clingo printed them.
  const named = new Map(), facts = new Map();
  unknowns.forEach((row, k) => { named.set(row.atom, k); named.set(plain(row.atom), k); });
  for (const row of rows) { facts.set(row.atom, row); facts.set(plain(row.atom), row); }
  // The answer a fact nobody stated gave, taken as so, in one combination: an index into answers, -1 where no case would
  // fit, or undefined where it was not tried. A result from before each was tried in every combination has one answer.
  const triedAt = (row, m) => row.at ? row.at[String(m)] : (m === shows.doubted_at ? row.answer : undefined);
  const triedIn = row => row.at ? Object.keys(row.at).length : 1;
  let mask = look.saved, doubt = null, missing = null, walking = null;

  const root = make("div", "clingo-form");

  // What holds in the case the switches pick, in the words the result gave. They speak only where the reader works: in
  // the reading while the reader works in the claim's item, and in a copy the page draws a second time, as the record
  // does, while the reader works in that copy. A claim the page puts back for another claim's pull says nothing.
  const here = make("div", "clingo-here");
  here.setAttribute("aria-live", "polite");
  let headline = make("p", "clingo-answer"), detail = make("p", "clingo-detail"), count = make("p", "clingo-count");
  here.append(headline, detail, count);
  const speak = context.voice?.(here, () => context.copy ? root : root.closest("li") ?? root);
  // The three lines go in together, put in afresh, so that the page's voice reads them out once.
  function tell(...texts) {
    if (!speak) return void ([headline.textContent, detail.textContent, count.textContent] = texts);
    speak(...[headline, detail, count].map((line, k) => make("p", line.className, texts[k])));
    [headline, detail, count] = here.children;
  }

  // One switch for each declared unknown.
  const switches = make("div", "clingo-switches");
  switches.setAttribute("role", "group");
  switches.setAttribute("aria-label", "The unknowns");
  const buttons = unknowns.map((row, k) => {
    const line = make("div", "clingo-unknown");
    const button = make("button", "clingo-switch");
    button.type = "button";
    button.setAttribute("role", "switch");
    button.dataset.k = String(k);
    const track = make("span", "clingo-track");
    track.append(make("span", "clingo-knob"));
    const label = make("span", "clingo-label");
    label.append(make("span", "clingo-means", row.means));
    button.append(track, label);
    button.title = row.atom;
    line.append(button);
    const notes = make("span", "clingo-notes");
    if (hinge.has(k)) {
      const mark = make("span", "clingo-hinge", "turns it over");
      mark.title = `changes the answer in ${row.turns} of the ${plural(row.ways, "way")} the other unknowns can fall`;
      notes.append(mark, make("span", "clingo-ways", `in ${row.turns} of ${plural(row.ways, "way")}`));
    }
    if (row.usual) notes.append(make("span", "clingo-usual", "usually so"));
    if (!row.arises) notes.append(make("span", "clingo-never", "never arises under these rules"));
    if (notes.childNodes.length) label.append(notes);
    switches.append(line);
    button.addEventListener("click", () => { stop(); flip(k); });
    return button;
  });
  if (!n) switches.append(make("p", "clingo-none", "No unknowns were declared, so the rules leave one case."));

  // Every combination as a square, in the order the walk takes them: each step changes as few unknowns as it can.
  const grid = make("div", "clingo-cases");
  grid.tabIndex = 0;
  grid.setAttribute("role", "group");
  grid.setAttribute("aria-label", `${plural(total, "combination")} of the unknowns. The arrow keys walk through them`);
  grid.dataset.size = total <= 16 ? "large" : total <= 64 ? "medium" : total <= 256 ? "small" : "tiny";
  const cells = new Map(look.order.map(m => {
    const cell = make("span", "clingo-case");
    cell.dataset.mask = String(m);
    cell.addEventListener("click", () => { stop(); go(m, true); });
    grid.append(cell);
    return [m, cell];
  }));
  grid.addEventListener("keydown", event => {
    const k = Math.max(0, look.order.indexOf(mask)), top = grid.firstElementChild?.offsetTop;
    let columns = 0;
    for (const cell of grid.children) { if (cell.offsetTop !== top) break; columns++; }
    columns = Math.max(1, columns);
    const step = {ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns, ArrowUp: -columns, Home: -k, End: total - 1 - k}[event.key];
    if (step === undefined) return;
    event.preventDefault();
    stop();
    go(look.order[Math.min(total - 1, Math.max(0, k + step))], true);
  });

  const legend = make("p", "clingo-legend");
  const cap = shows.counts?.most ?? 1024;
  legend.textContent = (total === 1 ? "The one square is the one combination" :
    `Each square is one combination of the ${plural(n, "unknown")}: all ${total.toLocaleString("en-GB")} that can arise, each worked out when the rules ran`) +
    `. Milfoil takes up to ${Math.log2(cap)} unknowns, so never more than ${cap.toLocaleString("en-GB")} combinations. ` +
    (shows.claim ? "Filled: the claim holds there. Half: it may or may not. Empty: it does not." : "Filled: the same answer as the ringed square.") +
    (look.allowed.length < total ? " Crossed: the rules rule it out." : "") + " The dotted ring is the answer the sentence gives.";

  const tools = make("div", "clingo-tools");
  const back = make("button", "clingo-back", "Back to the answer given");
  back.type = "button";
  back.addEventListener("click", () => { stop(); go(look.saved); });
  const walk = make("button", "clingo-walk", "Walk through every case");
  walk.type = "button";
  walk.addEventListener("click", () => move(true));  // Asked for by the reader, so it walks even with less motion.
  if (total > 1) tools.append(walk);
  tools.append(back);

  // The facts nobody stated, which a rule read as not so: the main risk, with the answer had each been so.
  const silent = make("div", "clingo-silent");
  const pressed = new Map();  // Never written into shows: the desk keeps it as it came.
  if (rows.length) {
    silent.append(make("p", "clingo-silent-title", "Counted as not so, because nobody stated it:"));
    const list = make("div", "clingo-silent-list");
    [...rows].sort((a, b) => b.changes - a.changes).forEach(row => {
      const button = make("button", "clingo-doubt" + (row.changes ? " clingo-changes" : ""));
      button.type = "button";
      button.setAttribute("aria-pressed", "false");
      button.append(make("span", "", row.says));
      if (row.changes) button.append(make("span", "clingo-would", "would change the answer"));
      button.addEventListener("click", () => {
        stop();
        if (doubt === row) { go(look.saved); return; }
        suppose(row);
      });
      pressed.set(row, button);
      list.append(button);
    });
    silent.append(list);
    if (shows.silent_more) silent.append(make("p", "clingo-legend", `and ${plural(shows.silent_more, "more such fact")}, left out here`));
    const within = Math.min(...rows.map(triedIn));
    if (total > 1) silent.append(make("p", "clingo-legend", within >= total ? "Each was tried as so, one at a time, in every combination." :
      `Each was tried as so, one at a time, in the ${within.toLocaleString("en-GB")} of the ${total.toLocaleString("en-GB")} combinations nearest the one shown first.`));
  } else {
    silent.append(make("p", "clingo-silent-title", "Anything nobody stated counts as not so."));
  }

  root.append(here, switches, grid, legend, tools, silent);
  place.append(root);

  // Pressing the drawing under the sentence replays the walk.
  const drawing = drawings.get(check);
  drawings.delete(check);
  if (drawing && total > 1) {
    drawing.classList.add("clingo-replays");
    drawing.addEventListener("click", () => move(true));
  }

  // What the form says where nothing was worked out for the world a pull names.
  const NOTHING = "Nothing was worked out for this world.";
  // Where the search for what to give up ran out before it reached a combination the rules rule out, as the answer says.
  const RAN_OUT = "The search ran out before it found the fewest rules or facts to give up.";
  const tried = `Only the unknowns below were tried both ways${rows.length ? ", and each fact nobody stated as so, one at a time" : ""}.`;
  const reasons = {
    unnamed: names => `${tried} ${listed(names)} ${names.length === 1 ? "was" : "were"} not.`,
    value: (atom, value) => `${atom} is either so or not, true or false, and was given ${JSON.stringify(value)}.`,
    never: k => `Under these rules it can never be so that ${unknowns[k].means}.`,
    apart: () => "No case under these rules has the unknowns set like this together.",
    elsewhere: () => "That fact nobody stated was tried as so with the unknowns set in other ways, and not this one.",
    together: () => "The facts nobody stated were tried as so one at a time, never together.",
  };

  function steady() {
    here.style.minHeight = "";
    const kept = [headline.textContent, detail.textContent, count.textContent];
    const texts = shows.answers.map(found => [upper(shows.claim ? found.claimed : found.told) + ".",
      shows.claim && found.besides ? upper(found.besides) + "." : "", "As in 1,024 of the 1,024 cases the rules leave open."]);
    for (const row of rows) {
      const found = row.answer >= 0 ? shows.answers[row.answer] : null;
      texts.push([`If it were so that ${row.says}: ` + (found ? (shows.claim ? found.claimed : found.told) : "no case would fit the rules") + ".",
        found && shows.claim && found.besides ? upper(found.besides) + "." : "",
        "That leaves the answer here as it is. It was worked out for this one combination of the unknowns only."]);
    }
    for (const found of [shows.none, ...Object.values(shows.ruled ?? {})].filter(Boolean)) {
      texts.push(["No case fits the rules with the unknowns set like this.", giveUp(found), `The rules leave ${plural(look.allowed.length, "case")} open.`]);
    }
    if (shows.give_up_left) texts.push(["No case fits the rules with the unknowns set like this.", RAN_OUT, `The rules leave ${plural(look.allowed.length, "case")} open.`]);
    const longest = [...named.keys(), ...facts.keys()].sort((a, b) => b.length - a.length)[0] ?? "";
    texts.push([NOTHING, reasons.unnamed([longest]), ""], [NOTHING, reasons.elsewhere(), ""]);
    unknowns.forEach((row, k) => { if (!row.arises) texts.push([NOTHING, reasons.never(k), ""]); });
    let tallest = 0;
    for (const text of texts.sort((a, b) => b.join("").length - a.join("").length).slice(0, 24)) {
      [headline.textContent, detail.textContent, count.textContent] = text;
      tallest = Math.max(tallest, here.getBoundingClientRect().height || 0);
    }
    [headline.textContent, detail.textContent, count.textContent] = kept;
    here.style.minHeight = tallest ? `${Math.ceil(tallest)}px` : "";
  }
  // Measured again whenever the width changes, and once the form's style sheet and the page's fonts are in, since the
  // loader links the sheet only when the form is first needed.
  let width = 0;
  const again = () => { width = root.clientWidth; steady(); };
  new ResizeObserver(() => { if (root.clientWidth !== width) again(); }).observe(root);
  for (const link of document.querySelectorAll?.('link[rel="stylesheet"]') ?? []) {
    if (/\/solvers\/clingo\.css$/.test(link.href ?? "") && !link.sheet) link.addEventListener("load", again, {once: true});
  }
  document.fonts?.ready?.then(() => { if (root.isConnected) again(); });

  // The nearest combination with one unknown set as asked, or none.
  function flip(k) {
    const want = !(mask >> k & 1);
    const target = look.order.filter(m => !!(m >> k & 1) === want)
      .sort((a, b) => bits(a ^ (mask ^ (1 << k))) - bits(b ^ (mask ^ (1 << k))) || a - b)[0];
    if (target !== undefined) go(target, true);
  }

  // Another combination. A fact taken as so stays so where it was tried, if the reader only moved.
  function go(next, keep = false) {
    if (!look.at.has(next)) return;
    if (!keep || !doubt || triedAt(doubt, next) === undefined) doubt = null;
    missing = null;
    mask = next;
    draw();
  }

  // A fact nobody stated taken as so: here, where it was tried here, else in the nearest combination it was tried in.
  function suppose(row) {
    doubt = row;
    missing = null;
    if (triedAt(row, mask) === undefined) {
      const near = look.order.filter(m => triedAt(row, m) !== undefined).sort((a, b) => bits(a ^ mask) - bits(b ^ mask) || a - b)[0];
      if (near !== undefined) mask = near;
    }
    draw();
  }

  function giveUp(found) {
    if (!found) return "";
    const entry = id => shows.entries?.[id]?.means ?? id;
    const sets = found.give_up ?? [];
    if (!sets.length) return "";
    const more = found.more ? ", among others" : "";
    if (sets[0].length === 1) return `Giving up any one of these would let ${n ? "a case fit" : "the rest hold"}: ${listed(sets.map(ids => entry(ids[0])), "or")}${more}.`;
    return `The fewest to give up are ${sets[0].length} at a time: ${sets.map(ids => listed(ids.map(entry))).join("; or ")}${more}.`;
  }

  function draw() {
    let lead, beside, tally;
    const answer = missing ? null : look.answer(mask);
    // The answer: the claim first where there is one, then what else was asked, as the result put it.
    if (missing) {
      lead = NOTHING;
      beside = missing;
      tally = "";
    } else if (doubt) {
      const index = triedAt(doubt, mask), found = index >= 0 ? shows.answers[index] : null, within = triedIn(doubt);
      lead = `If it were so that ${doubt.says}: ` + (found ? (shows.claim ? found.claimed : found.told) : "no case would fit the rules") + ".";
      beside = found && shows.claim && found.besides ? upper(found.besides) + "." : "";
      tally = ((found ? found.same : -1) !== look.group(mask) ? "That changes the answer here." : "That leaves the answer here as it is.") +
        (total === 1 ? "" : within >= total ? " It was worked out for each combination of the unknowns." : within === 1 ?
          " It was worked out for this one combination of the unknowns only." :
          ` It was worked out for ${plural(within, "combination")} of the unknowns, this one among them.`);
    } else if (answer) {
      lead = upper(shows.claim ? answer.claimed : answer.told) + ".";
      beside = shows.claim && answer.besides ? upper(answer.besides) + "." : "";
      const alike = look.allowed.filter(m => look.group(m) === answer.same).length, open = look.allowed.length;
      tally = open === 1 ? "The rules leave this one case open." :
        `As in ${alike.toLocaleString("en-GB")} of the ${open.toLocaleString("en-GB")} cases the rules leave open.`;
    } else {
      const none = !look.allowed.length;
      lead = none ? (n ? "No case fits these rules, however the unknowns fall." : "These rules cannot all hold at once.") :
        "No case fits the rules with the unknowns set like this.";
      const found = none ? shows.none : shows.ruled?.[String(mask)];
      beside = giveUp(found) || (!found && shows.give_up_left ? RAN_OUT : none ? "" : `Milfoil names what to give up for ${look.order.length - look.allowed.length > 32 ? "the first 32 such combinations" : "each such combination"}, and not for this one.`);
      tally = none ? "" : `The rules leave ${plural(look.allowed.length, "case")} open.`;
    }
    tell(lead, beside, tally);
    const known = look.at.has(mask) && !missing;
    root.classList.toggle("clingo-moved", mask !== look.saved || !!doubt || !!missing);
    buttons.forEach((button, k) => {
      const on = !!(mask >> k & 1);
      button.setAttribute("aria-checked", String(on));
      const possible = unknowns[k].arises && look.order.some(m => !!(m >> k & 1) !== on);
      button.disabled = !possible;
      button.classList.toggle("clingo-turned", on !== !!(look.saved >> k & 1));
    });
    for (const [m, cell] of cells) {
      cell.dataset.fill = fill(shows, look, m, known ? mask : look.saved);
      cell.classList.toggle("clingo-current", known && m === mask);
      cell.classList.toggle("clingo-saved", m === look.saved);
      const answerThere = look.answer(m);
      cell.title = answerThere ? upper(shows.claim ? answerThere.claimed : answerThere.told) : "The rules rule this combination out";
    }
    for (const [row, button] of pressed) button.setAttribute("aria-pressed", String(doubt === row && !missing));
    back.hidden = mask === look.saved && !doubt && !missing;
    root.dataset.state = missing ? "nothing" : doubt ? "doubt" : answer ? "case" : "out";
  }

  function stop() {
    if (walking) { clearTimeout(walking); walking = null; root.classList.remove("clingo-walking"); }
  }

  // Its own move: once through every case, each step to the nearest one not yet seen, and back to the answer given.
  function move(asked = false) {
    stop();
    if (total < 2) return;
    if (!asked && !motionOK()) return;  // Asked for less motion: the finished drawing is already there.
    const path = [...look.order.filter(m => m !== look.saved), look.saved];
    const pace = Math.max(28, Math.min(220, 2600 / path.length));
    root.classList.add("clingo-walking");
    let k = 0;
    const next = () => {
      go(path[k++]);
      walking = k < path.length ? setTimeout(next, pace) : (root.classList.remove("clingo-walking"), null);
    };
    go(look.saved);
    walking = setTimeout(next, pace);
  }

  // A pull of the claim's thread: {atom: true or false} for what the reader moved, everything else as the answer given
  // has it, or null to go back. Only a combination that was worked out is shown, and nothing stands in for one that was not.
  function pull(world) {
    stop();
    if (world == null || typeof world !== "object") { go(look.saved); return; }
    let want = look.saved, fact = null, why = null;
    const unnamed = [], moved = [];
    for (const [name, value] of Object.entries(world)) {
      const k = named.get(name) ?? named.get(plain(name)), row = facts.get(name) ?? facts.get(plain(name));
      if (k !== undefined) {
        if (typeof value !== "boolean") { why ??= reasons.value(unknowns[k].atom, value); continue; }
        want = value ? want | (1 << k) : want & ~(1 << k);
        if (value) moved.push(k);
      } else if (row) {
        if (typeof value !== "boolean") why ??= reasons.value(row.atom, value);
        else if (value && fact && fact !== row) why ??= reasons.together();
        else if (value) fact = row;
      } else {
        unnamed.push(name);
      }
    }
    if (unnamed.length) why = reasons.unnamed(unnamed);
    else if (!why && !look.at.has(want)) why = moved.filter(k => !unknowns[k].arises).map(reasons.never)[0] ?? reasons.apart();
    else if (!why && fact && triedAt(fact, want) === undefined) why = reasons.elsewhere();
    if (why) {
      doubt = null;
      missing = why;
      mask = want;
      draw();
    } else if (fact) {
      mask = want;
      suppose(fact);
    } else {
      go(want);
    }
  }

  draw();
  return {move: () => move(), pull};
}
