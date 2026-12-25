import {axis, svg} from "./plot.js";
import {openPause, pauses} from "./pause.js";

// How a turn formed, as a lab notebook: the question, what was read, the framing, each
// experiment as it runs and replays, then the answer. Live while the turn runs, and kept
// afterwards as the turn's own record. Times come from this desk's step log when it has them.
// A turn pauses before its last batch, so its pause stands before the replay that verifies the experiments.
const ORDER = ["question", "reading", "framing", "experiments", "pause", "verified", "paused", "answer", "live"];
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const motion = () => !reduced.matches && document.documentElement.dataset.motion!=="reduced";
const clock = t => t==null ? "" : Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
const sentence = text => (text||"").split(/(?<=[.!?])\s/)[0];
const short = id => (id||"").replace("sha256:","").slice(0,8);
const marks = {queued:"Queued", running:"Running", done:"Calculated", replaying:"Replaying",
  replayed:"Replayed", incomplete:"Partly replayed", failed:"Did not run"};

// The attempt that saved the experiments, else the one that wrote the answer, else the latest.
export function history(events, thread, index) {
  const own = events.filter(e => e.thread===thread && e.turn===index+1);
  const saved = own.findLast(e => e.status==="checks_saved") || own.findLast(e => e.status==="ready") || own.at(-1);
  return saved ? own.filter(e => e.attempt===saved.attempt) : [];
}

function host(url) {
  try {
    const {hostname, pathname} = new URL(url);
    const path = pathname.length>34 ? pathname.slice(0,32)+"…" : pathname;
    return hostname.replace(/^www\./,"")+(path==="/" ? "" : path);
  } catch { return url; }
}

// Every case's curve, the case the answer leads with in ink and the others in the blue pen.
function sparkline(parent, check, preview) {
  const {rows, surfaces} = check.response.result.result;
  const chart = svg("svg", {class:"nb-spark", viewBox:"0 0 100 40", preserveAspectRatio:"none", "aria-hidden":true}, parent);
  const xs = rows.map(r => axis(r, preview.x ?? null));
  const keys = Object.keys(surfaces).sort((a,b) => (a===preview.case)-(b===preview.case));
  const ys = keys.flatMap(k => rows.map(r => r.predictions[k][preview.y]));
  const [x0,x1,y0,y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const X = v => 1+98*(x1===x0 ? .5 : (v-x0)/(x1-x0));
  const Y = v => 38-36*(y1===y0 ? .5 : (v-y0)/(y1-y0));
  for (const k of keys) {
    const d = rows.map((r,i) => (i ? "L" : "M")+X(xs[i]).toFixed(2)+" "+Y(r.predictions[k][preview.y]).toFixed(2)).join("");
    svg("path", {d, class:k===preview.case ? "lead" : "other"}, chart);
  }
}

export function notebook(page, {surface, add, button, icon, lensName, solverName, stages, onOpen, onRetry, onEdit, onAccept}) {
  const list = add(page, "ol", "nb-entries");
  const entries = new Map(), rows = [];
  let live = null, first = true;

  function entry(id, label) {
    if (entries.has(id)) return entries.get(id);
    const row = document.createElement("li");
    row.className = "nb-entry"+(first || !motion() ? "" : " nb-enter");
    row.dataset.entry = id;
    const time = add(row, "time");
    const body = add(row, "div", "nb-body");
    if (label) add(body, "h3", "", label);
    const after = [...entries.values()].find(e => ORDER.indexOf(e.id)>ORDER.indexOf(id));
    list.insertBefore(row, after?.row || null);
    const made = {id, row, time, body};
    entries.set(id, made);
    return made;
  }
  function drop(id) {
    entries.get(id)?.row.remove();
    entries.delete(id);
  }
  function stamp(id, t) {
    const e = entries.get(id);
    if (e) e.time.textContent = clock(t);
  }

  function question(turn) {
    const {body} = entry("question", "Question");
    if (body.childElementCount>1) return;
    if (turn.selected) add(body, "p", "nb-chose", turn.selected);
    if (turn.input) add(body, "p", "nb-question", turn.input);
    if (turn.inspected?.title) add(body, "p", "nb-note", "While looking at "+turn.inspected.title);
  }
  function reading(sources) {
    const {body} = entry("reading", "Reading");
    if (body.dataset.count===String(sources.length)) return;
    body.dataset.count = sources.length;
    body.querySelector("ul")?.remove();
    const items = add(body, "ul", "nb-sources");
    for (const {url, error, truncated} of sources) {
      const item = add(items, "li", error ? "failed" : "");
      add(item, "span", "", host(url)).title = url;
      add(item, "small", "", error ? "Could not read" : truncated ? "First 32 KB read" : "Read");
    }
  }
  function framing(formulation) {
    const {body} = entry("framing", "Framing");
    if (body.childElementCount>1) return;
    const chips = add(body, "div", "nb-chips");
    for (const id of formulation.lenses) add(chips, "span", "nb-chip").append(icon("lens"), lensName(id)+" lens");
    for (const id of formulation.solvers) add(chips, "span", "nb-chip").append(icon("solver"), solverName(id)+" solver");
    if (formulation.basis) add(body, "p", "nb-text", formulation.basis);
    if (formulation.rubric) {
      const more = add(body, "details", "nb-conditions");
      add(more, "summary", "", "Conditions");
      add(more, "p", "nb-text", formulation.rubric);
    }
  }
  function experiments(turn, purposes, steps, previews) {
    const {body} = entry("experiments", "Experiments");
    purposes.forEach((purpose, i) => {
      let r = rows[i];
      if (!r) {
        const row = add(body, "div", "nb-run");
        add(row, "span", "nb-index", String(i+1));
        // The words keep the reading width. The status and curve go under them, or in the margin.
        const words = add(row, "div", "nb-words"), side = add(row, "div", "nb-side");
        r = rows[i] = {row, purpose:add(words, "p", "nb-purpose", purpose), result:add(words, "p", "nb-result"),
          mark:add(side, "span", "nb-mark"), spark:add(side, "div", "nb-mini"), state:"", drawn:false};
      }
      const check = turn.checks[i], preview = previews[i];
      let state = check ? "done" : "queued";
      for (const step of steps) if (step.index===i+1) state = {checking:"running", executed:"done", replaying:"replaying",
        replayed:step.complete===false ? "incomplete" : "replayed", check_failed:"failed", replay_failed:"failed"}[step.status] ?? state;
      // Without step times, the saved turn still says whether its experiments reproduced.
      if (check && turn.replayed!=null && !steps.some(s => s.status==="replayed"))
        state = turn.replayed ? "replayed" : "incomplete";
      if (check && !check.response.ok) state = "failed";
      if (state!==r.state) {
        r.state = r.row.dataset.state = state;
        r.mark.replaceChildren();
        if (state==="running" || state==="replaying") add(r.mark, "span", "nb-pulse");
        if (state==="replayed") r.mark.append(icon("check"));
        r.mark.append(marks[state]);
      }
      if (check && !r.drawn) {
        r.drawn = true;
        r.purpose.textContent = check.purpose;
        if (preview) {
          r.result.textContent = sentence(preview.note);
          sparkline(r.spark, check, preview);
        } else if (!check.response.ok) r.result.textContent = check.response.message || "This check did not run.";
      }
    });
  }
  function verified(turn) {
    const {body} = entry("verified", "Verified");
    const n = turn.checks.length;
    if (body.dataset.count===String(n)) return;
    body.dataset.count = n;
    while (body.childElementCount>1) body.lastElementChild.remove();
    add(body, "p", "nb-text", turn.replayed===false ? "Some solver checks were skipped or unavailable." :
      n===1 ? "The check reproduced exactly from its saved inputs." :
      (n===2 ? "Both" : "All "+n)+" checks reproduced exactly from their saved inputs.");
    add(body, "p", "nb-receipts", turn.checks.map(c => short(c.receipt_id)).join("  ·  "));
  }
  function answer(turn) {
    const {body} = entry("answer", "Answer");
    if (body.childElementCount>1) return;
    add(body, "h2", "nb-title", turn.answer.title);
    add(body, "p", "nb-insight", turn.answer.insight);
    button(body, "Open the answer", onOpen, "primary nb-open").prepend(icon("arrow"));
  }
  function paused(error) {
    const {body} = entry("paused", "Paused");
    const text = body.querySelector(".nb-text") || add(body, "p", "nb-text");
    text.textContent = error || "This turn stopped before it finished.";
    if (!body.querySelector("button")) {
      const actions = add(body, "div", "nb-actions");
      button(actions, "Retry turn", onRetry, "primary").prepend(icon("retry"));
      if (onEdit) button(actions, "Edit the question", onEdit, "link").prepend(icon("write"));
    }
  }
  // A retry starts its own clock. What the first attempt left carries no time of this one.
  function retried(on) {
    const body = entries.get("question")?.body;
    const note = body?.querySelector(".nb-retried");
    if (on && body && !note) add(body, "p", "nb-note nb-retried", "Retried after a pause. Times count from the retry.");
    if (!on) note?.remove();
    for (const e of entries.values()) {
      // Untimed, or marked so by an earlier update and not stamped since.
      const blank = !e.time.textContent || e.time.textContent === "earlier";
      const earlier = on && blank && !["live", "paused"].includes(e.id);
      if (blank) e.time.textContent = earlier ? "earlier" : "";
      e.time.classList.toggle("nb-earlier", earlier);
    }
  }
  function liveRow(text, t) {
    if (!live) {
      const made = entry("live");
      made.row.classList.add("nb-live");
      add(made.body, "span", "nb-pulse");
      live = {...made, text:add(made.body, "span", "nb-stage"), idle:add(made.body, "span", "nb-idle")};
      live.text.role = "status";
    }
    if (live.text.textContent!==text) live.text.textContent = text;
    live.time.textContent = clock(t);
  }

  function update({turn, phase, error, previews={}, progress=null, steps:saved=[]}) {
    // Follow the turn down the page unless the reader has scrolled up to an earlier step.
    const near = surface.scrollHeight-surface.scrollTop-surface.clientHeight<160;
    const steps = progress?.steps || saved;
    const at = status => steps.find(s => s.status===status)?.elapsed;
    const had = new Set(entries.keys());
    question(turn);
    stamp("question", steps.length ? 0 : null);
    if (turn.sources?.length) { reading(turn.sources); stamp("reading", at("fetched") ?? at("fetching")); }
    if (turn.formulation) { framing(turn.formulation); stamp("framing", at("prepared")); }
    const purposes = progress?.batch || turn.checks.map(c => c.purpose);
    if (purposes.length) { experiments(turn, purposes, steps, previews); stamp("experiments", at("checking")); }
    else if (turn.answer && turn.no_run) {
      const {body} = entry("experiments", "No experiment");
      if (body.childElementCount===1) add(body, "p", "nb-text", turn.no_run.reason);
    }
    // Verified only by a replay. A turn saved before replays were recorded stays Calculated.
    if (turn.checks.length && turn.replayed != null && turn.checks.every(c => c.response.ok)) {
      verified(turn);
      stamp("verified", steps.findLast(s => s.status==="checks_saved")?.elapsed);
    }
    if (turn.answer) { answer(turn); stamp("answer", at("ready")); }
    if (phase==="interrupted" && !turn.answer) paused(error);
    else drop("paused");
    // A pause waits for the reader, not the agent.
    const waiting = openPause(turn, phase);
    if (turn.pauses?.length) pauses(entry("pause", "Solver paused").body, turn, waiting, {add, button, icon, solverName, onAccept});
    retried(steps[0]?.status==="retry");
    const pending = !turn.answer && phase!=="interrupted" && !waiting;
    if (pending) {
      const status = progress?.cancelling ? "Cancelling" : progress ? stages[progress.status] || "Working" :
        phase==="waiting" ? "Waiting for your agent" : phase==="checking" ? "Running experiments" : "Thinking";
      const count = progress?.batch?.length, step = steps.findLast(s => s.status==="checking");
      liveRow(status+(progress?.status==="checking" && count ? " · "+step.index+" of "+count : ""), progress?.elapsed);
      const worker = progress?.worker?.state;
      const health = {active:"Codex active", waiting:"Waiting for input", responding:"Claude connected",
                      unconfirmed:"Status unconfirmed", starting:"Connecting"}[worker];
      live.idle.textContent = progress && !progress.cancelling ?
        [health, progress.idle>=15 ? "Last activity "+progress.idle+"s ago" : ""].filter(Boolean).join(" · ") : "";
    } else if (live) { drop("live"); live = null; }
    let latest = null;
    for (const e of entries.values()) if (e.id!=="live") latest = e;
    for (const e of entries.values()) e.row.classList.toggle("nb-latest", e===latest);
    // A finished turn opens at its question; a running one at its newest step.
    if ([...entries.keys()].some(id => !had.has(id)) && (first ? pending : near))
      // Only while this log is still the page: a frame that comes late must not move the page that replaced it.
      requestAnimationFrame(() => list.isConnected && surface.scrollTo({top:surface.scrollHeight, behavior:first || !motion() ? "auto" : "smooth"}));
    first = false;
  }
  return {update};
}
