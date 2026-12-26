// A chosen solver the agent could not use on this question waits for the researcher: the solver it offers in its
// place, or a reply in words. With no solver this desk runs left to offer, one it cannot run waits for the researcher
// to answer without it or to run the question where it runs, one not installed here to install it or answer without
// it, and one Milfoil itself failed on, or an alternative no request could be written for, to answer without it. Solvers an answer suggests wait in its setup, to add for
// the next turn.

// What the researcher can do where nothing is left to take a paused solver's place, by what its attempt came to.
const INSTEAD = {
  unavailable: name => `${name} isn’t installed on this desk, and no solver this desk runs is left to take its place. ` +
    `Install it with Milfoil’s solvers extra, python -m pip install '.[solvers]', or answer without it.`,
  error: name => `No solver this desk runs is left to take its place. Answer without ${name}, or reply in your own ` +
    "words.",
  refused: name => `No solver this desk runs is left to take its place. Answer without ${name}, or reply in your own ` +
    "words.",
};
const AWAY = name => "No solver this desk runs is left to take its place. Run this question where " +
  `${name} runs, on a local desk or with the command line, or answer without it.`;

// The pause the latest turn waits on, as the desk keeps it: the last one, unanswered, while its turn has no answer.
export function openPause(turn, phase) {
  const pause = turn?.pauses?.at(-1);
  return pause && phase === "waiting" && !turn.answer && !pause.accepted && !pause.reply ? pause : null;
}

// This turn's pauses in its notebook entry: each answered one in a line, the open one with what was tried and its action.
export function pauses(body, turn, open, {add, button, icon, solverName, onAccept}) {
  const key = JSON.stringify([turn.pauses, !!open]);
  if (body.dataset.key === key) return;
  body.dataset.key = key;
  body.firstElementChild.textContent = open ? "Solver paused" : !turn.pauses.every(p => p.accepted) ? "Pause answered" :
    turn.pauses.some(p => !p.alternative) ? "Solver set aside" : "Solver replaced";
  while (body.childElementCount > 1) body.lastElementChild.remove();
  for (const pause of turn.pauses) {
    const name = solverName(pause.solver), other = pause.alternative && solverName(pause.alternative);
    // A solver the researcher's setup chose gives way there too, for the turns after this one. One answered without
    // stays there, for a desk that runs it.
    const setup = turn.design.solvers.includes(pause.solver);
    if (pause !== open) {
      add(body, "p", "nb-note", !pause.accepted ? `${name} could not take this question. You replied: ${pause.reply}` :
        other ? `${other} took ${name}’s place on this question${setup ? " and in your setup" : ""}.` :
        `${name} was left out of this question${setup ? ", and stays in your setup" : ""}.`);
      continue;
    }
    // Where Milfoil itself failed, the card says so, and what it saw is in its own words.
    add(body, "p", "nb-text", `${pause.attempt === "error" ? `Milfoil itself failed running ${name} on` :
      `${name} can’t take`} this question. ${pause.why}`);
    add(body, "p", "nb-note", pause.tried);
    add(body, "p", "nb-note", pause.seen);
    if (!other) add(body, "p", "nb-note", (INSTEAD[pause.attempt] || AWAY)(name));
    const actions = add(body, "div", "nb-actions");
    button(actions, other ? `Use ${other} ${setup ? "from now on" : "instead"}` : `Answer without ${name}`, onAccept,
      "primary").prepend(icon("check"));
  }
}

// The solvers a turn worked with: its choice, with each one the researcher took in a paused one's place.
function worked(turn) {
  const taken = (turn.pauses || []).filter(p => p.accepted);
  const chosen = [...(turn.formulation || turn.design).solvers, ...taken.map(p => p.alternative).filter(Boolean)];
  return [...new Set(chosen)].filter(id => !taken.some(p => p.solver === id));
}

// An answer's suggested solvers in its setup, with one action that adds them to the setup the next turn starts from.
export function suggestions(section, turn, thread, {add, button, icon, label, solverName, configure, ready, quiet}) {
  const offered = turn.answer.suggestions || [];
  if (!offered.length) return;
  const row = add(section, "div");
  label(row, "Suggested");
  for (const {solver, adds} of offered) add(row, "p", "", `${solverName(solver)}: ${adds}`);
  const base = thread.design.solvers.length ? thread.design.solvers : worked(turn);
  const solvers = [...new Set([...base, ...offered.map(s => s.solver)])];
  if (!ready || offered.every(s => thread.design.solvers.includes(s.solver))) return;
  const names = offered.map(s => solverName(s.solver));
  const text = "Add " + (names.length > 1 ? names.slice(0, -1).join(", ") + " and " + names.at(-1) : names[0]);
  button(row, text, () => configure({...thread.design, solvers}), quiet ? "link" : "primary").prepend(icon("plus"));
}
