// The smallest living form, for tests/solver_forms.mjs. It only looks up what its solver returned in details.shows.
export const seen = {glyphs: [], shows: [], moves: 0, pulls: []};

export function glyph(sentence, check) {
  seen.glyphs.push({sentence, check});
  const mark = document.createElement("span");
  mark.className = "glyph";
  mark.dataset.runs = check.details.shows.runs;
  sentence.append(mark);
}

export function show(place, check, context) {
  seen.shows.push({place, check, context});
  const runs = document.createElement("ol");
  for (const run of check.details.shows.runs_held) {
    const item = document.createElement("li");
    item.dataset.held = run;
    runs.append(item);
  }
  place.append(runs);
  return {move() { seen.moves += 1; }, pull(world) { seen.pulls.push(world); }};
}
