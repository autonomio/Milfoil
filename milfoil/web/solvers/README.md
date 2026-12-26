# Living forms

A solver may draw its own living form beside its sentence on the desk and in the reading. It ships one ES module here,
named after its card in `formalgen/solvers`: `<name>.js`, and a `<name>.css` beside it if it needs one. Nothing else
names it. The workbench serves the files named after a card, and the catalog's `cards[<name>].form` and `.style` say which
exist, so the page never asks for a form that is not there. Without a form the sentence is drawn as it always was.

## The rule

**The page may turn, look up, count, weigh and replay what a solver returned. It may never search, prove, draw anything
new or invent.**

Whatever a form needs beyond its sentence, the solver has already returned in its evidence as `details.shows`: a JSON
object of at most 256 KB. The server turns evidence with a larger one, or one that is not an object, into an error, and
the page draws no form for it. It is for the page alone: the agent never reads it. Where code ran beside the small
model, it is what the code found, and `details.small` keeps the small model's numbers without a drawing of its own.

## What the module exports

Both are optional.

- `glyph(sentence, check)`: a drawing about ten pixels high, under the number in the sentence that came from the solver.
  The words of the sentence stay as they are.
- `show(place, check, context)`: the living form, drawn into `place`, a `div.solver-form` with `data-solver` set, right
  after the sentence. It may return an object with:
  - `move()`: the one move the form makes by itself, once, when its sentence is read;
  - `pull(world)`: its answer when the reader pulls the thread of the claim it answered, below;
  - `mark(layer, chart)`: its own mark on that thread, below.

`check` is the solver's evidence: `solver`, `claim_id`, `kind`, `status`, `details`, `limitations` and `counterexample`.
`context` is `{claim, checks, model}`: the claim it answered, every check on that claim, and the claim's small model as
the agent wrote it, or `null` for a claim without one. Where the page draws a sentence a second time, as "The full
record" repeats the reading's, `context.copy` is `true`. Such a copy keeps its live words to itself (`aria-live="off"`)
unless the reader is working in it, so that a pull both copies answer is read out once. `context.voice(region, scope)`
does this for a form: its words speak only where the reader works in `scope()`. A copy's scope is the copy and the
sentence before it, `[root, sentence]`, so that a press on the glyph in the sentence counts as working in the copy.

## The thread

Each claim has one thread: one possible world, which the reader can pull. The page passes a pull only to the forms drawn
for that claim, as `world`, an object `{name: value}` of what the reader moved. Everything else stays as the claim has
it. On the shared small model the names are the claim's quantities and its result. On a solver's own binding they are
the things the binding names. A value is a number, a word, or true or false. `null` goes back to what the solvers
returned.

A form answers from `details.shows` alone: it looks up, counts, weighs or replays what its solver worked out for that
world. Where it has nothing for that world, it says so, and never leaves another world's answer showing as if it were
this one's. A form's own controls, such as holding a thing equal or cutting an arrow, stay inside the form.

**A form follows a pull itself.** The page passes it every pull in turn, `null` included, and never draws it again for
one. So a form answers each world from what it has, keeps what the reader did in its own controls unless that world
leaves no room for it, and keeps the focus where the reader put it. When the reader lets go, the pull settles into the
canvas view, and the page stays as it is. The page is drawn again only for something else, such as a new turn or a
pull that came from elsewhere. A form drawn then is told the world on show once it is in, and a control named in
`data-figure-control`, a name of its own within the form, gets the focus back in the form drawn again (`keepFocus` in
`solver-forms.js`). The thread carries only worlds, and a world holds settings only. A reading such as 85 ± 5 is not a
setting: "Add what you know" stays with the figures that have several cases. A form given a name it does not know says it has nothing for that world.

### The figure

`milfoil/web/thread.js` draws the thread of every claim asked with the shared small model, in "How we know", over the
claim's solver sentences. It is the desk's what-if, not a second one. The Assuming line over it, and Keep, Reset and
Ask in the line under it, are the rerun's own (`milfoil/web/rerun.js`): pulling the thread is a rerun the page works out
from the claim's rule instead of asking the engine. When the reader lets go, the pull settles into the canvas view, so a
reload and the next question see it. Keep keeps it on the turn, beside the kept reruns. The agent is told both.

The thread has one scale for each quantity that can move and one for the result.

- Where a check returned the claim's rule with the scales of an alignment chart, every true case is one straight line.
  Pull any end, the result included, and the line turns about the far end. Pulling the result moves the quantity next
  to it. Where that one cannot give the result inside its range, the next one that can moves instead, the others held.
  Where none can, the one next to it goes as far as its range lets it, toward the result asked for.
- With three or more quantities, or where the rule came without scales, the thread bends from scale to scale, and says
  so. Each end still answers, because the page still works the rule out.
- Where no check returned a rule, as when the solver that writes rules was not picked or could not write this one, the
  thread ends at the last quantity and says that the page cannot say what this world gives. Pulls still reach the forms.

Its size, its scales and its place never change. The claim's limit is marked in pink on the result's scale, and a dotted
line keeps the claim's own world once the reader has moved it.

### The rule

A solver hands the thread a rule as `details.shows.rule`. The page uses the first check of the claim that has one, and
names no solver to find it.

- `result`: the result's name. `names`: the quantities that can move, each a name in the claim's `domain`.
- `gives`: for the result, `[tree]`, the result from the quantities. For a quantity, a list of trees, each one way to
  get it back from the result and the other quantities, the one that holds at the best guess first. A quantity that
  cannot be turned is left out. A rule may give the result alone, as where the formula is too long to turn: the thread
  then still works the result out as the quantities move, and its result's knob stays still, with a line that says why.
- `reach`: `[low, high]`, the lowest and highest result anywhere in the ranges. The result's scale spans it, so the
  claim's limit is drawn wherever a world inside the ranges can meet it. Find it with a fixed number of steps, never by
  the clock: SymPy works out a fine grid for up to three quantities and, for more, moves the most extreme draws along one
  quantity's range at a time, three times over. Then it looks for each end again in ever finer windows around where it
  was found, four times over, so that an end at a kink between the grid's points is reached.
- `fixed`: `{name: value}` for quantities held at one value, if any. `occasions`: the number of occasions, if more than one.
- `while`: `[[tree, op, tree], ...]`, where the formula applies, with `op` one of `<`, `<=`, `>`, `>=`. Outside, the
  result has no value, and the thread says the formula does not apply there.
- `scales` and `order`, together or not at all: `{name: [x tree, y tree]}` places each value of each scale on a unit
  square, and `order` lists the scales from left to right. They must put every true case on one straight line; check
  that by working out the determinant before returning them.

A tree is a whole number, a name, or a list whose first item says what to do with the rest: `["+", a, b, ...]` and
`["*", a, b, ...]`, `["-", a]` negates, `["/", a, b]`, `["^", a, b]`, `["e", m, k]` is m times ten to the k, `["pi"]`
and `["E"]`, and `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `abs`, `floor` and `ceil` take one
tree, `min` and `max` two or more. Write fractions as `["/", p, q]`: details are rounded to six digits, whole numbers
are not. The page works trees out with `milfoil/web/rule.js` and does nothing else with them: no simplifying, no
solving, no code. A rule that is not in this form is not drawn.

### A form's mark

A form puts its own mark on its claim's thread by returning `mark(layer, chart)` from `show`. The thread calls it each
time it draws: on every pull, on Reset and when its width changes. `layer` is an empty SVG `<g class="thread-mark"
data-solver="<name>">` between the scales and the line, emptied before each call. Draw into it alone, with SVG elements,
and keep nothing in it from one call to the next. `chart` says where things are:

- `names`, `result`, `order`, `ranges` (`{name: [low, high]}`), `units`, `limit` (`{op, at}` or `null`) and
  `straight`, whether every true case is one straight line;
- `world` and `saved`: the world on show and the claim's own, `{name: value}` for every scale;
- `width`, `height` and `small`, the size of the drawing;
- `at(name, value)`: the point `{x, y}` of that value on that scale, or `null` where it has none;
- `along(name, value)`: which way the scale runs there, as a unit step `{x, y}`;
- `line(values)`: the SVG path of the thread through these values, the world on show standing in for the rest;
- `work(values)`: the result where these values replace the world on show's, from the rule; `NaN` without one;
- `turn(name, values)`: the value of one quantity that gives `values[result]`, the others as `values` has them, the
  world on show standing in for the rest; `null` where none does;
- `holds(result)`: whether the claim holds at that result, or `null` without a limit.

A mark draws only what its solver returned in `details.shows`, placed with `at`, `along` and `line`. It never draws a
thread the page worked out for itself, never moves the scales and never takes the pointer: the layer lets every press
through to the thread. The thread inks only the mark of the solver whose sentence is being read: the one just under the
figure, or the one the reader points at or tabs to. Every other mark is not faded, it is gone. A form without `mark`
leaves the thread alone. Style a mark under `.thread-mark[data-solver="<name>"]` in the form's own sheet.

```js
export function show(place, check) {
  const flips = check.details.shows?.flips ?? {};  // already worked out by the solver
  return {
    mark(layer, chart) {
      for (const [name, places] of Object.entries(flips)) for (const value of places) {
        const p = chart.at(name, value);
        if (!p) continue;
        const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        dot.setAttribute("cx", p.x); dot.setAttribute("cy", p.y); dot.setAttribute("r", 3);
        layer.append(dot);
      }
    },
  };
}
```

## When a form fails

A form that cannot load, or fails while it draws, leaves its sentence alone. The style sheet is linked once, when the form
is first needed. Keep its rules under `.solver-form[data-solver="<name>"]` and the glyph's under a class of its own.

`milfoil/web/solver-forms.js` is the loader. The thread passes a pull with its `pull(claim, world)` and finds the marks
with its `marks(claim)`, where `claim` is the claim itself or its id. `tests/solver_forms.mjs` drives the loader with the
tiny form in `tests/solver_form.mjs`, and `tests/thread.mjs` drives the thread.
