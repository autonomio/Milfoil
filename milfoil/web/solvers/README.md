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
  - `pull(world)`: its answer when the reader pulls the thread of the claim it answered, below.

`check` is the solver's evidence: `solver`, `claim_id`, `kind`, `status`, `details`, `limitations` and `counterexample`.
`context` is `{claim, checks}`: the claim it answered and every check on that claim.

## The thread

Each claim has one thread: one possible world, which the reader can pull. The page passes a pull only to the forms drawn
for that claim, as `world`, an object `{name: value}` of what the reader moved. Everything else stays as the claim has
it. On the shared small model the names are the claim's quantities. On a solver's own binding they are the things the
binding names. A value is a number, a word, or true or false. `null` goes back to what the solvers returned.

A form answers from `details.shows` alone: it looks up, counts, weighs or replays what its solver worked out for that
world. Where it has nothing for that world, it says so, and never leaves another world's answer showing as if it were
this one's. A form's own controls, such as holding a thing equal or cutting an arrow, stay inside the form. The thread
carries only worlds.

## When a form fails

A form that cannot load, or fails while it draws, leaves its sentence alone. The style sheet is linked once, when the form
is first needed. Keep its rules under `.solver-form[data-solver="<name>"]` and the glyph's under a class of its own.

`milfoil/web/solver-forms.js` is the loader, and the page pulls a claim's thread with its `pull(claim, world)`. `tests/solver_forms.mjs` drives it with the tiny form in
`tests/solver_form.mjs`.
