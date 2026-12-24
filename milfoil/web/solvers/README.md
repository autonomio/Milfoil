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
the page draws no form for it.

## What the module exports

Both are optional.

- `glyph(sentence, check)`: a drawing about ten pixels high, under the number in the sentence that came from the solver.
  The words of the sentence stay as they are.
- `show(place, check, context)`: the living form, drawn into `place`, a `div.solver-form` with `data-solver` set, right
  after the sentence. It may return an object with:
  - `move()`: the one move the form makes by itself, once, when its sentence is read;
  - `pull(state)`: its answer to a pull of the shared thread, which passes `state` to every form on the page.

`check` is the solver's evidence: `solver`, `claim_id`, `kind`, `status`, `details`, `limitations` and `counterexample`.
`context` is `{claim, checks}`: the claim it answered and every check on that claim.

A form that cannot load, or fails while it draws, leaves its sentence alone. The style sheet is linked once, when the form
is first needed. Keep its rules under `.solver-form[data-solver="<name>"]` and the glyph's under a class of its own.

`milfoil/web/solver-forms.js` is the loader. `tests/solver_forms.mjs` drives it with the tiny form in
`tests/solver_form.mjs`.
