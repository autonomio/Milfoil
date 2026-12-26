# Plans and evidence

A plan groups related claims into a JSON object with a `claims` array. Use the same input for Python, the CLI and the [agent](agents.md). Start with [one bound](../examples/milfoil/tank.json) or [a spring checked five ways](../examples/milfoil/spring.json).

## Write a claim

```json
{
  "claims": [{
    "id": "range",
    "statement": "For x in [1, 3], x is at most 3.",
    "question": "mathematical_possibility",
    "parameters": {
      "interval": {"box": {"x": [1, 3]}, "expression": "x", "target": [1, 3]},
      "z3": {
        "variables": {"x": "real"},
        "assumptions": [
          {"coefficients": {"x": 1}, "op": ">=", "rhs": 1},
          {"coefficients": {"x": 1}, "op": "<=", "rhs": 3}
        ],
        "target": {"coefficients": {"x": 1}, "op": "<=", "rhs": 3}
      }
    },
    "stages": [
      {"solvers": ["interval"]},
      {"solvers": ["z3"], "requires_support": ["interval"]}
    ]
  }]
}
```

Save as `range.json` and run `milfoil range.json`. Both checks should report `supported` with the solvers extra installed. To collect independent results even when the first is inconclusive, put both names in the same `solvers` array in one stage.

| Field | Contract |
| --- | --- |
| `id`, `statement` | Nonempty strings. Use a unique ID per claim. Leave out the statement beside a shared model. |
| `question` | One of `logical_possibility`, `mathematical_possibility` (default), `physical_feasibility`, `practical_feasibility` or `empirical_validity`. This labels the question. It cannot change the strength of the evidence. |
| `assumptions`, `domain`, `units` | Optional list of strings and two objects. Copy the relevant constraints into the actual solver bindings. Text alone does not constrain a solver. |
| `parameters` | An object keyed by solver name. Supply a binding object for each scheduled solver, or one [shared model](#share-one-model). An optional [investigation](investigation.md) orders checks by expected gain. |
| `stages` | A nonempty array. Each stage lists one or more distinct solvers. Schedule each solver once per claim. Optional `requires_support` names solvers from earlier stages. All must report support for this stage to run. |

## Share one model

`sympy`, `z3`, `scipy`, `pymc` and `simpy` can all answer the same question. Write one small model in `parameters.model` and list them in one stage. [One example](../examples/milfoil/shift.json) asks whether an early shift gets you home on time more often than a split shift.

```json
{
  "claims": [{
    "id": "early-or-split",
    "parameters": {
      "model": {
        "quantities": {
          "early": {"low": 0, "high": 1},
          "split": {"low": 0, "high": 1}
        },
        "result": "lead",
        "formula": "early - split",
        "claim": [">", 0],
        "data": [
          {"of": "early", "yes": 8, "total": 10},
          {"of": "split", "yes": 7, "total": 10}
        ]
      }
    },
    "stages": [{"solvers": ["sympy", "z3", "scipy", "pymc", "simpy"]}]
  }]
}
```

Leave out `statement`, `domain` and `units`. Milfoil writes them from the model, so the claim says exactly what was calculated.

| Field | Contract |
| --- | --- |
| `quantities` | 1 to 12 names with `low` and `high`, how far each could plausibly be. Optional `best` defaults to the middle. Optional `unit`. Set `each_time` to true if it differs on every occasion. Otherwise it is one fixed unknown. Set `choice` to true if someone decides it. PyMC and SimPy then give the odds at `best`, and the values in its range with the best and the worst odds. |
| `result`, `unit` | The one number that answers the question and its optional unit. If luck decides, as with goals scored, make it the chance of a yes, write that chance out as the formula and claim `[">", 0.5]`. The average over the runs is then the odds. |
| `formula` | The result from the quantities. Use `+ - * / **`, numbers, `pi`, `exp`, `log`, `sqrt`, `sin`, `cos`, `floor`, `abs`, `min` and `max`. Every quantity must enter it. Milfoil parses this text and never executes it. |
| `claim` | What would make the answer yes, as `["<", number]`. Use `<`, `<=`, `>` or `>=`. |
| `while` | Optional comparisons that must hold for the formula to apply, such as `"load < 1"`. Up to six. |
| `occasions` | Optional. Average the result over up to 1,000 occasions. At least one quantity must differ each time. |
| `data` | Optional reported results, up to 20. Use `{"of": name, "yes": 8, "total": 10}`, `{"of": name, "events": 118, "over": 3}` or `{"of": name, "values": [4.1, 3.8]}`. Add `sd`, the error of one measurement, if the values do not differ. If results vary between occasions, put them on their typical level and add an `each_time` quantity for the swing around it. |

Reported results narrow the ranges for all five solvers. Milfoil refuses a formula without a value somewhere in the ranges, and results that do not fit the rest of the model. The message says what to change.

| Solver | Always | Cannot |
| --- | --- | --- |
| `sympy` | Brings back the law in one line, what drops out of it, the exact point where it tips and what one step more of each quantity adds | Say how likely anything is |
| `z3` | Brings back one actual case to look at, or proves there is none in the ranges, with the ranges it proved from other starting points and a failing case just outside each | Say whether a statement is true |
| `scipy` | Brings back the best choice next to what you would do anyway, how forgiving it is and where it flips | Say what you should want, only what each wish costs, or prove that nothing worse exists |
| `pymc` | Says what you believed before your results, what moved it and what to believe now, for this case, or what to measure first | Learn without results |
| `simpy` | Plays the steps beside the model out in time, 1,000 times, and brings back an ordinary run, a bad one and, where it went wrong by running long, how it began, and the early sign with its odds where one stands out. Without steps it only draws the formula | Say why something is unusual, or show that its steps match real life |

Read the finding in `details.says`. The numbers behind it are beside it. No solver can tell whether the model fits the situation, so check the formula and the ranges first.

Seeds are fixed and limits count steps, so a repeat gives the same numbers. Z3 counts its own resource units, never seconds, so a busy computer gives the same answer. It reads a formula exactly if it has no `pi`, `exp`, `log`, `sin` or `cos` and its powers are square roots or whole numbers up to 12. For the others, and where it cannot settle one, intervals rounded outward cover the ranges instead and `details.method` says so. PyMC draws four chains and leaves the odds out if they do not settle. Its sentence names your results, says how far the ones that pulled most would move the odds on their own, where the draws can tell them apart from the rest, and says what the answer takes for granted. Its `details.shows` holds the draws, so its form on the page can count them again for a measurement you ring in, without running PyMC. When fewer than 200 draws' worth fit, the form says that PyMC has to draw again.

On the desk, 100 small beads sit under the number in PyMC's sentence, filled where the claim holds. Its [living form](../milfoil/web/solvers/README.md) draws 100 worlds that fit what you know, each a thread from the unknowns to the result, and 100 beads on the result. Pressing the beads plays the one move: the worlds from before your results gather where the results put them, and the scale then opens around them. A pull of the claim's thread counts the same draws again for that world, and says so when PyMC drew nothing like it. While the thread is pulled, the form offers no ring on what the thread holds, Before and Now wait, and the form's note says why. While its sentence is read, PyMC marks the thread with the band its worlds make on each scale it drew: the middle half darker, and a tick where half lie on either side. Under a pull there is no band, since it would show the claim's own worlds.

## Add code to the model

`simpy`, `pymc`, `z3` and `scipy` can also take code for what one formula cannot hold. SimPy plays out steps that feed each other, such as a queue, stock or rivals' prices. PyMC learns a trend, or how much groups differ, from reported results. Z3 takes what people said and the rules in force, above all the one nobody mentioned, and finds which statements cannot all stand and the smallest change that frees them. SciPy searches a plan: what the person can change, what binds them and what they want. Put the code in `parameters.fuller`, beside `parameters.model`. It works out the same `result`. [One example](../examples/milfoil/fuller.json) follows a fish pond year by year and forecasts sales from the last twelve months.

SimPy also takes steps, on every desk: who comes and how, the steps they go through, and what one run measures. Steps are parsed against a strict shape and never evaluated, so a hosted desk takes them too. Each number may be a formula over the model's quantities.

```json
"fuller": {
  "simpy": {
    "steps": {
      "unit": "min",
      "come": {"who": "customers", "every": "minutes_between", "until": 480},
      "steps": [{"name": "till", "takes": "seconds_at_till / 60", "places": 1}],
      "measure": {"of": "wait", "take": "average"}
    }
  }
}
```

SimPy plays the steps 1,000 times across the ranges and up to 100 times at the best guess. It keeps each person's luck at the best guess: the gap before them and their time at each step, as multiples of the average. It keeps 20,000 of these numbers at most, so the more people and steps a run has, the fewer runs at the best guess it keeps, and the words count only those. The desk replays those runs from it, person by person, and in a world you pull the same people with the same luck live the run again. On the claim's thread, each kept run leaves one stroke on the result's scale, in the world on show. That spread is luck alone, which no measuring shrinks. It brings back an ordinary run, the one that misses the claim most and, where it misses by running long, how that began, and the early sign with its odds where one stands out. The early sign is picked on half the runs and its odds are counted on the other half. Where nobody reached the step measured, a count of people is 0. Any other measure gives no number there, and the words count such runs apart. It names what the steps take for granted, such as people coming at random, or one place at a step whose places the steps leave out, so a doubt can be worked in as a quantity of its own.

`sympy` takes code that writes down what the field knows, such as a balance, a rate of change, a conservation law or two sides answering each other, and SymPy works the law out from it with `solve`, `dsolve`, `summation` or a determinant. The law then stands beside the formula: where both give the same numbers, the formula is the same law written another way. Where they differ, SymPy says by how much at your best guess, and where they disagree on the answer the status is `inconclusive`.

```json
"fuller": {
  "sympy": {
    "code": "C = Function('C')\nt = symbols('t', positive=True)\ndecay = dsolve(Eq(C(t).diff(t), -log(2) / half_life * C(t)), C(t), ics={C(0): 120})\ncaffeine_left_at_11pm = decay.rhs.subs(t, 8)"
  }
}
```

```json
"fuller": {
  "pymc": {
    "data": {"sales": [82, 85, 91, 88, 94, 99, 97, 103, 104, 110, 108, 115]},
    "code": "level = Normal('level', 100, 50)\nrise = Normal('monthly_rise', 0, 10)\nswing = HalfNormal('monthly_swing', 20)\nNormal('sales', level + rise*arange(12), swing, observed=data['sales'])\nsales_next_month = Normal('next_month', level + rise*12, swing)"
  }
}
```

| Field | Contract |
| --- | --- |
| `simpy.code` | Plays out one run and sets the result. Milfoil plays it 1,000 times. `env`, the resources of SimPy, draws such as `exponential(mean)` and the quantities of the model are ready by name. |
| `simpy.steps` | In place of `simpy.code`, on every desk. `unit`, `come`, `steps` and `measure`, and optional `run`, the name of one run. `unit` is the unit of every time in the steps, and the result's own where the result is a time: `ms`, `s`, `min`, `h`, `day`, `week`, `month` or `year`, or in full, such as `minutes`. A unit of time it does not know is refused. `come` is `{"together": 8}`, or `every` with `until` or `count`, and optional `uneven` from 0, evenly spaced, through 1, at random, to 2, bunched, and `busier` stretches. Up to 6 steps, each with `name`, `takes`, and optional `places`, `uneven` and `share`. `measure` has `of`, one of `wait`, `time in`, `done` or `gap`, and `take`. The formulas in the steps have 400 parts in all. One run may bring 3,000 and play 20,000 events, and all the runs of a claim 4,000,000. Where the runs' own luck shows, before they are played, that they would pass that, the claim is refused then. |
| `simpy.quantities` | Optional. Up to 12 unknowns that the formula leaves out, in the format of the model. The steps may use them by name. |
| `pymc.code` | Says what could have produced the reported numbers and draws the result. Write the distributions of PyMC without `pm.` in front. |
| `pymc.data` | 1 to 20 named lists of reported numbers. |
| `sympy.code` | Writes down what the field knows and ends by setting the result to the law SymPy works out, an expression of the quantities alone. The quantities are ready as SymPy symbols, positive where their range is. Make other symbols with `symbols("t k")` and unknown functions with `Function("C")`. Text may only name these. |
| `sympy.quantities` | Optional. Up to 12 unknowns that the formula leaves out, in the format of the model. |
| `z3.code` | Sets the result, puts each thing a person said in `said("words", condition)` and each rule in force in `rule("words", condition)`. `number`, `whole`, `numbers`, `wholes` and `fact` name unknowns the formula leaves out. Use `If`, `And`, `Or` and `Not` on unknowns, and count yes or no with `If` rather than by multiplying unknowns, which Z3 cannot always settle. Z3 brings back the shortest list it finds of statements that cannot all stand and the smallest change that frees it, one case that fits what was said, or a proof that none fails. |
| `scipy.code` | One function, the plan. Its arguments are what the person can change, each `need(...)` in it says what binds them, and it returns the result. The last line calls it with what they would do anyway. The quantities of the model are the unknowns, ready by name. |
| `scipy.decide` | The range of each argument, as `{"low": 0, "high": 80, "whole": true, "unit": "loaves"}`, or its `options`. |
| `scipy.quantities` | Optional. Unknowns the formula leaves out, in the format of the model. Leave out `each_time`: the search of a range already holds its heaviest occasion. |

A bakery with 25 kg of flour, 6 oven hours and a loaf demand from 30 to 70 asks what to bake for at least 150 EUR:

```json
"fuller": {
  "scipy": {
    "code": "def plan(loaves, cakes):\n    need(0.5 * loaves + 0.3 * cakes <= flour_kg, \"the flour there is\")\n    need(loaves / 12 + cakes / 6 <= oven_hours, \"the hours the oven is free\")\n    sold = min(loaves, loaf_demand)\n    return 3.5 * sold + 9 * cakes - 1.2 * loaves - 2.5 * cakes\nprofit = plan(loaves=40, cakes=10)",
    "decide": {"loaves": {"low": 0, "high": 80, "whole": true, "unit": "loaves"}, "cakes": {"low": 0, "high": 30, "whole": true, "unit": "cakes"}}
  }
}
```

SciPy finds the best plan if things go as the best guesses say, 12 loaves and 30 cakes for 222.6 EUR, against 157 EUR for the 40 loaves and 10 cakes baked anyway. It says which guesses that rests on, how far each choice may go before a need breaks, what each need costs (the oven, 46 EUR) and where the best plan flips. It then holds each choice and each unknown at 15 settings across its range and searches the rest for the best and the worst found there. Between two settings that both do, it searches the middle too, and it finds each edge by halving, to a thousandth of the range. These searches are counted, nearest the best guesses first, and the sentence says when they ran out. A point any search found failing is never inside a stretch said to do, and the status rests on the worst any search found. Plans whose code shows straight lines, with no branch, comparison, `min`, `max` or `abs` on a choice, go through `milp`, limited to 20,000 branches a call and 100,000 in all, and never by time. A list, dict or set changed in place counts against every name that may reach it, and code the reading cannot follow, such as a function written inside another, counts as bent. A plan is proved only once `milp` has closed the gap to the best. The others, and those left when the branches run out, go through a seeded search, which follows how far a plan misses each need towards one that keeps them. Among plans that tie, what they would do anyway comes first, then the lowest values. Where no plan keeps every need, SciPy names the needs no plan keeps together and how far the closest plan misses each. The worst is the worst a search found, not a proof, and the sentence says so, with the settings SciPy tried first. `details.leans` keeps the guesses, and `details.shows` everything the form draws.

On the desk, a small bar for each setting of the first quantity held sits under the number in SciPy's sentence, and its [living form](../milfoil/web/solvers/README.md) draws them full size, each coloured by whether even the worst found there will do. On the claim's thread in **How we know**, SciPy's mark shades the stretch of each quantity's scale where, at every setting SciPy tried, even the worst it found will do. The page looks up every setting in `details.shows` and never works one out.

The answer from the code or the steps comes first in `details.says`, then what the formula alone gives. PyMC says it as it does for the formula: what the starting guesses in the code put the odds at before your results, and where your results moved them. If the formula does not allow that answer, the two disagree and the status is `inconclusive`. Find out which one is wrong and correct it. `details.small` keeps what the solver found from the formula.

Milfoil checks every word of the code against a short list before it runs. Imports, classes, files and hidden attributes are refused. SciPy also refuses a method or a type kept as a value instead of called, and more than 12 needs in one plan. It works out the page at its longest before the plan runs, and refuses one that could pass 64 KB. The code then runs in a process of its own, without the settings and keys of the one that started it. One SimPy run may take 200,000 steps, where an event counts as ten, and one SciPy plan 20,000. A built-in that walks what it is given, as `sum`, `sorted` or `list`, takes a step for each item, so `sum(range(n))` costs n steps. Z3 may spend 100,000 of its own resource units on one question and 6 million in all. After 240 seconds of computing or 3 GB of memory the process is stopped, and the check returns an error instead of a partial answer.

Only a local desk and the command line take code. They need macOS or Linux for it. A solver that runs only on your computer is refused on a hosted desk in the same way. On a hosted desk every claim runs in a process of its own, with the same limits: after 240 seconds of computing or 3 GB of memory it is stopped and the desk goes on answering other claims. Such a claim was not run. It returns an `error` whose `details.says` names the limit and what to narrow, never a verdict. Input in a solver's own plain shape, which is parsed and never evaluated, is taken on every desk in place of code. So `bindings.fuller` gives that plain format on every desk, and the format for code only where code runs. Its being there is no leave to write code: the agent sends code only where `bindings.fuller` gives a format for it.

## Ask what follows from rules

`clingo` says what follows from rules in every case that is still possible, and which unknown fact turns the answer over. Write the facts, the rules and their exceptions in clingo's own language, each with its source. Declare every fact nobody has stated that could matter as an unknown. Milfoil works out every combination of the unknowns in advance, up to 10 unknowns and so 1,024 combinations. Where no case fits, it names the fewest rules or facts to give up, or says that the search ran out before it found them.

```json
{
  "facts": [{"text": "bird(tweety;pingu).", "source": "the question"}, {"text": "penguin(pingu).", "source": "the question"}],
  "unknowns": [{"text": "{ injured(tweety) }.", "means": "Tweety is injured"}],
  "rules": [{"text": "flies(X) :- bird(X), not penguin(X), not injured(X).", "means": "birds fly unless they are penguins or injured", "source": "usual"}],
  "ask": ["flies/1"],
  "words": {"flies/1": "{0} flies"}
}
```

| Field | Contract |
| --- | --- |
| `facts` | Up to 80 entries of atoms someone stated as so, each with its `source`. Add `"fixed": true` to one nobody could change, so it is never offered to give up. |
| `unknowns` | Up to 10 choices of one atom without variables each, such as `{ court_separation }.`, with a condition after `:-` if it can only be so sometimes. `means` reads after "whether". Add `"usual": true` to one that is usually so. No fact or rule may make an unknown true. |
| `rules` | 1 to 80 rules, each with `means` and `source`. An exception is a `not` in the rule it overrides. A rule without a head forbids something, and so do the bounds of a choice, a comparison for a head, a disjunction whose every part has a condition, an atom with its classical negation, and a loop through `not` an odd number of times, through a count of what a rule makes, or through the condition of a part of a disjunction, which drops out where its condition fails, as in `ok :- not ok, sick(anna).`, `ok :- sick(anna), #count { 1 : ok } = 0.` or `a ; g : a :- sick(anna).` with `g :- a.`: a combination of the unknowns one of them rules out is said to be ruled out. A loop through `not` twice, as `works(anna) :- not rests(anna).` with `rests(anna) :- not works(anna).`, leaves a case one way or the other, so it holds as written, and so does such a loop beside one through `not` once that only an unknown lets go round, as `rests(anna) :- sick(anna), not rests(anna).`, wherever that unknown is not so. A combination where an unknown's condition cannot hold is left out, as one that cannot arise. While that is found, a loop the condition depends on is a choice of what its rule makes, with the same body, wherever the loop can go round in that combination: `ok :- tired(anna), not ok.` then never makes `ok`, as it never can. Elsewhere its rule holds as written: `works(P) :- person(P), not excused(P).` with `excused(P) :- works(P), sick(P).` makes `works(anna)` wherever `sick(anna)` is not so, and a condition that reads `not works(anna)` cannot hold there. Where a loop goes through a rule is read from the program as clingo grounds it, with every unknown free: where `a` attacks `b` and `b` attacks `c`, `in(X) :- arg(X), not out(X).` with `out(X) :- attacks(Y,X), in(Y).` makes a chain, `in(c)` is on no loop, and its rule holds as written there. A disjunction is read by its rules alone, since clingo grounds the condition of a part through atoms of its own. Where a loop can go round in a combination is read from its rules with what they read of it under `not`, in a count or in a conditional literal left out, on the unknowns as the combination sets them. A loop through what a choice makes always leaves a case, since the choice can leave it unmade, so its rules hold as written. Where its rules build a term from what the loop makes, as `n(X+1) :- n(X), not done(X).` does, that cannot be read, and the rule is a choice wherever the loop goes through it. Every variable takes its value from an atom in its rule that is not under `not`, or from `=`, as in `Y = X*2`. clingo's work to order two terms with `<`, `<=`, `>`, `>=`, `#min` or `#max` grows with the square of how deep they are: ten terms 10,000 deep took it 32 seconds of computing, every other count far inside its limit. So where the rules can nest a term deeper than 16 levels, such as a list built by recursion, Milfoil orders it itself as clingo grounds the rule, and counts that work from how deep each term came out: 1,000,000,000 steps for the job, each pair of levels gone down one, about 5 seconds of clingo's own work. The search for what to give up grounds the rules once more within the same count, so where that runs out, the answer stands, and says the search ran out before it found what to give up. A `#max` or `#min` counts each element against those before it, unless its rule reads only what no unknown, choice, disjunction or loop through `not` can change, which clingo works out as it grounds: there each element counts once, so the largest of 1,000 terms 30 deep answers. Ten terms grown together 300 deep answer, and 30,000 deep the count stops them, as it stops ten terms that a chain of 48 rules nests 9,120 deep, cycle or none. Terms only 16 deep, or compared with something that shallow, are ordered as written. |
| `ask` | The predicates that answer the question, as `name/arity`, or `[]` to ask only whether the rules can all hold. |
| `words` | Optional. Plain words for a predicate, with `{0}` and `{1}` for its arguments. Each atom's words are cut at 240 characters. |
| `claim` | Optional. One atom the person expects to follow, read as clingo writes it, however it is spaced. The status is `supported` only if it follows in every case, and otherwise `counterexample` with the nearest case where it does not. |

Without a claim the status is `supported`, or `counterexample` if no case fits the rules. A limit reached makes it `inconclusive`. Read the finding in `details.says`. `details.follows` holds what follows in every case and in some, up to 8 of each in the order the sentence names them, with a count of the rest: clingo's own order, numbers by their value, as far as three levels into an atom's arguments, where everyday terms such as `date(2026,9,30)` nest, and below that two terms alike in signature go the shorter first and then by their text, `details.hinge` the unknowns that turn the answer over, and `details.either_way` the answer with and without each.

Anything neither stated nor declared counts as not so. That is the main risk, so `details.silent` names each such fact a rule read, up to 64, and cuts one at 600 characters, more than any entry may state. Each is tried as so on its own, in every combination of the unknowns, or in the ones nearest the combination shown first where that would pass 512 tries, and the row says where it would change the answer, up to 8 places with a count of the rest. The sentence says how many were read and tried, and where. State such a fact or declare it, and run again. Numbers are whole and stay below 100,000,000. A rule whose arithmetic could pass 2,147,483,647 is refused, whether its values come from atoms or from `=`, because clingo's numbers wrap round without a word. Write money in whole units and name the unit in the words. A count of cases is never a chance.

clingo's own parser reads the rules in a process of its own that can open no file, and nothing is grounded until every statement has passed. `#include`, `#script`, `@` functions, `#show`, `#const`, `#external`, `#program`, `#minimize`, `#heuristic`, `#project`, `#edge`, theory atoms and names that start with `_` are refused. Limits count steps, never seconds, so a repeat gives the same answer on a busy computer as on an idle one. They count 200,000 ground statements, where each combination of values a rule goes through counts even when it makes nothing, and the values of the ranges in the rules count before clingo starts, Milfoil's own checks of the rules included, and the reason says how many are whose, but a choice's copy without its bounds, which Milfoil makes to find the combinations that can arise, is charged to the choice, so a bounded choice holds as many values as one without, while ranges in one term, as in `X = (1..1000,1..1000)`, go through every combination of their values and count so; 400,000 conflicts; 300,000,000 atoms across the models the search goes through, each model counting as many as there are atoms that could go either way, and more for a disjunction, below; and 4,000,000 atoms read, from the answers the searches end on and, with each distinct term in them once, to check their numbers. Atoms are put in that order at a cost no more than their text, which is counted, where clingo's own comparison of deep atoms would cost the square of their depth. A loop through `not` that an unknown's condition depends on costs more: the rules beneath the conditions are grounded once more as written, under a count of their own that counts each combination of values they go through as the search does, to read where the loop goes round, and its rule is copied once for each atom of the loop it reads other than plainly, and twice more as written, each copy counted. So `p(X) :- n(X), not q1(X), not q2(X), not q3(X), not q4(X).` with `q1(X) :- p(X), s(X).` and so on to `q4`, where `s(X)` can go either way, over `n(1..15001)`, grows past 200,000 and is stopped, though without these copies it grounds in 120,012 statements. clingo writes out each choice of values written with `;` before it grounds anything, a copy of its rule, or of its element, for each value, so what it writes is counted before it starts: 5,000,000 parts of rules, Milfoil's own checks of them included, with those of the statement that holds the most counted twice, for one statement written out takes clingo more memory than as many parts spread over many. 80 rules of ten such choices each, 3.6 million parts, answer, and so do 15 in one rule's body, 32,768 rules, while 16, which took 1.2 GB, stop, and so does one rule of nine choices of three values and one of four, 3.5 million parts, which took about 1 GB. A rule that reads what it makes, as `ok :- not ok, sick(anna), p0(0;1), …` does, clingo grounds again with each other copy of it, so its copies count about their square more: ten such choices answer, and eleven, which took 1 GB in 17 seconds, stop. Milfoil writes out no more than 64 copies of such a rule for its own checks; past that, clingo writes them out itself, as they are counted, and the loop is a choice of what its rule makes in every combination. Conditional literals in a body cost clingo far more than they look: its work to ground them grows with the square of how many the rules hold and with the cube of how many one rule holds, and Milfoil's check of what a rule reads repeats the rest of the rule for each of them. So they count 5,000,000 steps, the square of how many the rules hold and a hundredth of the cube of each rule's, about 2 seconds of clingo's work: a rule of 47 conditional literals that read facts answers, and one of 55, which took 4.1 seconds, stops, as does a condition such as `q(X) : r(X), p0(0;1), …, p9(0;1)`, which clingo writes out as 1,024 and which took 11.5 seconds. clasp writes a disjunction out as a rule for each of its atoms, which reads every other one, so 5,000 atoms in one took 1 GB. Those readings count 16,500,000, about 800 MB, so `p(X) : r(X) :- go.` over 4,000 values of `r` answers an ask about `go`, and each model the search goes through counts one atom more for every 20 of them, so `p(X) : X = 1..1400` answers and `p(X) : X = 1..2000` stops, where a choice of one, `1 { p(X) : X = 1..2000 } 1`, holds the same at the cost of its atoms alone. A disjunction that makes what it reads, as `p(X) : r(X) :- go.` with `go :- p(X).` does, costs clasp more again, for it checks each answer for a smaller one: its readings count 7 times over, so over 1,000 values it answers, and over 2,000, which took 24 seconds, it stops. A rule that builds a new value at each step of its own recursion and reads under `not` what depends on it, as `n(X+1) :- n(X), not done(X).` with `done(X) :- n(X), X >= 3.` does, never finishes grounding in clingo, however soon the `not` would stop it: it passes the 200,000 statements, and the reason says to bound the steps in the rule itself. Where each variable of the new value stands in an atom no rule makes as well, as `X` does in `n(X+1) :- n(X), m(X), not done(X).` over the facts `m(0..5)`, the steps stop with those values, so the reason names the ranges instead. Past 1 GB of memory or 120 seconds of computing the process is stopped, and the check returns an error instead of a partial answer. If clingo itself crashes, the error says so and names the signal: terms nested very deep can do it, wherever clingo goes through one. A process that sleeps for 300 seconds without computing anything, which only a fault could cause, is stopped too. A process that waits for the computer or the disk is never stopped for it, however long a busy computer keeps it waiting, unless it gets no time on the computer at all for an hour. An answer longer than 16 MB is a limit reached too, counted as each atom is first written out and as each new answer lists them, so it is reached before the answer is built. Milfoil reads no more than that from the process, and only the last 4 KB of what it says went wrong, of which it shows at most 600 characters. `details.search` gives what the job spent. `ground` and `named` come from grounding, the same on every platform. `conflicts` and `models` follow clasp's search, which each platform's build of clingo may take its own way, and with it whether a search close to a limit finishes. Only a local desk and the command line run it.

On the desk, a small square for each combination sits under the count of cases in clingo's sentence, and its [living form](../milfoil/web/solvers/README.md) gives each unknown a switch. The page looks up each combination's answer in `details.shows` and never works one out. Each combination there names the unknowns whose condition holds in every case of it, as the rules have it. A pull of the claim's thread names unknowns by their atoms, each `true` or `false`, or a fact nobody stated as `true`. For a world that was never worked out, the form says so and shows no other answer.

## Ask what caused it

`pyagrum` answers from a drawing of what can influence what. Name the `things` and their states, draw the `arrows` as
`"cause -> effect"`, and name any cause nobody measured under `hidden`. Give `counts` of every combination, or `chances`
of each thing given its causes. Then ask one question:

| Question | What it works out |
| --- | --- |
| `effect` | The plain comparison, and the fair one with the right things held equal. It says what to hold equal and what never to, or that these numbers cannot say, and what would let them. Margins come from redrawing the counts 1,000 times. |
| `diagnose` | How likely each cause is, which check to do first for what it costs, which check is worth nothing because no answer would change what you do, and how much a fix that fails would have to cost for another check to come first. |
| `wait` | Whether to act now or wait, period by period, and how far each number would have to move to change that. |

[Smoking](../examples/milfoil/smoking.json) asks about 1,314 women in Whickham. Plainly, smokers died less often. At
equal age they died more often, and without their ages the counts cannot say. The binding takes no files and no code.
pyAgrum runs in a process of its own with its memory watched, and every table goes through pyAgrum's own check. Only a
local desk and the command line run it.

The arrows are a belief. One forgotten common cause can make a wrong answer look solid, so the desk shows the drawing
for the reader to correct. `details.leans_on` names what the answer takes for granted and where in the binding to change it.

A hidden cause of just the two things compared may give a `strength` for everything not drawn, as two numbers and never
one: `common`, at most how many times as common it is in one group as in the other, either way round, and `changes`, at
most how many times it changes the chance of the outcome. Both hold within each group of what the answer holds equal,
such as each age. One number would hide two separate assumptions, so it is refused. The answer then bounds the ratio of
the two chances and states both numbers as given, and what was held equal, for the reader to judge each. With something
held equal, the bound is wider than with nothing: the cause can lean one way in one group and the other way in another.
An answer worked out by a longer formula, neither holding things equal nor going through something, is not bounded by a
strength at all, and stays undecided. Where nothing leads from x to y, none is needed: doing x cannot change y, whatever
influences both.

## Ask what the others will do

`openspiel` answers "What will the others do?" when several sides each choose, and what each ending is worth to each side is a number in one unit. `game` is the tree in Gambit's text format, which OpenSpiel shares: who moves when, who knows what (an information set) and what each ending pays. `table` is for moves made at the same time: list every combination, or give each move a number and one formula for each side. `numbers` names every number the answer rests on and where it came from (`person`, `source` or `usual`), and optionally how low or high it could plausibly be and a remark in `note`. `assume` takes a side's play as known instead of working it out. Milfoil checks the game itself before anything runs, because OpenSpiel reads some mistakes without a word. Write numbers with the digits 0 to 9, at most 30 in a row, with `.digits` or `/digits` and an exponent of at most two digits, such as `2.4`, `1/3` or `2.5e3`, inside formulas too; a number of more than 15 digits goes in as text, `"350.00000000000000001"`, as JSON keeps no more. Before it works anything out, Milfoil counts the steps of arithmetic that every ending takes for every set of numbers, and refuses more than 2,000,000. It also refuses chances and payoffs that need more than 3,000 digits after the point to count exactly, with the chances along each path multiplied. Everything it then does is paid for from one purse, the game and the ends of its ranges together: learning, round by round, and its measure of what is left to gain; counting, the search for ways to settle and the answers to your plans; every operation on exact numbers, dearer from 10 digits on. Each kind of work is weighed at the most it was measured to cost, and paid for before it is done, so the purse holds what its ticks come to at the rates measured on a busy computer, about 33 to 38 seconds of work; the dearest game built to test it spent nearly all of it, in 33 seconds. A large game, or one whose numbers are long, is learned and counted less far, never longer; places under a chance of 0 are left out of learning; and where the purse runs out the answer says that counting stopped, or that it was not done.

```json
{"me": "me", "unit": "euros", "game": "EFG 2 R \"offer\" { \"me\" \"buyer\" } \"\"\np \"\" 1 1 \"offers\" { \"high\" \"low\" } 0\np \"\" 2 1 \"hears high\" { \"accept\" \"refuse\" } 0\nt \"\" 1 \"\" { 8 2 }\nt \"\" 2 \"\" { 0 0 }\np \"\" 2 2 \"hears low\" { \"accept\" \"refuse\" } 0\nt \"\" 3 \"\" { 5 5 }\nt \"\" 4 \"\" { 0 0 }\n"}
```

OpenSpiel's CFR+ learns how every side plays against the others. Counting with exact fractions then checks that nobody gains by changing alone, and looks for every other way to settle where the game is small enough: through every mix for two sides, and where at most two of more sides mix. A side with a move that pays it more than any other whatever the others do, strictly, makes it in every way to settle; where all but one or two of the sides that choose have one, counting goes through every mix of the rest. `details.says` says how far it looked. A claim is `supported` or a `counterexample` only where counting went through every way to settle, as given and at both ends of every range. Otherwise it says what holds in every way found, and the claim stays `inconclusive`. Where the game settles in several ways, these numbers alone do not say which. If learning leaves a side more than a sliver to gain by changing, there is no answer to show, and it says so. For games of perfect information it also names a way that rests on a threat a side would not carry out. Places that play comes to less than once in 10,000 times go unnamed; where a side gets a choice only that rarely, it says how rarely, and never only where it never does. Each number with a low and a high is solved again at both ends, from the game's own count: only what the number changes is worked out again. Learning runs for a fixed number of rounds, so a repeat gives the same answer, and every number in the evidence is counted exactly or rounded to six digits. It runs in a process of its own, stopped after 240 seconds of computing or 2 GB of memory, and only on a local desk or the command line. It takes for granted that every side knows what it wants, plays well, and that each ending is worth a number to each. When only an order of wishes is known, `clingo` is the better pick.

## Ask why it keeps happening

`aeon` takes arrows in place of a formula: this pushes that up (`->`) or holds it down (`-|`). It tries every way the arrows could combine that fits their signs, from every start, and with each thing held on and held off for good. It brings back the loops that keep the trouble going, and the one lasting change that ends it from anywhere, in how many of the ways. Where no one change works in every way it says so. It names the best two held together where they end it in more ways than any one change, and says how many other pairs do as well; a pair never holds an outside fact as the story gives it. A count such as 12 of 16 counts ways the arrows could combine. It is never a chance.

```json
"parameters": {
  "arrows": [
    {"arrow": "left_out -> pushing", "basis": "told", "source": "When I feel left out I push for a talk"},
    {"arrow": "pushing -> criticised", "basis": "told", "source": "When I push, she feels criticised"},
    {"arrow": "criticised -> shut_down", "basis": "told", "source": "When she feels criticised she shuts down"},
    {"arrow": "shut_down -> left_out", "basis": "told", "source": "When she shuts down I feel left out"},
    {"arrow": "long_hours -> shut_down", "basis": "told", "source": "Long hours at work make her shut down sooner"},
    {"arrow": "evenings_together -| left_out", "basis": "told", "source": "Our evenings together help"},
    {"arrow": "pushing -| evenings_together", "basis": "told", "source": "There are no evenings together while I push"},
    {"arrow": "shut_down -| evenings_together", "basis": "told", "source": "There are no evenings together while she is shut down"}
  ],
  "outside": {"long_hours": "open"},
  "trouble": {"called": "the fight", "when": {"pushing": true, "shut_down": true}},
  "calm": {"called": "calm", "when": {"pushing": false, "shut_down": false}}
}
```

| Field | Contract |
| --- | --- |
| `arrows` | 1 to 40 of `{"arrow", "basis", "source"}`. Write `a ->? b` when the arrow may not matter at all. `basis` is `told`, `read` or `usual`. Add `"alone": true` when the story says this arrow on its own starts its target (`->`) or stops it (`-|`), or `"needed": true` (`->` only) when the target can be on only while this is on. |
| `rules` | Optional. A thing's rule when someone said how its arrows combine: `all`, `any` or a rule over its own arrows with `!`, `&`, `|` and brackets, with `basis` and `source`. Then no arrow into that thing is marked `?`, `alone` or `needed`, as the rule already says how they combine. Without one, every rule that fits the arrows is tried. |
| `outside` | Every thing no arrow points into: `"open"`, which tries on and off, or `{"is": true or false, "basis", "source"}`. |
| `trouble`, `calm` | `{"called": "a few of the reader's words", "when": {thing: true or false}}`. Calm differs from the trouble on at least one thing. The statement is "the fight keeps going", with the trouble's own words. |

It is `supported` when the trouble can keep going in every way, `counterexample` in none, and `inconclusive` in some. Each thing is on or off, and one thing changes at a time, in any order. Milfoil writes the AEON text itself from the checked arrows, so nothing in the binding reaches AEON as text. Up to 14 things, 4 arrows into a thing whose rule is left open, and 1,048,576 ways are taken. Up to 40 loops are listed, the main one first and then those through the trouble. The search for loops stops after 200,000 steps, and the answer then says so. AEON runs in a process of its own that may work through 120 million symbolic nodes for the single changes, and 120 million more each for two held together and for the drawings with an arrow left out, with no set above 250,000. After 120 seconds of computing or 2 GB of memory it is stopped, and the check returns an error that says what to draw differently. One that is blocked for 120 seconds, neither computing nor waiting to, is taken to be stuck and stopped too. Nothing that stops it ever changes an answer. Only a local desk and the command line run it.

## Choose a backend

| Name | What it checks | Binding or example |
| --- | --- | --- |
| `sympy`, `simpy` | A [shared model](#share-one-model) only | [Shift](../examples/milfoil/shift.json) |
| `interval` | Exact arithmetic enclosure over a closed box | [Tank](../examples/milfoil/tank.json). Use `box`, `expression`, `target` and optional `integer_variables`. Each binary node is `[operator, left, right]` with `+`, `-` or `*`. Maximum 63 nodes. |
| `z3` | A shared model, or whether an affine target follows from affine assumptions | [Range](../examples/milfoil/information-routing.json). Declare `int` or `real` variables and comparisons with `coefficients`, `op` and `rhs`. Use `<`, `<=`, `==`, `!=`, `>=` or `>`. |
| `information` | Finite discrete entropy implications using Shannon inequalities | [Two implications](../examples/milfoil/information.json). Up to six variables. An abstract entropy vector may have no realizing distribution. |
| `lean` | A named theorem against a supplied proposition and allowed axioms | [Standalone](../examples/milfoil/spring.json) or [Mathlib project](../examples/equations/information-proofs.json). Supply certificate, theorem and proposition. Select standalone mode or a Lake project. |
| `scipy` | A shared model, a plan written as [code beside it](#add-code-to-the-model), or an undamped oscillator trajectory at one parameter point | [Spring](../examples/milfoil/spring.json). Supply mass, stiffness, time, initial displacement, expected displacement and absolute tolerance. |
| `calculix` | Simulation readouts and mesh convergence | [Pressure](../examples/calculix/pressure.json). Supply a model, protocol and at least two meshes using trusted decks or deck files. |
| `pymc` | A shared model, a seeded spring prior prediction or a fitted posterior reference | [Spring](../examples/milfoil/spring.json) or [eight schools](../examples/milfoil/posteriordb-eight-schools.json). Keep diagnostics and comparison tolerances. |
| `coolprop` | A property at a supplied thermodynamic state | [Water](../examples/equations/coolprop-water.json). Use a canonical fluid, two distinct state properties, output code and target interval in SI units. |
| `clingo` | What follows from facts and rules in every case of the declared unknowns, and the fewest to give up where none fits | The [binding above](#ask-what-follows-from-rules). Local only. |
| `pyagrum` | What caused it, what is wrong, or whether to wait, from a drawing of what can influence what | [Smoking](../examples/milfoil/smoking.json). See [Ask what caused it](#ask-what-caused-it). Local only. |
| `openspiel` | Where a game settles once every side has answered the others: how often each side makes each move, what you get, how much anyone could still gain by changing, the other ways it could settle, and what the others do back to each move of yours | A binding of its own. Write `game` in Gambit's text format, or `table` for moves made at the same time, with `me` and the `numbers` it rests on. See [Ask what the others will do](#ask-what-the-others-will-do). Local only. |
| `aeon` | What keeps a trouble going and which one lasting change ends it, over every way the arrows could combine | [Ask why it keeps happening](#ask-why-it-keeps-happening). Supply arrows, the outside facts, the trouble and calm. Local only. |

For rational inputs use JSON integers or exact strings such as `"0.1"` and `"1/3"`. For a point use equal endpoints. Reusing the same variable in an interval expression can widen an enclosure. An enclosure that extends past the target needs a verified witness before it can disprove the claim.

The CLI resolves relative certificate, project and deck paths against the plan's directory. Use only trusted inputs for native tools. Preserve the plan with its referenced files. The output omits the parameter bindings.

## Add a solver

Each solver is one module in `formalgen/solvers` that defines `CARD`. Milfoil finds it there, and nothing else lists solvers. Helpers of its own, such as the code that runs in its engine's own process, go beside it in a module whose name starts with `_`. The card holds its name, its kind of evidence, its place in every list, the question people pick it by, what it always does and cannot do, and the function that reads the shared model or its own binding. It also holds what the agent is told: the binding and a guide to using it well, wherever it runs, and any code it takes beside the model, with its format and when to write it, only where that code runs. A solver may draw a [living form](../milfoil/web/solvers/README.md) beside its sentence on the desk.

Beside its code a solver may take input in a plain shape of its own, with `Code.plain`: the field it sits in, its format, and a function that parses it and names the quantities it uses. That input is parsed against its shape and never evaluated, so every desk takes it, a hosted one too, and `bindings.fuller` gives its format wherever the solver runs. The format for code comes after it only where code runs. It is worked out like code: in a process of its own, with memory watched from outside, and read back in the same way.

## Read the result

Look under `profiles[question]` for the claim ID. Each profile returns the claim metadata, an ordered `evidence` array and, when requested, an investigation trace. Each evidence row has `solver`, `claim_id`, `kind`, `status`, `details`, `limitations` and an optional counterexample value.

| Status | Interpretation and next step |
| --- | --- |
| `supported` | The encoded check succeeded within its stated scope. Check the encoding against the original question. |
| `counterexample` | The solver found a violating case. Inspect the witness and replay its inputs. |
| `inconclusive` | The check cannot decide. Inspect the reason, assumptions or tolerance. |
| `unavailable` | A dependency or required resource is missing. Check the [installation](install.md). |
| `error` | A binding or execution failed. Inspect the details before retrying. Where `details.fault` names an exception, Milfoil itself failed on a request it accepted, and no correction to the binding mends it. |
| `skipped` | A prerequisite failed or a binding was omitted. Inspect earlier evidence. |

A failed prerequisite does not erase earlier evidence. Keep conflicting results visible. Different solvers can cover different domains, as in the spring example where the Lean theorem uses integer millimetres and the interval calculation covers continuous extensions.
