"""Works out one question with pyAgrum in a process of its own: what caused it, what is it, or act now or wait.

The job comes in as JSON on standard input, already checked by `formalgen/solvers/pyagrum.py`. The answer leaves as JSON
on standard output. Nothing in the job is code: it holds names, labels and numbers only. Limits count things, states,
table cells, redraws, paths and halvings, never seconds, so a repeat gives the same answer. Importing this file loads only
the standard library, so a desk can import its package without pyAgrum.

For what one thing does to another, pyAgrum's do-calculus finds from the drawing alone whether the answer can be known
and by which formula. The formula is then worked out on the chances as seen: the counts themselves, never a network
that would wipe out what a hidden cause leaves in them.
"""

from copy import deepcopy
from itertools import combinations, product
import json
import math
import sys


SEED = 2027
REDRAWS = 1000  # pyAgrum's calculation is exact. Redrawing the counts this many times gives it margins.
DRAWS = 4_000_000_000  # Words drawn for all the redraws, at most. A million people, the most counted, need about a quarter.
DIGITS = 12  # Significant digits kept of each number pyAgrum's compiled code or the maths library gives back.
HALVINGS = 40  # To find where advice flips.
PATHS = 400  # Paths followed between a cause and its effect, at most.
STEPS = 200_000  # Steps taken while following paths through the drawing, at most.
CLOSE = 1e-9  # Two costs closer than this, relative to their size, are a tie.
UNSEEN = 60  # Groups nobody was counted in, tried one by one, at most.
FIX, COST = "the fix", "the cost"  # Their names hold a space, which no thing's name can, so they never meet one.


class Problem(Exception):
    """Something the question itself cannot give, said so that it can be put right."""


def _label(name):
    return name.replace("_", " ")


def _same(value):
    """A number as pyAgrum's compiled code or the platform's maths library gives it, cut at once to DIGITS significant digits.

    Their last bits can differ from one computer to another: a compiler may fuse a multiplication and an addition into one
    step, and each platform rounds its logarithms and powers in its own way. Cut here, before anything else reads them,
    such differences can reach the evidence only through a number that falls within a last bit of where its rounding
    turns. The sentence and the form need far fewer digits, and what is worked out here in plain arithmetic, from numbers
    that are the same everywhere, comes out the same everywhere. For the same reason no choice is left to pyAgrum: between
    two fixes or two moves that cost the same, its pick could turn on a last bit. Each is chosen here from the cut numbers,
    and of two that cost the same, the first fix by name and the sooner move.
    """
    return float(f"{float(value):.{DIGITS}g}") + 0.0


# ---------------------------------------------------------------- the drawing and the chances as seen

class Drawing:
    """What can influence what. Things come sorted by name, so the order of keys in a file never changes an answer."""

    def __init__(self, job, cut=None):
        self.job = job
        self.things = job["things"]
        self.names = list(self.things)
        self.arrows = [tuple(arrow) for arrow in job["arrows"] if tuple(arrow) != cut]
        self.hidden = job["hidden"]
        self.parents = {name: sorted(a for a, b in self.arrows if b == name) for name in self.things}
        self.counted = job["counted"]
        self.order, todo = [], sorted(name for name in self.things if not self.parents[name])
        while todo:  # Causes before what they influence, ties by name.
            name = todo.pop(0)
            self.order.append(name)
            todo = sorted(todo + [b for a, b in self.arrows if a == name and all(p in self.order for p in self.parents[b])])

    def edges(self):
        """Every arrow, those from hidden causes included."""
        return self.arrows + [(name, child) for name, spec in sorted(self.hidden.items()) for child in spec["affects"]]

    def latent(self, measured=()):
        """Hidden causes that stay unknown. One given a strength is bounded afterwards, so it is left out here."""
        return [(name, list(spec["affects"])) for name, spec in sorted(self.hidden.items())
                if spec["strength"] is None and name not in measured]

    def size(self, name):
        return len(self.things[name])


def _expand(values, axes, names):
    """An array over some things, laid out to combine with one over all of them."""
    import numpy as np

    present = [name for name in names if name in axes]
    values = np.transpose(values, [axes.index(name) for name in present])
    return values.reshape([values.shape[present.index(name)] if name in axes else 1 for name in names])


def _marginal(joint, names, keep):
    """The chances of the things in keep, in that order, with everything else added up."""
    import numpy as np

    summed = joint.sum(axis=tuple(i for i, name in enumerate(names) if name not in keep))
    present = [name for name in names if name in keep]
    return np.transpose(summed, [present.index(name) for name in keep]) if keep else summed


def _joint(drawing, counts):
    """The chance of every combination of all things: the counts as seen, then each stated thing given its causes."""
    import numpy as np

    joint = np.ones([drawing.size(name) for name in drawing.names])
    if drawing.counted:
        seen = np.asarray(counts, float).reshape([drawing.size(name) for name in drawing.counted])
        joint = joint * _expand(seen / seen.sum(), drawing.counted, drawing.names)
    for name in drawing.order:  # A stated thing never causes a counted one, so this is a chance of every combination.
        if name not in drawing.counted:
            parents = drawing.parents[name]
            table = np.asarray(drawing.job["stated"][name], float).reshape([drawing.size(p) for p in parents] + [drawing.size(name)])
            joint = joint * _expand(table, parents + [name], drawing.names)
    return joint


def _conditional(joint, names, name, given):
    """The chances of one thing in each group of others, even where nobody was, and the groups where nobody was."""
    import numpy as np

    within = _marginal(joint, names, list(given) + [name])
    total = within.sum(axis=-1, keepdims=True)
    table = np.where(total > 0, within / np.where(total > 0, total, 1), 1 / within.shape[-1])
    return table, [tuple(int(i) for i in row) for row in np.argwhere(total[..., 0] == 0)]


def _tables(drawing, joint):
    """Each thing's chances given its drawn causes, from the chances as seen, and the rows nobody was counted in."""
    tables, unseen = {}, []
    for name in drawing.names:
        tables[name], rows = _conditional(joint, drawing.names, name, drawing.parents[name])
        unseen += [(name, row) for row in rows] if name in drawing.counted else []
    return tables, unseen


def _fill(target, drawing, name, table):
    parents = drawing.parents[name]
    for row in product(*(range(drawing.size(parent)) for parent in parents)):
        target[{parent: drawing.things[parent][i] for parent, i in zip(parents, row)}] = [float(v) for v in table[row]]


def _network(drawing, tables):
    """The Bayesian network, after pyAgrum's own check of every table. Without that check it takes rows adding up to 1.2."""
    import pyagrum as gum

    bn = gum.BayesNet("question")
    for name, states in drawing.things.items():
        bn.add(gum.LabelizedVariable(name, "", list(states)))
    for arrow in drawing.arrows:
        bn.addArc(*arrow)
    for name, table in tables.items():
        _fill(bn.cpt(name), drawing, name, table)
    if problems := bn.check():
        raise Problem("pyAgrum's own check of the tables found: " + "; ".join(problems))
    return bn


def _causal(bn, drawing, measured=()):
    import pyagrum as gum

    latent = drawing.latent(measured)
    # Keep every drawn arrow. By default pyAgrum drops an arrow between two things that share a hidden cause.
    return gum.CausalModel(bn, latent, True) if latent else gum.CausalModel(bn)


def _inference(bn, evidence=None):
    import pyagrum as gum

    ie = gum.LazyPropagation(bn)
    if evidence:
        ie.setEvidence(evidence)
    ie.makeInference()
    return ie


# ---------------------------------------------------------------- the paths between a cause and its effect

def _below(edges, start):
    found, todo = set(), [start]
    while todo:
        node = todo.pop()
        for a, b in edges:
            if a == node and b not in found:
                found.add(b)
                todo.append(b)
    return found


def _paths(edges, x, y, held=()):
    """Every path between x and y that still links them once `held` is held equal, and whether it is x's own doing."""
    near = {}
    for a, b in edges:
        near.setdefault(a, []).append((b, 1))
        near.setdefault(b, []).append((a, -1))
    below = {node: _below(edges, node) for node in near}
    held, found, steps = set(held), [], [0]

    def walk(node, path, ways):
        steps[0] += 1
        if len(found) >= PATHS or steps[0] > STEPS:
            return
        if node == y:
            for i in range(1, len(path) - 1):
                meet = ways[i - 1] == 1 and ways[i] == -1  # Both arrows point into it.
                if meet and not ({path[i]} | below[path[i]]) & held or not meet and path[i] in held:
                    return
            found.append(dict(path=path, causal=all(way == 1 for way in ways)))
            return
        for nxt, way in sorted(near.get(node, [])):
            if nxt not in path:
                walk(nxt, path + [nxt], ways + [way])

    walk(x, [x], [])
    return found


def _threads(edges, x, y, held=()):
    """The arrows on paths that still link x and y: 'causal' where they carry what x does, 'link' where only a link."""
    taut = {}
    for path in _paths(edges, x, y, held):
        for a, b in zip(path["path"], path["path"][1:]):
            arrow = (a, b) if (a, b) in edges else (b, a)
            taut[arrow] = "causal" if path["causal"] or taut.get(arrow) == "causal" else "link"
    return [[a, b, kind] for (a, b), kind in sorted(taut.items())]


# ---------------------------------------------------------------- pyAgrum's formula, worked out on the chances as seen

def _to(values, have, names):
    import numpy as np

    present = [name for name in names if name in have]
    values = np.transpose(values, [have.index(name) for name in present])
    return values.reshape([values.shape[present.index(name)] if name in have else 1 for name in names])


def _term(tree, joint, names, fill):
    """One step of the formula. A chance within a group nobody was in is unknown, unless fill says what to take there."""
    import numpy as np

    op = tree["op"]
    if op == "P":
        wanted, knowing = list(tree["vars"]), list(tree.get("knowing") or [])
        within = _marginal(joint, names, knowing + wanted)
        if not knowing:
            return wanted, within
        total = within.sum(axis=tuple(range(len(knowing), within.ndim)), keepdims=True)
        values = np.where(total > 0, within / np.where(total > 0, total, 1), np.nan)
        for group in np.argwhere(total.reshape(total.shape[:len(knowing)]) == 0):
            key = (tuple(wanted), tuple(knowing), tuple(int(i) for i in group))
            if fill is not None:
                hot = np.zeros(within.shape[len(knowing):])
                hot.flat[fill.get(key, fill.get("*", 0)) % hot.size] = 1
                values[tuple(group)] = hot
        return knowing + wanted, values
    if op == "sum":
        have, values = _term(tree["term"], joint, names, fill)
        if tree["var"] not in have:
            raise Problem(f"pyAgrum's formula adds up over {tree['var']}, which its step does not hold")
        i = have.index(tree["var"])
        return have[:i] + have[i + 1:], values.sum(axis=i)
    if op in ("*", "/", "+", "-"):
        (one, a), (two, b) = _term(tree["op1"], joint, names, fill), _term(tree["op2"], joint, names, fill)
        have = one + [name for name in two if name not in one]
        a, b = _to(a, one, have), _to(b, two, have)
        if op == "*":  # Nothing times an unknown is still nothing: a group nobody can be in does not count.
            return have, np.where((a == 0) | (b == 0), 0.0, a * b)
        if op == "/":
            return have, np.where(b != 0, a / np.where(b != 0, b, 1), np.nan)
        return have, a + b if op == "+" else a - b
    raise Problem(f"pyAgrum's formula holds a step this engine cannot read: {op}")


def _formula(tree, joint, drawing, x, y, outcome, states, fill=None, spread=None):
    """P(outcome | do(x = state)) for each state, None where the counts cannot say.

    Some formulas keep a thing they must not depend on, such as z in w -> z -> x -> y with w sharing hidden causes with
    x and with y. Chances that fit the drawing give the same answer at each of its states. Counts fit it only roughly, so
    the answer is the average over its states, weighed by how common each is, and spread gets the lowest and highest.
    """
    import numpy as np

    have, values = _term(tree, joint, drawing.names, fill)
    extra = [name for name in have if name not in (x, y)]
    weights = np.asarray(_marginal(joint, drawing.names, extra), float) if extra else None
    found = {}
    for state in states:
        index = tuple(drawing.things[name].index(outcome if name == y else state) if name in (x, y) else slice(None) for name in have)
        chosen = np.asarray(values[index], float)
        known = ~np.isnan(chosen)
        if not known.any():
            found[state] = None
            continue
        if extra:
            weight = np.where(known, weights, 0.0)
            weight = weight if weight.sum() > 0 else known.astype(float)
            found[state] = float((np.where(known, chosen, 0.0) * weight).sum() / weight.sum())
        else:
            found[state] = float(chosen)
        if spread is not None:
            spread[state] = [float(chosen[known].min()), float(chosen[known].max())]
    return found


def _unknowns(tree, joint, drawing):
    """Every group nobody was counted in that some chance in the formula is taken within."""
    found = []

    def walk(node):
        if node["op"] == "P" and node.get("knowing"):
            import numpy as np

            wanted, knowing = list(node["vars"]), list(node["knowing"])
            total = _marginal(joint, drawing.names, knowing)
            for group in np.argwhere(np.asarray(total).reshape([drawing.size(n) for n in knowing]) == 0):
                key = (tuple(wanted), tuple(knowing), tuple(int(i) for i in group))
                if key not in found:
                    found.append(key)
        for child in ("term", "op1", "op2"):
            if child in node:
                walk(node[child])

    walk(tree)
    return found


def _unseen(tree, joint, drawing, x, y, outcome, states):
    """The groups nobody was counted in whose outcome would change the fair comparison. Where one does, it cannot be known."""
    keys = _unknowns(tree, joint, drawing)
    base = _formula(tree, joint, drawing, x, y, outcome, states, {"*": 0})
    found = []
    for key in keys[:UNSEEN]:
        wanted, knowing, group = key
        size = math.prod(drawing.size(name) for name in wanted)
        if any(_formula(tree, joint, drawing, x, y, outcome, states, {"*": 0, key: k}) != base for k in range(1, size)):
            found.append(dict(thing=wanted[0], given={name: drawing.things[name][i] for name, i in zip(knowing, group)}))
    return found or [dict(thing=None, given={})]


# ---------------------------------------------------------------- the effect of one thing on another

def _plain(joint, drawing, x, y, outcome, states):
    """Just comparing: the share with the outcome among those seen in each state. None where nobody was."""
    within = _marginal(joint, drawing.names, [x, y])
    found = {}
    for state in states:
        row = within[drawing.things[x].index(state)]
        found[state] = float(row[drawing.things[y].index(outcome)] / row.sum()) if row.sum() > 0 else None
    return found


def _way(cm, x, y, impact):
    """How it can be known: by holding something equal, by going through something, or by a longer calculation."""
    back = cm.backDoor(x, y)
    if back is not None:
        return dict(way="hold", hold=sorted(cm.namesFromIds(back)))
    front = cm.frontDoor(x, y)
    if front is not None:
        return dict(way="through", through=sorted(cm.namesFromIds(front)))
    return dict(way="formula" if impact.isIdentified() else "cannot")


def _choices(cm, drawing, x, y, hold):
    """Every smallest set that may be held equal, and what must not be held equal, with the reason."""
    import pyagrum as gum

    dag, at = cm.causalDAG(), cm.idFromName
    hidden = {at(name) for name in cm.latentVariablesNames()}
    sets = sorted(sorted(cm.namesFromIds(found)) for found in gum.DoorCriteria.enumerateBackdoorSets(
        dag, at(x), at(y), excluded_nodes=hidden, only_minimal=True))
    after, never = _below(drawing.edges(), x), []
    for name in drawing.things:
        if hold is None or name in (x, y, *hold):
            continue
        if not gum.DoorCriteria.satisfiesBackdoorCriterion(dag, at(x), at(y), [at(n) for n in (*hold, name)]):
            never.append(dict(name=name, why="caused" if name in after else "opens"))
    return sets[:12], never


def _knowable(drawing, x, y):
    """Which hidden causes, if measured, would let the numbers answer: one at a time, then two."""
    import pyagrum as gum

    names = [name for name, _ in drawing.latent()]
    for size in (1, 2):
        found = []
        for chosen in combinations(names, size):
            bn = gum.BayesNet("measured")
            for name, states in drawing.things.items():
                bn.add(gum.LabelizedVariable(name, "", list(states)))
            for name in chosen:
                bn.add(gum.LabelizedVariable(name, "", ["low", "high"]))
            for a, b in drawing.arrows + [(name, child) for name in chosen for child in drawing.hidden[name]["affects"]]:
                bn.addArc(a, b)
            for name in bn.names():  # Whether it can be known depends on the arrows only, so any chances will do.
                bn.cpt(name).fillWith(1).normalizeAsCPT()
            if gum.CausalImpact(_causal(bn, drawing, chosen), on={y}, doing={x}).isIdentified():
                found.append(list(chosen))
        if found:
            return found
    return []


def _ratio(p1, p0):
    return p1 / p0 if p0 > 0 else math.inf if p1 > 0 else 1.0


def tipping(ratio):
    """How strongly a cause nobody measured must be tied to both, as a ratio of chances, to explain a ratio away.

    VanderWeele and Ding, Annals of Internal Medicine 2017.
    """
    if not math.isfinite(ratio) or ratio <= 0:
        return None
    ratio = max(ratio, 1 / ratio)
    return ratio + math.sqrt(ratio * (ratio - 1))


def bounded(p1, p0, strength):
    """The fair difference once a cause nobody measured, this strongly tied to both, may push it either way.

    Ding and VanderWeele, Epidemiology 2016: the ratio of the two chances moves by at most s*s/(2s-1). The chance in the
    other state is kept as worked out.
    """
    factor, ratio = strength * strength / (2 * strength - 1), _ratio(p1, p0)
    if not math.isfinite(ratio):
        return None
    return [max(-p0, p0 * (ratio / factor - 1)), min(1 - p0, p0 * (ratio * factor - 1))]


def _model(drawing, joint):
    """pyAgrum's causal model of the drawing. Its tables come from the chances as seen; only its arrows decide the formula."""
    import pyagrum as gum

    cm = _causal(_network(drawing, _tables(drawing, joint)[0]), drawing)
    return cm, gum.CausalImpact(cm, on={drawing.job["question"]["on"]}, doing={drawing.job["question"]["of"]})


def effect(job, main=False):
    """Just comparing against the fair comparison, what to hold equal, and whether it can be known at all."""
    drawing, ask = Drawing(job), job["question"]
    x, y, outcome, states = ask["of"], ask["on"], ask["outcome"], [ask["doing"], ask["instead"]]
    joint = _joint(drawing, job["counts"])
    cm, impact = _model(drawing, joint)
    found = dict(plain=_plain(joint, drawing, x, y, outcome, states), fair=None, identified=impact.isIdentified(), unseen=[],
                 why=" ".join(impact.explanation().split()), **_way(cm, x, y, impact))
    if found["identified"]:
        found["tree"], found["formula"], spread = impact.toDict(), impact.toLatex(), {}
        fair = _formula(found["tree"], joint, drawing, x, y, outcome, states, spread=spread)
        found["spread"] = spread if any(high - low > 1e-9 for low, high in spread.values()) else None
        if None in fair.values():
            found["unseen"] = _unseen(found["tree"], joint, drawing, x, y, outcome, states)
        else:
            found["fair"] = fair
    else:
        found["knowable_if_measured"] = _knowable(drawing, x, y)
    if main:
        return found
    found["hold_sets"], found["never_hold"] = _choices(cm, drawing, x, y, found.get("hold")) if found["identified"] else ([], [])
    done = [edge for edge in drawing.edges() if edge[1] != x]  # As if everybody were put in a state: nothing decides x.
    found["threads"] = dict(seen=_threads(drawing.edges(), x, y), fair=_threads(done, x, y) if found["identified"] else None)
    return found


def effect_main(found, ask):
    """The number a claim is about, the fair difference as a share, None where it cannot be known, and no advice."""
    fair = found["fair"]
    return [None if fair is None else fair[ask["doing"]] - fair[ask["instead"]], None]


def _redraws(drawing, counts):
    """The counts drawn again, REDRAWS times, as the study itself might have come out: each time as many people as were
    counted, each drawn at random from all of them.

    Only whole numbers are used, so the draws are the same on every computer. Each draw is one word of the bit generator's
    own stream, which NumPy keeps the same everywhere and in every version: its top bits, as few as can name every person,
    and the next word where they name nobody. NumPy's multinomial would be quicker, but it draws through the platform's
    logarithms, so the same seed drew other counts on Linux than on a Mac. Every word is counted against DRAWS. People are
    lined up by the names of their states, so the same counts with their states written in another order are drawn the same.
    """
    import numpy as np

    shape = [drawing.size(name) for name in drawing.counted]
    sorts = [np.argsort(np.asarray(drawing.things[name]), kind="stable") for name in drawing.counted]
    cells = np.asarray(counts, np.int64).reshape(shape)[np.ix_(*sorts)].ravel()
    people = np.repeat(np.arange(cells.size), cells)  # Each person counted, as the cell they were counted in.
    total, words, used = people.size, np.random.PCG64(SEED), 0
    shift = np.uint64(64 - max(1, (total - 1).bit_length()))
    for _ in range(REDRAWS):
        drawn, need = [], total
        while need:
            if used + need > DRAWS:
                raise Problem(f"Drawing {total:,} people again {REDRAWS:,} times took more than {DRAWS:,} draws")
            top = words.random_raw(need) >> shift
            used += need
            drawn.append(top[top < total])
            need -= drawn[-1].size
        again = np.empty(shape, np.int64)
        again[np.ix_(*sorts)] = np.bincount(people[np.concatenate(drawn)], minlength=cells.size).reshape(shape)
        yield again.ravel()


def effect_redraws(job, found):
    """Margins: the same calculation on the counts drawn again and again, as the study itself might have come out."""
    import numpy as np

    drawing, ask = Drawing(job), job["question"]
    x, y, outcome, states = ask["of"], ask["on"], ask["outcome"], [ask["doing"], ask["instead"]]
    rows = dict(plain=[], fair=[], ratio=[])
    for counts in _redraws(drawing, job["counts"]):
        joint = _joint(drawing, counts)
        plain = _plain(joint, drawing, x, y, outcome, states)
        fair = _formula(found["tree"], joint, drawing, x, y, outcome, states) if found["fair"] else {}
        if None in plain.values() or None in fair.values():  # A group came out empty. As in the study, the draw is left out.
            continue
        rows["plain"].append(plain[states[0]] - plain[states[1]])
        if fair:
            rows["fair"].append(fair[states[0]] - fair[states[1]])
            rows["ratio"].append(_ratio(fair[states[0]], fair[states[1]]))
    margins = dict(used=len(rows["plain"]), tried=REDRAWS)
    for key, values in rows.items():
        values = np.asarray(values, float)
        values = values[np.isfinite(values)]
        if len(values):
            margins[key] = [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            margins[key + "_above"] = float((values > (1 if key == "ratio" else 0)).mean())
    return margins


def _held(joint, drawing, x, y, outcome, states, held):
    """Within each group of what is held equal, weighed by how common the group is overall. None where a group lacks a state."""
    import numpy as np

    within = _marginal(joint, drawing.names, list(held) + [x, y])
    weight = _marginal(joint, drawing.names, list(held))
    found = {}
    for state in states:
        part = within[..., drawing.things[x].index(state), :]
        total = part.sum(axis=-1)
        if np.any((weight > 0) & (total == 0)):
            found[state] = None
            continue
        share = np.where(total > 0, part[..., drawing.things[y].index(outcome)] / np.where(total > 0, total, 1), 0)
        found[state] = float((weight * share).sum())
    return found


def _cut(joint, drawing, a, b):
    """The chances as seen, once b no longer listens to a, and whether that needs a group nobody was seen in.

    b hears an independent copy of a, drawn as a is drawn overall, and keeps what it does with everything else before
    it (Janzing, Balduzzi, Grosse-Wentrup and Schoelkopf, Annals of Statistics 2013). What comes before b stays as seen,
    and what comes after it keeps what it does with everything before it.
    """
    import numpy as np

    names, order = drawing.names, drawing.order
    before = order[:order.index(b)]
    rest = [name for name in before if name != a]
    upto = _marginal(joint, names, before)
    table, _ = _conditional(joint, names, b, before)
    copy = _marginal(joint, names, [a])
    heard = (np.moveaxis(table, before.index(a), -1) * copy).sum(axis=-1)
    nobody = np.moveaxis(upto == 0, before.index(a), -1)
    unknown = bool(np.any(nobody & (np.expand_dims(_marginal(joint, names, rest), -1) > 0) & (copy > 0)))
    upto_b = _expand(upto, before, before + [b]) * _expand(heard, rest + [b], before + [b])
    keep = _marginal(joint, names, before + [b])
    after = order[order.index(b) + 1:]
    unknown = unknown or bool(after and np.any((upto_b > 0) & (keep == 0)))
    full = _expand(keep, before + [b], names)
    later = np.where(full > 0, joint / np.where(full > 0, full, 1), 1 / math.prod(drawing.size(n) for n in after))
    return _expand(upto_b, before + [b], names) * later, unknown


def effect_pulls(job, found):
    """What the drawing shows when the reader holds one thing equal or cuts one arrow, worked out here in advance."""
    import pyagrum as gum

    drawing, ask = Drawing(job), job["question"]
    x, y, outcome, states = ask["of"], ask["on"], ask["outcome"], [ask["doing"], ask["instead"]]
    joint = _joint(drawing, job["counts"])
    cm, _ = _model(drawing, joint)
    dag, at, pulls = cm.causalDAG(), cm.idFromName, []
    choices = [[name] for name in drawing.things if name not in (x, y)]
    if found.get("hold") and len(found["hold"]) > 1:
        choices.append(found["hold"])
    for held in choices:
        fair = found["identified"] and gum.DoorCriteria.satisfiesBackdoorCriterion(dag, at(x), at(y), [at(n) for n in held])
        pulls.append(dict(pull="hold", held=held, compare=_held(joint, drawing, x, y, outcome, states, held), fair=bool(fair),
                          threads=_threads(drawing.edges(), x, y, held)))
    for arrow in drawing.arrows:
        cut = Drawing(job, arrow)
        seen, unknown = _cut(joint, drawing, *arrow)
        if unknown:  # What b would do with a copy of a it was never seen with cannot be read from the counts.
            pulls.append(dict(pull="cut", arrow=list(arrow), compare=None, fair_compare=None, unseen=True,
                              threads=_threads(cut.edges(), x, y)))
            continue
        _, impact = _model(cut, seen)
        fair = _formula(impact.toDict(), seen, cut, x, y, outcome, states) if impact.isIdentified() else None
        pulls.append(dict(pull="cut", arrow=list(arrow), compare=_plain(seen, cut, x, y, outcome, states),
                          fair_compare=fair if fair and None not in fair.values() else None, threads=_threads(cut.edges(), x, y)))
    return pulls


# ---------------------------------------------------------------- what is wrong, and which check first

def _diagram(bn, drawing, ask, informed):
    """An influence diagram: every thing as chance, the fix as decision, and what each fix costs under each cause."""
    import pyagrum as gum

    d = gum.InfluenceDiagram()
    for name, states in drawing.things.items():
        d.addChanceNode(gum.LabelizedVariable(name, "", list(states)))
    for arrow in drawing.arrows:
        d.addArc(*arrow)
    for name in drawing.things:
        _fill(d.cpt(name), drawing, name, _table(bn, drawing, name))
    cause, fixes = ask["cause"], ask["fixes"]
    # Their names hold a space, which no thing's name can, so they never meet one.
    d.addDecisionNode(gum.LabelizedVariable(FIX, "", [fix["name"] for fix in fixes]))
    d.addUtilityNode(gum.LabelizedVariable(COST, "", ["cost"]))
    d.addArc(cause, COST)
    d.addArc(FIX, COST)
    for name in sorted(informed):
        d.addArc(name, FIX)
    for fix in fixes:
        for state, works in zip(drawing.things[cause], fix["works"]):
            d.utility(COST)[{cause: state, FIX: fix["name"]}] = -(fix["takes"] + (1 - works) * ask["if_it_fails"])
    return d


def _table(bn, drawing, name):
    import numpy as np

    parents = drawing.parents[name]
    table = np.zeros([len(drawing.things[p]) for p in parents] + [len(drawing.things[name])])
    for row in product(*(range(len(drawing.things[p])) for p in parents)):
        at = {p: drawing.things[p][i] for p, i in zip(parents, row)}
        table[row] = [float(bn.cpt(name)[{**at, name: s}]) for s in drawing.things[name]]
    return table


def _plan(bn, drawing, ask, seen, first=None):
    """The expected cost of putting it right: acting now, or after one check, with the fix after each answer.

    pyAgrum works out the cost. The fix is the one that costs least on average by the chances pyAgrum gives, and the first
    by name of two that cost the same.
    """
    import pyagrum as gum

    known = {name: state for name, state in seen.items() if isinstance(state, str)}  # Ruling a cause out is no answer.
    solver = gum.ShaferShenoyLIMIDInference(_diagram(bn, drawing, ask, {*known, *([first] if first else [])}))
    if seen:
        solver.setEvidence(seen)
    solver.makeInference()
    cost, cause = _same(-solver.MEU()["mean"]), ask["cause"]

    def chosen(evidence):
        belief = _belief(bn, drawing, cause, evidence)
        costs = [sum(belief[state] * (fix["takes"] + (1 - works) * ask["if_it_fails"]) for state, works in
                     zip(drawing.things[cause], fix["works"])) for fix in ask["fixes"]]
        return next(fix["name"] for fix, spent in zip(ask["fixes"], costs) if spent <= min(costs) or _tie(spent, min(costs)))

    if not first:
        return dict(cost=cost, fix=chosen(seen))
    chance = _inference(bn, seen).posterior(first)
    after = {a: chosen({**seen, first: a}) for a in drawing.things[first] if _same(chance[{first: a}]) > 0}
    return dict(cost=cost + ask["checks"][first], after=after)


def _belief(bn, drawing, cause, seen):
    found = _inference(bn, seen).posterior(cause)
    return {state: _same(found[{cause: state}]) for state in drawing.things[cause]}


def _tie(a, b):
    return abs(a - b) <= CLOSE * max(1.0, abs(a), abs(b))


def _checks(bn, drawing, ask, seen):
    """For each check not yet done: how much its answer narrows the cause, and with fixes, what doing it first costs."""
    import pyagrum as gum

    cause, found = ask["cause"], {}
    now = _plan(bn, drawing, ask, seen) if ask["fixes"] else None
    ie = _inference(bn, seen)
    for check, cost in ask["checks"].items():
        if check in seen:
            continue
        bits = _same(gum.InformationTheory(ie, [cause], [check]).mutualInformationXY())
        answers = {a: _same(ie.posterior(check)[{check: a}]) for a in drawing.things[check]}
        row = dict(bits=max(0.0, bits), price=cost, answers=answers)
        if now:
            row |= _plan(bn, drawing, ask, seen, check)
            row["worth"] = now["cost"] - row["cost"]
            # Worth nothing: whatever it shows, what you do and what it costs on average stay as they are.
            row["changes_nothing"] = _tie(row["cost"] - cost, now["cost"])
        found[check] = row
    first = None
    if found and now:
        best = min(found, key=lambda c: (found[c]["cost"], c))
        if found[best]["cost"] < now["cost"] and not _tie(found[best]["cost"], now["cost"]):
            first = best
    elif found:
        best = min(found, key=lambda c: (-found[c]["bits"] / max(found[c]["price"], 1e-12), c))
        first = best if found[best]["bits"] > 1e-12 else None
    return now, found, first


def _diagnose_flips(bn, drawing, ask, first):
    """How far what a failed fix costs may move before another check, or acting at once, comes first: the nearest multiple
    of it below and above, from nothing to ten times as much. Each is found in a counted number of halvings."""

    def at(scale):
        now, _, found = _checks(bn, drawing, dict(ask, if_it_fails=ask["if_it_fails"] * scale), ask["seen"])
        return found, now["fix"]

    flips = []
    for end in (0.0, 10.0):
        if at(end)[0] == first:
            continue
        near, far = 1.0, end
        for _ in range(HALVINGS):
            middle = (near + far) / 2
            near, far = (middle, far) if at(middle)[0] == first else (near, middle)
        then, fix = at(far)
        flips.append(dict(of="if_it_fails", scale=(near + far) / 2, side="under" if end == 0 else "over", first=then, fix=fix))
    return flips


def diagnose(job, main=False):
    drawing, ask = Drawing(job), job["question"]
    bn = _network(drawing, _tables(drawing, _joint(drawing, job["counts"]))[0])
    now, checks, first = _checks(bn, drawing, ask, ask["seen"])
    found = dict(belief=_belief(bn, drawing, ask["cause"], ask["seen"]), now=now, first=first)
    if main:
        return found
    return found | dict(checks=checks, flips=_diagnose_flips(bn, drawing, ask, first) if ask["fixes"] else [])


def diagnose_main(found, ask):
    """The belief in the cause the claim names, and the check to do first."""
    return [found["belief"][ask["claim"][0]], found["first"]]


def diagnose_pulls(job, found):
    """What each answer of each check, ruling out each cause, and knowing it for certain would leave: worked out here in
    advance. A reader may rule a cause out in the form, and pull the claim's thread to an answer or a cause known."""
    drawing, ask = Drawing(job), job["question"]
    bn = _network(drawing, _tables(drawing, _joint(drawing, job["counts"]))[0])
    cause, seen, pulls = ask["cause"], ask["seen"], []

    def after(pull, evidence):
        now, checks, first = _checks(bn, drawing, ask, evidence)
        return pull | dict(belief=_belief(bn, drawing, cause, evidence), now=now, first=first, next=checks.get(first))

    for check, row in found["checks"].items():
        for answer, chance in row["answers"].items():
            if chance > 0:
                pulls.append(after(dict(pull="answer", check=check, answer=answer), {**seen, check: answer}))
    states = drawing.things[cause]
    for k, state in enumerate(states):
        if 0 < found["belief"][state] < 1:
            ruled = [0.0 if i == k else 1.0 for i in range(len(states))]
            pulls.append(after(dict(pull="rule_out", cause=state), {**seen, cause: ruled}))
    for state in states:
        if 0 < found["belief"][state] < 1:
            pulls.append(after(dict(pull="known", cause=state), {**seen, cause: state}))
    return pulls


def diagnose_redraws(job, found):
    import numpy as np

    drawing, ask = Drawing(job), job["question"]
    known = set(_tables(drawing, _joint(drawing, job["counts"]))[1])
    beliefs, firsts = [], []
    for counts in _redraws(drawing, job["counts"]):
        tables, gaps = _tables(drawing, _joint(drawing, counts))
        if set(gaps) - known:  # A group the records did hold came out empty. That draw is left out.
            continue
        bn = _network(drawing, tables)
        beliefs.append(_belief(bn, drawing, ask["cause"], ask["seen"])[ask["claim"][0]])
        if ask["fixes"]:
            firsts.append(_checks(bn, drawing, ask, ask["seen"])[2])
    margins = dict(used=len(beliefs), tried=REDRAWS)
    if beliefs:
        margins["belief"] = [float(np.quantile(beliefs, 0.025)), float(np.quantile(beliefs, 0.975))]
    if firsts:
        margins["same_first"] = sum(first == found["first"] for first in firsts) / len(firsts)
    return margins


# ---------------------------------------------------------------- act now or wait

def _wait_diagram(ask, plan=None):
    """Each period: act or wait, the chance it goes wrong while you wait, and what each costs or gains.

    plan None leaves the choice to pyAgrum, which remembers all it has seen. plan k acts in period k, and the number of
    periods never acts.
    """
    import pyagrum as gum

    n, state = len(ask["periods"]), ["not yet", "done"]
    d = gum.InfluenceDiagram()
    d.addChanceNode(gum.LabelizedVariable("s0", "", state))
    d.cpt("s0").fillWith([1, 0])
    for t in range(n):
        (d.addDecisionNode if plan is None else d.addChanceNode)(gum.LabelizedVariable(f"do{t}", "", ["wait", "act"]))
        d.addArc(f"s{t}", f"do{t}")
        if plan is not None:
            for s in state:
                d.cpt(f"do{t}")[{f"s{t}": s}] = [0, 1] if t == plan and s == "not yet" else [1, 0]
        d.addChanceNode(gum.LabelizedVariable(f"s{t + 1}", "", state))
        d.addArc(f"s{t}", f"s{t + 1}")
        d.addArc(f"do{t}", f"s{t + 1}")
        d.addUtilityNode(gum.LabelizedVariable(f"u{t}", "", ["u"]))
        d.addArc(f"s{t}", f"u{t}")
        d.addArc(f"do{t}", f"u{t}")
        weight = _same((1 - ask["discount"]) ** t)  # A power, from the maths library.
        chance, act, wrong = ask["chance"][t], ask["act_cost"][t], ask["wrong_cost"][t]
        for s in state:
            for a in ("wait", "act"):
                waiting = s == "not yet" and a == "wait"
                d.cpt(f"s{t + 1}")[{f"s{t}": s, f"do{t}": a}] = [1 - chance, chance] if waiting else [0, 1]
                # Waiting risks the cost of it going wrong, after which it is done. Acting pays now and gains from now on.
                value = -chance * wrong if waiting else ask["gain"] - (act if s == "not yet" else 0)
                d.utility(f"u{t}")[{f"s{t}": s, f"do{t}": a}] = weight * value
    if ask["after"] == "act anyway":
        d.addUtilityNode(gum.LabelizedVariable("end", "", ["u"]))
        d.addArc(f"s{n}", "end")
        d.utility("end")[{f"s{n}": "not yet"}] = -ask["act_cost"][-1] * _same((1 - ask["discount"]) ** n)
        d.utility("end")[{f"s{n}": "done"}] = 0
    return d


def _wait_best(ask):
    """What the best plan costs on average, by pyAgrum remembering all it has seen, and its first move: to act now where
    acting now costs no more."""
    import pyagrum as gum

    solver = gum.ShaferShenoyLIMIDInference(_wait_diagram(ask))
    solver.addNoForgettingAssumption([f"do{t}" for t in range(len(ask["periods"]))])
    solver.makeInference()
    cost, now = _same(-solver.MEU()["mean"]), _wait_plan(ask, 0)
    return cost, "act" if now <= cost or _tie(now, cost) else "wait"


def _wait_plan(ask, k):
    import pyagrum as gum

    solver = gum.ShaferShenoyLIMIDInference(_wait_diagram(ask, k))
    solver.makeInference()
    return _same(-solver.MEU()["mean"])


def _scaled(ask, key, scale):
    changed = dict(ask)
    if key == "chance":
        changed[key] = [min(1.0, value * scale) for value in ask[key]]
    elif key == "gain":
        changed[key] = ask[key] * scale
    else:
        changed[key] = [value * scale for value in ask[key]]
    return changed


def _wait_flips(ask):
    """For each kind of number, the multiple of it at which acting now and waiting trade places, if there is one.

    Costs and gains are tried from nothing to ten times as much, chances from nothing to certain.
    """
    flips = []
    for key in ("act_cost", "wrong_cost", "gain", "chance"):
        largest = max(ask[key]) if isinstance(ask[key], list) else ask[key]
        low, high = 0.0, (1 / largest if largest > 0 else 0.0) if key == "chance" else 10.0
        if high <= 0:
            continue
        move = {scale: _wait_best(_scaled(ask, key, scale))[1] for scale in (low, 1.0, high)}
        if move[low] == move[high] == move[1.0]:
            continue
        # Search on the side of 1 where it changes. The nearest flip is the one a person can act on.
        low, high = (1.0, high) if move[high] != move[1.0] else (low, 1.0)
        below, above = move[low], move[high]  # There are two moves, so each end keeps its own as the ends close in.
        for _ in range(HALVINGS):
            middle = (low + high) / 2
            low, high = (middle, high) if _wait_best(_scaled(ask, key, middle))[1] == below else (low, middle)
        flips.append(dict(of=key, scale=(low + high) / 2, below=below, above=above))
    return flips


def wait(job, main=False):
    ask, n = job["question"], len(job["question"]["periods"])
    cost, first = _wait_best(ask)
    plans = [_wait_plan(ask, k) for k in range(n + 1)]
    # Waiting, it acts in the period whose plan costs least, and the sooner of two that cost the same. Past the last, never.
    later = min(plans[1:])
    k = 0 if first == "act" else next(k for k in range(1, n + 1) if plans[k] <= later or _tie(plans[k], later))
    plan = ["wait"] * k + (["act"] if k < n else [])
    found = dict(cost=cost, plan=plan, plans=plans, saving=plans[0] - later)
    return found if main else found | dict(flips=_wait_flips(ask))


def wait_main(found, ask):
    """What waiting saves against acting now, and the first move."""
    return [found["saving"], found["plan"][0]]


# ---------------------------------------------------------------- numbers given as a range

def put(job, where, value):
    """One number of the job set to a value. A stated chance moves the others in its row in proportion."""
    job = deepcopy(job)
    target = job
    for key in where[:-1]:
        target = target[key]
    if where[-1] == "*":
        target[:] = [value] * len(target)
        return job
    if where[0] == "stated":
        others = sum(v for i, v in enumerate(target) if i != where[-1])
        for i in range(len(target)):
            if i != where[-1] and others > 0:
                target[i] *= (1 - value) / others
    target[where[-1]] = value
    return job


def _grid(job, solve, main):
    """The number the claim is about at every combination of low, middle and high of the ranges."""
    found = []
    for corner in product(range(3), repeat=len(job["ranges"])):
        changed = job
        for spec, k in zip(job["ranges"], corner):
            changed = put(changed, spec["where"], (spec["low"], spec["mid"], spec["high"])[k])
        found.append(main(solve(changed, main=True), changed["question"]))
    return found


KINDS = dict(effect=(effect, effect_main), diagnose=(diagnose, diagnose_main), wait=(wait, wait_main))


def solve(job):
    import numpy as np
    import pyagrum as gum

    gum.setNumberOfThreads(1)  # One thread, so sums are always added in the same order.
    np.seterr(all="ignore")
    work, main = KINDS[job["kind"]]
    found = work(job)
    answer = dict(found=found, version=gum.__version__)
    if job["kind"] == "effect":
        answer["pulls"] = effect_pulls(job, found)
        if job["counts"] is not None:
            answer["margins"] = effect_redraws(job, found)
    elif job["kind"] == "diagnose":
        answer["pulls"] = diagnose_pulls(job, found)
        if job["counts"] is not None:
            answer["margins"] = diagnose_redraws(job, found)
    if job["ranges"]:
        answer["grid"] = _grid(job, work, main)
    return answer


def main():
    import resource

    out, sys.stdout = sys.stdout, sys.stderr  # Libraries may print. Only the answer leaves here.
    job = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU, (job["seconds"], job["seconds"] + 5))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        answer = solve(job)
    except Problem as problem:
        answer = dict(error=str(problem))
    except Exception as error:  # pyAgrum's own words, cut short.
        answer = dict(error=f"{type(error).__name__}: {' '.join(str(error).split())[:300]}")
    json.dump(answer, out, allow_nan=False)


if __name__ == "__main__":
    main()
