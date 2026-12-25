"""Runs AEON on one drawing of arrows in a process of its own. The job comes in as JSON on standard input, the answer
leaves on standard output.

Milfoil writes the AEON text itself from a checked binding, so nothing an agent wrote reaches AEON as text. Limits count
steps and the size of symbolic sets, never seconds, so a repeat gives the same answer. Only AEON's stable interface is used:
networks, the asynchronous graph, set operations, one-step predecessors, rule forms and permanent phenotype control.

Every count is a count of ways the arrows could combine: AEON's "colours", the update rules that fit every arrow's sign.
"""

import json
import sys


# Found by test (a sweep of dense drawings up to 14 things): a step costs about 0.1 to 0.2 microseconds of computing for
# each node of the set it starts from. The densest drawings that finished worked through 75 million nodes.
STEPS = 400_000  # One step is one predecessor computation for one thing.
NODES = 250_000  # The largest symbolic set allowed, in BDD nodes.
WORK = 120_000_000  # The sizes of the sets the steps started from, added up, in BDD nodes.
# Two held together count the same way, in a budget of their own, so the single changes never leave them too little. Only
# the pairs of things that lead to calm are worked out. No budget fits every drawing within the size limits: where this
# one runs out, the answer says plainly that two held together were not tried, and names none. A thing that leads to
# calm but changes little when held costs a pair about what a single change costs, so the fourth review's two drawings
# of 14 things whose costly things all lead to calm need 147.3 million and 204.5 million. Twice WORK would cover both,
# but would put the heaviest legal input near 85 to 90 seconds of computing, against the 120 that stop it. A node of
# theirs takes at most 0.155 microseconds, so this budget is about 19 seconds.
PAIRS = 120_000_000
CONTROL = 80_000_000  # AEON's own control, the cross-check of each single change, runs only when the work stayed under this.
PER_WAY = 64  # Up to this many ways, each way is reported on its own.


class Stopped(Exception):
    """A limit was reached. The job then ends with an error, never with a partial answer."""


class _Budget:
    """Counts steps and the size of what they find. Both depend only on the drawing, so a repeat stops at the same place."""

    def __init__(self, steps, nodes, work):
        self.left, self.nodes, self.most, self.used, self.work = steps, nodes, work, 0, 0

    def step(self, start):
        """One step back from start. What it costs follows the size of the set it starts from."""
        self.left -= 1
        self.used += 1
        self.work += start.symbolic_size()
        if self.left < 0:
            raise Stopped(f"stopped after {self.used - 1:,} steps")
        if self.work > self.most:
            raise Stopped(f"stopped after its steps had worked through {self.most:,} symbolic nodes")

    def hold(self, found):
        if found.symbolic_size() > self.nodes:
            raise Stopped(f"stopped when a set grew past {self.nodes:,} symbolic nodes")
        return found


def _closure(graph, start, universe, movers, budget):
    """Every state of the universe from which start can be reached, one thing changing at a time (saturation)."""
    found, i = budget.hold(start.intersect(universe)), len(movers) - 1
    while i >= 0:
        budget.step(found)
        step = graph.var_pre_out(movers[i], found).intersect(universe)
        if step.is_empty():
            i -= 1
        else:
            found, i = budget.hold(found.union(step)), len(movers) - 1
    return found


def _trap(graph, region, universe, movers, budget):
    """The greatest trap set inside region: the states of it from which nothing outside it can be reached."""
    return region.minus(_closure(graph, universe.minus(region), universe, movers, budget))


def _never(graph, settled, universe, movers, budget):
    """The states that can never reach the calm trap. They form a trap of their own."""
    return universe.minus(_closure(graph, settled, universe, movers, budget))


def _resting(graph, universe, movers, trouble, calm, budget):
    """Where it can come to rest, from backward reachability alone.

    A resting group (attractor) wholly inside a set exists exactly when the greatest trap set inside it is not empty, and
    every resting group lies inside the calm trap exactly when every state can reach it. The states that can never reach
    the calm trap form a trap of their own, and a start is sure to end calm when it cannot reach that trap.
    """
    in_trouble, in_calm = universe.intersect_vertices(trouble), universe.intersect_vertices(calm)
    stuck, settled = _trap(graph, in_trouble, universe, movers, budget), _trap(graph, in_calm, universe, movers, budget)
    # States from which the trouble can always be reached again: every resting group they lead to touches it.
    reach = _closure(graph, in_trouble, universe, movers, budget)
    returns = universe.minus(_closure(graph, universe.minus(reach), universe, movers, budget))
    cycles = returns.minus(_closure(graph, stuck, universe, movers, budget))
    never = _never(graph, settled, universe, movers, budget)
    sure = universe.minus(_closure(graph, never, universe, movers, budget))
    colors = universe.colors()
    return dict(lasts=stuck.colors(), keeps=returns.colors(), comes_back=cycles.colors(), calm_lasts=settled.colors(),
                ends=colors.minus(never.colors()), sure=sure)


def _ends(graph, universe, movers, calm, budget):
    """The ways in which every start comes to rest in calm: the part of _resting that two things held together need, worked
    out the same way and counted in the same budget."""
    settled = _trap(graph, universe.intersect_vertices(calm), universe, movers, budget)
    return universe.colors().minus(_never(graph, settled, universe, movers, budget).colors())


def _leading_to(net, names):
    """The things named, and every thing from which a path of arrows, doubted ones too, leads to one of them."""
    found = {net.find_variable(name) for name in names}
    todo = list(found)
    while todo:
        for source in net.predecessors(todo.pop()):
            if source not in found:
                found.add(source)
                todo.append(source)
    return {net.get_variable_name(variable) for variable in found}


def _value(expression, row):
    """The value of a rule form for one row of its inputs x_0, x_1, ..."""
    if expression.is_const():
        return bool(expression.as_const())
    if expression.is_var():
        return row[int(expression.as_var().removeprefix("x_"))]
    if expression.is_not():
        return not _value(expression.as_not(), row)
    if expression.is_and():
        a, b = expression.as_and()
        return _value(a, row) and _value(b, row)
    if expression.is_or():
        a, b = expression.as_or()
        return _value(a, row) or _value(b, row)
    if expression.is_xor():
        a, b = expression.as_xor()
        return _value(a, row) != _value(b, row)
    if expression.is_imp():
        a, b = expression.as_imp()
        return not _value(a, row) or _value(b, row)
    if expression.is_iff():
        a, b = expression.as_iff()
        return _value(a, row) == _value(b, row)
    if expression.is_cond():
        test, then, other = expression.as_cond()
        return _value(then, row) if _value(test, row) else _value(other, row)
    raise ValueError(f"cannot read the rule form {expression}")


def _rows(arity):
    return [tuple(bool(index >> (arity - 1 - bit) & 1) for bit in range(arity)) for index in range(2 ** arity)]


def _forms(graph, net, ba, order, rest):
    """Each open rule or open fact: its inputs, and every form it can take in the ways counted, strictest first. Where
    arrows marked alone fix part of a rule, rest names the inputs of the part left open, in the order they were written."""
    unit = graph.mk_unit_colors()
    found = []
    for name in order:
        variable = net.find_variable(name)
        parameter = f"f_{name}"
        if net.find_explicit_parameter(parameter) is None:
            continue
        inputs = rest.get(name) or [net.get_variable_name(regulator) for regulator in sorted(net.predecessors(variable))]
        rows = _rows(len(inputs))
        tables = {}
        for model in unit.items(retained=[parameter]):
            expression = model[parameter]
            tables[tuple(_value(expression, row) for row in rows)] = str(expression)
        if len(tables) < 2:
            continue
        ordered = sorted(tables, key=lambda table: (sum(table), table))
        found.append(dict(thing=name, parameter=parameter, inputs=inputs, tables=[[int(bit) for bit in table] for table in ordered],
                          colors=[graph.mk_function_colors(parameter, tables[table]).intersect(unit) for table in ordered]))
    return found


def _ways(forms, unit, total):
    """The colour set of each way, in a fixed order: the first open rule changes slowest."""
    if total > PER_WAY:
        return None
    sets = [unit]
    for form in forms:
        sets = [base.intersect(colors) for base in sets for colors in form["colors"]]
    if len(sets) != total or any(colors.cardinality() != 1 for colors in sets):
        raise ValueError("the ways do not split into the open rules one by one")
    return sets


def _marks(ways, colors):
    return None if ways is None else "".join("1" if not way.intersect(colors).is_empty() else "0" for way in ways)


def _split(forms, colors):
    """How many ways in each form of each open rule have this property."""
    return {form["thing"]: [colors.intersect(part).cardinality() for part in form["colors"]] for form in forms}


def _drawing(ba, text, order, trouble, calm, budget, *, deep, rest=None, given=None, control_limit=CONTROL, pair_budget=None):
    net = ba.BooleanNetwork.from_aeon(text)
    named = net.name_implicit_parameters()
    graph = ba.AsynchronousGraph(named)
    unit_colors, universe = graph.mk_unit_colors(), graph.mk_unit_colored_vertices()
    total = unit_colors.cardinality()
    every = list(graph.network_variables())
    trouble_v, calm_v = graph.mk_subspace_vertices(trouble), graph.mk_subspace_vertices(calm)
    base = _resting(graph, universe, every, trouble_v, calm_v, budget)
    both = base["lasts"].intersect(base["calm_lasts"])
    changes = {}
    for name in order:
        variable = named.find_variable(name)
        movers = [v for v in every if v != variable]
        for value in (False, True):
            held = universe.intersect_vertices(graph.mk_subspace_vertices({name: value}))
            changes[(name, value)] = _resting(graph, held, movers, trouble_v, calm_v, budget)
    result = dict(ways=total, lasts=base["lasts"].cardinality(), keeps=base["keeps"].cardinality(),
                  comes_back=base["comes_back"].cardinality(), calm_lasts=base["calm_lasts"].cardinality(),
                  calm_anywhere=base["ends"].cardinality(), both=both.cardinality(),
                  changes=[dict(thing=name, on=value, ends=row["ends"].cardinality(), lasts=row["lasts"].cardinality(),
                                keeps=row["keeps"].cardinality(), calm_lasts=row["calm_lasts"].cardinality())
                           for (name, value), row in changes.items()])
    if not deep:
        return result
    # AEON's own control finds the same single changes another way; if the two ever differ, nothing is reported. Its work
    # cannot be counted from here, so it runs only where the steps above stayed small, and only for one thing held.
    result["checked"] = budget.work <= control_limit
    if result["checked"]:
        control = ba.AsynchronousPerturbationGraph(named)
        found = ba.Control.phenotype_permanent(control, control.mk_subspace_vertices(calm), size_limit=1)
        for row in result["changes"]:
            if found.select_perturbation({row["thing"]: row["on"]}).cardinality() != row["ends"]:
                raise ValueError(f"AEON's control and its reachability disagree on holding {row['thing']} "
                                 f"{'on' if row['on'] else 'off'}")
        if found.select_perturbation({}).cardinality() != result["calm_anywhere"]:
            raise ValueError("AEON's control and its reachability disagree on doing nothing")
    forms = _forms(graph, named, ba, order, rest or {})
    ways = _ways(forms, unit_colors, total)
    held_states = 2 ** (len(order) - 1)
    for row in result["changes"]:
        part = changes[(row["thing"], row["on"])]
        row.update(sure=part["sure"].cardinality(), starts=total * held_states, split=_split(forms, part["ends"]),
                   marks=_marks(ways, part["ends"]), lasting=_marks(ways, part["lasts"]))
    result.update(
        sure=base["sure"].cardinality(), starts=total * 2 ** len(order),
        forms=[{key: form[key] for key in ("thing", "inputs", "tables")} for form in forms],
        split=dict(lasts=_split(forms, base["lasts"]), keeps=_split(forms, base["keeps"]), calm_lasts=_split(forms, base["calm_lasts"])),
        marks=None if ways is None else dict(lasts=_marks(ways, base["lasts"]), keeps=_marks(ways, base["keeps"]),
                                             calm_lasts=_marks(ways, base["calm_lasts"]), calm_anywhere=_marks(ways, base["ends"])))
    # Holding on or off exactly what calm means ends it by definition, and holding an outside fact as the story gives it
    # changes nothing, so neither is ever a change, alone or in a pair.
    given = given or {}

    def fair(hold):
        return calm not in [{name: on} for name, on in hold.items()] + [hold] and all(given.get(name) is not on
                                                                                     for name, on in hold.items())
    # A pair is named only where it ends it in more ways than the best fair single change, and than holding nothing.
    beat = max([result["calm_anywhere"]] + [row["ends"] for row in result["changes"] if fair({row["thing"]: row["on"]})])
    if beat < total and len(order) > 1:
        # Two held together, worked out like everything above and counted in a budget of their own, so that no answer
        # ever rests on work nobody counted, and the single changes never leave the pairs too little. Where their
        # budget runs out, no pair is named rather than some.
        # Calm's things and all that leads to them move on their own, as nothing else has an arrow into them. A thing
        # outside them cannot change whether every start comes to rest in calm, so held with another it ends it in just
        # as many ways as the other held alone, or as holding nothing if both are outside. That is never more than beat,
        # so such a pair is never named, and is known without being worked out.
        moving = _leading_to(named, calm)
        ahead = [name for name in order if name in moving]
        try:
            counted = []
            for i, first in enumerate(ahead):
                for second in ahead[i + 1:]:
                    pinned = [named.find_variable(first), named.find_variable(second)]
                    movers = [v for v in every if v not in pinned]
                    for a in (False, True):
                        for b in (False, True):
                            if not fair({first: a, second: b}):
                                continue
                            held = universe.intersect_vertices(graph.mk_subspace_vertices({first: a, second: b}))
                            ends = _ends(graph, held, movers, calm_v, pair_budget).cardinality()
                            if ends > beat:
                                counted.append(dict(things=[first, second], on=[a, b], ends=ends))
        except Stopped:
            result["pairs_stopped"] = True
        else:
            best = max((row["ends"] for row in counted), default=0)
            result["pairs"] = [row for row in counted if row["ends"] == best]
    return result


def run(job):
    import biodivine_aeon as ba

    def budget(work=None):
        return _Budget(job.get("steps", STEPS), job.get("nodes", NODES), job.get("work", WORK) if work is None else work)

    first, pairs = budget(), budget(job.get("pair_work", PAIRS))
    answer = _drawing(ba, job["aeon"], job["order"], job["trouble"], job["calm"], first, deep=True, rest=job.get("rest"),
                      given=job.get("given"), control_limit=job.get("control", CONTROL), pair_budget=pairs)
    answer.update(steps=first.used + pairs.used, work=first.work, pair_work=pairs.work, variants=[], variants_stopped=False)
    # Each arrow left out in turn shares one budget of its own. Where it runs out, the arrows after it are not tried.
    spare = budget()
    for text in job.get("variants", []):
        try:
            answer["variants"].append(_drawing(ba, text, job["order"], job["trouble"], job["calm"], spare, deep=False))
        except Stopped:
            answer["variants_stopped"] = True
            break
    answer["steps"] += spare.used
    return answer


def main():
    import resource

    out, sys.stdout = sys.stdout, sys.stderr  # Libraries may print. Only the answer leaves here.
    job = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU, (job["seconds"], job.get("hard", job["seconds"] + 5)))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        answer = run(job)
    except Stopped as error:
        answer = dict(error=f"AEON {error}", limit=True)
    except Exception as error:
        answer = dict(error=f"{type(error).__name__}: {str(error)[:300]}")
    json.dump(answer, out)


if __name__ == "__main__":
    main()
