"""AEON's questions answered a second way, by hand: every admissible rule, every state, every order of events.

Used by tests/test_solver_aeon.py. It shares no code with the solver: it reads the binding itself and never runs AEON.
A drawing is (things, arrows, rules, given): arrows are (source, target, sign, doubted, alone, needed) with sign +1 or -1.
rules maps a thing to a Python function of a dict of its regulators' values, or to "all"/"any".
given maps a thing with no arrows into it to True, False or "open".
"""
import re
from itertools import product


def _rows(k):
    return list(product((0, 1), repeat=k))


def forms(regulators, signs, doubted):
    """Every Boolean function of the regulators that respects each arrow's sign, and depends on every arrow not doubted."""
    rows, k = _rows(len(regulators)), len(regulators)
    found = []
    for bits in product((0, 1), repeat=len(rows)):
        table = dict(zip(rows, bits))
        ok = True
        for i in range(k):
            matters = False
            for row in rows:
                if row[i] == 0:
                    up = row[:i] + (1,) + row[i + 1:]
                    low, high = table[row], table[up]
                    if low != high:
                        matters = True
                    if signs[i] > 0 and low > high or signs[i] < 0 and low < high:
                        ok = False
            if not matters and not doubted[i]:
                ok = False
        if ok:
            found.append(table)
    return found


def ways(things, arrows, rules, given):
    """Every way of combining: one function for each thing, as a table over its regulators' values."""
    choices = []
    for t in things:
        into = [a for a in arrows if a[1] == t]
        regs = [a[0] for a in into]
        if not into:
            value = given[t]
            options = [{(): 0}, {(): 1}] if value == "open" else [{(): int(value)}]
            choices.append((t, regs, options))
            continue
        rule = rules.get(t)
        def kind(a):  # An arrow that decides on its own starts its target or stops it.
            alone, needed = len(a) > 4 and a[4], len(a) > 5 and a[5]
            return "start" if alone and a[2] > 0 else "stop" if alone or needed else None
        deciding = [a for a in into if kind(a)]
        if rule is None and deciding:
            rest = [a for a in into if not kind(a)]
            starts = kind(deciding[0]) == "start"
            tables = []
            for f in forms([a[0] for a in rest], [a[2] for a in rest], [a[3] for a in rest]):
                if all(v == (1 if starts else 0) for v in f.values()):
                    continue  # The deciding arrows would have nothing to decide.
                table = {}
                for row in _rows(len(regs)):
                    values = dict(zip(regs, row))
                    part = f[tuple(values[a[0]] for a in rest)]
                    lits = [values[a[0]] if a[2] > 0 else 1 - values[a[0]] for a in deciding]
                    table[row] = int(any(lits) or part) if starts else int(all(lits) and part)
                tables.append(table)
            choices.append((t, regs, tables))
            continue
        if rule is None:
            choices.append((t, regs, forms(regs, [a[2] for a in into], [a[3] for a in into])))
            continue
        table = {}
        for row in _rows(len(regs)):
            values = dict(zip(regs, row))
            if rule in ("all", "any"):
                lits = [values[r] if a[2] > 0 else 1 - values[r] for r, a in zip(regs, into)]
                table[row] = int(all(lits) if rule == "all" else any(lits))
            else:
                table[row] = int(bool(rule(values)))
        choices.append((t, regs, [table]))
    for pick in product(*(options for _, _, options in choices)):
        yield {t: (regs, table) for (t, regs, _), table in zip(choices, pick)}


def _successors(things, way, state, held):
    index = {t: i for i, t in enumerate(things)}
    out = []
    for i, t in enumerate(things):
        if t in held:
            continue
        regs, table = way[t]
        want = table[tuple(state[index[r]] for r in regs)]
        if want != state[i]:
            out.append(state[:i] + (want,) + state[i + 1:])
    return out


def _terminal(nodes, succ):
    """Terminal strongly connected groups of a small graph (iterative Tarjan)."""
    index, low, on, stack, groups, counter = {}, {}, set(), [], [], [0]
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(succ[root]))]
        index[root] = low[root] = counter[0]; counter[0] += 1; stack.append(root); on.add(root)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter[0]; counter[0] += 1; stack.append(child); on.add(child)
                    work.append((child, iter(succ[child])))
                    advanced = True
                    break
                if child in on:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                group = set()
                while True:
                    x = stack.pop(); on.discard(x); group.add(x)
                    if x == node:
                        break
                groups.append(group)
    terminal = []
    for group in groups:
        if all(s in group for x in group for s in succ[x]):
            terminal.append(group)
    return terminal


def analyse(things, way, trouble, calm, held=None):
    """Resting groups, and the starts from which every resting group reached is calm."""
    held = held or {}
    index = {t: i for i, t in enumerate(things)}
    states = [s for s in product((0, 1), repeat=len(things)) if all(s[index[t]] == int(v) for t, v in held.items())]
    succ = {s: _successors(things, way, s, held) for s in states}
    ends = _terminal(states, succ)
    in_t = lambda s: all(s[index[t]] == int(v) for t, v in trouble.items())
    in_c = lambda s: all(s[index[t]] == int(v) for t, v in calm.items())
    calm_ends = [e for e in ends if all(map(in_c, e))]
    bad = set().union(*(e for e in ends if not all(map(in_c, e)))) if len(calm_ends) < len(ends) else set()
    # A start is sure to end calm when it cannot reach any resting group that is not wholly calm.
    pred = {s: [] for s in states}
    for s, out in succ.items():
        for t in out:
            pred[t].append(s)
    reach_bad, todo = set(bad), list(bad)
    while todo:
        for p in pred[todo.pop()]:
            if p not in reach_bad:
                reach_bad.add(p); todo.append(p)
    return dict(
        lasts=any(all(map(in_t, e)) for e in ends),
        keeps=any(any(map(in_t, e)) for e in ends),
        comes_back=any(any(map(in_t, e)) and not all(map(in_t, e)) for e in ends),
        calm_lasts=bool(calm_ends),
        calm_anywhere=len(calm_ends) == len(ends),
        sure=len(states) - len(reach_bad), starts=len(states))


def tally(things, arrows, rules, given, trouble, calm, changes=True, pairs=False):
    """Counts over every way, and for each single lasting change; with pairs, for two held together as well."""
    all_ways = list(ways(things, arrows, rules, given))
    base = [analyse(things, w, trouble, calm) for w in all_ways]
    out = dict(ways=len(all_ways), **{key: sum(r[key] for r in base) for key in ("lasts", "keeps", "comes_back", "calm_lasts", "calm_anywhere")})
    out["both"] = sum(r["lasts"] and r["calm_lasts"] for r in base)
    if changes or pairs:
        out["changes"] = {}
        for t in things:
            for v in (False, True):
                rows = [analyse(things, w, trouble, calm, {t: v}) for w in all_ways]
                out["changes"][f"{t}={'on' if v else 'off'}"] = dict(
                    ends=sum(r["calm_anywhere"] for r in rows), lasts=sum(r["lasts"] for r in rows),
                    calm_lasts=sum(r["calm_lasts"] for r in rows), sure=sum(r["sure"] for r in rows), starts=sum(r["starts"] for r in rows))
    if pairs:
        # Never what calm means, never an outside fact held as the story gives it, and a pair only where it ends it in more
        # ways than the best such single change and than holding nothing.
        facts = {t: v for t, v in given.items() if v != "open"}

        def fair(hold):
            return calm not in [{t: v} for t, v in hold.items()] + [hold] and all(facts.get(t) is not v for t, v in hold.items())
        beat = max([out["calm_anywhere"]] + [row["ends"] for key, row in out["changes"].items()
                                             if fair({key.split("=")[0]: key.endswith("=on")})])
        out["pairs"] = None
        if beat < out["ways"] and len(things) > 1:
            found = []
            for i, p in enumerate(things):
                for q in things[i + 1:]:
                    for a, b in product((False, True), repeat=2):
                        if fair({p: a, q: b}):
                            ends = sum(analyse(things, w, trouble, calm, {p: a, q: b})["calm_anywhere"] for w in all_ways)
                            if ends > beat:
                                found.append(dict(things=[p, q], on=[a, b], ends=ends))
            out["pairs"] = [row for row in found if row["ends"] == max(r["ends"] for r in found)]
    return out


def from_binding(binding, changes=True, pairs=False):
    """Every count for an AEON binding, worked out by hand. Rules are read with their own small reader."""
    arrows = []
    for row in binding["arrows"]:
        s, kind, t = re.fullmatch(r"\s*(\w+)\s*(->\??|-\|\??)\s*(\w+)\s*", row["arrow"]).groups()
        arrows.append((s, t, 1 if kind.startswith("->") else -1, kind.endswith("?"), bool(row.get("alone")), bool(row.get("needed"))))
    things = list(dict.fromkeys(x for a in arrows for x in a[:2]))
    rules = {}
    for t, row in binding.get("rules", {}).items():
        rules[t] = row["rule"] if row["rule"] in ("all", "any") else _reader(row["rule"])
    given = {t: ("open" if v == "open" else v["is"]) for t, v in binding.get("outside", {}).items()}
    return tally(things, arrows, rules, given, binding["trouble"]["when"], binding["calm"]["when"], changes, pairs)


def _reader(text):
    """A rule over !, &, | and brackets, as a function of the inputs' values: | binds loosest, then &, then !."""
    tokens = re.findall(r"[A-Za-z]\w*|[!&|()]", text)

    def parse(at):
        def atom(at):
            if tokens[at] == "!":
                inner, at = atom(at + 1)
                return (lambda v: not inner(v)), at
            if tokens[at] == "(":
                inner, at = either(at + 1)
                return inner, at + 1
            name = tokens[at]
            return (lambda v: bool(v[name])), at + 1

        def both(at):
            left, at = atom(at)
            while at < len(tokens) and tokens[at] == "&":
                right, at = atom(at + 1)
                left = (lambda l, r: lambda v: l(v) and r(v))(left, right)
            return left, at

        def either(at):
            left, at = both(at)
            while at < len(tokens) and tokens[at] == "|":
                right, at = both(at + 1)
                left = (lambda l, r: lambda v: l(v) or r(v))(left, right)
            return left, at
        return either(at)
    return parse(0)[0]
