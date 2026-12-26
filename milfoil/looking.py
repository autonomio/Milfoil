"""Look at the topic through each lens. A reading says what one lens shows there, from a run of that lens alone.

Every lens of a new turn has a reading. When there are two or more, one further run joins them all."""

import re

from pydantic import Field

from formalgen.phenomena import model, neutral
from .manifest import Record

MOST = 6
_MEANS, _UNIT = 80, 40
_NUMBERS = ("no", "one", "two", "three", "four", "five", "six")


class Stands(Record):
    """What one quantity of the lens is in this topic."""

    quantity: str = Field(description="An input or an output of the lens, by its own name")
    means: str = Field(min_length=1, max_length=_MEANS, description="What it is in the topic, in a few plain words. "
                                                                    "It labels the figure")
    unit: str = Field(max_length=_UNIT, description="What one step of the same number counts in the topic, in one to three "
                                                    "words such as of 100, days or people. \"\" when it counts nothing")


class Look(Record):
    """The topic seen through one lens."""

    lens: str
    check: int = Field(description="The zero-based check that ran this lens alone")
    display: str = Field(description="The output of that run the reading rests on. Its figure stands beside it")
    stands: list[Stands]
    sees: str = Field(max_length=2000, description="When we look at this topic through this lens, what we see is …")
    blind: str = Field(max_length=480, description="What this lens cannot see here, or where the likeness stops")


class Together(Record):
    """The topic seen through all the lenses at once."""

    check: int = Field(description="The zero-based check that joined every lens")
    display: str = Field(description="The output of that run the reading rests on")
    sees: str = Field(max_length=2400, description="What shows only when the lenses are joined, where they agree "
                                                   "and where they pull apart")


def limit(lenses):
    """A turn looks through at most six lenses. Saved turns may hold more."""
    if len(lenses) > MOST:
        raise ValueError(f"A turn looks through at most {_NUMBERS[MOST]} lenses. This setup has {len(lenses)}, "
                         f"so choose the {_NUMBERS[MOST]} to keep.")


def reads(step):
    """The earlier outputs a saved step is fed by, plain or through a translation."""
    return [link if isinstance(link, str) else link["output"] for link in step["links"].values()]


def runs(checks):
    """Each successful experiment's index, the lenses in it, root first, and its receipt."""
    for index, check in enumerate(checks):
        if check["request"]["operation"] == "experiment" and check["response"]["ok"]:
            receipt = check["response"]["result"]
            manifest = receipt["plan"]["manifest"]
            yield index, [manifest["model"], *(step["model"] for step in manifest["steps"])], receipt


def _swept(document):
    return sorted(key for key, grid in (document.get("controls") or {}).items()
                  if (len(grid) if isinstance(grid, list) else grid["count"]) > 1)


def _crowded(document):
    """Why the figure of a run has no line to follow, or "". Causal worlds have a figure of their own."""
    swept = _swept(document)
    if len(swept) == 1 or document.get("worlds"):
        return ""
    return f"sweeps {_list(swept)} at once" if swept else "sweeps no input"


_LINE = ("The figure beside a reading follows one line: sweep one input in controls, put what you compare in hypotheses and "
         "keep the rest in fixed.")


def _given(receipt):
    """The inputs a run states, without those left at zero or at the value that switches them off."""
    plan = receipt["plan"]
    fixed, off = plan["manifest"]["fixed"], neutral(plan["manifest"]["model"])
    varied = [*plan["roles"]["controlled"], *plan["roles"]["uncertain"]]
    return [*varied, *(key for key in plan["roles"]["fixed"] if fixed[key] not in (0, off.get(key)))]


def _largest(receipt, key):
    """The largest value a quantity takes in a run."""
    manifest, result = receipt["plan"]["manifest"], receipt["result"]
    values = [manifest["fixed"].get(key), *(case.get(key) for case in manifest["hypotheses"].values()),
              *(row["controls"].get(key) for row in result["rows"]),
              *(surface["ranges"][key][side]["value"] for surface in result["surfaces"].values()
                if key in surface["ranges"] for side in ("min", "max"))]
    return max((abs(value) for value in values if isinstance(value, (int, float))), default=0)


def _moves(receipt):
    """Whether any output changes across the settings and cases of a run."""
    surfaces = list(receipt["result"]["surfaces"].values())
    for display in receipt["plan"]["displays"]:
        ends = [surface["ranges"][display][side]["value"] for surface in surfaces for side in ("min", "max")]
        if min(ends) != max(ends):
            return True
    return False


def _list(names, last="and"):
    *others, final = names
    return f"{', '.join(others)} {last} {final}" if others else final


def _ran(plan):
    """The quantities a run states or shows: its inputs, its displays and the controls it sweeps, a control that only
    feeds a projection included."""
    return plan["inputs"].keys() | plan["displays"].keys() | plan["manifest"]["controls"].keys()


def nameable(lens, plan):
    """What a reading resting on this run may say in stands. Every rule that asks for a name in stands asks only for one
    of these, so none asks for what another refuses."""
    # An output this run leaves out may still be what the joined figure shows.
    return _ran(plan) | model(lens).SPEC["outputs"].keys()


def _wrong(look, own):
    """What keeps one reading from resting on its lens. Every fault at once, so one reply can mend them all."""
    if look.check not in own:
        yield (f"check {look.check} is not a run of this lens alone" +
               (f". Its own runs are checks {_list([str(i) for i in own])}" if own else ""))
        return
    receipt = own[look.check]
    plan = receipt["plan"]
    if look.display not in plan["displays"]:
        yield f"{look.display} is not a display of check {look.check}. Choose {_list(list(plan['displays']), 'or')}"
    elif not receipt["result"]["rows"]:
        yield f"check {look.check} kept no rows to draw. Set sweep.retain"
    named = [item.quantity for item in look.stands]
    ran, known = _ran(plan), nameable(look.lens, plan)
    if len(set(named)) != len(named) or not set(named) <= known:
        yield f"stands names each quantity once, from {_list(sorted(known))}"
    if missing := [key for key in dict.fromkeys([*_given(receipt), look.display]) if key in known and key not in named]:
        yield f"say in stands what {_list(missing)} {'is' if len(missing) == 1 else 'are'} in this topic"
    for item in look.stands:
        # A provider that holds a text to its length stops in the middle of it.
        for said, most in ((item.means, _MEANS), (item.unit, _UNIT)):
            if len(said) >= most:
                yield f"{item.quantity} is cut off after {said!r}. Say it in fewer words"
        if len(re.findall(r"\d+", item.unit)) > 1:
            yield (f"{item.quantity} has a range as its unit. Give what one step of it counts, or \"\", and say in means what the "
                   "ends of the scale are")
        if "%" in item.unit and item.quantity in ran and _largest(receipt, item.quantity) <= 1:
            yield f"{item.quantity} never passes 1 in this run, so it is a share and not a percentage. Take % out of its unit"
    if len(look.sees.strip()) < 60:
        yield "say in sees what this lens shows about the topic"
    if not look.blind.strip():
        yield "say in blind what it cannot see here"


def _raise(problems):
    if problems:
        raise ValueError(" ".join(problems))


def _faults(answer, checks):
    """What keeps the readings an answer holds from resting on runs of its own turn."""
    found = list(runs(checks))
    problems = []
    if len({look.lens for look in answer.through}) != len(answer.through):
        problems.append("Give each lens one reading.")
    for look in answer.through:
        own = {index: receipt for index, models, receipt in found if models == [look.lens]}
        if wrong := list(_wrong(look, own)):
            problems.append(f"Reading of {look.lens}: {'; '.join(wrong)}.")
    if answer.together:
        joined = {index: (models, receipt) for index, models, receipt in found if len(models) > 1}
        models, receipt = joined.get(answer.together.check, ((), None))
        if receipt is None:
            problems.append(f"together: check {answer.together.check} does not join the lenses.")
        elif answer.together.display not in receipt["plan"]["displays"]:
            problems.append(f"together: choose {_list(list(receipt['plan']['displays']), 'or')} as display.")
        elif not receipt["result"]["rows"]:
            problems.append(f"together: check {answer.together.check} kept no rows to draw. Set sweep.retain.")
        if len(answer.together.sees.strip()) < 60:
            problems.append("together: say in sees what shows only when the lenses are joined.")
    return problems


def validate(answer, checks):
    """Any readings an answer holds rest on runs of its own turn, in a saved answer too."""
    _raise(_faults(answer, checks))


def _unnamed(answer, manifest, found):
    """What the axes of the joined figure show that no reading has put in the topic's words.

    It asks only for what that reading may name, from its own run. An axis its own run never had keeps its own name."""
    stages = {"": manifest["model"]} | {step["name"]: step["model"] for step in manifest["steps"]}
    said = terms(answer.model_dump(include={"through", "together"}), answer.together.check, manifest)
    rests = {look.lens: found[look.check][1]["plan"] for look in answer.through if look.check in found}
    for key in dict.fromkeys([answer.together.display, *_swept(manifest)]):
        stage, _, quantity = key.rpartition(".")
        lens = stages.get(stage)
        if key not in said and lens in rests and quantity in nameable(lens, rests[lens]):
            yield (f"The joined figure shows {key}, so say what {quantity} is in this topic in stands of the reading of "
                   f"{lens}.")


def account(answer, checks, lenses, broken=()):
    """A new answer looks through every lens of its turn, one at a time and then together. Only a broken one is missing."""
    due = [lens for lens in lenses if lens not in broken]
    seen = [look.lens for look in answer.through]
    problems = _faults(answer, checks)
    if missing := [lens for lens in due if lens not in seen]:
        problems.append(f"Look at the topic through {_list(missing)} and give the reading in through. No lens is left out.")
    if extra := [lens for lens in seen if lens not in due]:
        problems.append(f"This turn does not look through {_list(extra)}.")
    if len({" ".join(look.sees.split()).casefold() for look in answer.through}) != len(seen):
        problems.append("Two readings say the same. Each lens shows something of its own.")
    found = {index: (models, receipt) for index, models, receipt in runs(checks)}
    for look in answer.through:
        if look.check in found and not _moves(found[look.check][1]):
            problems.append(f"Check {look.check} gives {look.lens} the same result at every setting, so it shows nothing. "
                            "Rest the reading on a run that sweeps an input the lens answers to.")
    for look in [*answer.through, *filter(None, [answer.together])]:
        if look.check in found and (why := _crowded(found[look.check][1]["plan"]["manifest"])):
            problems.append(f"Check {look.check} {why}. {_LINE}")
    if len(due) > 1:
        if not answer.together:
            problems.append("Say in together what the lenses show when they are joined.")
        elif not set(due) <= set(found.get(answer.together.check, ((), None))[0]):
            problems.append("together rests on the check that joins every lens.")
        else:
            problems += _unnamed(answer, found[answer.together.check][1]["plan"]["manifest"], found)
    elif answer.together:
        problems.append("One lens has nothing to join, so together is null.")
    _raise(problems)


def require(lenses, broken=()):
    """An answer comes after its runs. Only a turn whose every lens is broken has none."""
    if due := [lens for lens in lenses if lens not in broken]:
        raise ValueError(f"Look at the topic through {_list(due)} before answering: run each on its own, then all of them "
                         "together. Every lens runs in every turn, whatever the question.")
    if not lenses:
        raise ValueError(f"Choose one to {_NUMBERS[MOST]} lenses with prepare and look at the topic through each before "
                         "answering. Every turn does, whatever the question.")


def cover(lenses, documents, broken=(), room=None, owed=0):
    """Each lens has a run of its own, one run joins them all, and each follows one input.

    The last batch of a turn completes them. An earlier one says how much room it leaves, which has to hold the rest and
    the checks the turn owes besides."""
    due, problems = [lens for lens in lenses if lens not in broken], []
    used = [([doc["model"], *(step["model"] for step in doc.get("steps") or [])], doc) for doc in documents]
    alone = {lens: [_crowded(doc) for models, doc in used if models == [lens]] for lens in due}
    joined = [_crowded(doc) for models, doc in used if len(models) > 1 and set(due) <= set(models)]
    missing, unjoined = [lens for lens in due if not alone[lens]], len(due) > 1 and not joined
    if room is not None:
        if len(missing) + unjoined + owed > room:
            problems.append(f"This leaves room for {room} more checks, and the turn still owes {len(missing) + unjoined + owed}: "
                            "one for each lens that has not run on its own and one that joins them all"
                            + (", and one with the claims of the chosen solvers still to run" if owed else "")
                            + ". Send those first.")
    elif missing:
        problems.append(f"Run {_list(missing)} on {'its' if len(missing) == 1 else 'their'} own, one experiment per lens "
                        "without steps. Every lens runs in every turn. If the topic gives no numbers, sweep the range "
                        "it leaves open.")
    if room is None and unjoined:
        problems.append(f"Run one more experiment that joins {_list(due)}: one as model and the others in steps, each fed "
                        "by an earlier one through links, with a translation where the units differ.")
    crowded = [f"The run of {lens} on its own {alone[lens][-1]}." for lens in due if alone[lens] and all(alone[lens])]
    if joined and all(joined):
        crowded.append(f"The run that joins the lenses {joined[-1]}.")
    if crowded:
        problems += [*crowded, _LINE, "Send each of these again that way."]
    _raise(problems)


def _percent(chance):
    return float(f"{100 * chance:.3g}")


def _chances(receipt, check):
    """The figure of a study of causes, which has no line to follow, only explanations to compare. Each choice has a row,
    from the lowest to the highest chance they leave it."""
    manifest, result = receipt["plan"]["manifest"], receipt["result"]
    worlds, study, tried = manifest["worlds"], result.get("design") or {}, {}
    weights = {} if study.get("conflict") else study.get("posterior") or {}
    left = [surface["ranges"] for world, surface in result["surfaces"].items() if weights.get(world, 1) > 0]
    # The first studies of causes were saved without a decision, and contradicted ones have none.
    scores = (result["worlds"].get("decision") or {}).get("actions", {})
    for seen in (manifest.get("design") or {}).get("observations") or []:
        if seen["value"] is not None:
            tally, count = tried.setdefault(seen["test"].split(":")[1], [0, 0]), seen.get("count", 1)
            tally[0], tally[1] = tally[0] + int(seen["value"]) * count, tally[1] + count
    # Only a study that weighs its explanations has an average.
    averaged = all("expected_success" in score for score in scores.values()) and bool(scores)
    rows = []
    for name in manifest["displays"]:
        own, chances = worlds["actions"][name], [ranges[name]["min"]["value"] for ranges in left]
        mark = (scores[name]["expected_success"] if averaged else
                min(chances, key=lambda chance: abs(chance - own["successes"] / own["total"])))
        said = f"{own['successes']} of {own['total']} {'reported' if worlds['basis'] == 'observed' else 'assumed'}"
        words = name.replace("_", " ")
        rows.append(dict(label=words[:1].upper() + words[1:], links=[],
                         detail=said + (", then {} of {} more.".format(*tried[name]) if name in tried else "."),
                         values=[_percent(chance) for chance in (min(chances), mark, max(chances))]))
    outcome = worlds["outcome"].strip().rstrip(".")
    return dict(kind="visual", form="interval", basis="derived", checks=[check], sources=[], items=rows, unit="%",
                title=f"{outcome[:1].upper() + outcome[1:]}: the chance with each choice",
                description="Each line runs from the lowest to the highest chance that " + (
                    "an explanation still open gives the choice. The mark is their average, each by its weight." if averaged
                    else "an explanation gives the choice. The mark is the chance nearest its own record."),
                x_label="", y_label="", labels=[], parameters=[],
                references=[dict(axis="x", value=_percent(result["worlds"]["baseline"]),
                                 label="If the choice made no difference")])


def compared(receipt):
    """What a study of causes found, in one line for the notebook."""
    rows = [(row["label"], row["values"][0], row["values"][-1]) for row in _chances(receipt, 0)["items"]]
    return "The chance is " + _list([f"{low:g}{f' to {high:g}' if high > low else ''}% with {name[:1].lower() + name[1:]}"
                                     for name, low, high in rows]) + "."


def pictured(look, elements, checks):
    """Where an answer holds the figure of a reading: the plot of its run, or the chances a study of causes gives."""
    if checks[look["check"]]["response"]["result"]["plan"]["manifest"].get("worlds"):
        found = (item["kind"] == "visual" and item["form"] == "interval" and item.get("checks") == [look["check"]]
                 for item in elements)
    else:
        found = (item["kind"] == "plot" and (item["check"], item["display"]) == (look["check"], look["display"])
                 for item in elements)
    return next((i for i, its in enumerate(found) if its), None)


def figures(answer, checks):
    """The figure each reading still lacks. A plot has the title its reading's own words give."""
    said, elements = answer.model_dump(include={"through", "together"}), [item.model_dump() for item in answer.elements]
    for look in [*said["through"], *filter(None, [said["together"]])]:
        if pictured(look, elements, checks) is not None:
            continue
        check, receipt = look["check"], checks[look["check"]]["response"]["result"]
        manifest = receipt["plan"]["manifest"]
        if manifest.get("worlds"):
            yield _chances(receipt, check)
        else:
            term = terms(said, check, manifest).get(look["display"])
            yield dict(kind="plot", title=term["means"] if term else "All together", check=check, display=look["display"])


def terms(answer, index, manifest):
    """What the quantities of one check are in the topic, where a reading rests on it."""
    looks = answer.get("through") or []
    together = answer.get("together") or {}
    if index != together.get("check") and all(index != look["check"] for look in looks):
        return {}
    named = {look["lens"]: look["stands"] for look in looks}
    stages = [("", manifest["model"]), *((step["name"] + ".", step["model"]) for step in manifest["steps"])]
    return {prefix + item["quantity"]: item for prefix, lens in stages for item in named.get(lens, ())}
