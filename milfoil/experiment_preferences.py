"""Optional, read-only preference snapshots for two equally informative tests."""

import re

from formalgen.preferences import assess, estimate, explanation, validate_names


VERSION = "milfoil/preference/v1"


def _names(context, when, options):
    if (not isinstance(options, dict) or len(options) != 2
            or not all(isinstance(s, str) and s for s in (context, when, *options, *options.values()))
            or not all(re.fullmatch(r"(?:0|[1-9][0-9]*):[a-zA-Z0-9_.-]+", name) for name in options)
            or len(set(options.values())) != 2):
        raise ValueError("Map two distinct measurement tests to two distinct preference options.")
    validate_names(context, when, *options.values())


def snapshot(preferences, context, options, *, when=None):
    """Export active labels from a caller-selected Preferences context without logging a decision."""
    _names(context, "default" if when is None else when, options)
    pair = sorted(options.values())
    if when is None:
        scopes = preferences.scopes(context, *pair)
        if any(s != context and preferences.model((s, *pair))[1]["observations"] for s in scopes):
            raise ValueError("Select an explicit condition or default for this preference snapshot.")
        when = "default"
    scope = context if when == "default" else f"{context}@{when}"
    evidence, revision, _ = preferences.applicable((scope, *pair), dict(context=context, when=when))
    current, model = preferences.model((evidence, *pair), history=True)
    if current != revision:
        raise ValueError("Preferences changed during export. Take a new snapshot.")

    labels = []
    for row in model["history"]:
        if row["source"] == "reset":
            break
        labels.append({key: row[key] for key in ("source", "choice", "forecast") if key in row})
        if row["restart"]:
            break
    # Local ordinals preserve order and detect repeated entries without exporting event IDs.
    for i, label in enumerate(reversed(labels), 1):
        label["revision"] = i
    return dict(version=VERSION, context=context, when=evidence.partition("@")[2] or "default",
                options=options.copy(), labels=labels)


def _labels(data):
    if (not isinstance(data, dict) or data.keys() != {"version", "context", "when", "options", "labels"}
            or data["version"] != VERSION):
        raise ValueError(f"Expected a {VERSION} snapshot.")
    _names(data["context"], data["when"], data["options"])
    labels, choices = data["labels"], data["options"].values()
    if not isinstance(labels, list) or len(labels) > 16:
        raise ValueError("Use at most 16 recent preference labels.")
    active = []
    fields = {"revision", "source", "choice"}
    for i, row in enumerate(labels):
        if not isinstance(row, dict) or not fields <= row.keys() <= fields | {"forecast"}:
            raise ValueError("Each label needs a local revision, source and choice.")
        source = row["source"]
        if (type(row["revision"]) is not int or row["revision"] != len(labels) - i
                or source not in ("rule", "correction", "chat", "card") or row["choice"] not in choices
                or ("forecast" in row and row["forecast"] not in choices)
                or (source == "rule" and (len(labels) != 1 or "forecast" in row))
                or (source == "correction" and row["revision"] != 1)):
            raise ValueError("Use unique, newest-first labels from one active comparison or a single rule.")
        active.append(dict(row, restart=source in ("correction", "rule")))
    # A full window may omit earlier votes. For a shorter history we can check
    # the recorded majority, except at the correction that started this window.
    if len(active) < 16:
        for i, row in enumerate(active):
            if "forecast" in row and row["source"] != "correction":
                previous = [older["choice"] for older in active[i + 1:]]
                if 2 * previous.count(row["forecast"]) <= len(previous):
                    raise ValueError("A forecast must reflect a majority before the choice.")
    return active


def validate_preference(data, probes, point_count):
    """Validate a portable snapshot at compile time, without opening a memory store."""
    _labels(data)
    for test in data["options"]:
        point, readout = test.split(":")
        if readout not in probes or len(point) > len(str(point_count)) or int(point) >= point_count:
            raise ValueError(f"Unknown preference test {test!r}.")


def apply_preference(report, data, current=None):
    """Resolve an exact top-rate tie without changing the scientific ranking or replay."""
    labels = _labels(data)
    context, when, options = data["context"], data["when"], data["options"]
    if not options.keys() <= report["tests"].keys():
        raise ValueError("Preference tests do not match this experiment.")
    scientific, ranking = report["next_test"], report["ranking"]
    top = ranking[0]["bits_per_cost"] if ranking else 0
    tied = {row["test"] for row in ranking if row["bits_per_cost"] == top and top > 0}
    decision = dict(context=context, when=when, reason="ineligible", choice=None)
    result = dict(report, scientific_next_test=scientific, preference=decision)
    if "policy" in report or report["conflict"] or scientific not in options or not options.keys() <= tied:
        if current is not None:
            raise ValueError("The chosen tests must still tie at the top of the scientific ranking")
        return result

    model = estimate(labels)
    reason, choice, alternatives = assess(options, model, {}, False)
    decision.update(reason=reason, choice=choice, alternatives=alternatives)
    if current is not None:
        if current not in options:
            raise ValueError("Choose one of the two preference tests")
        choice = current
        decision.update(reason="explicit", choice=choice,
                        explanation=f"Selected {choice} for this decision from two tied tests.")
    elif reason == "ask":
        decision["card"] = dict(title=f"Which approach do you prefer for {context}?",
                                options=[*sorted(options), "It depends", "Neither"])
    else:
        scope = context if when == "default" else f"{context}@{when}"
        decision["explanation"] = explanation(context, dict(decision, model=model, match=options, evidence=scope))
    result["next_test"] = choice
    if choice is None:
        result.pop("untried_test", None)
    elif choice in {event["test"] for event in report["history"]}:
        # The scientific pick is untried whenever just one of the tied tests is.
        result.setdefault("untried_test", scientific)
    return result
