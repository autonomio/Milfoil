"""One opportunity, a binary state and an action that can occur in either state."""

from itertools import permutations
from math import fsum
from statistics import mean, median

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


HOFMANN = "https://doi.org/10.1037/a0026545"
CANON = {
    "conditions": {
        "studies": ["R01", "R02", "R12"],
        "observe": "Name the actor, chosen goal, alternatives and window. Record capability, access, "
                   "social support, motivation, ease and whether a prompt was noticed.",
        "test": "Compare removing a barrier with adding a prompt. Count inaccessible windows separately.",
        "sources": ["https://behaviordesign.stanford.edu/resources/fogg-behavior-model",
                    "https://doi.org/10.1186/1748-5908-6-42"],
        "equations": ["behavior/action-log-odds"],
    },
    "experience": {
        "studies": ["R03", "R04"],
        "contemplative_observation": "SN 36.6 distinguishes painful feeling from the further distress of "
                                     "resistance. SN 12.2 relates contact, feeling, craving and clinging.",
        "observe": "Distinguish pleasant, unpleasant and neutral feeling. Separate an urge arising, noticing it, "
                   "reporting it and acting. A skipped probe is missing.",
        "test": "Compare spontaneous reports with independent probes. More reports may reflect better detection. "
                "Compare noticing with an equally long neutral pause, measuring baseline urge before assignment.",
        "sources": ["https://www.dhammatalks.org/suttas/SN/SN12_2.html",
                    "https://www.dhammatalks.org/suttas/SN/SN36_6.html",
                    "https://www.dhammatalks.org/suttas/MN/MN10.html",
                    "https://www.nature.com/articles/s41598-026-66405-4",
                    "https://doi.org/10.1093/ntr/nty126"],
        "equations": ["behavior/response", "behavior/report"],
    },
    "action": {
        "studies": ["R05", "R06", "R14"],
        "practice": "Śāntideva, Bodhicaryāvatāra 5.47–48. Examine the mind before acting or speaking "
                    "and pause when caught in attraction or aversion.",
        "observe": "Record intention before acting, waiting or declining, and the immediate and delayed costs of alternatives.",
        "test": "Vary reward timing while holding amounts fixed. Compare choices with and without the state.",
        "sources": [HOFMANN, "https://doi.org/10.1016/j.beproc.2008.12.017",
                    "https://doi.org/10.1901/jeab.1979.32-269",
                    "https://www.upaya.org/wp-content/uploads/2021/03/Santideva_bodhicaryavatara_skilton-and-crosby-trans.pdf#page=87"],
        "equations": ["behavior/discount", "behavior/matching"],
    },
    "adaptation": {
        "studies": ["R07", "R08", "R10", "R11"],
        "contemplative_observation": "MN 19 reports that recurrent patterns of thought incline the mind "
                                     "toward the same themes.",
        "observe": "Track repeated action and received reward independently in the same context.",
        "test": "Use learning (49) twice at the same cue. Change reward at fixed repetition. "
                "Compare expectation from reward with the trace from action.",
        "sources": ["https://www.dhammatalks.org/suttas/MN/MN19.html",
                    "https://doi.org/10.1037/rev0000120", "https://doi.org/10.1525/collabra.92949"],
        "equations": ["behavior/expectation", "behavior/habit"],
    },
    "transformation": {
        "studies": ["R09", "R13"],
        "practice": "SN 45.8 directs effort toward unskillful and skillful qualities of mind. "
                    "The directions below apply this distinction to switching between observed states.",
        "observe": "Track each wanted or unwanted pattern separately. Review consequences for self and others "
                   "before, during and after action.",
        "test": "Use switching (29) for starts and lapses, renewal (30) for time to return. "
                "Compare original groups after support ends. Use causation (58) only with sufficient pre-assignment strata.",
        "sources": ["https://www.dhammatalks.org/suttas/SN/SN45_8.html",
                    "https://www.dhammatalks.org/suttas/MN/MN61.html",
                    "https://doi.org/10.1038/s41586-021-04128-4"],
        "equations": ["behavior/transition"],
        "right_efforts": {
            "unwanted": {"absent": "prevent: decrease enter", "present": "abandon: increase leave"},
            "wanted": {"absent": "cultivate: increase enter", "present": "sustain: decrease leave"},
        },
    },
}

SPEC = {
    "basis": "model",
    "title": "Behavior change",
    "native": "Split a change in action between opportunity, state and response. Allow imperfect reports of the state.",
    "relation": "action = opportunity × (state × if_present + (1 − state) × if_absent). Each part of a change is what moving that "
                "factor alone does, averaged over every order in which the three can move. For reports replace the two "
                "response rates with sensitivity and false_positive. Bound joint reports and actions within each state.",
    "inputs": {
        "opportunity": "probability of an eligible window",
        "state": "probability of the state given eligibility",
        "if_present": "action probability given eligibility and state present",
        "if_absent": "action probability given eligibility and state absent",
        "opportunity_change": "added to opportunity",
        "state_change": "added to state",
        "present_change": "added to if_present",
        "absent_change": "added to if_absent",
        "sensitivity": "positive report probability given eligibility and state present",
        "false_positive": "positive report probability given eligibility and state absent",
    },
    "outputs": {
        "action": "active probability",
        "with_state": "joint probability of state and action per window",
        "without_state": "joint probability of state absence and action per window",
        "state_only": "probability of an eligible window with the state and no action",
        "change": "action after the changes minus action before",
        "from_opportunity": "part of it due to opportunity",
        "from_state": "part due to how often the state arises",
        "from_response": "part due to what people do with and without it",
        "reported": "positive report probability per window",
        "missed": "probability of a present state with a negative report per window",
        "reported_action_min": "least possible joint probability of positive report and action per window",
        "reported_action_max": "greatest possible joint probability of positive report and action per window",
    },
    "domain": "All probabilities in [0,1] for one population and window, also after the changes. Action requires eligibility. "
              "Use conditional rates from the same population. A zero-weight branch contributes nothing. "
              "Unknown state, report or action is missing, never absence. Report outputs use baseline rates. "
              "Defaults treat the recorded state as its own report. Modeling a distinct underlying state requires "
              "independent measurements or explicit assumptions about both reporting rates.",
    "example": {"opportunity": 1, "state": 0.5, "if_present": 0.75, "if_absent": 0.25, "opportunity_change": 0,
                "state_change": 0, "present_change": 0, "absent_change": 0, "sensitivity": 1, "false_positive": 0},
    "transfers": [
        {"target": "Urge and response",
         "mapping": "Measure urge before choice. Compare fewer urges with less action given an urge.",
         "limit": "Conditioning on a state changed by treatment can bias a causal comparison."},
        {"target": "Prompt detection",
         "mapping": "Use a noticed cue as the state. Allow action without that cue.",
         "limit": "A delivered prompt may go unnoticed. A self-initiated action can have other cues."},
    ],
    "sources": ["behavior/response", "behavior/report", HOFMANN, "https://causality.cs.ucla.edu/blog/index.php/2019/11/"],
    "canon": CANON,
}


@finite_inputs(SPEC)
def predict(opportunity, state, if_present, if_absent, opportunity_change=0, state_change=0, present_change=0,
            absent_change=0, sensitivity=1, false_positive=0):
    before = (opportunity, state, (if_present, if_absent))
    after = (opportunity + opportunity_change, state + state_change, (if_present + present_change, if_absent + absent_change))
    if not (0 <= sensitivity <= 1 and 0 <= false_positive <= 1
            and all(0 <= p <= 1 for o, s, response in (before, after) for p in (o, s, *response))):
        raise ValueError(SPEC["domain"])
    present = opportunity * state
    absent = opportunity * (1 - state)
    with_state = present * if_present
    without_state = absent * if_absent
    # Fréchet bounds in each stratum. Reporting and acting may depend on each other.
    reported = present * sensitivity + absent * false_positive
    low = (present * max(0, fsum((if_present, sensitivity, -1)))
           + absent * max(0, fsum((if_absent, false_positive, -1))))
    high = present * min(if_present, sensitivity) + absent * min(if_absent, false_positive)
    parts = [0, 0, 0]
    for order in permutations(range(3)):
        now = list(before)
        for k in order:
            start, now[k] = _action(*now), after[k]
            parts[k] += (_action(*now) - start) / 6
    return dict(action=min(opportunity, with_state + without_state), with_state=with_state,
                without_state=without_state, state_only=present * (1 - if_present), change=sum(parts),
                from_opportunity=parts[0], from_state=parts[1], from_response=parts[2],
                reported=min(opportunity, reported), missed=present * (1 - sensitivity),
                reported_action_min=min(low, opportunity), reported_action_max=min(high, opportunity))


def _action(opportunity, state, response):
    return opportunity * (state * response[0] + (1 - state) * response[1])


def sample(r):
    before = [r.random() for _ in range(4)]
    after = [r.choice([p, r.random()]) for p in before]
    names = list(SPEC["inputs"])
    moves = {name: b - a for name, a, b in zip(names[4:8], before, after)}
    return dict(zip(names, before)) | moves | dict(sensitivity=r.random(), false_positive=r.random())


def own_test():
    resisted, rare = predict(1, .5, .5, .1), predict(1, .2, .9, .15)
    fewer, weaker = predict(1, .5, .8, .2, state_change=-.25), predict(1, .5, .8, .2, present_change=-.3)
    return [
        shows("Two groups act equally often", resisted["action"], "=", rare["action"]),
        shows("One feels the urge and resists it far more often", resisted["state_only"], ">", 10 * rare["state_only"]),
        shows("Action falls as much through fewer urges", fewer["change"], "=", weaker["change"]),
        shows("as through a weaker response, and the parts tell which", fewer["from_response"], "=", weaker["from_state"]),
    ]


def invariants():
    def relabeled(x):
        other = x | dict(state=1 - x["state"], state_change=-x["state_change"], if_present=x["if_absent"], if_absent=x["if_present"],
                         present_change=x["absent_change"], absent_change=x["present_change"],
                         sensitivity=x["false_positive"], false_positive=x["sensitivity"])
        here, there = predict(**x), predict(**other)
        return here["action"] + 3 * here["change"] + 7 * here["from_state"], there["action"] + 3 * there["change"] + 7 * there["from_state"]

    def whole(x):
        keys = ("opportunity", "state", "if_present", "if_absent")
        moves = ("opportunity_change", "state_change", "present_change", "absent_change")
        after = predict(**{key: min(1, max(0, x[key] + x[move])) for key, move in zip(keys, moves)})
        y = predict(**x)
        return y["from_opportunity"] + y["from_state"] + y["from_response"], after["action"] - y["action"]

    def complement(x):
        y = predict(**x)
        negative = predict(**x | dict(sensitivity=1 - x["sensitivity"], false_positive=1 - x["false_positive"]))
        return y["reported_action_min"] + negative["reported_action_max"], y["action"]

    def undone(x):
        keys = ("opportunity", "state", "if_present", "if_absent")
        moves = ("opportunity_change", "state_change", "present_change", "absent_change")
        back = {key: min(1, max(0, x[key] + x[move])) for key, move in zip(keys, moves)} | {move: -x[move] for move in moves}
        here, there = predict(**x), predict(**back)
        return (here["from_opportunity"] + 3 * here["from_state"] + 7 * here["from_response"],
                -there["from_opportunity"] - 3 * there["from_state"] - 7 * there["from_response"])

    return [holds("Relabeling the states and exchanging conditional rates preserves total action", sample, relabeled),
            holds("The least action with a positive report leaves the most with a negative report", sample, complement),
            holds("The three parts add up to the whole change", sample, whole),
            holds("Undoing a change reverses every part of it", sample, undone)]


def transfer_response(before, opportunity, state, peers):
    """Estimate current action when only other settings have reported their new response rates.

    Before and each member of a peer (before, after) pair give opportunity, if_present
    and if_absent. Only the change in opportunity predicts shifts in response odds.
    """
    import numpy as np

    def logit(p):
        return np.log(p) - np.log1p(-p)

    def changes(start, end):
        x = end["opportunity"] - start["opportunity"]
        rates = np.array([[r[k] for k in ("if_present", "if_absent")] for r in (start, end)])
        if not ((rates > 0) & (rates < 1)).all() or not all(0 <= r["opportunity"] <= 1 for r in (start, end)):
            raise ValueError("Peer opportunities must be probabilities and response rates strictly between zero and one.")
        return x, logit(rates[1]) - logit(rates[0])

    pairs = [changes(*pair) for pair in peers]
    if not pairs:
        raise ValueError("Need a reference setting observed before and after the change.")
    x, y = map(np.asarray, zip(*pairs))
    dx = x - x.mean()
    # Shrink the slope by one fifth and retain the average shift when all changes coincide.
    slope = .8 * (dx @ y) / (dx @ dx) if np.ptp(x) > 1e-12 else 0
    shift = y.mean(axis=0) + slope * (opportunity - before["opportunity"] - x.mean())
    base = [before["if_present"], before["if_absent"]]
    if not all(0 <= p <= 1 for p in (before["opportunity"], *base)):
        raise ValueError(SPEC["domain"])
    # Finite shifts in odds preserve a baseline probability of zero or one.
    present, absent = [float(np.exp(-np.logaddexp(0, -logit(p) - d))) if 0 < p < 1 else p for p, d in zip(base, shift)]
    return dict(action=predict(opportunity, state, present, absent)["action"], if_present=present, if_absent=absent)


def follow_through(intention, responses):
    """Use one (action given yes, action otherwise) pair per independent study of the same behavior.

    Move away from stated intention only as far as at least two studies unanimously support.
    The envelope is a description of transfer across these studies, not a confidence interval.
    """
    if not 0 <= intention <= 1:
        raise ValueError(SPEC["domain"])
    actions = [predict(1, intention, present, absent)["action"] for present, absent in responses]
    low, high = (min(actions), max(actions)) if len(actions) >= 2 else (0, 1)
    return dict(action=min(high, max(low, intention)), low=low, high=high, studies=len(actions))


def _transit(before, opportunity, state, transit, peers):
    """Estimate solo driving when current public transit use among commuters is also known."""
    import numpy as np

    def base(start, vehicles, share):
        fixed = _action(1, vehicles, (start["if_present"], start["if_absent"]))
        return fixed * (1 - share) / (1 - start["transit"])

    def features(start):
        return start["if_present"], start["transit"]

    # Only peers supply a current response. Use their change beyond the transit adjustment.
    gap = np.array([_action(1, b["state"], (b["if_present"], b["if_absent"])) - base(a, b["state"], b["transit"])
                    for a, b in peers])
    x = np.array([features(a) for a, _ in peers])
    scale = np.where(x.std(0) > 0, x.std(0), 1)
    dx = (x - x.mean(0)) / scale
    slope = np.linalg.solve(dx.T @ dx + len(peers) * np.eye(2), dx.T @ gap)
    shift = (features(before) - x.mean(0)) / scale @ slope
    fixed = base(before, state, transit)
    return tuple(opportunity * p for p in (fixed + gap.mean() + shift, fixed, fixed + gap.mean()))


def _consensus(intention, groups):
    """Use median rates only where the other papers' intention gaps all point the same way."""
    gaps = [mean(s[1] - s[2] for s in group) for group in groups]
    if len(gaps) < 2 or min(gaps) <= 0 <= max(gaps):
        return intention
    rates = [median(mean(s[i] for s in group) for group in groups) for i in (3, 4)]
    return _action(1, intention, rates)


def evidence():
    """Compare transfer across locations and across papers, keeping each source together."""
    commutes, intentions = table("commutes"), table("intentions")
    transit, panels = table("commute_transit"), table("action_panels")
    within, between = {}, {}
    states = {row["state"]: list(map(_commute, *(row[key] for key in commutes["columns"][1:])))
              for row in commutes["rows"]}
    for row in transit["rows"]:
        for (inputs, _), share in zip(states[row["state"]], row["transit"], strict=True):
            inputs["transit"] = share
    for name, ((before, drove), *later) in states.items():
        within[name] = []
        for year, (now, drive) in enumerate(later, 1):
            peers = [(series[0][0], series[year][0]) for k, series in states.items() if k != name and not held_back(k)]
            updated, base, shifted = _transit(before, now["opportunity"], now["state"], now["transit"], peers)
            current = transfer_response(before, now["opportunity"], now["state"], peers)
            going = now["opportunity"] - before["opportunity"]
            fixed = _action(now["opportunity"], now["state"], (before["if_present"], before["if_absent"]))
            drift = mean(_action(1, now["state"], (b["if_present"] - a["if_present"], b["if_absent"] - a["if_absent"]))
                         for a, b in peers)
            within[name].append([100 * abs(guess - drive) for guess in (
                updated, current["action"], fixed, drove + going, drove * now["opportunity"] / before["opportunity"],
                fixed + now["opportunity"] * drift, base, shifted)])

    # Several papers report separate samples. A paper must never help forecast another of its own samples.
    papers = {}
    for row in intentions["rows"] + panels["rows"]:
        people = row["meant_to"] + row["others"]
        meant, did = row["meant_to"] / people, (row["and_did"] + row["and_did_too"]) / people
        papers.setdefault(row["paper"], []).append((row["behavior"], meant, did, row["and_did"] / row["meant_to"],
                                                   row["and_did_too"] / row["others"]))
    rates = {paper: mean(did for _, _, did, *_ in samples) for paper, samples in papers.items()}
    for paper, samples in papers.items():
        others = [v for k, v in papers.items() if k != paper and not held_back(k)]
        between[paper] = []
        for behavior, meant, did, *_ in samples:
            alike = [group for group in others if group[0][0] == behavior]
            pool = alike if len(alike) >= 3 else others
            present, absent = (mean(mean(s[i] for s in group) for group in pool) for i in (3, 4))
            previous = predict(1, meant, present, absent)["action"]
            comparable = [(mean(s[3] for s in group), mean(s[4] for s in group)) for group in alike]
            guess = follow_through(meant, comparable)["action"]
            between[paper].append([100 * abs(g - did) for g in (
                _consensus(meant, alike), guess, previous, meant, usual(rates, paper))])
    fixed_rates = "the state's 2019 response rates"
    borrowed = "borrowing average response rates"
    return [
        versus(within, rivals=["the earlier response odds forecast", fixed_rates, "solo driving that falls point for point with commuting",
                               "the same share of those who go out", "the mean shift in response rates elsewhere",
                               "adjusting only for transit", "the mean shift after adjusting for transit"],
               unit="U.S. states' commuters", error="points off the share driving alone", source=commutes["source"],
               locator=" ".join([commutes["locator"], transit["source"], transit["locator"]]),
               gives="action", times=(.01,), variants={fixed_rates: {}},
               scope="Estimate solo driving in 2021 to 2024 given current commuting, vehicle availability and transit use. "
                     "Use 2019 driving and transit shares to estimate residual shifts from same-year development peers. "
                     "Repeat comparison on the same states."),
        versus(between, rivals=["the nearest forecast from comparable papers", borrowed, "counting everyone who said they would",
                                "the usual action rate in other papers"], unit="papers",
               error="points off the share that did it", source=intentions["source"],
               locator=" ".join([intentions["locator"], panels["source"], panels["locator"]]),
               gives="action", times=(.01,), variants={borrowed: {}},
               scope="Use median response rates when two or more other development papers on this behavior all overestimate "
                     "or all underestimate action from intention. Each paper contributes once. Published counts were visible during collection."),
    ]


def _commute(workers, at_home, no_vehicle, drive_with, drive_without):
    """The lens inputs for one year, and the share of all workers who drove alone."""
    going = workers - at_home
    inputs = dict(opportunity=going / workers, state=1 - no_vehicle / going,
                  if_present=drive_with / (going - no_vehicle), if_absent=drive_without / no_vehicle)
    return inputs, (drive_with + drive_without) / workers


def checks():
    # Of 100 windows, 80 are eligible. Of those, 20 have the state and 60 do not.
    case = predict(0.8, 0.25, 0.75, 0.1, sensitivity=0.6, false_positive=0.05)
    # Then the state turns up in 40 of the 80 and the response to it drops to one in two.
    moved = predict(0.8, 0.25, 0.75, 0.1, state_change=0.25, present_change=-0.25)
    return [compare(key, case[key], count / 100, method="count outcomes in 100 synthetic windows")
            for key, count in dict(with_state=15, without_state=6, state_only=5, action=21,
                                   reported=15, missed=8, reported_action_min=7, reported_action_max=15).items()] + [
        compare("Change", moved["change"], 0.03, method="24 of 100 windows after and 21 before"),
        compare("Part due to more frequent states", moved["from_state"], 0.105,
                method="mean of 13 windows with the old response and 8 with the new one"),
    ]


def observations():
    inputs = dict(opportunity=1, state=0.42, if_present=0.174, if_absent=0.696)
    return dict(kind="calibration", source=HOFMANN, locator="Hofmann et al. (2012), Results, "
                "descriptive statistics and test of core model (Fig. 2)",
                scope="One window per reported desire. The state is attempted resistance. Mix the published "
                      "regression probabilities using the descriptive resistance rate. The overall rate comes "
                      "from the same study. This is neither a held-out test nor an effect of training.",
                reports=7827, inputs=inputs, estimated_action=predict(**inputs)["action"], reported_action=0.48)
