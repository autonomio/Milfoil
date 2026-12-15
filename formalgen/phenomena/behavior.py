"""One opportunity, a binary state and an action that can occur in either state."""

from . import compare, finite_inputs


HOFMANN = "https://doi.org/10.1037/a0026545"
CANON = {
    "conditions": {
        "observe": "Name the actor, chosen goal, alternatives and window. Record capability, access, "
                   "social support, motivation, ease and whether a prompt was noticed.",
        "test": "Compare removing a barrier with adding a prompt. Count inaccessible windows separately.",
        "sources": ["https://behaviordesign.stanford.edu/resources/fogg-behavior-model",
                    "https://doi.org/10.1186/1748-5908-6-42"],
        "equations": ["behavior/action-log-odds"],
    },
    "experience": {
        "contemplative_observation": "SN 36.6 distinguishes painful feeling from the further distress of "
                                     "resistance. SN 12.2 relates contact, feeling, craving and clinging.",
        "observe": "Distinguish pleasant, unpleasant and neutral feeling. Record onset and duration "
                   "of an urge separately from the response.",
        "test": "Compare recognizing an urge with an equally long neutral pause. Measure the urge before assignment.",
        "sources": ["https://www.dhammatalks.org/suttas/SN/SN12_2.html",
                    "https://www.dhammatalks.org/suttas/SN/SN36_6.html",
                    "https://www.dhammatalks.org/suttas/MN/MN10.html",
                    "https://doi.org/10.1093/ntr/nty126"],
        "equations": ["behavior/response"],
    },
    "action": {
        "practice": "Śāntideva, Bodhicaryāvatāra 5.47–48. Examine the mind before acting or speaking "
                    "and pause when caught in attraction or aversion.",
        "observe": "Record acting, waiting or declining and the immediate and delayed costs of alternatives.",
        "test": "Vary reward timing while holding amounts fixed. Compare choices with and without the state.",
        "sources": [HOFMANN, "https://doi.org/10.1016/j.beproc.2008.12.017",
                    "https://doi.org/10.1901/jeab.1979.32-269",
                    "https://www.upaya.org/wp-content/uploads/2021/03/Santideva_bodhicaryavatara_skilton-and-crosby-trans.pdf#page=87"],
        "equations": ["behavior/discount", "behavior/matching"],
    },
    "adaptation": {
        "contemplative_observation": "MN 19 reports that recurrent patterns of thought incline the mind "
                                     "toward the same themes.",
        "observe": "Track repeated action and received reward independently in the same context.",
        "test": "Change reward at fixed repetition. Compare learning from outcomes with learning from doing.",
        "sources": ["https://www.dhammatalks.org/suttas/MN/MN19.html",
                    "https://doi.org/10.1037/rev0000120", "https://doi.org/10.1525/collabra.92949"],
        "equations": ["behavior/expectation", "behavior/habit"],
    },
    "transformation": {
        "practice": "SN 45.8 directs effort toward unskillful and skillful qualities of mind. "
                    "The directions below apply this distinction to switching between observed states.",
        "observe": "Track each wanted or unwanted pattern separately. Review consequences for self and others "
                   "before, during and after action.",
        "test": "Link successive opportunities. Compare entry, exit and recovery after support is withdrawn.",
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
    "title": "Behavior change",
    "native": "Split action at a necessary opportunity by a recorded state such as an urge.",
    "relation": "action = opportunity × (state × if_present + (1 − state) × if_absent)",
    "inputs": {
        "opportunity": "probability of an eligible window",
        "state": "probability of the state given eligibility",
        "if_present": "action probability given eligibility and state present",
        "if_absent": "action probability given eligibility and state absent",
    },
    "outputs": {
        "action": "active probability",
        "with_state": "joint probability of state and action per window",
        "without_state": "joint probability of state absence and action per window",
        "state_only": "probability of an eligible window with the state and no action",
    },
    "domain": "All probabilities in [0,1] for one population and window. Action requires eligibility. "
              "Use conditional rates from the same population. A zero-weight branch contributes nothing. "
              "Unknown state or action is missing, never absence.",
    "example": {"opportunity": 1, "state": 0.5, "if_present": 0.75, "if_absent": 0.25},
    "transfers": [
        {"target": "Urge and response",
         "mapping": "Measure urge before choice. Compare fewer urges with less action given an urge.",
         "limit": "Conditioning on a state changed by treatment can bias a causal comparison."},
        {"target": "Prompt detection",
         "mapping": "Use a noticed cue as the state. Allow action without that cue.",
         "limit": "A delivered prompt may go unnoticed. A self-initiated action can have other cues."},
    ],
    "sources": ["behavior/response", HOFMANN],
    "canon": CANON,
}


@finite_inputs(SPEC)
def predict(opportunity, state, if_present, if_absent):
    if not all(0 <= p <= 1 for p in (opportunity, state, if_present, if_absent)):
        raise ValueError(SPEC["domain"])
    present = opportunity * state
    with_state = present * if_present
    without_state = opportunity * (1 - state) * if_absent
    return dict(action=min(opportunity, with_state + without_state), with_state=with_state,
                without_state=without_state, state_only=present * (1 - if_present))


def checks():
    # Of 100 windows, 80 are eligible. Of those, 20 have the state and 60 do not.
    case = predict(0.8, 0.25, 0.75, 0.1)
    return [compare(key, case[key], count / 100, method="count outcomes in 100 synthetic windows")
            for key, count in dict(with_state=15, without_state=6, state_only=5, action=21).items()]


def observations():
    inputs = dict(opportunity=1, state=0.42, if_present=0.174, if_absent=0.696)
    return dict(kind="calibration", source=HOFMANN, locator="Hofmann et al. (2012), Results, "
                "descriptive statistics and test of core model (Fig. 2)",
                scope="One window per reported desire. The state is attempted resistance. Mix the published "
                      "regression probabilities using the descriptive resistance rate. The overall rate comes "
                      "from the same study. This is neither a held-out test nor an effect of training.",
                reports=7827, inputs=inputs, estimated_action=predict(**inputs)["action"], reported_action=0.48)
