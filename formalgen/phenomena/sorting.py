"""Sorting and segregation."""

from . import compare


SPEC = {
    "title": "Sorting and segregation",
    "native": "An agent considers one vacant site. It moves only if dissatisfied now and satisfied there.",
    "relation": "Move when current similar share < threshold ≤ candidate similar share.",
    "inputs": {
        "current_like": "similar occupied neighbors now",
        "current_total": "occupied neighbors now",
        "new_like": "similar neighbors after relocation",
        "new_total": "occupied neighbors after relocation",
        "threshold": "required similar fraction",
    },
    "outputs": {"move": "0 or 1", "final_share": "similar neighbor fraction after decision"},
    "domain": "Integer occupied counts 1 to 1000000, similar counts from zero to total, threshold in "
              "[0,1]. One feasible move with given neighborhoods.",
    "example": {"current_like": 1, "current_total": 4, "new_like": 3, "new_total": 4, "threshold": 0.5},
    "transfers": [{
        "target": "Seating choice",
        "mapping": "Sites become seats and similar neighbors are familiar people.",
        "limit": "An individual rule. Aggregate segregation requires repeated updates of a spatial "
                 "layout and a mixing baseline.",
    }],
    "sources": [
        "https://ccl.northwestern.edu/netlogo/models/Segregation",
    ],
}


def predict(current_like, current_total, new_like, new_total, threshold):
    for like, total in ((current_like, current_total), (new_like, new_total)):
        if not (1 <= total <= 1_000_000 and 0 <= like <= total and int(like) == like and int(total) == total):
            raise ValueError(SPEC["domain"])
    if not 0 <= threshold <= 1:
        raise ValueError(SPEC["domain"])
    before, after = current_like / current_total, new_like / new_total
    move = before < threshold <= after
    return dict(move=int(move), final_share=after if move else before)


def checks():
    return [
        compare("Satisfied at equality", predict(2, 4, 3, 4, 0.5)["move"], 0,
                method="two of four meets the requirement"),
        compare("Unacceptable vacancy", predict(0, 4, 1, 4, 0.5)["move"], 0,
                method="still fewer than two similar neighbors"),
        compare("Seat with familiar neighbors", predict(1, 4, 2, 3, 0.5)["final_share"], 2 / 3,
                method="relocate from a minority to a majority of familiar people"),
    ]
