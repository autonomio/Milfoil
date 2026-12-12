"""Matching and partner choice."""

from . import compare


SPEC = {
    "title": "Matching and partner choice",
    "native": "Two applicants propose to two single-place programs with strict complete preferences. "
              "Rejections are final.",
    "relation": "Each applicant applies to their favorite program. If both apply together, the "
                "preferred applicant stays and the other moves.",
    "inputs": {
        "first": "favorite program of applicant 0",
        "second": "favorite program of applicant 1",
        "program0": "preferred applicant at program 0",
        "program1": "preferred applicant at program 1",
    },
    "outputs": {
        "assignment0": "program for applicant 0",
        "assignment1": "program for applicant 1",
        "proposals": "total number of applications",
    },
    "domain": "Every preference is 0 or 1. Both sides find both options acceptable. One place per "
              "program. Applicant-proposing rule.",
    "example": {"first": 0, "second": 0, "program0": 1, "program1": 0},
    "transfers": [{
        "target": "Pairing jobs to machines",
        "mapping": "Jobs rank two machines, and each machine ranks the jobs by its own priority.",
        "limit": "Preference stability need not minimize completion time or maximize total output.",
    }],
    "sources": [
        "https://www.nobelprize.org/uploads/2018/06/shapley-lecture.pdf#page=1",
    ],
}


def predict(first, second, program0, program1):
    if any(v not in (0, 1) for v in (first, second, program0, program1)):
        raise ValueError(SPEC["domain"])
    winner = (program0, program1)[int(first)]
    assignment = int(first) if first != second or winner == 0 else 1 - int(first)
    return dict(assignment0=assignment, assignment1=1 - assignment, proposals=2 + int(first == second))


def checks():
    return [
        compare("Distinct choices", predict(1, 0, 0, 1)["assignment0"], 1,
                method="both applicants obtain their top choice"),
        compare("Shared favorite", predict(0, 0, 1, 0)["assignment0"], 1,
                method="program zero would form a blocking pair with applicant one otherwise"),
        compare("Job reassignment", predict(1, 1, 0, 0)["proposals"], 3,
                method="two original requests and one reassignment"),
    ]
