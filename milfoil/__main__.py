"""Run Milfoil from the console script or python -m milfoil."""

import os

from formalgen import milfoil as solvers


def main(argv=None):
    # Match the hosted solver environment without changing Python library callers.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    # An agent may write SimPy or PyMC code for a desk on this computer. A hosted desk starts elsewhere, so it never does.
    if os.name == "posix":
        solvers.FULLER = "simpy", "pymc"
    return solvers.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
