"""Run Milfoil from the console script or python -m milfoil."""

import os

from formalgen import milfoil as solvers


def main(argv=None):
    # Match the hosted solver environment without changing Python library callers.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    # While a command runs, an agent may write code beside a model for it, and solvers that run only on this computer
    # may run. A hosted desk starts elsewhere, so it never does.
    before = solvers.FULLER, solvers.LOCAL
    if os.name == "posix":
        solvers.FULLER = solvers.CODE
    solvers.LOCAL = True
    try:
        return solvers.main(argv)
    finally:
        solvers.FULLER, solvers.LOCAL = before


if __name__ == "__main__":
    raise SystemExit(main())
