"""Run Milfoil from the console script or python -m milfoil."""

import os

from formalgen.milfoil import main as run


def main(argv=None):
    # Match the hosted solver environment without changing Python library callers.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
