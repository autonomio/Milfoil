"""Stand-ins for an engine's work, for the fence tests. A claim's process imports them by name, as it imports an engine."""

import time

from formalgen.milfoil import CARDS
from formalgen.solver_evidence import Evidence


def spin(claim):
    """Work that never settles."""
    while True:
        pass


def hog(claim):
    """Work that holds more memory the longer it runs, about 640 MB a second, with little computing."""
    held = []
    while True:
        held.append(bytearray(64 << 20))
        held[-1][::4096] = b"x" * len(range(0, 64 << 20, 4096))
        time.sleep(0.1)


def refuse(claim):
    raise ValueError("x needs a low below its high")


def fail(claim):
    raise KeyError("x")


def quick(claim):
    """An answer straight away, from the engine the claim is named after."""
    return Evidence(claim.id, claim.id, CARDS[claim.id].kind, "supported", {"says": "Quick."})
