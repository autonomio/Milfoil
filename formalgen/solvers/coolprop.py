"""CoolProp reads a property of a real fluid in a given state."""

from ..solver_thermo import coolprop as _binding
from . import Card


CARD = Card(
    name="coolprop", kind="simulation", order=7, library="CoolProp", asks="What is this fluid like in this state?",
    always="Checks a property of a fluid in a given state.", cannot="Can't check anything else.", run=_binding,
    binding='fluid, output code, state (two distinct property codes to numbers), target [low,high] in SI.',
    packages=("CoolProp",))
