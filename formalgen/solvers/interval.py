"""Interval arithmetic encloses an expression over a box of ranges, exactly. Saved plans still use it, but people pick Z3."""

from ..solver_bounds import interval as _binding
from . import Card


CARD = Card(
    name="interval", kind="bound", order=8, library="Interval", asks="Can these ranges carry the result past its target?",
    always="Always encloses the expression over the whole box, with exact endpoints.",
    cannot="Can't show which values break the target.", run=_binding,
    binding='box maps variable names to [low,high], expression is a variable, number or '
            'nested ["+" or "-" or "*",left,right], target is [low,high]. '
            'Use integers or quoted exact decimals and fractions. Reuse an endpoint from '
            '["profiles","mathematical_possibility",0,"evidence",0,"details","enclosure",0].',
    offered=False)
