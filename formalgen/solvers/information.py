"""Information checks a rule about entropy or mutual information, as Z3 reads it over a few variables."""

from ..solver_information import information as _binding
from . import Card


CARD = Card(
    name="information", kind="constraint", order=6, library="Information", asks="Does this rule about information always hold?",
    always="Checks a rule about entropy or information for up to six variables.", cannot="Can't check anything else.",
    run=_binding,
    binding='variables is a string of single letters, unit "bits". Each entry in assumptions '
            'and the target has coefficients (e.g. H(X), I(X;Y|Z) to integer or rational string), op (==, >=, <=) and rhs.',
    packages=("z3-solver",))
