"""CalculiX runs finite-element decks on this computer and reads the result. Its files come only from a trusted plan."""

from ..solver_legacy import calculix as _binding
from . import Card, Files


def _resolve(binding, base):
    if "calculix_deck_files" in binding:
        paths = binding["calculix_deck_files"]
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise ValueError("calculix_deck_files must be an array of strings")
        binding["calculix_deck_files"] = [str(base / path) for path in paths]


def _named(binding):
    decks = binding.get("calculix_deck_files", [])
    if not isinstance(decks, list):
        raise ValueError("Expected a list of CalculiX decks")
    return list(decks)


CARD = Card(
    name="calculix", kind="physical_simulation", order=10, library="CalculiX", asks="How does the part bear its load?",
    always="Always runs the decks on at least two meshes and checks that the readouts converge.",
    cannot="Can't run without a trusted plan.", run=_binding, offered=False, files=Files(_resolve, _named))
