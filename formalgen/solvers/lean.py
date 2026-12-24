"""Lean audits a proof certificate on this computer. Its files come only from a trusted plan."""

from ..solver_legacy import lean as _binding
from . import Card, Files


def _resolve(binding, base):
    for key in ("lean_certificate", "lean_project"):
        if isinstance(binding.get(key), str) and binding[key].strip():
            binding[key] = str(base / binding[key])


def _named(binding):
    certificate = binding.get("lean_certificate")
    return [certificate] if certificate else []


CARD = Card(
    name="lean", kind="proof", order=9, library="Lean", asks="Does the proof hold?",
    always="Always audits the named theorem against the stated proposition and allowed axioms.",
    cannot="Can't run without a trusted plan.", run=_binding, offered=False, files=Files(_resolve, _named))
