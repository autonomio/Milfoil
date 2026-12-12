#!/usr/bin/env python3
"""Build the QUDT dimension index from two pinned Turtle files using RDFLib."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from rdflib import Graph, Namespace, RDF


REVISION = "91870e1e281e5ce048e019eb5871832f2ee69f1d"
URL = f"https://github.com/qudt/qudt-public-repo/blob/{REVISION}/src/main/rdf/vocab"
UNITS = "0fd10340a9ff300137f5619a99c648f84ac915a412243a5d40873999f3ddb7b4"
VECTORS = "0124777a197e31615f299d8013d608fa19e492b6cc10521673bdac20d6840d7e"
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT_NS = "http://qudt.org/vocab/unit/"
BASIS = ["mol", "A", "m", "cd", "kg", "K", "s"]
VECTOR_PATTERN = re.compile("".join(fr"{axis}(-?\d+(?:\.\d+)?)" for axis in "AELIMHT") + "D[01]")


def load(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from pinned QUDT revision {REVISION}")
    return Graph().parse(data=raw.decode(), format="turtle")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("units", "vectors", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args(argv)
    units, vectors = load(args.units, UNITS), load(args.vectors, VECTORS)
    dimension_ids, dimensions = {}, {}
    for unit in units.subjects(RDF.type, QUDT.Unit):
        if not str(unit).startswith(UNIT_NS):
            continue
        vector = units.value(unit, QUDT.hasDimensionVector, any=False)
        if vector is None or (vector, RDF.type, QUDT.QuantityKindDimensionVector) not in vectors:
            raise ValueError(f"No declared vector for {unit}")
        identifier = str(vector).rsplit("/", 1)[-1]
        dimension_ids[str(unit).removeprefix(UNIT_NS)] = identifier
        if identifier == "NotApplicable":
            dimensions[identifier] = None
            continue
        match = VECTOR_PATTERN.fullmatch(identifier.replace("dot", "."))
        if match is None:
            raise ValueError(f"Unrecognized vector {identifier}")
        dimensions[identifier] = [value if "." in value else int(value) for value in match.groups()]

    source = {
        "publisher": "QUDT.org", "version": "3.5.4", "revision": REVISION,
        "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_file": "QUDT-CC-BY-4.0.txt",
        "changes": "Extracted the unit-to-vector links and decoded the seven SI base exponents.",
        "units": {"url": URL + "/unit/VOCAB_QUDT-UNITS-ALL.ttl", "sha256": UNITS},
        "vectors": {"url": URL + "/dimensionvectors/VOCAB_QUDT-DIMENSION-VECTORS.ttl", "sha256": VECTORS},
    }
    header = json.dumps({"source": source, "basis": BASIS}, indent=2)[:-2]
    sections = []
    for name, mapping in (("dimensions", dimensions), ("units", dimension_ids)):
        rows = [f"    {json.dumps(key)}: {json.dumps(value)}" for key, value in sorted(mapping.items())]
        sections.append(f"  {json.dumps(name)}: {{\n" + ",\n".join(rows) + "\n  }")
    args.output.write_text(header + ",\n" + ",\n".join(sections) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
