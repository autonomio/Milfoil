#!/usr/bin/env python3
"""Derive the eight-schools reference summaries from pinned PosteriorDB archives."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


REVISION = "299b77cfbf813ba581620622b2826592512b5d98"
URL = f"https://github.com/stan-dev/posteriordb/blob/{REVISION}/posterior_database"
DATA_NAME = "eight_schools.json"
DRAWS_NAME = "eight_schools-eight_schools_noncentered.json"
DATA_SHA = "8e37cc01fe05b0e1779255e9bd386261f3d61daf7f75f02f72f38cdc9750531c"
DRAWS_SHA = "0858641e630c877103dba2b78beaf6bc1f39435fc43d2894c4dff5d609c7a264"


def load(path, member, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from pinned PosteriorDB revision {REVISION}")
    with ZipFile(BytesIO(raw)) as archive:
        return json.loads(archive.read(member))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "draws", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args(argv)
    data = load(args.data, DATA_NAME, DATA_SHA)
    chains = load(args.draws, DRAWS_NAME, DRAWS_SHA)
    stats = {}
    for name in ("mu", "tau", *(f"theta[{i}]" for i in range(1, data["J"] + 1))):
        values = np.asarray([chain[name] for chain in chains]).flatten()
        stats[name] = {"mean": round(float(values.mean()), 10), "sd": round(float(values.std(ddof=1)), 10),
                       "q05_q95": np.quantile(values, [0.05, 0.95]).round(10).tolist()}
    asset = {
        "id": "posteriordb/eight-schools", "data": data,
        "source": {
            "publisher": "Stan Developers and their Assignees", "version": "1.1.0", "revision": REVISION,
            "license": "BSD-3-Clause", "license_file": "PosteriorDB-BSD.txt",
            "likelihood_model": URL + "/models/pymc/eight_schools_noncentered.py",
            "data": {"url": URL + "/data/data/" + DATA_NAME + ".zip", "sha256": DATA_SHA},
            "reference_draws": {"url": URL + "/reference_posteriors/draws/draws/" + DRAWS_NAME + ".zip",
                                "sha256": DRAWS_SHA, "sampler": "Stan", "chains": len(chains),
                                "draws_per_chain": len(chains[0]["mu"])},
        },
        "reference": stats,
    }
    args.output.write_text(json.dumps(asset, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
