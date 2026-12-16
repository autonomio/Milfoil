# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.18.1", "pandas==3.1.2", "pyreadstat==1.3.8", "rdata==1.1.0"]
# ///
"""Recompute public atlas checks with Milfoil. Run uv run --with . benchmark/behavior.py.

Download to temporary storage, verify content before parsing and retain only aggregate results.
HeartSteps V1 by Klasnja et al. (CC BY 4.0). See docs/behavior.md for sources and transformations.
"""

import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pyreadstat
import rdata

from milfoil import analyze_behavior

FILES = {
    "finaldata.csv": (
        "https://raw.githubusercontent.com/alessandro992/A-large-multi-site-test-of-self-administered-mindfulness/5f8df77/finaldata.csv",
        "bd4f57642c72e32d9a2289ede8dddfb970a68ab07e3d318776b7a11d57887561",
    ),
    "heart.csv": (
        "https://raw.githubusercontent.com/klasnja/HeartStepsV1/3016391de426116bdef41880d72bc8cd4b9b2477/data_files/suggestions.csv",
        "60ee7896183d7084a084f9a6e8ef2d0afea2e7fecdb41d6b15382ce1745c5ddb",
    ),
    "bell.rds": (
        "https://osf.io/download/mtcfa/",
        "d7abef054a6734a6c1deec561ef5a015d3378f9030ec777c34c7e7f8395be73c",
    ),
    "blanke.sav": (
        "https://osf.io/download/y7qsn/",
        "f3e383e3b4bd191188db98ec78a440d63fd14a6488a00bb5dd76cfa609c6f133",
    ),
    "app.csv": (
        "https://osf.io/download/akq8s/",
        "22c0328e62157cce5d54e92828955d13fc39e317ad57fa87fad82d6e03e8e6eb",
    ),
}


def get(folder, name):
    path = Path(folder) / name
    url, expected = FILES[name]
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--proto", "=https", url, "-o", str(path)], check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{name} changed. Inspect the release and schema before updating.")
    return path


def verify(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)
    return actual


def heartsteps(path):
    # Reconstruct the study clock using the authors' decision-slot convention.
    starts, points, rows = {}, [], []
    with path.open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            if not r["decision.index.nogap"]:
                continue
            person = r["user.index"]
            j = int(float(r["decision.index.nogap"]))
            if j == 0:
                starts[person] = int(r["sugg.select.slot"]) - 1
            day = (j + starts[person]) // 5
            if day > 41 or not r["send.active"] or r["avail"] != "True":
                continue
            rows.append(
                dict(
                    person=person,
                    assigned=int(r["send"] == "True"),
                    day=day,
                    available=True,
                    probability=0.6,
                    prior=float(r["jbsteps30pre.zero"]),
                    phone=float(r["gfsteps30"]) if r["gfsteps30"] else None,
                    wrist=float(r["jbsteps30"]) if r["jbsteps30"] else None,
                )
            )
            points.append(
                dict(
                    person=person,
                    assigned=int(r["send"] == "True"),
                    probability=0.6,
                    outcome=math.log(0.5 + float(r["jbsteps30.zero"])),
                    moderators=[day],
                    baseline=[math.log(0.5 + float(r["jbsteps30pre.zero"])), day],
                )
            )
    full = analyze_behavior("R14", dict(points=points))["estimates"]
    sensors = analyze_behavior("D01", dict(rows=rows))["estimates"]
    time = full["models"]["moderated"]
    for row in points:
        row["holdout"] = row["moderators"][0] >= 28
    hold = analyze_behavior("R14", dict(points=points))["estimates"]["models"]
    return dict(
        available=verify(full["available"], 6061),
        missing=verify([sensors[k + "_observed"]["missing"] for k in ("phone", "wrist")], [2551, 552]),
        zero=verify(sensors["wrist_zero"]["models"]["moderated"]["coefficients"], time["coefficients"]),
        coefficients=verify(time["coefficients"][-2:], [0.5074368713892604, -0.0184842670146473]),
        cluster_se=verify(time["person_se"][-2:], [0.15051007706001243, 0.0060966361538914516]),
        later_mse=verify(
            [hold[k]["holdout"]["mse"] for k in ("none", "constant", "moderated")],
            [7.526508152270167, 7.557452146977217, 7.521247884767269],
        ),
    )


def bell(path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing constructor for R class.*")
        d = rdata.read_rds(str(path), default_encoding="latin1")
    d = d.sort_values(["ID", "days_since_download"])
    rows = [
        dict(
            person=str(r.ID),
            day=int(r.days_since_download),
            assigned="ZXY".index(r.subversion),
            probabilities=[0.4, 0.3, 0.3],
            opened=int(r.primary_outcome),
            later=int(r.outcome_24hour),
        )
        for r in d.itertuples()
    ]
    estimates = analyze_behavior("D02", dict(rows=rows))["estimates"]
    # Independent reference, estimator_EMEE.R with no controls or moderators, target p = .5.
    pooled = [
        [estimates[endpoint]["pooled"][k][0] for k in ("log_ratio", "person_se", "adjusted_se")]
        for endpoint in ("opened", "later")
    ]
    daily = d.primary_outcome.to_numpy(dtype=int).reshape(349, 30)
    histories = [dict(pattern="opened", direction="wanted", states=row[:20].tolist()) for row in daily]
    args = dict(histories=histories, initial=float(daily[:, 19].mean()), seconds=86400, horizon=86400)
    path = [
        analyze_behavior("R09", dict(**args, forecast_steps=t))["estimates"]["patterns"][0] for t in range(1, 11)
    ]
    return dict(
        entry=verify(path[0]["enter"]["risk"], 489 / 5913),
        excursion=verify(
            pooled,
            [
                [1.246936995385, 0.0981140881594, 0.0984178505394],
                [0.2128287423933, 0.0335626058335, 0.0336920586025],
            ],
        ),
        exit=verify(path[0]["leave"]["risk"], 533 / 718),
        forecast=verify(float(np.mean([r["forecast"]["active"] for r in path])), 0.09950854216634),
        observed=verify(float(daily[:, 20:].mean()), 203 / 3490),
    )


def blanke(path):
    x, _ = pyreadstat.read_sav(str(path))
    x = x[x.a_ftl <= 54].sort_values(["ID_anonym", "a_ftl"])
    good = (x.A_miss == 2) & x[["M_Att1", "M_noju1", "M_rum1", "M_bekuem"]].notna().all(axis=1)
    same = (x.ID_anonym == x.ID_anonym.shift(-1)) & (x.a_ftl.shift(-1) == x.a_ftl + 1)
    same &= (x.A_time.dt.date == x.A_time.shift(-1).dt.date) & (x.A_time < x.A_time.shift(-1))
    x = x.assign(future=x.M_rum1.shift(-1).where(same & good.shift(-1, fill_value=False) & (x.a_ftl != 36)))
    rows = [
        dict(
            person=str(r.ID_anonym),
            current=int(r.M_rum1),
            holdout=bool(r.a_ftl > 36),
            next_rating=None if np.isnan(r.future) else int(r.future),
            predictors=[r.M_bekuem, r.M_Att1, 6 - r.M_noju1],
        )
        for r in x[good].itertuples()
    ]
    fit = analyze_behavior("R04", dict(ratings=rows, ordinal=False))["estimates"]["lagged"]

    # Original OSF coding, six prompts per study day. Reverse the judgment item
    # once here. The harmonized P06 input already has this direction.
    def level(v):
        return None if np.isnan(v) else int(v)

    prompts = [
        dict(
            id=str(r.ID_anonym),
            day=(int(r.a_ftl) - 1) // 6 + 1,
            beep=int(r.a_ftl),
            time=r.A_time.hour + r.A_time.minute / 60 + r.A_time.second / 3600 if r.A_miss == 2 else 0.0,
            miss_status=int(r.A_miss != 2),
            attention_present=level(r.M_Att1),
            nonjudgmental_feelings=level(6 - r.M_noju1),
            ruminate_feelings=level(r.M_rum1),
        )
        for r in x.itertuples()
    ]
    ordinal = analyze_behavior("P06", dict(rows=prompts, cutoff_day=7))["estimates"]
    errors = [ordinal[k]["heldout"]["mse"] for k in ("lag", "forward", "reverse")]
    # Independent R cumulative logits with ridge 0.05, BFGS and free cutpoints.
    np.testing.assert_allclose(errors, [1.6941827, 1.69681526, 1.57750959], atol=1.0e-4, rtol=0)
    return dict(
        held_out=verify(fit["full"]["holdout"]["n"], 845),
        ordinal_pairs=verify(
            [ordinal["forward"]["n"], ordinal["forward"]["heldout"]["n"], ordinal["skipped"]], [1742, 845, 563]
        ),
        ordinal_mse=errors,
        mse=verify([fit[k]["holdout"]["mse"] for k in ("prior", "full")], [1.6711407980123085, 1.636107138959337]),
    )


def one_sec(path):
    rows = []
    totals = {str(i): dict(arm=str(i), time=280, attempts=0, completed=0) for i in range(1, 7)}
    with path.open(encoding="utf-8") as file:
        for r in csv.DictReader(file, delimiter=";"):
            cell = totals[r["week"]]
            rows.append(
                dict(
                    participantUuid=r["participantUuid"],
                    week=int(r["week"]),
                    action=r["action"],
                    secondsSinceOneSecSetup=float(r["secondsSinceOneSecSetup"]),
                )
            )
            cell["attempts"] += 1
            cell["completed"] += int(r["action"] == "openedApp")
    results = analyze_behavior("R01", dict(exposures=list(totals.values())))["estimates"]
    first, last = (results[j]["counts"] for j in ("1", "6"))
    paired = analyze_behavior("D03", dict(rows=rows))["estimates"]["paired"]
    return dict(
        paired_users=verify(paired["n"], 268),
        paired_reductions=verify(paired["reduction"], [0.2687907258675557, 0.5814412421659836, 0.3825385466137532]),
        attempts=verify(sum(v["counts"]["attempts"] for v in results.values()), 215134),
        change=verify(1 - last["completed"] / first["completed"], 0.24720833176674062),
        attempts_change=verify(1 - last["attempts"] / first["attempts"], 0.36897843213224846),
    )


def multisite(path):
    result = analyze_behavior("P12", dict(csv_text=path.read_text(encoding="utf-8"), held_sites=["utah"]))[
        "estimates"
    ]
    flow = result["flow"]
    return dict(
        flow=verify([flow["raw"], flow["retained"], result["sites"]], [6691, 2239, 37]),
        means=verify(
            [r["mean"] for _, r in sorted(result["arms"].items())],
            [1.94958159, 1.72836538, 1.72846482, 1.70105386, 1.67678792],
        ),
        heldout=verify(result["heterogeneous"]["heldout"]["n"], 130),
    )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(
            json.dumps(
                dict(
                    heartsteps=heartsteps(get(folder, "heart.csv")),
                    bell=bell(get(folder, "bell.rds")),
                    blanke=blanke(get(folder, "blanke.sav")),
                    one_sec=one_sec(get(folder, "app.csv")),
                    multisite=multisite(get(folder, "finaldata.csv")),
                ),
                indent=2,
                allow_nan=False,
            )
        )
