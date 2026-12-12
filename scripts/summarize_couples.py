"""Reproduce the pooled four-week results from a licensed local study ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


SHA256 = "65a67b71c0543b1b0ce55b5ac8224da2e695d574c9e5df779f855c5a7d489b20"
PERSON = ["couple_id", "participant_id"]
PROMPT = ["couple_id", "day_id", "eventIndex", "eventName"]
TIMES = ("Morning", "Day", "Evening")
OWN, PARTNER = "RS2.A.Partner", "RS2.P.Partner"


def describe(scores):
    return {"n": len(scores), "mean": f"{scores.mean():.4f}", "sd": f"{scores.std():.4f}"}


def correlations(frame):
    """Pool observations, then remove each respondent's mean on the same subset."""
    data = frame.set_index(PERSON)
    centered = data - data.groupby(level=PERSON).transform("mean")
    return {
        method: {key: f"{values.rs.corr(values[key]):.4f}" for key in values if key != "rs"}
        for method, values in (("pooled", data), ("within_person", centered))
    }


def summarize(events, post):
    scores = (events.RS1 + events.RS3 + 10 - events.RS4) / 3
    regular = events.eventName.isin(TIMES) & events.eventState.eq("Ok")
    prompts = events.assign(rs=scores).loc[regular].dropna(subset=["rs"])
    people = prompts.groupby(PERSON).rs.agg(["mean", "median"])
    weeks = (prompts.eventIndex - 1) // 35 + 1

    # Keep one report per partner at the same scheduled prompt, in both directions.
    groups = prompts.groupby(PROMPT)
    matched = (groups.rs.transform("size") == 2) & (groups.participant_id.transform("nunique") == 2)
    paired = prompts[PERSON + ["rs"]].assign(other=groups.rs.transform("sum") - prompts.rs)[matched]
    ratings = prompts[PERSON + ["rs", OWN, PARTNER]].dropna().rename(columns={OWN: "own", PARTNER: "partner"})

    # The post-study scale runs from 1 to 100 and RS3 is annoyance.
    completed = post.loc[post.ended.eq(True)].set_index(PERSON)
    recall = (completed.RS1 + completed.RS2 + 101 - completed.RS3) / 3
    linked = people.join(recall.rename("recall"), how="inner", validate="one_to_one").dropna()
    return {
        "all_rows": len(events),
        "complete_items": describe(scores.dropna()),
        "completed_prompts": {**describe(prompts.rs), "couples": prompts.couple_id.nunique()},
        "person_means": describe(people["mean"]),
        "time_of_day": {name: describe(prompts.rs[prompts.eventName == name]) for name in TIMES},
        "weeks": [describe(group.rs) for _, group in prompts.groupby(weeks)],
        "matched": {"couples": paired.couple_id.nunique(), "occasions": len(paired) // 2,
                    **correlations(paired)},
        "behavior_ratings": {"observations": len(ratings), "people": len(ratings.drop_duplicates(PERSON)),
                             **correlations(ratings)},
        "retrospective": {"people": len(linked), **{
            key: f"{linked.recall.corr(linked[key]):.4f}" for key in ("mean", "median")}},
    }


def from_archive(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected couples archive digest")
        stream.seek(0)
        with ZipFile(stream) as archive:
            def read(number, fields):
                with archive.open(f"zrce18mo99_fd{number}.tsv") as table:
                    return pd.read_csv(table, sep="\t", usecols=PERSON + fields)

            events = read(4, ["day_id", "eventIndex", "eventName", "eventState", "RS1", "RS3", "RS4", OWN, PARTNER])
            post = read(5, ["ended", "RS1", "RS2", "RS3"])
            return summarize(events, post)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(from_archive(parser.parse_args().archive), indent=2))
