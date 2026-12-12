"""Local exploratory test of heat exchange as a predictor of next-prompt satisfaction.

Run python -m scripts.check_couples_transfer PATH_TO_ZIP. Requires pandas.
Only aggregate results leave memory. No duration or causal interpretation.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .summarize_couples import PERSON, PROMPT, SHA256, TIMES


def transitions(events):
    regular = events.eventName.isin(TIMES) & events.eventState.eq("Ok")
    scores = (events.RS1 + events.RS3 + 10 - events.RS4) / 3
    frame = events.assign(score=scores).loc[regular & scores.notna()].copy()
    baseline = frame[frame.eventIndex <= 35].groupby(PERSON).score.mean()
    frame = frame.join(baseline.rename("personal"), on=PERSON).dropna(subset=["personal"])
    groups = frame.groupby(PROMPT)
    paired = (groups.score.transform("size") == 2) & (groups.participant_id.transform("nunique") == 2)
    frame["partner"] = groups.score.transform("sum") - frame.score
    frame = frame.loc[paired].sort_values(PERSON + ["day_id", "eventIndex"])
    following = frame.groupby(PERSON + ["day_id"])[["eventIndex", "score"]].shift(-1)
    return frame.assign(target=following.score).loc[following.eventIndex == frame.eventIndex + 1]


def evaluate(events):
    pairs = transitions(events)
    # Reserve one fifth of couples, by deterministic hash, before fitting. No overnight steps.
    held = pairs.couple_id.map(lambda x: int(hashlib.sha256(str(x).encode()).hexdigest(), 16) % 5 == 0)
    train = pairs[~held & pairs.eventIndex.between(36, 69)]
    test = pairs[held & pairs.eventIndex.between(71, 139)]
    if train.empty or test.empty:
        raise ValueError("Need distinct training and evaluation couples with consecutive prompts")

    def fit(bath, limit):
        diff = train[bath] - train.score
        if not (diff @ diff):
            raise ValueError("Unidentified exchange rate")
        return float(np.clip((diff @ (train.target - train.score)) / (diff @ diff), 0, limit))

    # Two equal thermal masses move at most halfway toward each other in one step.
    exchange, reversion = fit("partner", .5), fit("personal", 1)
    predictions = {"persistence": test.score, "exchange": test.score + exchange * (test.partner - test.score),
                   "own_history": test.score + reversion * (test.personal - test.score)}
    losses = pd.DataFrame({name: (p - test.target) ** 2 for name, p in predictions.items()})
    per_pair = losses.groupby(test.couple_id).mean()
    return dict(source="Zygar, Hagemeyer, Pusch & Schönbrodt (2020), doi:10.5160/psychdata.zrce18mo99_v20000",
                scope="One-step paired satisfaction, same scheduled prompts. No causal inference.",
                train_couples=train.couple_id.nunique(), test_couples=len(per_pair),
                train_transitions=len(train) // 2, test_transitions=len(test) // 2,
                exchange_weight=exchange, own_history_weight=reversion,
                equal_couple_rmse=np.sqrt(per_pair.mean()).to_dict(),
                fraction_exchange_beats_own=float((per_pair.exchange < per_pair.own_history).mean()))


def from_archive(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected couples archive digest")
        stream.seek(0)
        with ZipFile(stream) as archive, archive.open("zrce18mo99_fd4.tsv") as table:
            events = pd.read_csv(table, sep="\t", usecols=PROMPT + ["participant_id", "eventState", "RS1", "RS3", "RS4"])
    return evaluate(events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(from_archive(parser.parse_args().archive), indent=2, allow_nan=False))
