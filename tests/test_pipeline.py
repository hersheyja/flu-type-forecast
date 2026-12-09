# tests for the important parts of the pipeline
# run from the repo root: python tests/test_pipeline.py (or make test)

import sys

sys.path.insert(0, "src")

import numpy as np
import pandas as pd

import clean
import features
import model

viruses = ["H1N1", "H3N2", "B"]


def test_season_of():
    # oct 2015 - may 2016 should all be the 2015 season
    assert clean.season_of(2015, 40) == 2015
    assert clean.season_of(2015, 52) == 2015
    assert clean.season_of(2016, 5) == 2015
    assert clean.season_of(2016, 20) == 2015
    print("ok: season_of")


def test_cleaning():
    rs = clean.build_region_season(clean.load_weekly())
    assert len(rs) == 269
    # no tiny seasons left
    assert (rs["total"] >= clean.min_positives).all()
    # 2020 (covid) should be gone
    assert 2020 not in rs["season"].values
    # winner has to be the flu with the most positive tests
    assert (rs["winner"] == rs[viruses].idxmax(axis=1)).all()
    # shares add up to 1
    assert np.allclose(rs[[f"share_{v}" for v in viruses]].sum(axis=1), 1)
    print("ok: cleaning")


def test_features_only_use_the_past():
    clean.main()
    features.main()
    df = pd.read_csv("data/processed/features.csv")
    rs = pd.read_csv("data/processed/region_season.csv")
    assert len(df) == 259
    assert not df[model.features].isna().any().any()
    assert df["seasons_since_H1N1"].between(1, 10).all()

    # last season's share has to come from an earlier season, never the same one
    for _, row in df.sample(30, random_state=0).iterrows():
        earlier = rs[(rs["region"] == row["region"]) & (rs["season"] < row["season"])]
        last = earlier.sort_values("season").iloc[-1]
        assert np.isclose(row["prev_share_H3N2"], last["share_H3N2"])
    print("ok: features only use the past")


def test_top2():
    guesses = model.top2(np.array([[0.1, 0.7, 0.2]]), ["B", "H1N1", "H3N2"])
    assert guesses == [["H1N1", "H3N2"]]
    print("ok: top2")


def test_model_beats_baseline():
    model.main()
    results = pd.read_csv("data/processed/results.csv").set_index("method")
    baseline = results.loc["Always the most common virus", "accuracy"]
    balanced = results.loc["Linear SVM (balanced)", "accuracy"]
    # should match the readme (57.9%), small wiggle room for library versions
    assert abs(balanced - 0.579) < 0.02
    assert balanced > baseline
    print("ok: model beats the baseline")


if __name__ == "__main__":
    test_season_of()
    test_cleaning()
    test_features_only_use_the_past()
    test_top2()
    test_model_beats_baseline()
    print("all tests passed")
