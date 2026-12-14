"""Check the saved lists against the source data without fitting any model."""

from pathlib import Path
import numpy as np
import pandas as pd
from src.usps import (BASELINE, FEATURES, load_data, make_examples, pooled_metrics,
                      rank_districts, review_choices, review_metrics, time_splits)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def check():
    raw = load_data(ROOT / "data" / "usps_quarterly.csv")
    assert raw.shape[0] == 800 and raw.district.nunique() == 50
    assert raw.groupby("quarter").size().eq(50).all()
    district_set = set(raw.district)
    assert all(set(group.district) == district_set for _, group in raw.groupby("quarter"))
    examples = make_examples(raw)
    train, valid, test = time_splits(examples)
    assert [len(part) for part in (train, valid, test)] == [400, 100, 100]
    assert not {"below_target", "new_drop", "actual_rate", "previous_rate"} & set(FEATURES)
    for delay in (0, 1):
        windows = make_examples(raw, delay)
        lookup = raw.set_index(["district", "period"]).on_time_pct
        for i in range(1, 5):
            keys = pd.MultiIndex.from_arrays([windows.district, windows.period - i - delay])
            np.testing.assert_allclose(windows[f"lag{i}"], lookup.reindex(keys))
    files = ["test_rankings.csv", "patchtst_rankings.csv"]
    ranked = pd.concat([pd.read_csv(RESULTS / f) for f in files], ignore_index=True)
    assert len(ranked) == 600 and ranked.model.nunique() == 6
    assert ranked.groupby(["model", "quarter"]).size().eq(50).all()
    keys = ["quarter", "district"]
    fields = ["previous_rate", "actual_rate", "below_target", "new_drop"]
    truth = test.set_index(keys)[fields].sort_index()
    for name, group in ranked.groupby("model"):
        pd.testing.assert_frame_equal(group.set_index(keys)[fields].sort_index(), truth, check_dtype=False)
        order = group.sort_values(["quarter", "score", "district"], ascending=[True, False, True])
        np.testing.assert_array_equal(order["rank"], np.tile(np.arange(1, 51), 2))
        if name == BASELINE:
            np.testing.assert_allclose(group.score, -group.previous_rate)
        if name == "PatchTST":
            np.testing.assert_allclose(group.score, -group.forecast_pct)
    summary = pd.read_csv(RESULTS / "model_comparison.csv", index_col="model")
    pd.testing.assert_frame_equal(pooled_metrics(ranked).sort_index(),
                                  summary.drop(columns="validation_hits").sort_index(),
                                  check_dtype=False, check_exact=False)
    checks = pd.read_csv(RESULTS / "reserved_slots.csv")
    for row in checks.itertuples():
        group = examples[examples.quarter == row.quarter]
        picked = review_choices(group, reserved=2 if row.rule == "Reserve two" else 0)
        assert len(picked) == 10 and picked.district.nunique() == 10
        assert (picked.below_target.sum(), picked.new_drop.sum()) == (row.hits, row.new_hits)
    rolling = pd.read_csv(RESULTS / "rolling_backtest.csv")
    assert len(rolling) == 24
    assert not rolling.duplicated(["scenario", "model", "quarter"]).any()
    assert set(rolling.scenario) == {"After publication", "Quarter start"}
    assert set(rolling.model) == {"Latest rate", "Random forest"}
    for scenario, delay in (("After publication", 0), ("Quarter start", 1)):
        windows = make_examples(raw, delay)
        for quarter, group in rolling[rolling.scenario == scenario].groupby("quarter"):
            assert set(group.model) == {"Latest rate", "Random forest"}
            current = windows[windows.quarter == quarter]
            assert len(current) == 50
            latest = int(current.last_input_period.iloc[0])
            training_rows = int((windows.period <= latest).sum())
            baseline = review_metrics(rank_districts(current, -current.lag1, "Latest rate")).iloc[0]
            for row in group.itertuples():
                assert row.training_rows == training_rows
                assert (row.k, row.districts, row.cases, row.new_cases) == (
                    10, 50, int(current.below_target.sum()), int(current.new_drop.sum()))
                assert 0 <= row.new_hits <= row.hits <= min(row.k, row.cases)
                assert row.repeat_hits == row.hits - row.new_hits
                np.testing.assert_allclose(row.precision, row.hits / row.k)
                np.testing.assert_allclose(row.recall, row.hits / row.cases)
                np.testing.assert_allclose(row.lift, row.precision / (row.cases / 50))
                if row.model == "Latest rate":
                    assert (row.hits, row.new_hits) == (baseline.hits, baseline.new_hits)
    print("Verified the source panel, time windows, six test rankings, saved metrics, "
          "reserved-slot choices and rolling baseline. Forest training is not rerun here.")


if __name__ == "__main__":
    check()
