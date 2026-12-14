"""Prepare district-level USPS quarterly data and rank review candidates."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = 96.5
CAPACITY = 10
BASELINE = "Previous-quarter rate"
FEATURES = [
    "lag1", "lag2", "lag3", "lag4", "delta1", "mean4", "std4",
    "quarter_sin", "quarter_cos",
]


def load_data(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    keys = ["district", "fiscal_year", "fiscal_quarter"]
    required = keys + ["on_time_pct", "source_url"]
    missing = set(required) - set(data)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data[required].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Missing data or duplicate district-quarter")
    if not data.on_time_pct.between(0, 100).all():
        raise ValueError("Percentages must be in the interval [0, 100].")
    if not data.fiscal_quarter.isin([1, 2, 3, 4]).all():
        raise ValueError("Fiscal quarters must run from 1 to 4.")
    data["period"] = data.fiscal_year * 4 + data.fiscal_quarter - 1
    data["quarter"] = "FY" + data.fiscal_year.astype(str) + " Q" + data.fiscal_quarter.astype(str)
    return data.sort_values(["district", "period"]).reset_index(drop=True)


def make_examples(data, delay=0):
    """At target t, delay=0 uses t-1..t-4. A one-quarter embargo uses t-2..t-5."""
    if delay not in (0, 1):
        raise ValueError("delay must be 0 or 1")
    result = data.sort_values(["district", "period"]).copy()
    groups = result.groupby("district")
    result["actual_rate"] = result.on_time_pct
    result["below_target"] = (result.actual_rate < TARGET).astype(int)
    result["previous_rate"] = groups.on_time_pct.shift()
    result["last_input_period"] = groups.period.shift(1 + delay)
    for lag in range(1, 5):
        result[f"lag{lag}"] = groups.on_time_pct.shift(lag + delay)
    consecutive = result.period - groups.period.shift(4 + delay) == 4 + delay
    result = result.loc[consecutive].copy()
    history = result[["lag1", "lag2", "lag3", "lag4"]]
    result["delta1"] = result.lag1 - result.lag2
    result["mean4"] = history.mean(axis=1)
    result["std4"] = history.std(axis=1, ddof=0)
    angle = 2 * np.pi * result.fiscal_quarter / 4
    result["quarter_sin"] = np.sin(angle)
    result["quarter_cos"] = np.cos(angle)
    # Evaluation only. The previous quarter may be unavailable in the delay scenario.
    result["new_drop"] = (result.previous_rate >= TARGET) & (result.below_target == 1)
    if result[FEATURES].isna().any().any():
        raise ValueError("Incomplete historical window")
    return result.sort_values(["period", "district"]).reset_index(drop=True)


def time_splits(examples):
    train = examples[examples.fiscal_year <= 2025]
    valid = examples[(examples.fiscal_year == 2026) & (examples.fiscal_quarter <= 2)]
    test = examples[(examples.fiscal_year == 2026) & (examples.fiscal_quarter >= 3)]
    if not (len(train) and len(valid) and len(test)):
        raise ValueError("Need nonempty training, validation and test periods")
    assert train.period.max() < valid.period.min() <= valid.period.max() < test.period.min()
    return train, valid, test


def rank_districts(frame, scores, name):
    """Use only the risk score and district name for a deterministic ranking."""
    cols = ["quarter", "district", "previous_rate", "actual_rate", "below_target", "new_drop"]
    ranked = frame[cols].copy()
    ranked["model"] = name
    ranked["score"] = np.asarray(scores).reshape(-1)
    if not np.isfinite(ranked.score).all():
        raise ValueError("A score was missing or invalid.")
    ranked = ranked.sort_values(["quarter", "score", "district"], ascending=[True, False, True])
    ranked["rank"] = ranked.groupby("quarter").cumcount() + 1
    return ranked.reset_index(drop=True)


def review_metrics(ranked, k=CAPACITY):
    """Compute district-quarter counts and the gain at a fixed per-quarter capacity."""
    rows = []
    for (model, quarter), g in ranked.groupby(["model", "quarter"], sort=False):
        if not 1 <= k <= len(g) or g.district.duplicated().any():
            raise ValueError("Check the review budget and district keys.")
        top = g[g["rank"] <= k]
        hits, cases = int(top.below_target.sum()), int(g.below_target.sum())
        new_hits, new_cases = int(top.new_drop.sum()), int(g.new_drop.sum())
        rows.append(dict(
            model=model, quarter=quarter, k=k, districts=len(g), cases=cases, hits=hits,
            precision=hits / k, recall=hits / cases if cases else np.nan,
            lift=(hits / k) / (cases / len(g)) if cases else np.nan,
            new_cases=new_cases, new_hits=new_hits, repeat_hits=hits - new_hits,
        ))
    return pd.DataFrame(rows)


def pooled_metrics(ranked, k=CAPACITY):
    totals = review_metrics(ranked, k).groupby("model", sort=False)[
        ["k", "districts", "cases", "hits", "new_cases", "new_hits", "repeat_hits"]
    ].sum()
    totals["precision"] = totals.hits / totals.k
    totals["recall"] = totals.hits / totals.cases.replace(0, np.nan)
    totals["lift"] = totals.precision / (totals.cases / totals.districts)
    return totals[["hits", "precision", "recall", "lift", "repeat_hits", "new_hits"]]


def review_choices(group, k=CAPACITY, reserved=0):
    """Choose districts using only prior rates and names in one quarter."""
    if group.quarter.nunique() != 1 or group.district.duplicated().any():
        raise ValueError("Provide one row per district in one quarter.")
    if not 0 <= reserved <= k <= len(group):
        raise ValueError("Invalid capacity or number of reserved slots.")
    ordered = group.sort_values(["lag1", "district"]).reset_index(drop=True)
    watch = ordered[ordered.lag1 >= TARGET].head(reserved)
    rest = ordered.drop(watch.index).head(k - len(watch))
    return pd.concat([watch.assign(reserved=True), rest.assign(reserved=False)], ignore_index=True)
