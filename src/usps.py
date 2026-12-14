"""USPS Package Services district-quarter data and leakage-safe features."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = 96.5
FEATURES = [
    "lag1", "lag2", "lag3", "lag4", "delta1", "mean4", "std4",
    "quarter_sin", "quarter_cos",
]


def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"district", "fiscal_year", "fiscal_quarter", "on_time_pct", "source_url"}
    missing = required - set(df)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[list(required)].isna().any().any():
        raise ValueError("Missing source, district, quarter, or rate")
    if df.duplicated(["district", "fiscal_year", "fiscal_quarter"]).any():
        raise ValueError("Duplicate district-quarter rows")
    if not df.on_time_pct.between(0, 100).all():
        raise ValueError("Rates outside 0–100 percent")
    df["period"] = df.fiscal_year * 4 + df.fiscal_quarter - 1
    return df.sort_values(["district", "period"]).reset_index(drop=True)


def make_examples(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for district, group in df.groupby("district"):
        group = group.sort_values("period").reset_index(drop=True)
        for i in range(4, len(group)):
            segment = group.iloc[i - 4 : i + 1]
            if not np.all(np.diff(segment.period) == 1):
                continue
            history = segment.on_time_pct.iloc[:4].to_numpy(dtype=float)
            y = float(segment.on_time_pct.iloc[-1])
            q = int(segment.fiscal_quarter.iloc[-1])
            rows.append({
                "district": district,
                "fiscal_year": int(segment.fiscal_year.iloc[-1]),
                "fiscal_quarter": q,
                "period": int(segment.period.iloc[-1]),
                "actual_rate": y,
                "below_target": int(y < TARGET),
                "lag1": history[-1],
                "lag2": history[-2],
                "lag3": history[-3],
                "lag4": history[-4],
                "delta1": history[-1] - history[-2],
                "mean4": float(history.mean()),
                "std4": float(history.std()),
                "quarter_sin": float(np.sin(2 * np.pi * q / 4)),
                "quarter_cos": float(np.cos(2 * np.pi * q / 4)),
            })
    result = pd.DataFrame(rows).sort_values(["period", "district"]).reset_index(drop=True)
    if result[FEATURES].isna().any().any():
        raise ValueError("Feature construction produced missing values")
    return result


def time_splits(examples: pd.DataFrame):
    train = examples[(examples.fiscal_year <= 2025)]
    valid = examples[(examples.fiscal_year == 2026) & (examples.fiscal_quarter <= 2)]
    test = examples[(examples.fiscal_year == 2026) & (examples.fiscal_quarter >= 3)]
    if not (len(train) and len(valid) and len(test)):
        raise ValueError("Expected nonempty chronological train, validation, and test splits")
    return train, valid, test
