"""Reproduce the forest rankings and inspect feature choices without test-set tuning.

Run from the repository root with ``python -m src.diagnostics``. The comparisons
below are retrospective diagnostics: the FY2026 test quarters were seen during
earlier project work, so they are not a fresh model-selection set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.review import rank_districts, review_results


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "usps_quarterly.csv"
RESULTS = ROOT / "results"
CUTOFF = 96.5
LAGS = ["lag1", "lag2", "lag3", "lag4"]
FULL = LAGS + ["change", "mean4", "prior_area", "fiscal_quarter", "fiscal_year"]


def examples_from_reports() -> pd.DataFrame:
    data = pd.read_csv(DATA).sort_values(
        ["district", "fiscal_year", "fiscal_quarter"]
    ).reset_index(drop=True)
    keys = ["district", "fiscal_year", "fiscal_quarter"]
    assert len(data) == 800 and not data.duplicated(keys).any()
    assert data.groupby(keys[1:]).district.nunique().eq(50).all()
    assert data.groupby("district").area.nunique().eq(1).all()
    assert data.groupby(keys[1:] + ["area"]).area_rate.nunique().eq(1).all()
    assert data[["on_time_pct", "area_rate"]].notna().all().all()

    data["below"] = data.on_time_pct < CUTOFF
    group = data.groupby("district")
    for i in range(1, 5):
        data[f"lag{i}"] = group.on_time_pct.shift(i)
    data["change"] = (data.lag1 - data.lag2).round(1)
    data["mean4"] = data[LAGS].mean(axis=1).round(3)
    data["prior_area"] = group.area_rate.shift(1)
    data["new_drop"] = data.below & (data.lag1 >= CUTOFF)
    data["period"] = data.fiscal_year * 4 + data.fiscal_quarter - 1
    sample = data.dropna(subset=FULL).copy()
    assert len(sample) == 600
    assert (sample.groupby("district").period.diff().dropna() == 1).all()
    # The area input is from the previous report; current rates are outcomes.
    previous = data.set_index(["district", "period"]).area_rate
    index = pd.MultiIndex.from_arrays([sample.district, sample.period - 1])
    np.testing.assert_allclose(sample.prior_area, previous.reindex(index))
    for area in sorted(data.area.unique()):
        sample[f"area_{area}"] = (sample.area == area).astype(int)
    return sample


def forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100, max_depth=4, min_samples_leaf=8, random_state=42
    )


def hits(model, frame: pd.DataFrame, features: list[str]) -> tuple[int, int]:
    scores = model.predict_proba(frame[features])[:, 1]
    ranked = rank_districts(frame, scores, "Random forest")
    summary = review_results(ranked, k=10)
    return int(summary["hits"]), int(summary["new_hits"])


def path_contributions(model, row: pd.DataFrame, features: list[str]):
    """Decompose the forest score into root values and split-path changes.

    This is an exact accounting of this fitted forest, not a causal effect or
    a score that predicts what would happen if a feature were changed.
    """
    x = row[features].to_numpy()[0]
    contributions = np.zeros(len(features), dtype=float)
    roots = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        class_one = list(estimator.classes_).index(1)

        def positive_rate(node):
            values = tree.value[node, 0]
            return float(values[class_one] / values.sum())

        node = 0
        roots.append(positive_rate(node))
        while tree.children_left[node] != -1:
            feature = int(tree.feature[node])
            child = (tree.children_left[node] if x[feature] <= tree.threshold[node]
                     else tree.children_right[node])
            contributions[feature] += positive_rate(child) - positive_rate(node)
            node = child
    roots_mean = float(np.mean(roots))
    contributions /= len(model.estimators_)
    score = float(model.predict_proba(row[features])[0, 1])
    np.testing.assert_allclose(roots_mean + contributions.sum(), score, atol=1e-12)
    return roots_mean, contributions, score


def main() -> None:
    sample = examples_from_reports()
    train = sample[sample.fiscal_year <= 2025]
    valid = sample[(sample.fiscal_year == 2026) & (sample.fiscal_quarter <= 2)]
    test = sample[(sample.fiscal_year == 2026) & (sample.fiscal_quarter >= 3)]
    assert [len(x) for x in (train, valid, test)] == [400, 100, 100]
    variants = {
        "Full report model": FULL,
        "Add area category": FULL + [f"area_{a}" for a in sorted(sample.area.unique())],
        "No prior area rate": [f for f in FULL if f != "prior_area"],
        "No year or quarter": [f for f in FULL if f not in ("fiscal_year", "fiscal_quarter")],
        "Raw four lags only": LAGS,
    }
    rows = []
    fitted_full = None
    for name, features in variants.items():
        model = forest().fit(train[features], train.below)
        if name == "Full report model":
            fitted_full = model
        validation_hits, validation_new = hits(model, valid, features)
        test_hits, test_new = hits(model, test, features)
        rolling_hits = rolling_new = 0
        for period in range(2025 * 4 + 2, 2026 * 4 + 4):
            history = sample[sample.period < period]
            current = sample[sample.period == period]
            assert len(current) == 50 and history.period.max() == period - 1
            rolling_model = forest().fit(history[features], history.below)
            found, new_found = hits(rolling_model, current, features)
            rolling_hits += found
            rolling_new += new_found
        rows.append({"feature_set": name, "validation_hits_of_20": validation_hits,
                     "validation_new_hits": validation_new,
                     "historical_test_hits_of_20": test_hits,
                     "historical_test_new_hits": test_new,
                     "rolling_hits_of_60": rolling_hits,
                     "rolling_new_hits": rolling_new})

    baseline_rolling = 0
    for period in range(2025 * 4 + 2, 2026 * 4 + 4):
        current = sample[sample.period == period]
        baseline_rolling += int(review_results(
            rank_districts(current, -current.lag1, "Prior rate"), 10)["hits"])
    assert baseline_rolling == 48

    saved = pd.read_csv(RESULTS / "test_rankings.csv")
    for quarter in (3, 4):
        current = test[test.fiscal_quarter == quarter]
        expected = saved[(saved.method == "Random forest") &
                         (saved.fiscal_quarter == quarter)]
        reproduced = rank_districts(
            current, fitted_full.predict_proba(current[FULL])[:, 1], "Random forest"
        )
        assert expected.district.tolist() == reproduced.district.tolist()
        np.testing.assert_allclose(expected.score, reproduced.score, atol=1e-12)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / "feature_diagnostics.csv", index=False)
    details = []
    for district, quarter in (("New York 2", 3), ("Indiana", 4)):
        row = test[(test.district == district) & (test.fiscal_quarter == quarter)]
        assert len(row) == 1
        root, values, score = path_contributions(fitted_full, row, FULL)
        for feature, contribution in zip(FULL, values):
            details.append({"district": district, "quarter": f"FY2026 Q{quarter}",
                            "feature": feature, "feature_value": float(row[feature].iloc[0]),
                            "root_score": root, "path_contribution": contribution,
                            "forest_score": score})
    local = pd.DataFrame(details)
    local.to_csv(RESULTS / "local_forest_explanations.csv", index=False)
    print(comparison.to_string(index=False))
    print("\nPrior-rate rolling hits:", baseline_rolling, "of 60 review slots")
    for district, group in local.groupby("district"):
        print("\n", district, group.quarter.iloc[0], "forest score", round(group.forest_score.iloc[0], 4))
        print(group.sort_values("path_contribution", key=abs, ascending=False)
              [["feature", "feature_value", "path_contribution"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
