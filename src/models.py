"""Common classifiers and a fixed-capacity evaluation for district review."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .usps import BASELINE, FEATURES, rank_districts


def classifiers():
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        ),
        "K-nearest neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "Shallow tree": DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=15, class_weight="balanced", random_state=42
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=8,
            class_weight="balanced", random_state=42, n_jobs=1
        ),
    }


def score_models(models, frame):
    rankings = [rank_districts(frame, -frame.lag1, BASELINE)]
    for name, model in models.items():
        scores = model.predict_proba(frame[FEATURES])[:, 1]
        rankings.append(rank_districts(frame, scores, name))
    return pd.concat(rankings, ignore_index=True)


def tie_range(group, k=10):
    """Bounds on hits if score ties at the last review slot are broken differently."""
    cutoff = group.loc[group["rank"] == k, "score"].item()
    certain = group[group.score > cutoff]
    tied = group[group.score == cutoff]
    slots = k - len(certain)
    low = certain.below_target.sum() + max(0, slots - (tied.below_target == 0).sum())
    high = certain.below_target.sum() + min(slots, tied.below_target.sum())
    return int(low), int(high)
