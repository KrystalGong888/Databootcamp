# Feature diagnostics and individual forest predictions

This supplement responds to the instructor's suggestions to inspect which inputs drive individual predictions, use postal area as a feature, and represent calendar time. It adds checks to the latest group submission without changing the reported model or treating a retrospective comparison as a fresh experiment.

Run `python -m src.diagnostics` from the project root after `python -m pip install -r requirements.txt`. The script reconstructs the 600 usable district-quarter examples from the 800 published rows, checks the district/area mapping, verifies that `prior_area` comes from the preceding quarter, reproduces the saved random-forest test rankings, and writes two CSV files in `results/`.

## Feature comparisons

Each version uses the same forest settings: 100 trees, maximum depth 4, minimum leaf size 8, seed 42. The train/validation/historical-test split is FY2024–25, FY2026 Q1–Q2, and FY2026 Q3–Q4. A second check fits only on preceding quarters and predicts the next quarter for six dates from FY2025 Q3 through FY2026 Q4. Every count is the number of actual below-96.5% districts among the first ten names per quarter.

| Feature set | Validation / 20 calls | Historical test / 20 calls | Six-quarter rolling / 60 calls | Rolling new drops |
| --- | ---: | ---: | ---: | ---: |
| Full report model | 19 | 10 | 45 | 1 |
| Add one-hot postal area | 19 | 10 | 44 | 1 |
| Remove prior area rate | 19 | 10 | 45 | 1 |
| Remove fiscal year and quarter | 18 | 11 | 45 | 0 |
| Four raw district lags only | 17 | 10 | 41 | 2 |
| Previous-rate rule (benchmark) | 19 | 9 | **48** | — |

The benchmark's 19 and 9 counts come from Notebook 02; the six-quarter count is recalculated by the diagnostic script. The one-hot area label did not improve these observed results. The report model *already* includes a prior-quarter area rate plus numeric fiscal year and quarter. Neither the target-quarter district rate nor its target-quarter area rate enters a feature. The year is a linear number, so this check does not establish that a long-term trend is modeled well. Adding a calendar date would be another encoding of the same quarter, not new information.

The six rolling quarters overlap model development and the earlier inspected test dates. They are useful for diagnosing stability, but are **not independent confirmation** of an improved model. One-quarter differences of one or two hits are small. In particular, do not choose the “no time” version because it happened to find 11 historical test cases: that test was already seen. The safer current choice is the simple rule, with the forest retained as a comparison. New future quarters are needed for a clean prospective comparison.

## What drove two forest scores?

For every tree, we start with its root positive-class proportion. Each split on the district's path changes that proportion. We add the changes for each feature, then average over the 100 trees. The root mean plus all feature contributions equals the forest's predicted below-cutoff score to numerical precision. This is a description of one fitted model, **not a causal explanation** or a reliable estimate of what would happen if an input were changed.

| Case | Forest score | Selected largest path contributions |
| --- | ---: | --- |
| New York 2, FY2026 Q3 | 0.924 | `lag4` +0.099; `fiscal_quarter` +0.058; `change` +0.050; `lag1` +0.042 |
| Indiana, FY2026 Q4 | 0.147 | `fiscal_quarter` −0.168; `lag4` −0.139; `change` −0.065; `lag1` −0.044 |

New York 2 ranked eighth in the forest and was reviewed; Indiana ranked 22nd and was missed. Related lag and mean features share information, so neither split-importance percentages nor path contributions should be read as independent causal effects. The separate two-level decision tree in the main report is a readable example of tree rules; its path cannot be used to explain the forest score. The full nine-feature breakdowns, root scores and input values are in [`results/local_forest_explanations.csv`](results/local_forest_explanations.csv).

## Data we still need

The USPS district reports provide rates, area totals, targets and report dates, but do not provide district package volume, staffing hours or local backlog. Those might explain operational risk and help catch new drops, but they cannot be inferred from the published percentages. If obtained, they should be joined by district and quarter, made available *before* the prediction date, and checked for coverage and leakage before adding them to a future model.
