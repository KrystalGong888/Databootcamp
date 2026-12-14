# Predicting USPS Package Services Districts Below a Service Target

## 1. Introduction

The operational question is: **if USPS could prioritize only ten of its fifty postal districts for additional review each quarter, could a predictive model identify more districts that will fall below 96.5% Package Services on-time performance than a rule based on last quarter?** A useful result would be a ranked inspection list made before the quarter's outcome is known. This project treats 96.5% as a fixed screening cutoff. It is the FY2026 annual target shown in the USPS Package Services reports; applying it to individual quarters and to earlier fiscal years is an analytical choice.

The main finding is cautious. A random forest placed 11 of the 17 below-cutoff district-quarter results in the top ten across held-out FY2026 Q3 and Q4, versus 9 for the previous-quarter ranking. However, the previous-quarter ranking, logistic regression, and random forest tied on the earlier validation set. The simplicity tie-break favored the simpler rule, so the experiment does not justify claiming that machine learning reliably improves inspection choices.

## 2. Data description and source

The dataset was assembled from the [USPS Service Performance Results](https://about.usps.com/what/performance/service-performance/) pages for quarterly **Package Services** performance. It includes FY2023 Q1 through FY2026 Q4. Each record is one postal district in one fiscal quarter and has the district name, fiscal year, fiscal quarter, reported percentage on time, and its specific official source URL. There are **800 rows**, with exactly **50 districts in each of 16 quarters**. The analysis excludes four area summaries and national summaries. Checks found no missing values, duplicate district-quarter records, or percentages outside 0–100.

USPS describes Package Services as including Media Mail/Library Mail and Bound Printed Matter products. Its published caveats matter: the measured parcels may not represent the entire Package Services population, and the combined result is unweighted. The dataset contains district-level percentages only. It has no package counts, volume weights, operational incidents, weather, or staffing data. Consequently, this project predicts the published district percentage, not the probability that any particular package arrives late.

## 3. Exploratory data analysis

The [EDA notebook](notebooks/01_eda.ipynb) shows the first rows, data checks, quarter trends, a rate distribution, and district summaries. The number of districts below the fixed 96.5% cutoff varied substantially: **50 in FY2025 Q2**, **9 in FY2026 Q3**, and **8 in FY2026 Q4**. The simple mean of district percentages was **97.47% in FY2026 Q4**. That is not the USPS national rate, because each district receives equal weight in the mean. Across all 16 quarters, Hawaii, Puerto Rico, and Alaska had the lowest mean rates; Pennsylvania 1 had the highest.

These patterns suggest a model should consider the most recent level, short-term change, variability, and quarter of year. They also show why random train/test splitting is inappropriate: it could train on a future quarter while evaluating an earlier one.

## 4. Models and methods

Each example uses one district's **four preceding quarters** to predict whether its next quarter's rate is below 96.5%. The nine input features are the four lagged rates, most recent change, four-quarter mean and standard deviation, and sine/cosine encodings of the target quarter. District names identify observations but are not features. All feature values would be available before the predicted quarter.

The [modeling notebook](notebooks/02_modeling.ipynb) fits four course-level classifiers: standardized, class-weighted logistic regression; standardized 15-neighbor KNN; a depth-three decision tree; and a limited-depth random forest. The benchmark ranks districts by their previous-quarter rate, lowest first. Models were deliberately kept simple because only 400 training examples were available. Their settings were fixed rather than tuned on the test set.

The split follows time: **400 training examples** with FY2024–FY2025 target quarters, **100 validation examples** for FY2026 Q1–Q2, and **100 held-out test examples** for FY2026 Q3–Q4. Model choice maximizes the number of below-cutoff districts among the top ten per validation quarter; ties favor the simpler method. The same top-ten measure is then computed once on the test set. We also report recall and lift at 20% inspection capacity. Lift is the top-ten precision divided by that quarter's below-cutoff prevalence.

The supplementary [Hugging Face PatchTST notebook](notebooks/03_hf_patchtst.ipynb) demonstrates a numerical time-series model trained with `TrainingArguments` and `Trainer`, connecting to the course's electricity forecasting and fine-tuning lessons. It forecasts a percentage and reports a regression loss, so its loss is **not directly comparable** to top-ten classification hits. The model is initialized for four-quarter windows rather than claiming to fine-tune the published checkpoint's weights.

## 5. Results and interpretation

On validation, the previous-quarter ranking, logistic regression, and random forest each found **19 of the possible 20** below-cutoff districts in the two top-ten lists. The tie-break selected the previous-quarter ranking. The decision tree found 17 and KNN found 14.

| Method | FY2026 Q3 hits / 9 | FY2026 Q4 hits / 8 | Total hits / 17 |
|---|---:|---:|---:|
| Previous-quarter ranking, selected | 4 | 5 | 9 |
| Logistic regression | 5 | 4 | 9 |
| KNN | 5 | 4 | 9 |
| Shallow decision tree | 5 | 5 | 10 |
| Random forest | 6 | 5 | 11 |

Each quarterly list has ten districts. On the combined test set, the previous-quarter ranking's 9 hits yield **45% precision among its 20 inspection slots** and **52.9% recall of the 17 below-cutoff outcomes**. The random forest's 11 hits yield **55% precision** and **64.7% recall**. The random forest's average precision over all 100 test examples was 0.605 and its ROC AUC was 0.797; those probability-based measures are secondary to the inspection-capacity question. Its aggregate top-20%-capacity lift is approximately **3.24** (55% precision divided by 17% prevalence), compared with **2.65** for the previous-quarter ranking.

The results show why business capacity matters. A binary rule that alerts whenever last quarter was below 96.5% produced **39 alerts for 100 held-out observations** and found **13 of the 17** below-cutoff outcomes. It catches more cases than a ten-per-quarter list, but asks the organization to inspect about twice as many districts. In FY2026 Q4, New York 2 recovered from 89.3% to 98.7%, a false alert for a simple previous-quarter rule. Indiana moved from 96.8% to 96.1%, a newly below-cutoff district missed by both the selected ranking and the random forest's top ten. Co-Wy and Ohio 2 were also outside those top-ten lists.

The logistic coefficients and random forest feature importances shown in the modeling notebook are descriptive associations, not causal explanations. The random forest's gain appeared in FY2026 Q3; it **did not improve the FY2026 Q4 top-ten hit count** over the simple rule. With only two held-out quarters, this difference could be unstable.

## 6. Conclusion and next steps

The prior-quarter rate is a strong and transparent benchmark. The random forest's held-out ranking is promising, but the validation tie and short history do not support replacing the benchmark yet. The current recommendation is to retain the previous-quarter ranking for a ten-district review list while testing the random forest prospectively as a challenger.

The next analysis should extend the historical record, confirm district-name and measurement consistency across years, collect operational covariates if available, and use rolling-quarter backtests over more seasons. It should also decide the cost of missed underperforming districts versus unnecessary inspections before choosing an alert threshold or review capacity. The published district rates and 96.5% cutoff should be interpreted with the source limitations above.

## 7. Course-method connection

This work follows the course's [EDA notebook expectations](https://jfkoehler.github.io/bootcamp_fa_26/eda_visualization_group_project.html), [logistic classification](https://jfkoehler.github.io/bootcamp_fa_26/logistic_regression_lesson_updated.html), [decision trees and lift](https://jfkoehler.github.io/bootcamp_fa_26/intro_decision_tree_updated.html), [ensemble comparison](https://jfkoehler.github.io/bootcamp_fa_26/ensemble_learning_lift_gain_b.html), and [time-ordered forecasting splits](https://jfkoehler.github.io/bootcamp_fa_26/electricity_forecasting.html). The optional PatchTST notebook also reflects the course's Hugging Face `Trainer` material.
