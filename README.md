# USPS Package Services district risk

This project asks whether the previous four quarters of a postal district's Package Services on-time percentage can identify districts likely to fall below a 96.5% screening cutoff in the following quarter. The repository contains three executed notebooks, a complete [report](REPORT.md), the source data, and the feature-construction code.

## Main finding

On held-out FY2026 Q3–Q4, 17 district-quarter results were below 96.5%. Among 10 inspection priorities per quarter, the previous-quarter ranking found 9 of those 17; logistic regression and KNN each found 9; a shallow decision tree found 10; and a random forest found 11. The validation set had a three-way tie and the simplicity tie-break selected the previous-quarter ranking, so this experiment does **not** demonstrate a reliable improvement from machine learning. In FY2026 Q4 alone, the previous-quarter ranking, tree, and forest each found 5 of 8 below-cutoff districts.

## Data

`data/usps_quarterly.csv` has 800 district-quarter rows: 50 districts in each quarter from FY2023 Q1 through FY2026 Q4. It was transcribed from the [USPS Service Performance Results](https://about.usps.com/what/performance/service-performance/) Package Services quarterly performance tables. Each row retains its specific source URL. Area and national summary rows were excluded. The source provides district-level percentages, not package-level observations; USPS warns that the measurement may not represent all packages and that its combined Package Services result is unweighted.

The 96.5% figure is the FY2026 **annual** Package Services target. Applying it to each district-quarter is a project screening choice, not a claim that USPS officially grades every quarter at that threshold.

## Repository layout

| Path | Purpose |
|---|---|
| `data/usps_quarterly.csv` | Official district-quarter results and source URLs |
| `src/usps.py` | Data checks, lagged features, and chronological split |
| `notebooks/01_eda.ipynb` | Data description, trends, target balance, district variation |
| `notebooks/02_modeling.ipynb` | Baseline, logistic regression, KNN, tree, forest, lift, held-out results |
| `notebooks/03_hf_patchtst.ipynb` | Supplementary Hugging Face `Trainer` time-series experiment |
| `REPORT.md` | Complete project write-up and interpretation |
| `requirements.txt` | Python dependencies |
| `requirements-hf.txt` | Additional dependencies for the supplementary notebook |

## Reproduce

Create a Python environment and run:

```bash
pip install -r requirements.txt
jupyter lab
```

Open and run `notebooks/01_eda.ipynb`, then `notebooks/02_modeling.ipynb`. To run the supplementary model, install `requirements-hf.txt` and open `notebooks/03_hf_patchtst.ipynb`. All three notebooks already contain saved outputs from completed runs. `src/usps.py` uses only values available before the predicted quarter.

## Evaluation design

Four past quarters create each example. Training targets are FY2024–FY2025; validation targets are FY2026 Q1–Q2; held-out test targets are FY2026 Q3–Q4. The operational metric counts truly below-cutoff districts among the ten highest-risk districts each quarter. The prior-quarter baseline ranks districts by their last observed on-time percentage. Model selection uses validation results only.

The previous-quarter binary alert (`last quarter < 96.5%`) flagged 39 of 100 held-out district-quarter examples and caught 13 of 17 below-cutoff cases. This has a different inspection workload from choosing exactly 10 districts each quarter.

## Limitations and next steps

There are only 16 quarters, and the held-out set contains two quarters. Model differences are therefore unstable. District boundaries, service definitions, and measurement methods should be checked before extending the series. Future work should add more history, run rolling-quarter backtests, and assess rankings prospectively.

## Submission

Upload this folder to a GitHub repository and submit that repository URL in the course assignment. No repository has been created or uploaded by this project folder.
