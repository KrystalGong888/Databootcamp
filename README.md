# Which ten USPS districts should be reviewed next quarter?

**NYU Stern · Data Bootcamp · Fall 2026**

If an operations team has ten reviews per quarter, how well can four quarters of delivery history identify districts about to fall below 96.5% on-time performance? Can the review list also catch new declines?

**[Read the full report](REPORT.md)**  ·  [Quarterly data](data/usps_quarterly.csv)  ·  [Model comparison](results/model_comparison.csv)

## What we found

In FY2026 Q3–Q4, 17 of 100 district-quarter observations fell below the cutoff. The random forest found **11 of 17** with 20 reviews. A simple ranking by the last published rate found **9**, and PatchTST found **10**. Every method missed all four new drops. Both of the forest's additional hits were districts already below the cutoff.

The simple rule tied for first on validation and led the refitted forest in a six-quarter replay. We recommend keeping that rule as the default and prospectively testing two slots for districts just above the line.

![Cumulative share of the 17 below-cutoff cases found at different review budgets](figures/forecast_capacity.png)

## Read the analysis in order

| Notebook | Question | Tools |
|---|---|---|
| [01 · Exploratory analysis](notebooks/01_eda.ipynb) | How common are shortfalls, and where do they persist? | Data validation, heatmaps, transition rates, correlation, K-means and silhouette scores |
| [02 · Modeling and decisions](notebooks/02_modeling.ipynb) | Which ranking earns the ten reviews? | Logistic regression, KNN, decision tree, random forest, gain, lift, error analysis and rolling backtests |
| [03 · Forecasting](notebooks/03_hf_patchtst.ipynb) | Does predicting a continuous rate improve the list? | Hugging Face Datasets, PyTorch, PatchTST, Trainer and the same review budget |

Each notebook includes its code, outputs and interpretation. The [source files](src/) separate feature construction, model definitions and plots from the analysis. The [figures](figures/) and [results](results/) supply the report and live demonstration.

## Data and timing

The [USPS Package Services reports](https://about.usps.com/what/performance/service-performance/) provide 800 observations from 50 districts over 16 fiscal quarters. Each CSV row includes its source URL. USPS reports 96.5% as an annual target for FY2026. Here it serves as a fixed screening cutoff across all years. The ten-review limit is a planning assumption.

Training targets cover FY2024–FY2025. Validation uses FY2026 Q1–Q2 and testing uses Q3–Q4. The primary analysis updates historical inputs after the preceding quarter is published. The rolling backtest also evaluates a quarter-start scenario with a one-quarter reporting delay.

## Run the project

All outputs are saved. You can read the notebooks on GitHub without installing anything. For a local run, open a terminal in the repository root. The saved run used Python 3.14.7 on CPU. Use a fresh virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `.venv\Scripts\activate` to activate the environment. The [Streamlit app](app.py) uses the saved rankings. Change the quarter, model and capacity, then reveal outcomes or explore the reserved slots. No training or model downloads are needed for the demo.

For a class demonstration, start with FY2026 Q4, ten reviews and the previous-quarter rule. Show the ranked list before revealing outcomes, then compare it with the forest. The reserved-slot page is a retrospective proposal developed after examining the results, not an independently validated improvement.

To reproduce all three notebooks, stop Streamlit, keep the same environment and run the following commands.

```bash
python -m pip install -r requirements-hf.txt
python -m jupyter lab
```

Use **Restart Kernel and Run All Cells** for notebooks 01, 02 and 03 in that order. Notebook 02 writes the rankings and validation metrics used by 03. The forecasting notebook initializes a small PatchTST locally. CPU and library versions may affect the exact scores. To reproduce just the EDA and classical models, the first requirements file is sufficient.

After running the notebooks, verify the saved outputs from the repository root.

```bash
python check_results.py
```

This fast check verifies the data panel, historical input windows, saved test rankings, metrics, reserved-slot choices and rolling baseline. It does not retrain the classifiers or PatchTST; rerun the notebooks for that full reproduction.
