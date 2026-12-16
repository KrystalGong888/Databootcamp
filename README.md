# Which ten USPS districts should we review?

**Data Bootcamp · Fall 2026 · USPS Package Services**

[Offline HTML](index.html) · [Written report](REPORT.md) · [PDF report](USPS_Report.pdf) · [Feature diagnostics](DIAGNOSTICS.md) · [Explore the data](notebooks/01_eda.ipynb) · [Compare models](notebooks/02_modeling.ipynb)

## Project brief

A manager has time to call ten of 50 districts after the latest quarterly results arrive. Can we improve on calling the districts with the lowest recent on-time rates? We assume ten reviews for this exercise. We want to find shortfalls and separately count districts that have just fallen below 96.5%.

We have four years of published district rates. The reports leave out local staffing, package counts and the costs of a review. We use four previous quarters to rank districts, compare the lists on later dates and measure cumulative gain and lift. The local Streamlit app lets the reader change the number of reviews and see who is left out.

**Finding.** The simple rule tied the random forest in validation. In the two test quarters the rule found 9 of 17 cases. Logistic regression and the forest each found 10. All methods missed the four new drops at ten reviews per quarter.

An additional [retrospective feature check](DIAGNOSTICS.md) tests the teacher's suggestions about postal area, fiscal year and which inputs drove two specific forest predictions. Across six sequential quarters, the simple rule found 48 cases in 60 review slots versus 45 for the full forest. These quarters overlap model development and are not a new held-out test.

## Open the offline report

Download the project and open `index.html` in a browser. The file contains the saved district rankings, the metrics for each review budget, model examples and the report. You can open it without an internet connection. The source links lead to the original USPS reports.

The HTML file displays a snapshot of the notebook results. Use the local Python app below to inspect any new results after rerunning the notebooks.

## Run the Streamlit app locally

From the project folder, run the following commands in your Python environment.

```bash
python -m pip install streamlit pandas
python -m streamlit run app.py
```

**Review list** lets you choose the quarter, method and number of calls. Hide the actual outcomes before choosing a list. Use the table toolbar to save it as CSV. **Model insights** follows the fitted decision tree for any district. Try New York 2 in Q3 and Indiana in Q4. **Project report** includes the findings and figures.

The app uses the rankings saved by Notebook 02. It recalculates gain, precision and lift when you move the slider. The model scores are historical and stay fixed. The tree explanation follows the splits in the saved tree figure. If you change the model, check the splits again.

## Reproduce the project

The notebooks include saved outputs. To rerun, open a terminal in this folder and use a clean Python environment. We tested with Python 3.14, pandas 3.0.5 and scikit-learn 1.9.1.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

1. Run [01_eda.ipynb](notebooks/01_eda.ipynb) to check the data and plot seasonal patterns and persistence.
2. Run [02_modeling.ipynb](notebooks/02_modeling.ipynb) to build the features, fit the four classifiers, compare them with the benchmark and write the [rankings](results/test_rankings.csv), [comparison](results/model_comparison.csv) and [feature importance](results/importance.csv). Both notebooks read the original CSV. The shared [review functions](src/review.py) rank districts and calculate the metrics.
3. Run the [Streamlit app](app.py) again to see the local results.
4. Run `python -m src.diagnostics` to reproduce the [feature comparisons](results/feature_diagnostics.csv) and [district-level forest score breakdowns](results/local_forest_explanations.csv). The script checks that its original forest rankings match Notebook 02 before writing results. See [DIAGNOSTICS.md](DIAGNOSTICS.md) for interpretation.

## Reading the data

[usps_quarterly.csv](data/usps_quarterly.csv) contains one row per district per fiscal quarter. We compiled the district rows in the [USPS Package Services quarterly reports](https://about.usps.com/what/performance/service-performance/) and matched each district to its area heading. We attached the published area total and annual goal by report and area. We excluded national and area totals from the district count. The source link in each row opens that quarter's report.

| Column | Meaning |
| --- | --- |
| district, area | USPS district and one of four postal areas |
| fiscal_year, fiscal_quarter | Q1 covers Oct–Dec of the prior calendar year, Q2 Jan–Mar, Q3 Apr–Jun and Q4 Jul–Sep |
| on_time_pct | District percentage on time, on a 0–100 scale. Below 96.5 is the positive class |
| area_rate | Published on-time percentage for the district’s area. Only the previous report enters the model |
| annual_target | Annual USPS product goal. Used to check the origin of the cutoff |
| source_url | Official quarterly table used for that observation |

The inputs are four lagged district rates, the latest change in percentage points, the four-quarter mean, the prior area rate, the target year and quarter. The model never sees the target quarter's district or area rate. All scores are sorted from high to low. For the benchmark, the score is the negative prior rate. Alphabetical district order breaks ties.

## Course references

We used the [project brief in the syllabus](https://jfkoehler.github.io/bootcamp_fa_26/syllabus.html), [KNN and scaling](https://jfkoehler.github.io/bootcamp_fa_26/knn_classification.html), [logistic regression](https://jfkoehler.github.io/bootcamp_fa_26/logistic_regression_lesson_updated.html), [tree rules and gain](https://jfkoehler.github.io/bootcamp_fa_26/intro_decision_tree_updated.html), [ensemble comparison](https://jfkoehler.github.io/bootcamp_fa_26/ensemble_learning_lift_gain_b.html), [time-ordered splits](https://jfkoehler.github.io/bootcamp_fa_26/electricity_forecasting.html) and [Streamlit](https://jfkoehler.github.io/bootcamp_fa_26/streamlit_og.html).
