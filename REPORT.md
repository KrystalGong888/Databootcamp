# Which ten USPS districts should be reviewed next quarter?

**Data Bootcamp · Fall 2026 · USPS Package Services**

## 1. The decision

Imagine that a regional operations team can investigate ten of 50 postal districts each quarter. Which districts should it call first? We use four quarters of on-time delivery history to rank districts by the risk that their next reported rate falls below 96.5%. We also ask a harder question. Can the team identify a district that is still above the cutoff but about to fall below it?

**Our recommendation is to start with the lowest recently published rates and test a small change to the review policy.** In the two held-out quarters, the random forest found 11 of 17 shortfalls, compared with nine for the previous-quarter rule. Its two extra hits were both repeat shortfalls. All six approaches missed every new drop. In a longer rolling comparison, the simple rule found more cases than the refitted forest.

A review means checking local conditions before deciding whether to intervene. The ten-slot budget is a planning assumption. Each review and each shortfall receive equal weight because we have no district-level cost or volume estimates.

## 2. Data and measurement

We assembled **800 district-quarter observations** from 16 [USPS Package Services reports](https://about.usps.com/what/performance/service-performance/), covering FY2023 Q1 through FY2026 Q4. The [source file](data/usps_quarterly.csv) keeps the district, fiscal year, fiscal quarter, on-time percentage and source URL. We excluded area and national summaries. All 50 district labels occur once in every quarter. We found no missing rates, duplicate observations or percentages outside 0–100.

The [FY2026 report](https://about.usps.com/what/performance/service-performance/fy2026-q4-package-services-quarterly-performance.html) lists a 96.5% annual target. The [FY2024 report](https://about.usps.com/what/performance/service-performance/fy2024-q4-package-services-quarterly-performance.html) lists 90%. Using 96.5% throughout lets us compare the same outcome across years. **This is our screening rule.** Official targets can change, so a historical observation below this line does not establish a violation. A reported 96.5% meets the cutoff.

USPS cautions that measured pieces may not represent all Package Services mail and describes its combined result as unweighted. Our unit is a published district percentage. A small district has the same influence as a large one. Estimating the number of delayed parcels would require volume data.

## 3. What the data show

### Timing changes what ten reviews can accomplish

Across the full sample, 475 of 800 observations fell below the screen. In FY2025 Q2, all 50 districts were below it. Even perfect ranking could reach only one in five of them. In the last two quarters, just nine and eight districts were below it. Ten accurate choices could have covered every case.

![Equal-weight district means and below-cutoff counts across 16 quarters. The last two bars show the test period.](figures/quarterly_trend.png)

Q2 had the lowest district mean in each fiscal year. The four-year mean was 93.95% in Q2 and 96.63% in Q4. This motivates comparing the latest rate with the same quarter a year earlier. Four annual cycles give limited evidence about future seasonality. The [district heatmap](figures/district_history.png) shows which declines were widespread.

### A good rule for repeat cases can miss emerging problems

Across 750 consecutive quarter pairs, districts already below the cutoff stayed below 72.6% of the time. Those at or above the cutoff fell below it 32.5% of the time. The first group gives the team a strong starting point. The second group contains the new declines we want to detect.

![Of 283 observations at or above 96.5%, 92 moved below. Of 467 below, 339 stayed below.](figures/transitions.png)

### Districts have different histories

We standardized each district’s FY2023–FY2025 mean, standard deviation and Q2 gap relative to the other quarters. K-means separated 16 districts averaging 93.51% with a typical within-district standard deviation of 2.64 points from 34 averaging 95.92% with 1.43 points. Two and three clusters had near-identical silhouette scores, both about 0.443. We show [two groups](figures/profiles.png) for ease of interpretation. These profiles describe historical variation and play no role in assigning review slots.

## 4. Models and evaluation

We define a shortfall as an observed rate strictly below 96.5%. A new drop is a shortfall following a quarter at or above 96.5%. A repeat follows another shortfall. We calculate those outcomes only for scoring. District names keep each time series together and break ties alphabetically.

### Protecting the time order

The first four quarters supply history. We split the remaining 600 examples by **target quarter**. A random split could put future outcomes in the training set.

| Split | Target quarters | Examples | Shortfalls | Share |
|---|---|---:|---:|---:|
| Train | FY2024 Q1–FY2025 Q4 | 400 | 255 | 63.75% |
| Validate | FY2026 Q1–Q2 | 100 | 45 | 45% |
| Test | FY2026 Q3–Q4 | 100 | 17 | 17% |

Models stay fixed during the main test. As each report becomes available, we update the inputs. For example, a Q4 ranking can use Q3 results after publication. This is a within-quarter screening exercise. Section 6 tests the stricter timing needed for a list prepared on the first day of a quarter.

### Six ways to rank the districts

- **Previous-quarter rate.** Review the ten lowest published rates first. This is the benchmark a manager could reproduce with a spreadsheet.
- **Logistic regression and KNN.** Fit a linear risk score and a 15-neighbor classifier. Both use standardization fitted on training rows only.
- **Shallow tree and random forest.** Compare a tree limited to depth three with 200 trees limited to depth four. They can represent interactions between season, recent changes and historical levels. Logistic regression and both tree models use balanced class weights.
- **PatchTST.** Forecast next quarter’s rate from the four quarterly rates and rank the lowest forecasts first. We trained a small PyTorch model from scratch using the architecture described in the [IBM Granite model card](https://huggingface.co/ibm-granite/granite-timeseries-patchtst). The published checkpoint uses a different number of channels and a much longer history.

The four classifiers use nine predictors. These include the four lagged rates, most recent change, four-quarter mean and standard deviation, and sine and cosine of the target quarter. The [correlations](figures/correlations.png) show overlap between the historical levels and their summaries. PatchTST receives only the four raw values. All approaches face the same dates and review budget.

### Choosing a method

The primary score counts shortfalls among ten selections per quarter. Precision divides hits by reviews, recall divides hits by actual shortfalls, and lift divides precision by the observed shortfall rate. We pool counts across quarters for the reported test metrics. A rule predicting every test observation as above the cutoff would have achieved 83% accuracy while identifying no cases.

On validation, the previous-quarter rule, logistic regression and the forest each found 19 cases in 20 reviews. Their mean quarterly recall also tied. We chose the **previous-quarter rule** for simplicity before comparing test outcomes. The supplementary PatchTST run found 16 validation cases. We did not change the selection after seeing the test results.

## 5. Held-out findings

### The forest gained two cases in one quarter

The two test quarters contain 17 shortfalls in 100 observations. The table compares ten reviews per quarter. Validation counts refer to a separate set of 20 reviews.

| Method | Validation hits | Q3 hits | Q4 hits | Test hits | Precision | Recall | Lift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous-quarter rate | 19 | 4 | 5 | 9 | 45% | 52.9% | 2.65× |
| Logistic regression | 19 | 5 | 4 | 9 | 45% | 52.9% | 2.65× |
| K-nearest neighbors | 14 | 5 | 4 | 9 | 45% | 52.9% | 2.65× |
| Shallow tree | 17 | 5 | 5 | 10 | 50% | 58.8% | 2.94× |
| Random forest | 19 | 6 | 5 | **11** | **55%** | **64.7%** | **3.24×** |
| PatchTST | 16 | 5 | 5 | 10 | 50% | 58.8% | 2.94× |

The forest's 55% precision is 3.24 times the 17% test prevalence. Its list included nine reviews of districts that met the cutoff and missed six shortfalls. The previous-quarter list had 11 such reviews and missed eight. Switching from the simple rule to the forest would have added **New York 2** and **Ohio 1** as successful reviews in Q3. Both were already below the line.

The forest’s pooled ROC AUC was 0.797 and its average precision was 0.605. These measures describe rankings across a range of thresholds. They cannot tell the manager whether the tenth review helped. Neither the forest nor the benchmark had ties at the tenth slot. For the shallow tree, different choices among tied districts could yield 10 to 14 hits. That uncertainty makes small differences hard to interpret.

### What the models learned

The [shallow tree](figures/decision_tree.png) first split on the rate four quarters earlier at about 95.45%. The forest assigned that same feature 23.9% of its impurity-based importance. Season is identical for all districts in a given quarter. It can change the overall logistic risk score without changing the order of districts. Trees can use season to decide which historical pattern matters. Correlated predictors share information, so these measures cannot establish the causes of delays.

The [forecasting notebook](notebooks/03_hf_patchtst.ipynb) uses three overlapping two-quarter patches, two attention layers and four heads. Hugging Face Trainer completed **250 optimizer steps** over ten epochs. Mean training loss was 4.5624, final logged training loss was 4.2259 and final validation MSE was 7.5907. Validation MSE varied from 2.91 to 18.55. We retained the fixed schedule. Test mean absolute error was 1.359 percentage points, compared with 1.477 for carrying forward the previous rate. The improvement in forecast accuracy produced one additional hit.

### All four new drops fell outside every top ten

Thirteen of the 17 test cases were repeats. The other four had met the cutoff one quarter earlier. The table shows how far down the priority lists these cases appeared. Smaller ranks receive earlier review.

| Quarter | District | Previous | Actual | Prior-rate rank | Forest rank | PatchTST rank |
|---|---|---:|---:|---:|---:|---:|
| FY2026 Q3 | Ia-Ne-Sd | 97.5% | 95.3% | 44 | 33 | 33 |
| FY2026 Q4 | Indiana | 96.8% | 96.1% | 11 | 20 | 17 |
| FY2026 Q4 | Ohio 2 | 97.0% | 96.0% | 18 | 15 | 13 |
| FY2026 Q4 | Co-Wy | 97.8% | 96.3% | 28 | 38 | 31 |

Indiana missed the benchmark list by one place. In contrast, adding a few more reviews would still have missed Ia-Ne-Sd. The right response depends on whether the team wants to find as many current shortfalls as possible or to prioritize emerging risk.

## 6. What would change the decision?

### Review capacity

At five slots per quarter, the benchmark, forest and PatchTST each found eight cases. At 15 each found 12, including one new drop. The forest led at ten. Simply flagging every district below the line last quarter caught 13 of 17 cases, but required 39 reviews, including 30 in Q3. Counting hits without holding workload fixed would reward a much longer list.

![Cumulative gain against the share expected under random selection. The vertical line marks ten reviews per quarter.](figures/forecast_capacity.png)

### Publication timing

The [USPS Office of Inspector General](https://www.uspsoig.gov/focus-areas/service-performance) describes a four-to-six-week publication lag for quarterly scores on the Postal Regulatory Commission website. We replayed FY2025 Q3 through FY2026 Q4 under two information schedules. Each quarter we refitted the forest using only labels available under that schedule and gave each method ten reviews.

| When the list is prepared | Latest rate and training label available | Latest-rate hits | Forest hits |
|---|---|---:|---:|
| After the previous report arrives | One quarter earlier | 48 of 60 | 45 of 60 |
| At the start of the quarter | Two quarters earlier | 44 of 60 | 42 of 60 |

The denominators are review slots. There were 110 actual shortfalls across the six quarters. The rolling test covers different conditions, retrains the forest and overlaps the main test. The simple rule led under both schedules. These results limit confidence in the forest’s two-quarter advantage. They do not measure a causal effect of reporting delays.

### An exploratory change to the policy

After seeing the missed new drops, we tried reserving two slots for districts with the lowest prior rates at or above 96.5%. We filled the other eight by the lowest remaining rates. The choices use only prior data. The policy itself was developed after examining the results, so this is a retrospective exercise.

| FY2026 quarter | Standard hits | Reserved-policy hits | New drops found with reserved slots |
|---|---:|---:|---|
| Q1 | 9 | 8 | Texas 1 |
| Q2 | 10 | 10 | New Jersey and New York 2 |
| Q3 | 4 | 4 | None |
| Q4 | 5 | 6 | Indiana |
| **Full year** | **28** | **28** | **4 of 22 new drops** |

The standard rule found zero new drops that year. The alternative exchanged four repeat hits for four new ones across 40 reviews. Q1 lost a hit and Q4 gained one. A manager who values prevention could test that trade-off prospectively.

## 7. Conclusion and next steps

Use the latest available rate as the starting list. Retain the forest as a comparison. The data show that the team can concentrate reviews on recurring problems, while the harder question of new declines remains open.

1. **Test the two reserved slots prospectively.** Freeze both rules before the next release, save each dated list and compare total hits, new-drop recall and unnecessary reviews over four new quarters.
2. **Record what an investigation costs.** Track review hours, follow-up actions and the cost of missing a new decline. Use those values to decide how many slots to reserve.
3. **Improve the inputs.** Check district boundaries and reporting definitions before adding earlier years. Look for volume, staffing and disruption indicators available by the decision date. Evaluate them with the same rolling procedure.

The sample contains just 16 quarters. Districts share shocks, and neighboring training windows overlap. The 100 test rows therefore provide only two distinct test periods. A prospective comparison over additional seasons would carry more weight than another small change in model complexity.

[Exploratory notebook](notebooks/01_eda.ipynb) · [Modeling notebook](notebooks/02_modeling.ipynb) · [Forecasting notebook](notebooks/03_hf_patchtst.ipynb)
