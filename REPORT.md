# Which ten USPS districts should we review?

**Data Bootcamp · Fall 2026 · USPS Package Services**

## A decision with ten available calls

After USPS releases a quarterly report, suppose a manager has time to follow up with ten of 50 districts. A call would ask local staff to check for delays, backlogs or staffing gaps. Can a model identify more districts that will fall below 96.5% in the next report than a list based on the latest on-time rates?

**We would start with the ten lowest recent rates.** The simple rule tied the random forest in validation. In the two test quarters the forest and logistic regression each found one extra shortfall. All five methods missed every district that had just slipped below the cutoff.

Ten calls are our planning assumption. We count each district once per quarter. A district can appear in both quarters.

## What the reports tell us

We used 16 [USPS Package Services reports](https://about.usps.com/what/performance/service-performance/) from FY2023 through FY2026. All 800 district-quarter records had a rate between 0% and 100%. We found no missing or duplicate district-quarter records. The reports describe measured service in a district. They cannot tell us how many delayed packages a call would prevent.

The published annual goal was 90% in [FY2023](https://about.usps.com/what/performance/service-performance/fy2023-q4-package-services-quarterly-performance.html) and [FY2024](https://about.usps.com/what/performance/service-performance/fy2024-q4-package-services-quarterly-performance.html). It rose to 96.5% in [FY2025](https://about.usps.com/what/performance/service-performance/fy2025-q4-package-services-quarterly-performance.html) and stayed there in [FY2026](https://about.usps.com/what/performance/service-performance/fy2026-q4-package-services-quarterly-performance.html). We apply 96.5% to every quarter to keep the definition consistent. Exactly 96.5% passes. A historical shortfall under our rule does not establish a violation of the annual goal.

![Quarterly district means and counts below 96.5% through FY2025](figures/quarters.png)

Three observations from FY2023–25 shaped our model.

- **Season.** Q2, January through March, had the lowest mean each year. In FY2025 Q2 all 50 districts fell short, so even a perfect ten-district list could cover only 20% of cases.
- **Persistence.** The next rate was below 96.5% in 299 of 398 cases that started below it (75.1%), compared with 70 of 152 that started at or above it (46.1%). That makes last quarter a useful benchmark.
- **Area.** Across the four postal areas, unweighted district averages ranged from 94.56% in Southern to 95.51% in Atlantic. We included the previous published area rate as regional context.

## How we compared the lists

We used four past district rates, their average, the latest change, the preceding area rate and the target fiscal year and quarter. FY2023 supplied the first year of history. We trained on FY2024–25 (400 rows), compared models on FY2026 Q1–Q2 (100) and evaluated them on Q3–Q4 (100). We kept the fitted models fixed and updated the inputs after each report. This timing allows Q4 to use Q3 once published.

We scaled the inputs for logistic regression and 15-neighbor KNN. A two-level decision tree gave us rules we could read. A random forest combined 100 trees. Each method ranked 50 districts per quarter. We settled ties alphabetically and selected the first ten.

The prior-rate rule and the forest each found 19 of 45 validation cases. We favored the simpler rule in a tie. We had seen these test quarters in earlier project work, so the results below are a historical comparison.

## What 20 reviews found

| Method | Validation hits | Q3 hits | Q4 hits | Test hits | Gain | Lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior rate | 19 | 4 | 5 | 9 | 52.9% | 2.65× |
| Logistic regression | 17 | 5 | 5 | 10 | 58.8% | 2.94× |
| KNN | 13 | 5 | 4 | 9 | 52.9% | 2.65× |
| Decision tree | 14 | 4 | 4 | 8 | 47.1% | 2.35× |
| Random forest | 19 | 5 | 5 | 10 | 58.8% | 2.94× |

Of 100 test records, 17 fell short. Predicting that everyone would meet the cutoff gives 83% accuracy while finding zero shortfalls. The forest found 10 of 17 cases (**58.8% gain**) in 20 calls (**50% precision**). Dividing 50% by the overall 17% case rate gives **2.94× lift**. At five calls per quarter the forest and the simple rule each found eight cases. At fifteen they each found twelve.

![Cumulative gain and lift at different review budgets](figures/gain_lift.png)

## Why one district moved onto the list

![Random forest feature importance](figures/importance.png)

The year-ago rate accounted for 24.1% of the forest's total split improvement. Fiscal quarter accounted for 19.8% and the rate three quarters back for 14.7%. Quarter helps separate seasons, although every district in a single list shares it. Related rates can share importance. These numbers describe how the forest used the data. They cannot explain the operational causes of delays.

![Two-level decision tree with training counts](figures/tree.png)

**New York 2 in Q3** ranked 11th by prior rate and eighth in the forest. Its actual rate was 89.3%. The separate decision tree illustrates the warning signs. Its year-ago rate of 93.8% sent it left at the 95.45% split. Its recent fall from 96.6% to 94.1% sent it left again. In that branch, 86 of 88 training records fell short, compared with 67 of 89 in the adjacent branch.

**Indiana in Q4** dropped from 96.8% to 96.1%. It ranked 11th by prior rate and 22nd in the forest. Neither list included it. Of the 17 cases, 13 were repeats and four were new drops. All ten forest hits were repeats.

## Follow-up: which inputs drove the forest scores?

We decomposed each forest score into the average root score and the changes along the path through each tree. For New York 2 in Q3, the score was 0.924; its year-ago rate (`lag4`) added 0.099, fiscal quarter added 0.058, recent change added 0.050 and last quarter's rate (`lag1`) added 0.042. For Indiana in Q4, the score was only 0.147; quarter subtracted 0.168 and the year-ago rate subtracted 0.139. The decomposition adds up exactly to the fitted forest score, but it describes the model's arithmetic, not the cause of service performance. The separate two-level tree above is useful for illustrating readable rules; it does not explain the forest's score.

We also tested the teacher's suggestions as retrospective feature checks. The current model already uses target fiscal year, target fiscal quarter and the *previous* published area rate. Adding a fixed one-hot postal-area label left validation and the two-quarter historical test unchanged (19 and 10 hits), and found 44 versus 45 hits for the full forest across six sequential quarters. Removing the prior area rate also left the observed counts unchanged. Dropping both time fields found 18 validation hits and 45 rolling hits. The simple prior-rate rule found 48 rolling hits. These small differences do not establish that any feature is useless: the periods overlap earlier development, and 50 districts per quarter give limited evidence. We therefore keep the original trained model for comparison and do not select a new model using these retrospective results. [Reproduce the checks and inspect all feature contributions](DIAGNOSTICS.md).

## What we would do next

Keep the simple list and record the forest's choices alongside it before each of the next four reports. Compare repeat cases and new drops separately, and pre-register the review budget and feature sets before those reports arrive. If local package counts or staffing hours become available before the calls, test whether they help identify new drops at the same budget. We would need a separate evaluation to learn whether the calls improved service.
