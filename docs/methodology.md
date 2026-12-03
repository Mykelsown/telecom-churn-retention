# Methodology

## The brief

Company A, an anonymised telecom provider, supplied two files about 100,000 customers.
The questions: **who is likely to churn in the next 31 to 60 days, and is it worth
contacting them with a retention offer?**

## 1. Data

- `Client.csv` (subscriber, handset, household attributes) and `Record.csv` (usage and
  revenue averages, churn label, tenure) joined on `Customer_ID`.
- The join is checked: exactly 100,000 customers, no duplicate IDs.

## 2. Exploratory analysis

Churn rate plotted against handset age, months in service, change in minutes of use,
customer-care calls and monthly revenue, each against the overall average. Takeaways
that shaped the features: **older handsets churn more**, and **falling usage is an early
warning**. Revenue alone barely separates leavers from stayers.

## 3. Features

Five engineered measures:

| Feature | Meaning |
|---|---|
| `usage_trend_3v6` | last 3 months of minutes vs the 6-month average |
| `rev_trend_3v6` | the same for revenue |
| `fail_rate` | dropped or blocked calls as a share of attempts |
| `rev_per_min` | price paid per minute |
| `eqp_years` | handset age in years |

**Responsible-AI choice:** the `ethnic` column is removed before modelling, so retention
targeting never depends on ethnicity.

## 4. Models

- **Baseline:** logistic regression with median imputation, scaling, one-hot encoding
  and tail clipping at the 0.5th/99.5th percentiles (fitted on training data only).
- **LightGBM:** native categoricals and missing values. The number of trees is chosen
  by early stopping on a 15% slice of the *training* set, so the hold-out test set is
  never touched during tuning.
- **Stability:** the LightGBM configuration is retrained on 5 stratified folds of all
  the data to confirm the score does not depend on one split.

## 5. Evaluation

- ROC-AUC and average precision on the 20% hold-out.
- Decile analysis: rank test customers by risk, cut into ten groups, compare real churn
  per group with the average.
- Gain-based feature importance.

## 6. Business case

The client file has about 50% churn, far above real-world levels, so money figures use
**reweighting**: test customers are weighted so the effective churn rate matches the
0.93% monthly rate carriers report. One monthly campaign is then simulated for the
riskiest 5%, 10% and 20%, compared with random targeting of the same size, and the
break-even offer cost per contact is computed. A sensitivity grid varies churn rate and
save rate.

| Assumption | Value | Source |
|---|---|---|
| Monthly churn | 0.93% | T-Mobile 2025 postpaid phone churn (Yahoo Finance, 2026) |
| Sensitivity churn | 0.89%, 1.02% | T-Mobile Q3 and Q4 2025 |
| ARPU | $58.72 | mean `rev_Mean` in the client data |
| Margin | 32.7% | Verizon Q4 2025 adjusted EBITDA $11.9B / revenue $36.4B |
| Months of margin credited | 12 | conservative choice |
| Save rate | 26% | Ultra Mobile case study (targeted high-risk churn fell from 68% to 50%) |

## 7. Reproducibility

Seed 42 in every random step. The model learns only from the two client files. Outside
sources are used only for the business assumptions above.
