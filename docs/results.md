# Results

Numbers from the run on the client's data (100,000 customers, seed 42), as recorded in
[`notebooks/telecom_churn_analysis.ipynb`](../notebooks/telecom_churn_analysis.ipynb).

## Model performance (20% hold-out, never used for fitting or tuning)

| Model | ROC-AUC |
|---|---:|
| Random guess | 0.500 |
| Logistic regression (baseline) | 0.635 |
| **LightGBM** | **0.698** |
| LightGBM, 5-fold CV on all data (stability check) | 0.700 mean |

LightGBM improves on the baseline by about 0.06 AUC, and the cross-validated score
agrees with the hold-out score, so the result is not a lucky split.

## Business case (per 100,000 customers, one monthly campaign)

Assumptions (sources in [`methodology.md`](methodology.md)): 0.93% real monthly churn,
32.7% margin, 12 months of margin per saved customer, 26% of contacted leavers saved.

| | Riskiest 10% by model | Random 10% |
|---|---:|---:|
| Customers contacted | 10,008 | 10,000 |
| Actual leavers reached | 266 | 93 |
| Leavers saved | 69 | 24 |
| Margin protected | $15,010 | $5,480 |
| **Break-even offer cost per contact** | **$1.50** | **$0.55** |

- Contacting the model's riskiest 10% reaches **2.9x more leavers** than contacting
  10% at random, and **28.6%** of all monthly leavers.
- The business can spend up to **2.74x more per retention offer** and still break even.
- Without intervention, about 930 customers and $54,610 of monthly revenue leave each
  month. A saved leaver is worth about $227 of margin over 12 months.

### Campaign size

| Share contacted | Model break-even | Random break-even |
|---|---:|---:|
| 5% | $1.74 | $0.55 |
| 10% | $1.50 | $0.55 |
| 20% | $1.18 | $0.55 |

Smaller, sharper campaigns justify a richer offer. Wider campaigns reach more leavers
but each contact is worth less.

### Sensitivity: break-even cost for the riskiest 10%

| Monthly churn \ save rate | 10% | 15% | 26% |
|---|---:|---:|---:|
| 0.89% | $0.55 | $0.83 | $1.44 |
| 0.93% | $0.58 | $0.87 | $1.50 |
| 1.02% | $0.63 | $0.95 | $1.65 |

The model-led campaign stays profitable for a low-cost offer (an SMS discount or
small data bonus) under every combination tested.
