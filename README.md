# Telecom Churn Retention

**Who is about to leave, and is it worth keeping them?**
Churn prediction and a retention business case for a telecom client.
Final assignment, GCI World 2026 (Matsuo-Iwasawa Lab, The University of Tokyo).

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-9ACD32)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![AUC](https://img.shields.io/badge/hold--out%20ROC--AUC-0.698-1f3a5f)

| | |
|---|---|
| **Client** | Company A, an anonymised telecom provider |
| **Data** | 100,000 customers, 2 files, about 100 columns of usage, revenue, handset and household data |
| **Question** | Who will churn in the next 31 to 60 days, and does a retention campaign pay for itself? |
| **Model** | LightGBM vs a logistic-regression baseline |
| **Result** | **0.698 ROC-AUC** on unseen customers (baseline 0.635), 0.700 in 5-fold CV |
| **Business impact** | Targeting the riskiest 10% supports a **2.7x higher** break-even offer cost than random targeting |

---

## Key findings

1. **Older handsets and falling usage predict churn.** Both shaped the engineered
   features (handset age, 3- vs 6-month usage and revenue trends, call failure rate).
2. **LightGBM beats the baseline by about 0.06 AUC,** and the cross-validated score
   matches the hold-out score, so the gain is real rather than a lucky split.
3. **The model finds leavers.** Contacting its riskiest 10% reaches 266 actual leavers
   per 100,000 customers a month, against 93 for a random 10%: 2.9x more, and 28.6%
   of all monthly leavers.
4. **It pays.** With realistic churn, margin and save-rate assumptions, a campaign
   aimed at the riskiest 10% breaks even at up to **$1.50 per contact**, against
   **$0.55** for random targeting.
5. **It stays profitable under different assumptions.** A sensitivity grid over churn
   rate (0.89% to 1.02%) and save rate (10% to 26%) puts break-even between $0.55 and
   $1.65 per contact, comfortably above the cost of an SMS or data-bonus offer.

Full numbers: [`docs/results.md`](docs/results.md).
Approach and sources: [`docs/methodology.md`](docs/methodology.md).

## What makes it robust

- **No leakage.** The tree count is tuned on a slice of the training data. The 20%
  hold-out is used once, for the final score.
- **Honest money maths.** The client file has about 50% churn, so customers are
  reweighted to the real-world 0.93% monthly rate before any dollar figure is computed.
- **Responsible AI.** The ethnicity column is removed so targeting never depends on it.
- **Sourced assumptions.** Every business input (churn rate, margin, save rate) cites a
  public source. The model itself learns only from the client's files.
- **Reproducible.** Seed 42 everywhere. The packaged pipeline gives exactly the same
  metrics and business figures as the original notebook on the same data (checked).

---

## Project structure

```
telecom-churn-retention/
├── data/                          # Client.csv + Record.csv go here (confidential, not committed)
├── docs/
│   ├── methodology.md             # brief, features, models, business case and sources
│   └── results.md                 # all metrics and business figures
├── notebooks/
│   └── telecom_churn_analysis.ipynb   # the submitted analysis notebook, with outputs
├── scripts/
│   └── make_synthetic_data.py     # schema-identical fake data for trying the pipeline
├── src/churn/
│   ├── config.py                  # seed, sourced business inputs, chart style
│   ├── data.py                    # load and join with integrity checks
│   ├── eda.py                     # exploratory charts
│   ├── features.py                # engineered features, sensitive-column removal, split
│   ├── models.py                  # logistic baseline and LightGBM
│   ├── evaluate.py                # ROC, deciles, CV stability, feature importance
│   ├── business.py                # reweighting, campaign simulation, break-even grid
│   └── __main__.py                # runs everything end to end
├── tests/                         # pytest: features, business maths, full pipeline
├── Makefile
└── requirements.txt
```

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Mykelsown/telecom-churn-retention.git
cd telecom-churn-retention

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

The client data is confidential and **not included**. If you have it, put
`Client.csv` and `Record.csv` in `data/` (see [`data/README.md`](data/README.md)).

Without it, you can still run everything on synthetic data with the same 103 columns.
The synthetic numbers will not match the results above:

```bash
make synthetic
```

## Usage

### Run the full analysis

```bash
make run
# equivalent to: PYTHONPATH=src python -m churn --data-dir data --out-dir output
```

The run takes a few minutes on 100,000 customers and writes:

| Output | Contents |
|---|---|
| `output/results.json` | every metric and business figure |
| `output/fig/eda_*.png` | churn by handset age, tenure, usage change, care calls, revenue |
| `output/fig/model_roc.png` | LightGBM vs baseline ROC curves |
| `output/fig/model_deciles.png` | real churn rate per risk decile |
| `output/fig/model_importance.png` | top 10 drivers of the predictions |
| `output/fig/business_profit.png` | net benefit vs offer cost, model vs random |
| `output/fig/business_sensitivity.png` | break-even heatmap across assumptions |

Options: `--data-dir`, `--out-dir`, `--any-size` (skip the 100,000-row check).

To change a business assumption, edit `BUSINESS_INPUTS` in
[`src/churn/config.py`](src/churn/config.py) and re-run.

### Run the notebook

```bash
jupyter notebook notebooks/telecom_churn_analysis.ipynb
```

It reads `../data/` locally, or mounts Google Drive in Colab.

### Run the tests

```bash
make test
```

11 tests cover the feature formulas, removal of the sensitive column, the stratified
split, category alignment, the reweighting and break-even maths, and a full pipeline
run on synthetic data.

## Possible next steps

- Uplift modelling to target customers who are *persuadable*, not just at risk
- Probability calibration so risk scores read as true churn probabilities
- SHAP explanations per customer for the retention team
- A/B test design to measure the real save rate instead of assuming 26%

## Acknowledgements

Final assignment for **GCI World 2026**, the global data science program run by the
Matsuo-Iwasawa Laboratory at the University of Tokyo. Client data and course
materials are not reproduced here.

## Author

**Micheal Samuel** ([@Mykelsown](https://github.com/Mykelsown)) ·
[Portfolio](https://mykelsown.netlify.app) ·
[LinkedIn](https://www.linkedin.com/in/micheal-samuel-ba602b292/)

Released under the [MIT License](LICENSE).
