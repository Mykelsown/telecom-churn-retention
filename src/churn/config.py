"""Seed, chart style and the business assumptions behind the money figures.

Every business number has a source. The model itself only learns from the two
client CSV files; outside sources are used only to put a dollar value on its output.
"""

from __future__ import annotations

from pathlib import Path

SEED = 42
TARGET = "churn"
ID_COL = "Customer_ID"

# Sensitive attribute, deliberately excluded so targeting never depends on it.
EXCLUDED_COLUMNS = ["ethnic"]

DATA_DIR = Path("data")
OUT_DIR = Path("output")

BUSINESS_INPUTS = {
    "customers": 100_000,      # size of the customer base being modelled
    "monthly_churn": 0.0093,   # T-Mobile 2025 postpaid phone churn, 0.93% a month (Yahoo Finance, 2026)
    "arpu_monthly": 58.72,     # average rev_Mean in Record.csv
    "margin": 0.327,           # Verizon Q4 2025: adjusted EBITDA $11.9B on revenue of $36.4B
    "months_counted": 12,      # only 12 months of margin are credited per retained customer
    "save_rate": 0.26,         # Ultra Mobile case study: churn among targeted high-risk customers fell from 68% to 50%
}

# Sensitivity grid for the break-even analysis.
CHURN_GRID = [0.0089, 0.0093, 0.0102]  # T-Mobile Q3 2025, full-year 2025, Q4 2025
SAVE_GRID = [0.10, 0.15, 0.26]

# Chart palette
NAVY, TEAL, ORANGE, GREY = "#1f3a5f", "#1b9aaa", "#e07a1f", "#8a94a0"


def apply_chart_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })
