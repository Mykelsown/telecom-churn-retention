"""Exploratory charts: churn rate by handset age, tenure, usage change, care calls and revenue.

Each bar chart draws the overall churn rate as a reference line so groups are easy to compare.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import GREY, ORANGE, TARGET, TEAL


def churn_by_bins(df: pd.DataFrame, col: str, bins, labels, path: Path, title: str, xlabel: str) -> pd.DataFrame:
    b = pd.cut(df[col], bins=bins, labels=labels)
    g = df.groupby(b, observed=True)[TARGET].agg(["mean", "size"])
    avg = df[TARGET].mean() * 100

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(g.index.astype(str), g["mean"] * 100, color=TEAL)
    ax.axhline(avg, color=ORANGE, ls="--", lw=1.5)
    ax.text(-0.45, avg + 0.8, "average", color=ORANGE, ha="left", fontsize=10)
    for bar, v in zip(bars, g["mean"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_ylim(0, max(g["mean"] * 100) + 8)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Churn rate (%)")
    fig.savefig(path)
    plt.close(fig)
    return g


def run_eda(df: pd.DataFrame, fig_dir: Path) -> dict:
    """Draw the EDA charts into ``fig_dir`` and return the underlying churn rates."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    overall = df[TARGET].mean() * 100

    g_eq = churn_by_bins(df, "eqpdays", [-1000, 180, 365, 545, 730, 5000],
                         ["<6 mo", "6-12 mo", "12-18 mo", "18-24 mo", "24+ mo"],
                         fig_dir / "eda_equipment_age.png", "Older handsets churn far more", "Age of current handset")
    res["churn_by_eqp"] = {str(k): float(v) for k, v in g_eq["mean"].items()}

    g_mo = churn_by_bins(df, "months", [0, 6, 12, 24, 36, 100], ["0-6", "7-12", "13-24", "25-36", "37+"],
                         fig_dir / "eda_tenure.png", "Churn by months in service", "Months in service")
    res["churn_by_tenure"] = {str(k): float(v) for k, v in g_mo["mean"].items()}

    chg = pd.cut(df["change_mou"], [-1e9, -300, -100, -25, 25, 100, 1e9],
                 labels=["< -300", "-300 to -100", "-100 to -25", "flat", "+25 to +100", "> +100"])
    g_ch = df.groupby(chg, observed=True)[TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(g_ch.index.astype(str), g_ch.values, color=[ORANGE if v > overall else TEAL for v in g_ch.values])
    ax.axhline(overall, color=GREY, ls="--", lw=1.2)
    for i, v in enumerate(g_ch.values):
        ax.text(i, v + 0.4, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_ylim(0, g_ch.max() + 8)
    ax.set_title("Falling usage is an early warning", loc="left")
    ax.set_xlabel("Change in minutes of use vs prior 3-month average")
    ax.set_ylabel("Churn rate (%)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.savefig(fig_dir / "eda_usage_change.png")
    plt.close(fig)
    res["churn_by_usage_change"] = {str(k): float(v) for k, v in g_ch.items()}

    care = pd.cut(df["custcare_Mean"], [-1, 0, 3, 1000], labels=["0 calls", "1-3 calls", "4+ calls"])
    g_care = df.groupby(care, observed=True)[TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(g_care.index.astype(str), g_care.values, color=TEAL)
    for i, v in enumerate(g_care.values):
        ax.text(i, v + 0.4, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_ylim(0, g_care.max() + 8)
    ax.set_title("Churn by customer care calls per month", loc="left")
    ax.set_ylabel("Churn rate (%)")
    fig.savefig(fig_dir / "eda_care.png")
    plt.close(fig)
    res["churn_by_care"] = {str(k): float(v) for k, v in g_care.items()}

    fig, ax = plt.subplots(figsize=(7, 4))
    for val, col, lab in [(0, TEAL, "Stayed"), (1, ORANGE, "Churned")]:
        ax.hist(df.loc[df[TARGET] == val, "rev_Mean"].clip(upper=200), bins=40, alpha=0.65,
                color=col, label=lab, density=True)
    ax.set_title("Monthly revenue is similar for both groups", loc="left")
    ax.set_xlabel("Mean monthly revenue ($, capped at 200)")
    ax.set_ylabel("Share of customers")
    ax.legend(frameon=False)
    fig.savefig(fig_dir / "eda_revenue.png")
    plt.close(fig)
    res["rev_mean_stay"] = float(df.loc[df[TARGET] == 0, "rev_Mean"].mean())
    res["rev_mean_churn"] = float(df.loc[df[TARGET] == 1, "rev_Mean"].mean())
    res["rev_mean_all"] = float(df["rev_Mean"].mean())
    res["rev_median_all"] = float(df["rev_Mean"].median())
    return res
