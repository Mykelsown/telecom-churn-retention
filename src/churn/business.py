"""Retention business case.

About half of the customers in the client file churned, far more than in real life, so
before attaching money to anything the test customers are reweighted to the monthly churn
rate carriers actually report. Then one monthly campaign is simulated: contact the riskiest
share of customers, credit 12 months of margin for every leaver who is saved, and find the
most that can be spent per contact while still breaking even. The same is done for a
random sample of the same size, to show what the model adds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import CHURN_GRID, GREY, NAVY, ORANGE, SAVE_GRID


def reweight(y: np.ndarray, true_rate: float) -> np.ndarray:
    """Weights that turn the sample churn rate into ``true_rate``."""
    p_s = float(np.mean(y))
    return np.where(y == 1, true_rate / p_s, (1 - true_rate) / (1 - p_s))


def customer_value(revenue: np.ndarray, margin: float, months: int) -> np.ndarray:
    """Margin earned over ``months`` from a customer who stays."""
    return np.clip(revenue, 0, None) * margin * months


@dataclass
class Campaign:
    y: np.ndarray          # actual churn of the test customers
    risk: np.ndarray       # model risk score
    value: np.ndarray      # value of keeping each customer
    customers: int         # size of the real customer base

    def __post_init__(self):
        self.order = np.argsort(-self.risk)

    def risk_mask(self, share: float, weights: np.ndarray) -> np.ndarray:
        """Riskiest customers that add up to ``share`` of the (reweighted) customer base."""
        cum = np.cumsum(weights[self.order]) / weights.sum()
        k = int(np.searchsorted(cum, share)) + 1
        m = np.zeros(len(self.y), bool)
        m[self.order[:k]] = True
        return m

    def targeted(self, share: float, churn_rate: float, save_rate: float) -> dict:
        """One month of contacting the riskiest ``share`` of customers."""
        w = reweight(self.y, churn_rate)
        scale = self.customers / w.sum()
        m = self.risk_mask(share, w)
        contacted = scale * w[m].sum()
        reached = scale * (w[m] * self.y[m]).sum()
        protected = scale * (w[m] * self.y[m] * self.value[m]).sum() * save_rate
        return dict(contacted=contacted, reached=reached, saved=reached * save_rate,
                    protected=protected, breakeven=protected / contacted)

    def avg_value_leaver(self, churn_rate: float) -> float:
        w = reweight(self.y, churn_rate)
        return float((w * self.y * self.value).sum() / (w * self.y).sum())

    def random(self, share: float, churn_rate: float, save_rate: float) -> dict:
        """The same campaign size, but customers picked at random."""
        contacted = share * self.customers
        reached = contacted * churn_rate
        protected = reached * self.avg_value_leaver(churn_rate) * save_rate
        return dict(contacted=contacted, reached=reached, saved=reached * save_rate,
                    protected=protected, breakeven=protected / contacted)

    def breakeven_grid(self, share: float = 0.10, churn_grid=CHURN_GRID, save_grid=SAVE_GRID) -> np.ndarray:
        """Break-even offer cost for the riskiest ``share`` across churn and save-rate assumptions."""
        grid = np.zeros((len(churn_grid), len(save_grid)))
        for a, pc in enumerate(churn_grid):
            w = reweight(self.y, pc)
            m = self.risk_mask(share, w)
            for b, sr in enumerate(save_grid):
                grid[a, b] = (w[m] * self.y[m] * self.value[m]).sum() * sr / w[m].sum()
        return grid


def business_case(campaign: Campaign, inputs: dict, fig_dir: Path) -> dict:
    p_true, save = inputs["monthly_churn"], inputs["save_rate"]
    shares = {str(q): {"model": campaign.targeted(q, p_true, save), "random": campaign.random(q, p_true, save)}
              for q in (0.05, 0.10, 0.20)}
    head = shares["0.1"]
    grid = campaign.breakeven_grid()

    _plot_profit(head, fig_dir)
    _plot_sensitivity(grid, fig_dir)

    return {
        "inputs": inputs,
        "avg_value_per_saved_leaver": campaign.avg_value_leaver(p_true),
        "leavers_per_month": float(inputs["customers"] * p_true),
        "revenue_leaving_per_month": float(inputs["customers"] * p_true * inputs["arpu_monthly"]),
        "by_share": shares,
        "grid_churn": CHURN_GRID,
        "grid_save": SAVE_GRID,
        "grid_breakeven": grid.tolist(),
        "random_breakeven_10": head["random"]["breakeven"],
        "lift_in_breakeven": head["model"]["breakeven"] / head["random"]["breakeven"],
        "recall_at_10": head["model"]["reached"] / (inputs["customers"] * p_true),
    }


def _plot_profit(head: dict, fig_dir: Path) -> None:
    costs = np.linspace(0, 3, 60)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(costs, (head["model"]["protected"] - head["model"]["contacted"] * costs) / 1e3, color=ORANGE, lw=2.5,
            label="Riskiest 10% by model")
    ax.plot(costs, (head["random"]["protected"] - head["random"]["contacted"] * costs) / 1e3, color=GREY, lw=2,
            ls="--", label="Random 10%")
    ax.axhline(0, color="black", lw=0.8)
    be_m, be_r = head["model"]["breakeven"], head["random"]["breakeven"]
    ax.scatter([be_m, be_r], [0, 0], color=NAVY, zorder=5)
    ax.annotate(f"model break-even ${be_m:.2f}", (be_m, 0), xytext=(be_m + 0.25, 5), fontsize=10, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY))
    ax.annotate(f"random break-even ${be_r:.2f}", (be_r, 0), xytext=(be_r + 0.25, -9), fontsize=10, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY))
    ax.set_xlabel("Offer cost per customer contacted ($)")
    ax.set_ylabel("Net benefit per monthly campaign\n(per 100k customers, $ thousand)")
    ax.set_title("The model lets me spend more per offer and still profit", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.savefig(fig_dir / "business_profit.png")
    plt.close(fig)


def _plot_sensitivity(grid: np.ndarray, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.imshow(grid, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(SAVE_GRID)))
    ax.set_xticklabels([f"{int(s*100)}%" for s in SAVE_GRID])
    ax.set_yticks(range(len(CHURN_GRID)))
    ax.set_yticklabels([f"{c*100:.2f}%" for c in CHURN_GRID])
    for a in range(len(CHURN_GRID)):
        for b in range(len(SAVE_GRID)):
            ax.text(b, a, f"${grid[a, b]:.2f}", ha="center", va="center",
                    color="white" if grid[a, b] > grid.max() * 0.6 else "black", fontsize=11)
    ax.set_xlabel("Share of contacted leavers saved")
    ax.set_ylabel("Monthly churn rate")
    ax.set_title("Most I can spend per contact and break even", loc="left", fontsize=11)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(fig_dir / "business_sensitivity.png")
    plt.close(fig)
