"""Charts for the README, drawn from results/ only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titlesize": 13, "axes.titleweight": "bold", "figure.dpi": 160})


def equity(results: Path, out: Path) -> None:
    dev = pd.read_csv(results / "dev_returns.csv", index_col=0, parse_dates=True)[["gbm_14", "ridge_14", "equal_14"]].dropna()
    dev.columns = ["locked", "ridge", "equal"]
    test = pd.read_csv(results / "test_returns.csv", index_col=0, parse_dates=True)[["locked", "ridge", "equal"]]
    nav = (1 + pd.concat([dev, test])).cumprod() - 1
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    names = {"equal": ("Equal weight", AQUA, 1.4), "ridge": ("Ridge", ORANGE, 1.4), "locked": ("Gradient boosting (chosen)", BLUE, 2.2)}
    for c, (label, color, w) in names.items():
        ax.plot(nav.index, nav[c], color=color, lw=w, label=label)
    split = test.index[0]
    ax.axvline(split, color=MUTED, lw=1, ls=(0, (4, 3)))
    top = nav.max().max() * 1.12
    ax.set_ylim(top=top)
    ax.text(split - pd.Timedelta(days=20), top, "Development: choices made here", ha="right", va="top", color=MUTED)
    ax.text(split + pd.Timedelta(days=20), top, "Test: run once", ha="left", va="top", color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("Return after fees, slippage and funding", pad=12)
    ax.legend(frameon=False, loc="lower right", reverse=True)
    fig.tight_layout()
    fig.savefig(out / "equity.png")
    plt.close(fig)


def second_round(results: Path, out: Path) -> None:
    dev, test = (pd.read_csv(results / f, index_col=0, parse_dates=True) for f in ("dev2_returns.csv", "test2_returns.csv"))
    nav = (1 + pd.concat([dev, test])).cumprod() - 1
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for c, (label, color, w) in {"trend": ("Trend", AQUA, 1.4), "carry": ("Funding carry", ORANGE, 1.4), "mix": ("Half and half", BLUE, 2.2)}.items():
        ax.plot(nav.index, nav[c], color=color, lw=w, label=label)
    split, top = test.index[0], nav.max().max() * 1.15
    ax.axvline(split, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_ylim(top=top)
    ax.text(split - pd.Timedelta(days=20), top, "Development", ha="right", va="top", color=MUTED)
    ax.text(split + pd.Timedelta(days=20), top, "Test: run once", ha="left", va="top", color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("Second round: return after costs, without interest on idle cash", pad=12)
    ax.legend(frameon=False, loc="lower right", reverse=True)
    fig.tight_layout()
    fig.savefig(out / "second_round.png")
    plt.close(fig)


def signals(results: Path, out: Path) -> None:
    d = json.loads((results / "diagnosis.json").read_text())
    t = pd.DataFrame({k: {s: v["sharpe_before_costs"] for s, v in d[k]["signals"].items()} for k in ("development", "test")})
    t = t.sort_values("development")
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    y = range(len(t))
    ax.hlines(y, t.min(axis=1), t.max(axis=1), color="#c9c9c9", lw=2, zorder=1)
    ax.scatter(t.development, y, s=64, color=BLUE, label="Development (Jul 2021 to Dec 2023)", zorder=2, edgecolor="white")
    ax.scatter(t.test, y, s=64, color=ORANGE, label="Test (Jan 2024 to Nov 2026)", zorder=3, edgecolor="white")
    ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
    ax.set_yticks(list(y), [pretty(s) for s in t.index])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Sharpe ratio before fees and slippage")
    ax.set_title("What each signal earned before and after 2024", pad=34)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2)
    fig.tight_layout()
    fig.savefig(out / "signals.png")
    plt.close(fig)


def pretty(name: str) -> str:
    if name.startswith("volume_trend"):
        return "Volume trend, 5 vs 30 days"
    words = name.split("_")
    return f"{' '.join(words[:-1]).capitalize().replace('Low vol', 'Low volatility')}, {words[-1]} day{'s' if words[-1] != '1' else ''}"


def draw(results: str = "results", out: str = "figures") -> None:
    Path(out).mkdir(exist_ok=True)
    equity(Path(results), Path(out))
    signals(Path(results), Path(out))
    second_round(Path(results), Path(out))
