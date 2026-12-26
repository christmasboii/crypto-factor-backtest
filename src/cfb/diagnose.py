"""Why the test result differed from development. Written after the test run: it explains, it selects nothing."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import signals as sg
from . import stats
from .data import load_panel, universe
from .research import (DEV_END, ML_START, SIGNALS, TEST_END, TEST_START, backtest, compute_signals, daily, describe, score_for)

PERIODS = {"development": (ML_START, DEV_END), "test": (TEST_START, TEST_END)}


def contract_pnl(res, p, start: str, end: str) -> pd.DataFrame:
    """Close-to-close P&L of each contract as a fraction of NAV, before costs, funding included."""
    held = res.positions.shift(1).fillna(0.0)
    r = (p.close.ffill().pct_change(fill_method=None) - p.funding).reindex_like(held).fillna(0.0)
    return (held * r).loc[start:end]


def one_period(args) -> tuple[str, dict]:
    name, root = args
    start, end = PERIODS[name]
    p = load_panel(root, end=end)
    mask = universe(p)
    sigs = compute_signals(p, mask)
    cfg = json.loads(Path("config.json").read_text())
    out: dict = {"signals": {}}
    for k in SIGNALS:
        d = daily(backtest(sg.rank_normalise(sigs[k], mask), p, mask, start, end, hold=cfg["hold"]), start)
        out["signals"][k] = {"sharpe_before_costs": stats.sharpe(d.price + d.funding), "sharpe": stats.sharpe(d.ret)}

    score = score_for(cfg["model"], cfg["signals"], sigs, p, mask)
    res = backtest(score, p, mask, start, end, hold=cfg["hold"])
    pnl = contract_pnl(res, p, start, end)
    total, by = pnl.sum().sum(), pnl.sum().sort_values()
    out["contracts"] = {"total": total, "worst": by.head(10).to_dict(), "best": by.tail(10)[::-1].to_dict()}
    held = res.positions.shift(1).loc[start:end]
    out["long_short"] = {"long": pnl.where(held > 0).sum().sum(), "short": pnl.where(held < 0).sum().sum()}

    # Does the score order returns, and does that turn into money? Mean forward 14-day return by score quintile, less the universe mean.
    fwd = (p.close.ffill().shift(-15) / p.close.ffill().shift(-1) - 1).where(mask).loc[start:end].iloc[:-15]
    q = np.ceil(score.where(mask).loc[fwd.index].rank(axis=1, pct=True) * 5)
    rel_mean, rel_med = fwd.sub(fwd.mean(axis=1), axis=0), fwd.sub(fwd.median(axis=1), axis=0)
    out["quintiles_14d"] = {int(k): {"mean": rel_mean.where(q == k).mean(axis=1).mean(), "median": rel_med.where(q == k).median(axis=1).mean(),
                                     "share_up_over_50pct": float((fwd.where(q == k) > 0.5).sum().sum() / (q == k).sum().sum())} for k in range(1, 6)}
    out["funding_mean_abs_annual"] = float(p.funding.where(mask).loc[start:end].abs().mean(axis=1).mean() * 365)
    out["funding_dispersion_annual"] = float(p.funding.where(mask).loc[start:end].std(axis=1).mean() * 365)
    d = daily(res, start)
    before = d.price + d.funding
    out["locked"] = describe(res, start) | {"worst_10_days": d.ret.nsmallest(10).sum(), "best_10_days": d.ret.nlargest(10).sum(),
                                            "sharpe_before_costs": stats.sharpe(before)}
    out["worst_days"] = {str(k.date()): v for k, v in d.ret.nsmallest(5).items()}
    return name, out


def diagnose(root: str = "data", out: str = "results") -> dict:
    with ProcessPoolExecutor(2) as ex:
        r = dict(ex.map(one_period, [(k, root) for k in PERIODS]))
    a, b = (pd.read_csv(f"{out}/{f}_returns.csv", index_col=0)[c].dropna() for f, c in
            (("dev", "gbm_14"), ("test", "locked")))
    r["development_minus_test_daily_t"] = (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
    Path(f"{out}/diagnosis.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
    return r
