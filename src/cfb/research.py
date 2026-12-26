"""Development on 2020-2023, and the single run on the test period."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import signals as sg
from . import stats
from .data import Panel, load_panel, universe
from .engine import Costs, Result, run
from .portfolio import build_targets
from .spreads import half_spread

DEV_START, DEV_MID, DEV_END = "2020-07-01", "2022-01-01", "2023-12-31"
ML_START = "2021-07-01"
TEST_START, TEST_END = "2024-01-01", "2026-11-30"
CAPITAL = 1e6
SIGNALS = {
    **{f"momentum_{k}": ("momentum", {"lookback": k}) for k in (7, 14, 28, 56)},
    **{f"residual_momentum_{k}": ("residual_momentum", {"lookback": k}) for k in (14, 28)},
    **{f"reversal_{k}": ("reversal", {"lookback": k}) for k in (1, 3)},
    **{f"carry_{k}": ("carry", {"lookback": k}) for k in (3, 7, 14)},
    **{f"low_vol_{k}": ("low_vol", {"lookback": k}) for k in (30, 60)},
    "volume_trend_5_30": ("volume_trend", {"short": 5, "long": 30}),
}


def family(name: str) -> str:
    return name.rstrip("0123456789_")


def compute_signals(p: Panel, mask: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for name, (func, kw) in SIGNALS.items():
        extra = {"mask": mask} if func == "residual_momentum" else {}
        out[name] = getattr(sg, func)(p, **kw, **extra)
    return out


def backtest(score: pd.DataFrame, p: Panel, mask: pd.DataFrame, start: str, end: str, hold: int = 1,
             costs: Costs | None = None, capital: float = CAPITAL, **portfolio) -> Result:
    """The first position is decided at the close before `start`, so the first return is on `start`.
    The position is the average of the last `hold` daily targets."""
    targets = build_targets(score, mask, p, **portfolio).rolling(hold, min_periods=1).mean()
    first = pd.Timestamp(start) - pd.Timedelta(days=1)
    return run(targets.loc[first:end], p, costs or Costs(half_spread_bps=half_spread(p)), capital=capital)


def daily(res: Result, start: str) -> pd.DataFrame:
    return res.daily.loc[start:]


def describe(res: Result, start: str) -> dict:
    d = daily(res, start)
    gross = d.price + d.funding
    out = stats.summary(d.ret) | {"gross_sharpe": stats.sharpe(gross), "turnover_per_day": d.turnover.mean(), "avg_gross": d.gross.mean()}
    return out | {f"{c}_per_year": d[c].mean() * 365 for c in ("price", "funding", "fees", "slippage")}


def score_for(kind: str, chosen: list[str], sigs: dict, p: Panel, mask: pd.DataFrame) -> pd.DataFrame:
    if kind == "equal":
        return sg.combine([sg.rank_normalise(sigs[s], mask) for s in chosen])
    return sg.walk_forward_ml(p, sigs, mask, model=kind)


def develop(root: str = "data", out: str = "results") -> None:
    p = load_panel(root, end=DEV_END)
    mask = universe(p)
    sigs = compute_signals(p, mask)
    rows, curves = [], {}

    for name, s in sigs.items():
        res = backtest(sg.rank_normalise(s, mask), p, mask, DEV_START, DEV_END)
        d = daily(res, DEV_START)
        ic = stats.information_coefficient(s, p, mask, 1).loc[DEV_START:]
        before = d.price + d.funding
        rows.append({"stage": "single", "name": name, "hold": 1, **describe(res, DEV_START),
                     "gross_sharpe_half1": stats.sharpe(before[d.index < DEV_MID]),
                     "gross_sharpe_half2": stats.sharpe(before[DEV_MID:]), "ic_1d": ic.mean()})
        curves[name] = d.ret

    best = {}
    for r in rows:
        f = family(r["name"])
        if f not in best or r["gross_sharpe"] > best[f]["gross_sharpe"]:
            best[f] = r
    chosen = [r["name"] for r in best.values() if min(r["gross_sharpe_half1"], r["gross_sharpe_half2"]) > 0]

    if chosen:
        for kind in ("equal", "ridge", "gbm"):
            score = score_for(kind, chosen, sigs, p, mask)
            for k in (7, 14, 28):
                res = backtest(score, p, mask, ML_START, DEV_END, hold=k)
                rows.append({"stage": "combined", "name": kind, "hold": k, **describe(res, ML_START)})
                curves[f"{kind}_{k}"] = daily(res, ML_START).ret

    trials = pd.DataFrame(rows)
    Path(out).mkdir(exist_ok=True)
    trials.round(4).to_csv(f"{out}/trials.csv", index=False)
    pd.DataFrame(curves).round(7).to_csv(f"{out}/dev_returns.csv")
    if chosen:
        c = trials[trials.stage == "combined"]
        eq, ml = c[c["name"] == "equal"], c[c["name"] != "equal"]
        win = eq.loc[eq.sharpe.idxmax()]
        if ml.sharpe.max() >= win.sharpe + 0.2:
            win = ml.loc[ml.sharpe.idxmax()]
        cfg = {"model": win["name"], "hold": int(win.hold), "signals": chosen}
        Path("config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(cfg)
