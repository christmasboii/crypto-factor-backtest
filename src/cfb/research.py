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
             costs: Costs | None = None, capital: float = CAPITAL, delay: int = 0, **portfolio) -> Result:
    """The first position is decided at the close before `start`, so the first return is on `start`.
    The position is the average of the last `hold` daily targets."""
    targets = build_targets(score, mask, p, **portfolio).rolling(hold, min_periods=1).mean()
    targets = targets.shift(delay).fillna(0.0)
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


def choose_signals(rows: list[dict]) -> list[str]:
    """Best variant of each family before costs, kept only if it was positive in both halves."""
    best: dict[str, dict] = {}
    for r in rows:
        f = family(r["name"])
        if f not in best or r["gross_sharpe"] > best[f]["gross_sharpe"]:
            best[f] = r
    return [r["name"] for r in best.values() if min(r["gross_sharpe_half1"], r["gross_sharpe_half2"]) > 0]


def choose_model(combined: pd.DataFrame, hurdle: float = 0.2) -> pd.Series:
    """Best Sharpe after costs, but a learned model must beat equal weight by `hurdle`."""
    equal, learned = combined[combined["name"] == "equal"], combined[combined["name"] != "equal"]
    best_equal, best_learned = equal.loc[equal.sharpe.idxmax()], learned.loc[learned.sharpe.idxmax()]
    return best_learned if best_learned.sharpe >= best_equal.sharpe + hurdle else best_equal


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

    chosen = choose_signals(rows)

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
        win = choose_model(trials[trials.stage == "combined"])
        cfg = {"model": win["name"], "hold": int(win.hold), "signals": chosen}
        Path("config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        r = pd.Series(curves[f"{cfg['model']}_{cfg['hold']}"])
        luck = {"sharpe": stats.sharpe(r), "sharpe_interval": stats.block_bootstrap(r),
                "deflated_sharpe_net_trials": stats.deflated_sharpe(r, trials.sharpe.to_numpy()),
                "deflated_sharpe_gross_trials": stats.deflated_sharpe(r, trials.gross_sharpe.to_numpy())}
        Path(f"{out}/development.json").write_text(json.dumps(luck, indent=1, default=float) + "\n")
        print(cfg, luck)


def market_returns(p: Panel, mask: pd.DataFrame) -> pd.DataFrame:
    r = p.close.ffill().pct_change(fill_method=None)
    return pd.DataFrame({"btc": r["BTCUSDT"], "market": r.where(mask.shift(1, fill_value=False)).mean(axis=1)})


def legs(res: Result, p: Panel, start: str) -> dict:
    """Close-to-close price and funding return of the long and the short book, per year, before costs."""
    held = res.positions.shift(1).fillna(0.0)
    r = (p.close.ffill().pct_change(fill_method=None) - p.funding).reindex_like(held).fillna(0.0)
    out = {}
    for name, w in (("long", held.clip(lower=0)), ("short", held.clip(upper=0))):
        x = (w * r).sum(axis=1).loc[start:]
        out[name] = {"return_per_year": x.mean() * 365, "sharpe": stats.sharpe(x)}
    return out


def evaluate(root: str = "data", out: str = "results", start: str = TEST_START, end: str = TEST_END, tag: str = "test") -> dict:
    """Run the locked configuration once, with the pre-declared robustness checks."""
    path = Path(f"{out}/{tag}.json")
    if path.exists():
        raise SystemExit(f"{path} exists: the test period is run once. Delete it only to reproduce the same result.")
    cfg = json.loads(Path("config.json").read_text())
    p = load_panel(root, end=end)
    mask = universe(p)
    sigs = compute_signals(p, mask)
    hold, spread = cfg["hold"], half_spread(p)
    score = score_for(cfg["model"], cfg["signals"], sigs, p, mask)

    def go(s=score, m=mask, costs=None, **kw):
        return backtest(s, p, m, start, end, hold=hold, costs=costs or Costs(half_spread_bps=spread), **kw)

    base = go()
    d = daily(base, start)
    mk = market_returns(p, mask).loc[start:end]
    report = {
        "config": cfg, "start": start, "end": end, "headline": describe(base, start),
        "sharpe_interval": stats.block_bootstrap(d.ret), "mean_return_interval": stats.block_bootstrap(d.ret, lambda x: x.mean() * 365),
        "probabilistic_sharpe": stats.probabilistic_sharpe(d.ret),
        "alpha": stats.newey_west_alpha(d.ret, mk), "legs": legs(base, p, start),
        "by_year": {str(y): describe(Result(g, None, None, None, None), start) for y, g in d.groupby(d.index.year)},
        "market": {c: stats.summary(mk[c]) for c in mk},
        "ic_1d": stats.information_coefficient(score, p, mask, 1).loc[start:].mean(),
        "ic_14d": stats.information_coefficient(score, p, mask, 14).loc[start:].mean(),
        "blocked": int(base.blocked.sum()) if hasattr(base.blocked, "sum") else base.blocked, "exit_cost": base.exit_cost,
    }
    curves = {"locked": d.ret}
    path.write_text(json.dumps(report, indent=1, default=float) + "\n")
    d.round(7).to_csv(f"{out}/{tag}_daily.csv")

    rivals = {"equal": score_for("equal", cfg["signals"], sigs, p, mask), "ridge": score_for("ridge", cfg["signals"], sigs, p, mask),
              "gbm": score_for("gbm", cfg["signals"], sigs, p, mask)}
    variants = {f"model: {k}": go(s) for k, s in rivals.items() if k != cfg["model"]}
    for k in list(variants):
        curves[k.split(": ")[1]] = daily(variants[k], start).ret
    variants |= {
        "spread x2": go(costs=Costs(half_spread_bps=spread * 2)),
        "impact x2": go(costs=Costs(half_spread_bps=spread, impact_coef=2.0)),
        "impact x0.5": go(costs=Costs(half_spread_bps=spread, impact_coef=0.5)),
        "maker fee 2 bps": go(costs=Costs(half_spread_bps=spread, fee_bps=2.0)),
        "one more day of delay": go(delay=1),
    }
    variants |= {f"capital {c / 1e6:g}m": go(capital=c) for c in (1e5, 1e7, 5e7)}
    for n in (30, 100):
        m = universe(p, n=n)
        sg_n = compute_signals(p, m)
        variants[f"top {n} contracts"] = go(score_for(cfg["model"], cfg["signals"], sg_n, p, m), m)
    report["variants"] = {k: describe(v, start) for k, v in variants.items()}

    path.write_text(json.dumps(report, indent=1, default=float) + "\n")
    pd.DataFrame(curves).round(7).to_csv(f"{out}/{tag}_returns.csv")
    return report
