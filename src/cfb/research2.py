"""Second and third strategies: funding carry, the published trend rule, and the half-and-half mix."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats
from .data import Panel, load_panel
from .engine import Costs, Result, run
from .research import DEV_END, DEV_START, TEST_END, TEST_START
from .spot import load_spot, spot_name
from .strategies import SPOT, carry_targets, joint_costs, joint_panel, trend_targets

GRID = [(lookback, t) for lookback in (3, 7, 14) for t in (0.05, 0.10, 0.20)]
UNSEEN_START = "2025-04-01"  # after the data of the published trend paper ends
# 3-month US Treasury bills, average percent a year. To 2025: FRED series RIFLGFCM03NA; 2026: mean of January to November,
# testfol.io/charts/3-month-treasury-bill-rate/table/by-month
BILLS = {2020: 0.36, 2021: 0.04, 2022: 2.09, 2023: 5.28, 2024: 5.18, 2025: 4.21, 2026: 3.75}


def bills(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(index.year, index).map(BILLS) / 100 / 365


def used_capital(res: Result) -> pd.Series:
    """Share of capital tied up overnight: spot in full, and margin of half the size of the contracts."""
    is_spot = res.positions.columns.str.startswith(SPOT)
    size = res.positions.abs().shift(1).fillna(0.0)
    return (size.loc[:, is_spot].sum(axis=1) + 0.5 * size.loc[:, ~is_spot].sum(axis=1))


def excess(res: Result, start: str, end: str | None = None) -> pd.Series:
    """Return above bills. Idle cash is held in bills, so only the capital in use is charged the bill rate."""
    ret = res.daily.ret
    return (ret - used_capital(res) * bills(ret.index)).loc[start:end]


def excess_strict(res: Result, start: str, end: str | None = None) -> pd.Series:
    """The same if idle cash earned nothing at all."""
    ret = res.daily.ret.loc[start:end]
    return ret - bills(ret.index)


class Market:
    """Data up to `end`, joined once and shared by every backtest."""

    def __init__(self, root: str, end: str):
        self.perps, self.spot = load_panel(root, end=end), load_spot(root, end=end)
        self.panel, self.costs, self.end = joint_panel(self.perps, self.spot), joint_costs(self.perps, self.spot), end

    def go(self, targets: pd.DataFrame, start: str, costs: Costs | None = None, delay: int = 0, capital: float = 1e6) -> Result:
        t = targets.reindex(columns=self.panel.close.columns, fill_value=0.0).shift(delay).fillna(0.0)
        first = pd.Timestamp(start) - pd.Timedelta(days=1)
        return run(t.loc[first : self.end], self.panel, costs or self.costs, capital=capital)


def describe(res: Result, start: str, end: str | None = None) -> dict:
    d = res.daily.loc[start:end]
    x, strict = excess(res, start, end), excess_strict(res, start, end)
    out = stats.summary(d.ret) | {"sharpe_above_bills": stats.sharpe(x), "excess_per_year": x.mean() * 365, "sharpe_idle_cash_unpaid": stats.sharpe(strict),
                                     "turnover_per_day": d.turnover.mean(), "avg_gross": d.gross.mean()}
    return out | {f"{c}_per_year": d[c].mean() * 365 for c in ("price", "funding", "fees", "slippage")}


def pick(trials: pd.DataFrame) -> pd.Series:
    """Best Sharpe on the grid, unless a neighbour is less than half as good: then the best average over neighbours."""
    g = trials.pivot(index="lookback", columns="threshold", values="sharpe_above_bills").fillna(-np.inf).to_numpy()  # never traded: never picked

    def near(i: int, j: int) -> list[float]:
        return [g[a, b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if 0 <= a < g.shape[0] and 0 <= b < g.shape[1]]

    i, j = np.unravel_index(g.argmax(), g.shape)
    if min(near(i, j)) < g[i, j] / 2:
        smooth = np.array([[np.mean([g[a, b], *near(a, b)]) for b in range(g.shape[1])] for a in range(g.shape[0])])
        i, j = np.unravel_index(smooth.argmax(), g.shape)
    lookbacks, thresholds = sorted(trials.lookback.unique()), sorted(trials.threshold.unique())
    return trials[(trials.lookback == lookbacks[i]) & (trials.threshold == thresholds[j])].iloc[0]


def coin_of(column: str) -> str:
    """The same name for a coin's spot pair and its contract (1000SHIBUSDT and spot:SHIBUSDT)."""
    return column.removeprefix(SPOT).split("@")[0] if column.startswith(SPOT) else spot_name(column)


def best_coin(res: Result, m: Market, start: str) -> str:
    """The coin with the largest price and funding profit, spot and contract together."""
    held = res.positions.shift(1).fillna(0.0)
    r = (m.panel.close.ffill().pct_change(fill_method=None) - m.panel.funding.fillna(0.0)).reindex_like(held).fillna(0.0)
    pnl = (held * r).loc[start:].sum()
    return pnl.groupby(coin_of).sum().idxmax()


def without(targets: pd.DataFrame, coin: str) -> pd.DataFrame:
    drop = [c for c in targets if coin_of(c) == coin]
    return targets.assign(**{c: 0.0 for c in drop})


def checks(m: Market, carry: dict, start: str) -> tuple[dict[str, Result], dict[str, dict]]:
    """The three portfolios, and the robustness runs of each."""
    c, t = carry_targets(m.perps, m.spot, **carry), trend_targets(m.perps).reindex(columns=m.panel.close.columns, fill_value=0.0)
    targets = {"carry": c, "trend": t, "mix": 0.5 * c + 0.5 * t}
    base = {k: m.go(w, start) for k, w in targets.items()}
    double = joint_costs(m.perps, m.spot, spread_factor=2.0, impact=2.0)
    double = Costs(double.fee_bps * 2, double.half_spread_bps, double.impact_coef)
    runs = {}
    for k, w in targets.items():
        coin = best_coin(base[k], m, start)
        runs[k] = {"all costs x2": m.go(w, start, costs=double), "one more day of delay": m.go(w, start, delay=1),
                   f"without the best coin ({coin})": m.go(without(w, coin), start), "capital 10m": m.go(w, start, capital=1e7)}
    for n in (30, 100):
        runs["carry"][f"top {n} contracts"] = m.go(carry_targets(m.perps, m.spot, **carry, n=n), start)
    for n in (10, 40):
        runs["trend"][f"top {n} contracts"] = m.go(trend_targets(m.perps, n=n), start)
    return base, {k: {name: describe(r, start) for name, r in v.items()} for k, v in runs.items()}


def by_year(res: Result, start: str) -> dict:
    return {str(y): describe(res, f"{y}-01-01", f"{y}-12-31") for y in sorted(set(res.daily.loc[start:].index.year))}


def develop(root: str = "data", out: str = "results") -> None:
    m = Market(root, DEV_END)
    rows = [{"lookback": k, "threshold": t, **describe(m.go(carry_targets(m.perps, m.spot, k, t), DEV_START), DEV_START)} for k, t in GRID]
    trials = pd.DataFrame(rows)
    trials.round(4).to_csv(f"{out}/carry_trials.csv", index=False)
    win = pick(trials)
    cfg = {"lookback": int(win.lookback), "threshold": float(win.threshold)}
    base, runs = checks(m, cfg, DEV_START)
    report = {"carry": cfg, "deflated_sharpe_carry": stats.deflated_sharpe(excess(base["carry"], DEV_START), trials.sharpe_above_bills.to_numpy()),
              "portfolios": {k: describe(r, DEV_START) | {"by_year": by_year(r, DEV_START)} for k, r in base.items()}, "variants": runs}
    Path(f"{out}/development2.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    pd.DataFrame({k: r.daily.loc[DEV_START:].ret for k, r in base.items()}).round(7).to_csv(f"{out}/dev2_returns.csv")
    Path("config2.json").write_text(json.dumps(cfg, indent=2) + "\n")


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm's step-down correction for testing several strategies on one period."""
    out, worst = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, (len(p) - i) * v))
        out[k] = worst
    return out


def evaluate(root: str = "data", out: str = "results") -> dict:
    """The single run on the test period."""
    path = Path(f"{out}/test2.json")
    if path.exists():
        raise SystemExit(f"{path} exists: the test period is run once. Delete it only to reproduce the same result.")
    cfg = json.loads(Path("config2.json").read_text())
    m = Market(root, TEST_END)
    base, runs = checks(m, cfg, TEST_START)
    btc = m.perps.close["BTCUSDT"].pct_change(fill_method=None).loc[TEST_START:].rename("btc")
    report: dict = {"carry": cfg, "portfolios": {}}
    for k, r in base.items():
        x, late = excess(r, TEST_START), excess(r, UNSEEN_START)
        report["portfolios"][k] = describe(r, TEST_START) | {
            "sharpe_interval": stats.block_bootstrap(x), "excess_interval": stats.block_bootstrap(x, lambda v: v.mean() * 365),
            "alpha_to_btc": stats.newey_west_alpha(x, btc), "by_year": by_year(r, TEST_START),
            "from_april_2025": describe(r, UNSEEN_START) | {"sharpe_interval": stats.block_bootstrap(late),
                                                          "excess_interval": stats.block_bootstrap(late, lambda v: v.mean() * 365)}}
    first = json.loads(Path(f"{out}/test.json").read_text())["mean_return_interval"]
    means = {"first strategy": first} | {k: v["excess_interval"] for k, v in report["portfolios"].items()}
    raw = {k: v[3] for k, v in means.items()}  # two-sided, on the mean return: read together with its sign
    report["shown_to_work"] = {k: v[1] > 0 for k, v in means.items()}
    report |= {"p_values": raw, "p_values_holm": holm(raw), "btc": stats.summary(btc), "variants": runs}
    path.write_text(json.dumps(report, indent=1, default=float) + "\n")
    pd.DataFrame({k: r.daily.loc[TEST_START:].ret for k, r in base.items()}).round(7).to_csv(f"{out}/test2_returns.csv")
    return report
