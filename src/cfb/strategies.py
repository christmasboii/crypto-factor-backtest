"""Funding carry hedged with spot, and the published trend rule. Row D uses data known at the close of D."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .data import FIELDS, Panel, universe
from .engine import Costs
from .spot import KEEP_PREFIX, spot_name
from .spreads import half_spread

SPOT = "spot:"  # prefix of spot columns in the joint panel
LOOKBACKS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
PERP_FEE, SPOT_FEE = 5.0, 10.0
MAX_BASIS = 0.05  # a wider gap between contract and spot price means they are not the same coin


def multiplier(contract: str) -> int:
    m = None if contract.split("@")[0] in KEEP_PREFIX else re.match(r"1(000)+(?=[A-Z])", contract)
    return int(m.group()) if m else 1


def joint_panel(perps: Panel, spot: Panel) -> Panel:
    """Contracts and spot pairs side by side, on the days of the contracts."""
    renamed = {f: getattr(spot, f).reindex(perps.close.index).add_prefix(SPOT) for f in FIELDS}
    return Panel(**{f: pd.concat([getattr(perps, f), renamed[f]], axis=1) for f in FIELDS})


def joint_costs(perps: Panel, spot: Panel, spread_factor: float = 1.0, impact: float = 1.0) -> Costs:
    """Spot pays 10 bps instead of 5, and is charged double the spread rule, which was fitted on contracts."""
    s = half_spread(spot).reindex(perps.close.index).add_prefix(SPOT) * 2
    spread = pd.concat([half_spread(perps), s], axis=1) * spread_factor
    fee = pd.Series([SPOT_FEE if c.startswith(SPOT) else PERP_FEE for c in spread.columns], spread.columns)
    return Costs(fee_bps=fee, half_spread_bps=spread, impact_coef=impact)


def lazy(desired: pd.DataFrame, ret: pd.DataFrame, band: float = 0.2) -> pd.DataFrame:
    """Let a position drift with its price, and trade only when it is `band` or more away from the desired weight."""
    want, r = desired.to_numpy(float), np.nan_to_num(ret.reindex_like(desired).to_numpy(float))
    out, held = np.zeros_like(want), np.zeros(want.shape[1])
    for t in range(len(want)):
        held = held * (1 + r[t])
        keep = (want[t] != 0) & (held != 0) & (np.abs(want[t] - held) < band * np.abs(want[t]))
        held = np.where(keep, held, want[t])
        out[t] = held
    return pd.DataFrame(out, desired.index, desired.columns)


def pairs(perps: Panel, spot: Panel, n: int = 50, min_history: int = 90, min_volume: float = 1e6) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Tradable (contract, spot) pairs per day. Columns are "contract|spot"."""
    top = universe(perps, n=n, min_history=min_history)
    days = perps.close.index
    s_close = spot.close.reindex(days)
    s_ok = s_close.notna() & (s_close.notna().cumsum() >= min_history) & (spot.quote_volume.reindex(days).rolling(30, min_periods=1).median() >= min_volume)
    by_name: dict[str, list[str]] = {}
    for c in s_close:
        by_name.setdefault(c.split("@")[0], []).append(c)
    out = {}
    for c in top.columns[top.any()]:
        for s in by_name.get(spot_name(c), []):
            basis = np.log(perps.close[c] / (s_close[s] * multiplier(c)))
            ok = top[c] & s_ok[s] & (basis.abs() < MAX_BASIS)
            if ok.any():
                out[f"{c}|{s}"] = ok
    return pd.DataFrame(out, index=days), by_name


def carry_targets(perps: Panel, spot: Panel, lookback: int, threshold: float, n: int = 50, gross: float = 2 / 3, cap: float = 0.10) -> pd.DataFrame:
    """Long spot and short the contract for coins whose recent funding is high. Columns follow `joint_panel`."""
    ok, _ = pairs(perps, spot, n=n)
    contract = [c.split("|")[0] for c in ok]
    annual = (perps.funding.rolling(lookback, min_periods=lookback).mean() * 365)[contract]
    rate, valid = annual.to_numpy(), ok.to_numpy()
    on, held = np.zeros_like(valid), np.zeros(valid.shape[1], dtype=bool)
    for t in range(len(valid)):
        held = valid[t] & (np.where(held, rate[t] > threshold / 2, rate[t] > threshold))
        on[t] = held
    count = on.sum(axis=1, keepdims=True)
    size = pd.DataFrame(on * np.minimum(gross / np.maximum(count, 1), cap), ok.index, ok.columns)
    ret = pd.DataFrame({c: spot.close[c.split("|")[1]].reindex(ok.index).pct_change(fill_method=None) for c in ok})
    size = lazy(size, ret)
    long = size.T.groupby([SPOT + c.split("|")[1] for c in ok]).sum().T
    short = -size.T.groupby(contract).sum().T
    columns = [*perps.close.columns, *(SPOT + spot.close.columns)]
    return pd.concat([short, long], axis=1).reindex(columns=columns, fill_value=0.0)


def donchian_positions(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """1 while in a trade: enter at a new `lookback`-day high, leave below a stop that only moves up."""
    high = close.rolling(lookback, min_periods=lookback).max().to_numpy()
    low = close.rolling(lookback, min_periods=lookback).min().to_numpy()
    price, middle = close.to_numpy(), (high + low) / 2
    out, inside, stop = np.zeros_like(price), np.zeros(price.shape[1], dtype=bool), np.full(price.shape[1], -np.inf)
    for t in range(len(price)):
        inside &= ~(price[t] < stop)  # against the stop set at the previous close
        inside &= np.isfinite(price[t])
        enter = ~inside & (price[t] >= high[t])
        stop = np.where(enter, middle[t], np.where(inside, np.fmax(stop, middle[t]), -np.inf))
        inside |= enter
        out[t] = inside
    return pd.DataFrame(out, close.index, close.columns)


def trend_targets(perps: Panel, n: int = 20, vol_target: float = 0.25, max_leverage: float = 2.0) -> pd.DataFrame:
    """Average of nine breakout rules, each position scaled to `vol_target`, with 1/n of capital per contract."""
    seasoned = universe(perps, n=n, min_history=365)
    seasoned.loc[:"2020-12-31"] = universe(perps, n=n, min_history=90).loc[:"2020-12-31"]  # the archive starts in 2020
    on = sum(donchian_positions(perps.close, k) for k in LOOKBACKS) / len(LOOKBACKS)
    ret = perps.close.pct_change(fill_method=None)
    vol = ret.rolling(90, min_periods=60).std() * np.sqrt(365)
    size = (vol_target / vol).clip(upper=max_leverage)
    return lazy((on * size / n).where(seasoned, 0.0).fillna(0.0), ret)
