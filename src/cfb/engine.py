"""Daily backtest of target weights on perpetual futures, kept in contract units and dollars.

Day d, in order: units held overnight are marked from the last close to the VWAP; the order decided at the close of d-1
is filled at the VWAP; the new units are marked from the VWAP to the close; funding, fees and slippage are booked.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from cfb.data import Panel

WINDOW = 30  # days in the trailing volume and volatility used by the impact cost
MIN_OBS = 10  # fewer observations than this: no estimate, so no new position
COLUMNS = ["nav", "ret", "price", "funding", "fees", "slippage", "turnover", "gross", "net"]


@dataclass(frozen=True)
class Costs:
    """Cost per dollar traded = fee + half spread + impact_coef * daily vol * sqrt(trade value / median daily volume)."""

    fee_bps: pd.Series | float = 5.0  # a series holds one fee per symbol
    half_spread_bps: pd.DataFrame | float = 2.0  # a frame is days x symbols; row d-1 is used on day d
    impact_coef: float = 1.0


@dataclass(frozen=True)
class Result:
    """`daily`: price, funding, fees, slippage and turnover are fractions of the prior-day NAV; gross and net of the
    same day's closing NAV. `positions`: closing weights. `trades`: signed value traded over prior-day NAV."""

    daily: pd.DataFrame
    positions: pd.DataFrame
    trades: pd.DataFrame
    blocked: int  # orders not filled: contract untraded that day, or no price, volume or volatility estimate yet
    exit_cost: float  # cost of closing the final positions, as a fraction of final NAV; NOT charged in `daily`


def liquidity(panel: Panel, half_spread_bps: pd.DataFrame | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Half spread, daily volatility and median daily dollar volume, each known at the close of its row."""
    traded = panel.close.notna() & panel.vwap.notna()
    ret = panel.close.where(traded).pct_change(fill_method=None)
    vol = ret.rolling(WINDOW, min_periods=MIN_OBS).std()
    adv = panel.quote_volume.where(traded).rolling(WINDOW, min_periods=MIN_OBS).median()
    if isinstance(half_spread_bps, pd.DataFrame):
        missing = panel.close.columns.difference(half_spread_bps.columns)
        if len(missing):
            raise ValueError(f"half_spread_bps has no column for {list(missing[:5])}")
        spread = half_spread_bps.reindex(index=panel.close.index, columns=panel.close.columns)
    else:
        spread = pd.DataFrame(half_spread_bps, index=panel.close.index, columns=panel.close.columns, dtype=float)
    # The last known estimate stays in use through a suspension, so a held position can always be closed.
    return tuple(x.ffill().to_numpy(float) for x in (spread, vol, adv.where(adv > 0)))


def run(targets: pd.DataFrame, panel: Panel, costs: Costs = Costs(), capital: float = 1e6, band: float = 0.0) -> Result:
    """Backtest `targets` (row D: weights decided at the close of D, filled on D+1). The first row has no P&L."""
    if not 0 <= band <= 1:
        raise ValueError("band must be between 0 and 1")
    index, symbols = targets.index, panel.close.columns
    first = panel.close.index.get_indexer(index[:1])[0]
    if first < 0 or not index.equals(panel.close.index[first : first + len(index)]):
        raise ValueError("targets must cover consecutive days of the panel")
    if len(targets.columns.difference(symbols)):
        raise ValueError("targets has symbols that are not in the panel")
    target = targets.reindex(columns=symbols, fill_value=0.0).to_numpy(float)
    if not np.isfinite(target).all():
        raise ValueError("targets must not contain NaN or infinity")

    close, vwap = panel.close.to_numpy(float), panel.vwap.to_numpy(float)
    funding = np.nan_to_num(panel.funding.to_numpy(float))
    traded = np.isfinite(close) & np.isfinite(vwap)
    mark = pd.DataFrame(np.where(traded, close, np.nan)).ffill().to_numpy()
    # Only use of later data: a contract with no later rows in the whole panel is taken as delisted, not suspended.
    last_row = np.where(traded.any(0), len(traded) - 1 - traded[::-1].argmax(0), -1)

    spread, vol, adv = liquidity(panel, costs.half_spread_bps)
    fee = costs.fee_bps.reindex(symbols) if isinstance(costs.fee_bps, pd.Series) else pd.Series(costs.fee_bps, index=symbols, dtype=float)
    if fee.isna().any():
        raise ValueError("fee_bps has no value for some symbols")
    fee_rate = fee.to_numpy(float) * 1e-4
    known = np.isfinite(spread)
    if costs.impact_coef:
        known &= np.isfinite(vol) & np.isfinite(adv)

    def slippage(value: np.ndarray, row: int) -> float:
        """Dollars lost trading `value` dollars per contract, from estimates known at the close of `row`."""
        i = np.flatnonzero(value)
        cost = value[i] * spread[row, i] * 1e-4
        if costs.impact_coef:
            cost += value[i] * costs.impact_coef * vol[row, i] * np.sqrt(value[i] / adv[row, i])
        return cost.sum()

    n_days, n = target.shape
    daily = np.zeros((n_days, len(COLUMNS)))
    daily[0, 0] = capital
    positions, trades = np.zeros((n_days, n)), np.zeros((n_days, n))
    units, nav, blocked = np.zeros(n), float(capital), 0

    for t in range(1, n_days):
        d = first + t
        live = traded[d]
        prior = np.nan_to_num(mark[d - 1])
        fill = np.where(live, vwap[d], prior)
        end = np.where(live, close[d], prior)

        goal, weight = target[t - 1], units * prior / nav
        wanted = np.divide(goal * nav, prior, out=np.zeros(n), where=prior > 0)
        small = np.abs(goal - weight) < band * np.abs(goal)  # never true if goal is 0 or changes sign, as band <= 1
        can = live & (prior > 0) & known[d - 1]
        blocked += int(((goal != 0) & ~can).sum())
        new = np.where(can & ~small, wanted, units)
        new[(units != 0) & (d > last_row)] = 0.0  # delisted: closed at the last close, with costs

        value = (new - units) * fill
        size = np.abs(value)
        price = units @ (fill - prior) + new @ (end - fill)
        paid = (0.5 * (units + new) * fill * funding[d])[live].sum()  # longs pay when the rate is positive
        parts = np.array([price, -paid, fee_rate @ size, slippage(size, d - 1), size.sum()]) / nav
        ret = parts[0] + parts[1] - parts[2] - parts[3]
        trades[t] = value / nav
        nav *= 1 + ret
        units = new
        if nav <= 0:
            # The loss is booked in full, even beyond 100%, and the account stays closed: later rows are flat.
            warnings.warn(f"NAV reached {nav:.0f} on {index[t].date()}; trading stops", stacklevel=2)
            daily[t, :7] = nav, ret, *parts
            daily[t + 1 :, 0] = nav
            units = np.zeros(n)
            break
        positions[t] = units * end / nav
        daily[t] = nav, ret, *parts, np.abs(positions[t]).sum(), positions[t].sum()

    left = np.abs(units * np.nan_to_num(mark[first + n_days - 1]))
    exit_cost = (fee_rate @ left + slippage(left, first + n_days - 1)) / nav if nav > 0 else 0.0
    return Result(
        pd.DataFrame(daily, index=index, columns=COLUMNS),
        pd.DataFrame(positions, index=index, columns=symbols),
        pd.DataFrame(trades, index=index, columns=symbols),
        blocked,
        float(exit_cost),
    )
