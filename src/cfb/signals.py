"""Cross-sectional signals. Higher = expected to do better; row D uses rows <= D only.

A signal is NaN when the contract did not trade on D or when any day in its lookback is missing.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from cfb.data import Panel


def log_returns(p: Panel) -> pd.DataFrame:
    """Daily close-to-close log returns, NaN next to a missing day."""
    return np.log(p.close / p.close.shift(1))


def momentum(p: Panel, lookback: int, skip: int = 0) -> pd.DataFrame:
    """Log return over `lookback` days, ending `skip` days before D."""
    total = log_returns(p).rolling(lookback).sum().shift(skip)
    return total.where(p.close.notna())


def reversal(p: Panel, lookback: int) -> pd.DataFrame:
    return -momentum(p, lookback)


def carry(p: Panel, lookback: int) -> pd.DataFrame:
    """Minus the mean daily funding: a long earns funding when the rate is negative."""
    return -p.funding.rolling(lookback).mean()


def low_vol(p: Panel, lookback: int) -> pd.DataFrame:
    return -log_returns(p).rolling(lookback).std()


def market_log_return(p: Panel, mask: pd.DataFrame | None = None) -> pd.Series:
    """Equal-weight return of the contracts in the universe the day before, or of all contracts when there are none."""
    ret = p.close / p.close.shift(1) - 1
    market = ret.mean(axis=1)
    if mask is not None:
        known = mask.reindex_like(ret).eq(True).shift(1, fill_value=False)
        market = ret.where(known).mean(axis=1).fillna(market)
    return np.log1p(market)


def residual_momentum(
    p: Panel, lookback: int, beta_window: int = 60, mask: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Momentum minus beta times the market's momentum; beta from the `beta_window` days up to D."""
    ret = log_returns(p)
    market = market_log_return(p, mask)
    mean_market = market.rolling(beta_window).mean()
    cov = ret.mul(market, axis=0).rolling(beta_window).mean() - ret.rolling(beta_window).mean().mul(mean_market, axis=0)
    beta = cov.div(market.rolling(beta_window).var(ddof=0), axis=0)
    return momentum(p, lookback) - beta.mul(market.rolling(lookback).sum(), axis=0)


def volume_trend(p: Panel, short: int, long: int) -> pd.DataFrame:
    """Minus log(short average / long average) of quote volume."""
    volume = p.quote_volume
    ratio = volume.rolling(short).mean() / volume.rolling(long).mean()
    return -np.log(ratio.where(ratio > 0))


def rank_normalise(x: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Rank across the universe, mapped linearly to [-1, 1]. Ties share the average rank, so each row has mean 0."""
    ranks = x.where(mask.reindex_like(x).eq(True)).rank(axis=1)
    n = ranks.count(axis=1)
    return ranks.sub((n + 1) / 2, axis=0).div(((n - 1) / 2).clip(lower=0.5), axis=0)


def combine(ranked: list[pd.DataFrame], weights: list[float] | None = None) -> pd.DataFrame:
    """Weighted average. A missing signal counts as 0 (neutral); NaN only where every signal is missing."""
    weights = [1.0] * len(ranked) if weights is None else weights
    if len(weights) != len(ranked):
        raise ValueError("one weight per signal")
    total = sum(w * x.fillna(0.0) for w, x in zip(weights, ranked)) / sum(abs(w) for w in weights)
    present = sum(x.notna().astype(int) for x in ranked) > 0
    return total.where(present)


def forward_label(p: Panel, mask: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return from close D+1 to close D+1+horizon, demeaned across the universe of D. Uses future rows by design.

    Day D+1 is the trading day. A contract that stops inside the window keeps its last close, so that
    contracts which collapse and are delisted stay in the training set.
    """
    exit_close = p.close.ffill(limit=horizon).shift(-1 - horizon)
    label = (exit_close / p.close.shift(-1) - 1).where(mask)
    return label.sub(label.mean(axis=1), axis=0)


def _model(name: str):
    if name == "ridge":  # no intercept: features and labels both have mean 0 each day
        return Ridge(alpha=100.0, fit_intercept=False)
    if name == "gbm":
        return HistGradientBoostingRegressor(
            max_iter=100, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=1.0,
            early_stopping=False, random_state=0,
        )
    raise ValueError(f"unknown model {name!r}")


def walk_forward_ml(
    p: Panel,
    features: dict[str, pd.DataFrame],
    mask: pd.DataFrame,
    model: str = "ridge",
    horizon: int = 5,
    refit: str = "MS",
    min_train_days: int = 365,
    start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Predicted label for every contract in the universe, from a model refitted on past data only.

    Features are rank-normalised here; a missing one counts as 0. A refit at the close of day R trains on the rows
    whose label ends on or before R, and scores rows from R until the next refit. Training needs `min_train_days`
    distinct days. `start`: no scores before this date, which is also a refit date.
    """
    index = p.close.index
    mask = mask.reindex_like(p.close).eq(True)
    x = np.stack([rank_normalise(f.reindex_like(p.close), mask).to_numpy() for f in features.values()], axis=-1)
    scorable = mask.to_numpy() & np.isfinite(x).any(axis=-1)
    x = np.nan_to_num(x)
    y = forward_label(p, mask, horizon).to_numpy()
    trainable = scorable & np.isfinite(y)

    dates = pd.date_range(index[0], index[-1], freq=refit)
    if start is not None:
        start = max(pd.Timestamp(start), index[0])
        dates = dates[dates > start].insert(0, start)
    refits = np.unique(index.searchsorted(dates))
    refits = refits[refits < len(index)]

    scores = np.full(mask.shape, np.nan)
    for r, end in zip(refits, np.append(refits[1:], len(index))):
        train = trainable[: max(r - horizon, 0)]  # row i is usable if i + 1 + horizon <= r
        if train.any(axis=1).sum() < min_train_days:
            continue
        fitted = _model(model).fit(x[: len(train)][train], y[: len(train)][train])
        rows = scorable[r:end]
        if rows.any():
            scores[r:end][rows] = fitted.predict(x[r:end][rows])
    return pd.DataFrame(scores, index=index, columns=p.close.columns)
