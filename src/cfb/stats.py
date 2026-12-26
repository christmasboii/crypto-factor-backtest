"""Performance statistics. Returns are daily and simple; a year has 365 days."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, NamedTuple, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

if TYPE_CHECKING:
    from cfb.data import Panel

YEAR = 365
Returns = pd.Series | np.ndarray


def _clean(ret: Returns) -> np.ndarray:
    x = np.asarray(ret, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("need a one-dimensional series of at least 2 finite returns")
    return x


def sharpe(ret: Returns, periods: int = YEAR) -> float:
    """Annualised mean over standard deviation; NaN if the returns are constant."""
    x = np.asarray(ret, dtype=float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(periods)) if np.ptp(x) > 0 else np.nan


def _shape(x: np.ndarray) -> tuple[float, float]:
    """Skewness and kurtosis (3 for a normal distribution)."""
    if np.ptp(x) == 0:
        return np.nan, np.nan
    z = (x - x.mean()) / x.std()
    return float((z**3).mean()), float((z**4).mean())


def summary(ret: Returns) -> dict[str, float]:
    """`max_drawdown` is negative; `kurtosis` is 3 for a normal; `hit_rate` ignores days with a return of exactly 0."""
    x = _clean(ret)
    # A loss of 100% or more ends the account: wealth stays at zero.
    wealth = np.concatenate([[1.0], np.cumprod(np.maximum(1 + x, 0.0))])
    under = wealth / np.maximum.accumulate(wealth) - 1
    days = np.arange(len(wealth))
    last_peak = np.maximum.accumulate(np.where(under == 0, days, 0))
    skew, kurtosis = _shape(x)
    active = x[x != 0]
    return {
        "annual_return": float(wealth[-1] ** (YEAR / len(x)) - 1),
        "annual_vol": float(x.std(ddof=1) * np.sqrt(YEAR)),
        "sharpe": sharpe(x),
        "max_drawdown": float(under.min()),
        "longest_drawdown_days": int((days - last_peak).max()),
        "skew": skew,
        "kurtosis": kurtosis,
        "hit_rate": float((active > 0).mean()) if len(active) else np.nan,
        "days": len(x),
    }


class Interval(NamedTuple):
    estimate: float
    low: float
    high: float
    p_value: float  # two-sided, for a true value of zero


def _bootstrap(length: int, value: Callable[[np.ndarray], float], block: float, n: int, seed: int, level: float) -> Interval:
    """Stationary bootstrap (Politis and Romano 1994): circular blocks of geometric length with mean `block`."""
    if block < 1:
        raise ValueError("block must be at least 1")
    rng, days = np.random.default_rng(seed), np.arange(length)
    draws = np.empty(n)
    for i in range(n):
        new = rng.random(length) < 1 / block
        new[0] = True
        start_day = np.maximum.accumulate(np.where(new, days, 0))
        draws[i] = value((rng.integers(length, size=length)[start_day] + days - start_day) % length)
    estimate = value(days)
    if np.isfinite(estimate):
        draws[np.isnan(draws)] = 0.0  # a resample made only of idle days has no return and no Sharpe ratio
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    p = (1 + (np.abs(draws - estimate) >= abs(estimate)).sum()) / (n + 1) if np.isfinite(draws).all() else np.nan
    return Interval(float(estimate), float(low), float(high), float(p))


def block_bootstrap(
    ret: Returns, stat: Callable[[np.ndarray], float] = sharpe, block: float = 20, n: int = 5000, seed: int = 0, level: float = 0.95
) -> Interval:
    """Percentile interval for `stat`, a function of a 1-D array."""
    x = _clean(ret)
    return _bootstrap(len(x), lambda i: stat(x[i]), block, n, seed, level)


def paired_bootstrap(
    a: Returns, b: Returns, stat: Callable[[np.ndarray], float] = sharpe, block: float = 20, n: int = 5000, seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Interval for stat(a) - stat(b), drawing the same days from both."""
    if isinstance(a, pd.Series) and isinstance(b, pd.Series) and not a.index.equals(b.index):
        raise ValueError("the two series must have the same dates")
    x, y = _clean(a), _clean(b)
    if len(x) != len(y):
        raise ValueError("the two series must have the same length")
    return _bootstrap(len(x), lambda i: stat(x[i]) - stat(y[i]), block, n, seed, level)


def psr_from_moments(sr: float, benchmark: float, n: int, skew: float, kurtosis: float) -> float:
    """Probability that the true Sharpe ratio exceeds `benchmark`. Both ratios are per period, not annualised."""
    return float(norm.cdf((sr - benchmark) * np.sqrt(n - 1) / np.sqrt(1 - skew * sr + (kurtosis - 1) / 4 * sr**2)))


def expected_max_sharpe(variance: float, n_trials: int) -> float:
    """Expected best Sharpe ratio of `n_trials` worthless independent strategies whose ratios have this variance."""
    if n_trials < 2:
        return 0.0
    g = np.euler_gamma
    return float(np.sqrt(variance) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e))))


def probabilistic_sharpe(ret: Returns, benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe ratio exceeds `benchmark`, which is annualised."""
    x = _clean(ret)
    return psr_from_moments(sharpe(x, 1), benchmark / np.sqrt(YEAR), len(x), *_shape(x))


def deflated_sharpe(ret: Returns, trial_sharpes: Sequence[float]) -> float:
    """Probabilistic Sharpe ratio against the best ratio expected by luck from all the trials (Bailey and Lopez de
    Prado 2014). `trial_sharpes`: ANNUALISED ratio of every configuration tried, the chosen one included."""
    trials = np.asarray(trial_sharpes, dtype=float)
    if len(trials) == 0 or not np.isfinite(trials).all():
        raise ValueError("trial_sharpes must be finite and not empty")
    variance = trials.var(ddof=1) if len(trials) > 1 else 0.0
    return probabilistic_sharpe(ret, expected_max_sharpe(variance, len(trials)))


def newey_west_alpha(ret: pd.Series, factors: pd.DataFrame | pd.Series | None = None, lags: int = 10) -> dict:
    """Regression of `ret` on `factors` with Newey-West (Bartlett) errors. With no factors, a test of the mean."""
    x = pd.DataFrame(index=ret.index) if factors is None else pd.DataFrame(factors)
    if not x.index.equals(ret.index):
        raise ValueError("ret and factors must have the same dates")
    y, X = _clean(ret), np.column_stack([np.ones(len(ret)), x.to_numpy(float)])
    if not np.isfinite(X).all():
        raise ValueError("factors must be finite")
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        raise ValueError("factors are collinear")
    resid = y - X @ beta
    score = X * resid[:, None]
    meat = score.T @ score
    for lag in range(1, min(lags, len(y) - 1) + 1):
        gamma = score[lag:].T @ score[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(bread @ meat @ bread))
    t = beta / se
    return {
        "alpha_daily": float(beta[0]),
        "alpha_annual": float(beta[0] * YEAR),
        "alpha_t": float(t[0]),
        "alpha_p": float(2 * norm.sf(abs(t[0]))),
        "betas": dict(zip(x.columns, map(float, beta[1:]))),
        "beta_t": dict(zip(x.columns, map(float, t[1:]))),
        "r2": float(1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))),
    }


def information_coefficient(score: pd.DataFrame, panel: Panel, mask: pd.DataFrame, horizon: int) -> pd.Series:
    """Daily rank correlation, within `mask`, of the score on D with the return from the close of D+1 (the trading day)
    to the close of D+1+horizon. NaN if fewer than 5 contracts or the horizon passes the end of the panel.

    A contract delisted within the horizon keeps its last close: dropping it would condition on survival.
    """
    exit_price = panel.close.ffill().shift(-1 - horizon)
    forward = (exit_price / panel.close.shift(-1) - 1).reindex(index=score.index, columns=score.columns)
    inside = mask.reindex(index=score.index, columns=score.columns, fill_value=False).astype(bool)
    valid = score.notna() & forward.notna() & inside
    a, b = score.where(valid).rank(axis=1), forward.where(valid).rank(axis=1)
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    spread = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    return ((a * b).sum(axis=1) / spread.where(spread > 0)).where(valid.sum(axis=1) >= 5).rename("ic")
