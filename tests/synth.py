"""Synthetic panels for tests."""

import numpy as np
import pandas as pd

from cfb.data import Panel


def make_panel(
    n_days: int = 400,
    n_symbols: int = 12,
    seed: int = 0,
    late: int = 2,
    delist: int = 1,
    start: str = "2020-01-01",
    market_vol: float = 0.03,
    idio_vol: float = 0.04,
    funding_vol: float = 3e-4,
    log_returns: np.ndarray | None = None,
) -> Panel:
    """Contracts S000, S001, ... with one common factor (betas 0.5 to 1.5).

    The last `late` symbols list at staggered dates in the first half; the `delist` symbols S000, S001, ... stop
    trading for good at about 3/4 of the sample. Data are NaN when not trading.
    `log_returns` (n_days x n_symbols) replaces the random close-to-close log returns.
    """
    rng = np.random.default_rng(seed)
    shape = (n_days, n_symbols)
    if log_returns is None:
        beta = np.linspace(0.5, 1.5, n_symbols)
        log_returns = market_vol * rng.standard_normal((n_days, 1)) * beta + idio_vol * rng.standard_normal(shape)
    log_close = np.log(rng.uniform(1, 100, n_symbols)) + np.cumsum(log_returns, axis=0)
    log_open = log_close - log_returns
    wick = 0.01 * np.abs(rng.standard_normal((2, *shape)))
    log_high = np.maximum(log_open, log_close) + wick[0]
    log_low = np.minimum(log_open, log_close) - wick[1]
    log_vwap = log_low + rng.uniform(0.2, 0.8, shape) * (log_high - log_low)
    volume = np.exp(rng.uniform(15, 20, n_symbols) + 0.3 * rng.standard_normal(shape))
    funding = 1e-4 + funding_vol * rng.standard_normal(shape)

    alive = np.ones(shape, bool)
    for k in range(late):
        alive[: (k + 1) * n_days // (2 * (late + 1)), n_symbols - 1 - k] = False
    for k in range(delist):
        alive[3 * n_days // 4 + k :, k] = False

    index = pd.date_range(start, periods=n_days, freq="D")
    columns = [f"S{j:03d}" for j in range(n_symbols)]

    def frame(x: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(np.where(alive, x, np.nan), index=index, columns=columns)

    return Panel(
        open=frame(np.exp(log_open)),
        high=frame(np.exp(log_high)),
        low=frame(np.exp(log_low)),
        close=frame(np.exp(log_close)),
        vwap=frame(np.exp(log_vwap)),
        quote_volume=frame(volume),
        funding=frame(funding),
    )
