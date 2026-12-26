"""From scores to target weights: volatility-scaled, dollar and beta neutral, capped, scaled to a volatility target."""

import numpy as np
import pandas as pd

from cfb.data import Panel

DAYS = 365
TOL = 1e-9


def risk_matrix(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Demeaned returns X (days x names) with X'X / (days - 1) as covariance, and the number of observations per name.

    Missing days become 0 and the column is scaled up, so that a short history does not understate volatility.
    """
    seen = np.isfinite(returns)
    n_obs = seen.sum(axis=0)
    mean = np.where(seen, returns, 0.0).sum(axis=0) / np.maximum(n_obs, 1)
    scale = np.sqrt((len(returns) - 1) / np.maximum(n_obs - 1, 1))
    return np.where(seen, returns - mean, 0.0) * scale, n_obs


def neutraliser(vol: np.ndarray, beta: np.ndarray | None) -> np.ndarray:
    """Matrix P such that P @ w has zero sum (and zero beta), changing w as little as possible in units of risk."""
    a = np.ones((1, len(vol))) if beta is None else np.vstack([np.ones(len(vol)), beta])
    adjust = a.T / vol[:, None] ** 2
    return np.eye(len(vol)) - adjust @ np.linalg.pinv(a @ adjust) @ a


def neutral_capped(raw: np.ndarray, p: np.ndarray, gross: float, cap: float, iterations: int = 100) -> np.ndarray:
    """Neutral weights with |w| <= cap and gross exposure `gross`, or less if the cap makes that impossible."""
    w = p @ raw
    if np.abs(w).sum() <= TOL * np.abs(raw).sum():  # nothing left but rounding error
        return np.zeros_like(raw)
    for _ in range(iterations):
        w = w * gross / np.abs(w).sum()
        if np.abs(w).max() <= cap * (1 + TOL):
            break
        w = p @ np.clip(w, -cap, cap)
    w = p @ w  # removes rounding error; the scaling below keeps neutrality, so both constraints hold exactly
    return w * min(1.0, cap / np.abs(w).max(), gross / np.abs(w).sum())


def build_targets(
    score: pd.DataFrame,
    mask: pd.DataFrame,
    panel: Panel,
    vol_window: int = 30,
    gross: float = 1.0,
    max_weight: float = 0.10,
    beta_neutral: bool = True,
    vol_target: float | None = 0.10,
    rebalance_every: int = 1,
    band: float = 0.0,
    max_gross: float = 3.0,
) -> pd.DataFrame:
    """Target weights as a fraction of NAV; row D uses rows <= D. No NaN; 0 outside the universe.

    `max_weight` applies to the portfolio of gross exposure `gross`, before it is scaled to `vol_target`
    (None: no scaling). Names need returns on half of the `vol_window` days. Beta is to the equal-weight return of
    the universe of day D over the window. Rebalances on rows 0, k, 2k, ... of the panel, and skips one when the total
    change would be below `band` times the new gross exposure. In between the target is held, except that contracts
    leaving the universe go to 0 and the rest is made neutral again.
    """
    close = panel.close
    ret = (close / close.shift(1) - 1).to_numpy()
    member = mask.reindex_like(close).eq(True).to_numpy() & close.notna().to_numpy()
    scores = score.reindex_like(close).to_numpy(dtype=float)
    out = np.zeros(close.shape)
    held, limit = np.zeros(close.shape[1]), 0.0  # current target and its per-name cap

    for d in range(vol_window, len(close)):
        rebalance = d % rebalance_every == 0
        if not rebalance and not held[~member[d]].any():
            out[d] = held
            continue
        ids = np.flatnonzero(member[d])
        x, n_obs = risk_matrix(ret[d - vol_window + 1 : d + 1, ids])
        vol = np.sqrt((x**2).sum(axis=0) / (vol_window - 1))
        market = x.mean(axis=1) if len(ids) else np.zeros(vol_window)
        usable = (n_obs >= max(vol_window / 2, 2)) & (vol > 0)
        new, new_limit = np.zeros_like(held), 0.0

        def constraints(keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            floored = np.maximum(vol[keep], 0.1 * np.median(vol[keep]))  # a pegged price would get all the weight
            beta = x[:, keep].T @ market / max(market @ market, 1e-300) if beta_neutral else None
            return neutraliser(floored, beta), floored, beta

        def check(w: np.ndarray, beta: np.ndarray | None, cap: float) -> None:
            assert abs(w.sum()) < TOL and (beta is None or abs(w @ beta) < TOL), "not neutral"
            assert np.abs(w).max() <= cap + TOL and np.abs(w).sum() <= max(gross, max_gross) + TOL, "above a limit"

        keep = usable & np.isfinite(scores[d, ids])
        if rebalance and keep.any():
            p, floored, beta = constraints(keep)
            w = neutral_capped(scores[d, ids[keep]] / floored, p, gross, max_weight)
            size = 1.0
            if vol_target is not None and w.any():
                forecast = np.sqrt(((x[:, keep] @ w) ** 2).sum() / (vol_window - 1) * DAYS)
                size = min(vol_target / max(forecast, 1e-300), max_gross / np.abs(w).sum())
            new_limit = max_weight * size
            check(w * size, beta, new_limit)
            new[ids[keep]] = w * size

        if not rebalance or (new.any() and np.abs(new - held).sum() < band * np.abs(new).sum()):
            keep = usable & (held[ids] != 0)
            new, new_limit = np.zeros_like(held), limit
            if np.abs(held).sum() > np.abs(held[ids[keep]]).sum() + TOL:  # a held contract has left
                if keep.any():
                    p, _, beta = constraints(keep)
                    before = np.abs(held[ids[keep]]).sum()
                    w = neutral_capped(held[ids[keep]], p, before, limit)
                    check(w, beta, limit)
                    new[ids[keep]] = w
            else:
                new = held
        held, limit = new, new_limit
        out[d] = held
    return pd.DataFrame(out, index=close.index, columns=close.columns)
