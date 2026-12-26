import dataclasses

import numpy as np
import pandas as pd
import pytest

from cfb.portfolio import build_targets, neutral_capped, neutraliser, risk_matrix
from synth import make_panel

RAW = dict(vol_target=None)  # no scaling: gross 1


@pytest.fixture(scope="module")
def setup():
    p = make_panel(300, 30, seed=5)
    rng = np.random.default_rng(0)
    # membership is random by blocks of 10 days, so contracts join and leave
    member = np.repeat(rng.random((30, 30)) < 0.7, 10, axis=0) & p.close.notna().to_numpy()
    mask = pd.DataFrame(member, p.close.index, p.close.columns)
    score = pd.DataFrame(rng.uniform(-1, 1, mask.shape), mask.index, mask.columns).where(mask)
    return p, mask, score


def returns(p):
    return p.close / p.close.shift(1) - 1


def betas(p, mask, d, window=30):
    """Independent calculation, for names with a full window: slope on the mean return of the universe of day d."""
    r = returns(p).iloc[d - window + 1 : d + 1].loc[:, mask.iloc[d]]
    market = r.mean(axis=1)
    return r.apply(lambda c: np.cov(c, market)[0, 1] / market.var())


def full_days(p, mask, window=30):
    """Rows where every member has a full window (betas() is exact there)."""
    full = returns(p).notna().rolling(window).sum() == window
    ok = (full | ~mask).all(axis=1) & mask.any(axis=1)
    return [d for d in np.flatnonzero(ok) if d >= window]


def panel_from_returns(r):
    r = np.asarray(r, float)
    return make_panel(len(r), r.shape[1], log_returns=np.log1p(r), late=0, delist=0)


def frame(row, p):
    return pd.DataFrame(np.tile(np.asarray(row, float), (len(p.close), 1)), p.close.index, p.close.columns)


def test_hand_computed_weights():
    sign = np.array([1, 1, -1, -1] * 3)
    other = np.array([1, -1] * 6)
    p = panel_from_returns(np.column_stack([0.01 * sign, 0.01 * other, 0.02 * sign, 0.02 * other]))
    mask = p.close.notna()
    w = build_targets(frame([1, -1, 1, -1], p), mask, p, vol_window=4, max_weight=1, beta_neutral=False, **RAW)
    np.testing.assert_allclose(w.iloc[-1], np.array([2, -2, 1, -1]) / 6)  # score / vol, vol 1 : 1 : 2 : 2
    # portfolio return = (2 + 2) / 6 * 0.01 * (sign - other); variance with ddof 1 = (0.04/6)^2 * 8 / 3
    vol = 0.04 / 6 * np.sqrt(8 / 3) * np.sqrt(365)
    for target, size in ((0.10, 0.10 / vol), (5.0, 3.0)):
        scaled = build_targets(
            frame([1, -1, 1, -1], p), mask, p, vol_window=4, max_weight=1, beta_neutral=False, vol_target=target
        )
        np.testing.assert_allclose(scaled.iloc[-1], size * w.iloc[-1])


def test_basic_properties(setup):
    p, mask, score = setup
    w = build_targets(score, mask, p)
    assert w.shape == p.close.shape and w.notna().all(axis=None)
    assert (w.where(~mask, 0) == 0).all(axis=None) and (w.iloc[:30] == 0).all(axis=None)
    assert (w.iloc[30:].abs().sum(axis=1) > 0.1).all()
    assert w.sum(axis=1).abs().max() < 1e-9
    corr = w.where(mask).corrwith(score, axis=1).iloc[30:]
    assert corr.min() > 0.5


def test_neutral_to_universe_return(setup):
    p, mask, score = setup
    days = full_days(p, mask)
    assert len(days) > 100
    w, dollar_only = build_targets(score, mask, p), build_targets(score, mask, p, beta_neutral=False)
    exposure = [abs(w.iloc[d] @ betas(p, mask, d).reindex(w.columns, fill_value=0)) for d in days]
    assert max(exposure) < 1e-9
    assert dollar_only.sum(axis=1).abs().max() < 1e-9
    unhedged = [abs(dollar_only.iloc[d] @ betas(p, mask, d).reindex(w.columns, fill_value=0)) for d in days]
    assert np.mean(unhedged) > 0.01


@pytest.mark.parametrize("cap", [0.10, 0.06])
def test_cap_binds_and_book_stays_neutral(setup, cap):
    p, mask, score = setup
    score = score.copy()
    score.iloc[:, 4] = 50.0  # without the cap this name would be half of the book
    score = score.where(mask)
    free = build_targets(score, mask, p, max_weight=1.0, **RAW)
    w = build_targets(score, mask, p, max_weight=cap, **RAW)
    held = mask.iloc[:, 4].to_numpy() & (np.arange(300) >= 30)
    assert free.iloc[held, 4].min() > 0.2
    assert w.abs().max(axis=None) <= cap + 1e-9
    assert (w.iloc[held, 4] > 0.9 * cap).all()
    assert w.sum(axis=1).abs().max() < 1e-9
    assert max(abs(w.iloc[d] @ betas(p, mask, d).reindex(w.columns, fill_value=0)) for d in full_days(p, mask)) < 1e-9
    enough = mask.sum(axis=1).iloc[30:] * cap >= 1.3
    assert enough.sum() > 50
    np.testing.assert_allclose(w.iloc[30:].abs().sum(axis=1)[enough], 1.0, atol=0.01)  # the others take the rest


def test_cap_scales_with_volatility_target(setup):
    p, mask, score = setup
    unit = build_targets(score, mask, p, max_weight=0.06, **RAW)
    w = build_targets(score, mask, p, max_weight=0.06)
    size = w.abs().sum(axis=1) / unit.abs().sum(axis=1)
    assert ((w.abs().max(axis=1) - 0.06 * size).dropna() < 1e-9).all()
    np.testing.assert_allclose(w.iloc[30:], unit.mul(size, axis=0).iloc[30:], atol=1e-9)


def test_impossible_cap_reduces_gross():
    p = make_panel(60, 6, late=0, delist=0)
    w = build_targets(frame([3, 1, 0, -1, -2, 2], p), p.close.notna(), p, max_weight=0.1, **RAW).iloc[-1]
    assert abs(w.sum()) < 1e-9 and 0.3 < w.abs().sum() <= 0.6 and w.abs().max() <= 0.1 + 1e-12


@pytest.mark.parametrize("names", [1, 2])
def test_too_few_names_gives_no_position(names):
    p = make_panel(60, 6, late=0, delist=0)
    mask = p.close.notna()
    mask.iloc[:, names:] = False
    assert (build_targets(frame([3, 1, 0, -1, -2, 2], p), mask, p) == 0).all(axis=None)


def test_forecast_volatility_hits_target(setup):
    p, mask, score = setup
    r = returns(p)
    for target, window in ((0.10, 30), (0.2, 45)):
        w = build_targets(score, mask, p, vol_target=target, vol_window=window)
        for d in full_days(p, mask, window)[::7]:
            trailing = r.iloc[d - window + 1 : d + 1].fillna(0) @ w.iloc[d]
            assert trailing.std() * np.sqrt(365) == pytest.approx(target)


def test_gross_limit(setup):
    p, mask, score = setup
    w = build_targets(score, mask, p, vol_target=5.0)
    np.testing.assert_allclose(w.iloc[30:].abs().sum(axis=1), 3.0)
    w = build_targets(score, mask, p, vol_target=5.0, max_gross=2.0)
    np.testing.assert_allclose(w.iloc[30:].abs().sum(axis=1), 2.0)


def test_rebalance_every_holds_except_for_leavers(setup):
    p, mask, score = setup
    w = build_targets(score, mask, p, rebalance_every=7)
    daily = build_targets(score, mask, p)
    held_days = leaver_days = 0
    for d in range(35, 300):
        if d % 7 == 0:
            pd.testing.assert_series_equal(w.iloc[d], daily.iloc[d])
            continue
        left = (w.iloc[d - 1] != 0) & ~mask.iloc[d]
        if not left.any():
            pd.testing.assert_series_equal(w.iloc[d], w.iloc[d - 1], check_names=False)
            held_days += 1
            continue
        leaver_days += 1
        assert (w.iloc[d][left] == 0).all() and abs(w.iloc[d].sum()) < 1e-9
        stay = ~left & (w.iloc[d - 1] != 0)
        if w.iloc[d - 1][left].abs().sum() < 0.4 * w.iloc[d - 1].abs().sum():
            assert np.corrcoef(w.iloc[d][stay], w.iloc[d - 1][stay])[0, 1] > 0.95
        assert (w.iloc[d][~stay] == 0).all()  # nothing new is bought between rebalances
        if d in full_days(p, mask):
            assert abs(w.iloc[d] @ betas(p, mask, d).reindex(w.columns, fill_value=0)) < 1e-9
    assert held_days > 100 and leaver_days > 10


def test_band_skips_small_changes():
    p = make_panel(200, 12, late=0, delist=0)
    mask = p.close.notna()
    rng = np.random.default_rng(1)
    score = frame(np.linspace(-1, 1, 12), p) + 0.05 * rng.standard_normal(p.close.shape)
    moved = lambda w: (w.diff().abs().sum(axis=1).iloc[31:] > 0)
    free, banded = build_targets(score, mask, p), build_targets(score, mask, p, band=0.2)
    assert moved(free).all() and 0 < moved(banded).mean() < 0.5
    change = banded.diff().abs().sum(axis=1).iloc[31:]
    assert (change[change > 0] >= 0.2 * banded.abs().sum(axis=1).iloc[31:][change > 0]).all()


def test_missing_scores(setup):
    p, mask, score = setup
    score = score.copy()
    score.iloc[100, :10] = np.nan
    score.iloc[101] = np.nan
    w = build_targets(score, mask, p)
    assert (w.iloc[100, :10] == 0).all() and w.iloc[100].abs().sum() > 0
    assert (w.iloc[101] == 0).all() and w.iloc[102].abs().sum() > 0


def test_risk_matrix_with_short_history():
    r = np.random.default_rng(0).normal(0, 0.02, (30, 3))
    r[:12, 1] = np.nan
    x, n = risk_matrix(r)
    np.testing.assert_array_equal(n, [30, 18, 30])
    np.testing.assert_allclose((x**2).sum(axis=0) / 29, np.nanvar(r, axis=0, ddof=1))
    np.testing.assert_allclose(x[:, [0, 2]].T @ x[:, [0, 2]] / 29, np.cov(r[:, [0, 2]].T))


def test_short_history_needs_half_a_window():
    p = make_panel(100, 12, late=0, delist=0)
    p.close.iloc[:50, 0] = np.nan  # first return on row 51
    w = build_targets(frame([1, -1] * 6, p), p.close.notna(), p)
    assert (w.iloc[:65, 0] == 0).all() and (w.iloc[65:, 0] > 0).all()  # row 65 has 15 of 30 returns


def test_neutral_capped_handles_nothing_left():
    p = neutraliser(np.ones(3), None)
    np.testing.assert_array_equal(neutral_capped(np.full(3, 0.7), p, 1.0, 0.5), 0)


@pytest.mark.parametrize("day", [100, 147, 226])  # 147 is a rebalance day of the weekly run, 226 is after the delisting
def test_no_look_ahead(setup, day):
    p, mask, score = setup
    rng = np.random.default_rng(9)
    close, mask2, score2 = p.close.copy(), mask.copy(), score.copy()
    close.iloc[day + 1 :] *= rng.uniform(0.3, 3, close.iloc[day + 1 :].shape)
    close.iloc[day + 1 :, 7] = np.nan
    mask2.iloc[day + 1 :] = rng.random(mask.iloc[day + 1 :].shape) < 0.5
    score2.iloc[day + 1 :] = rng.uniform(-1, 1, score.iloc[day + 1 :].shape)
    q = dataclasses.replace(p, close=close)
    for kw in ({}, dict(rebalance_every=7), dict(band=0.5)):
        a, b = build_targets(score, mask, p, **kw), build_targets(score2, mask2, q, **kw)
        pd.testing.assert_frame_equal(a.iloc[: day + 1], b.iloc[: day + 1])
        assert not a.iloc[day + 1 :].equals(b.iloc[day + 1 :])
