"""The choice of strategy and the timing of the backtest wrapper."""
import dataclasses

import numpy as np
import pandas as pd
import pytest
from synth import make_panel

from cfb import signals as sg
from cfb.data import universe
from cfb.engine import Costs
from cfb.portfolio import build_targets
from cfb import stats
from cfb.engine import Result
from cfb.research import backtest, choose_model, choose_signals, describe, legs, market_returns
from cfb.spreads import half_spread

COSTS = Costs(half_spread_bps=2.0)


@pytest.fixture(scope="module")
def setup():
    p = make_panel(260, 16, seed=3)
    mask = universe(p, n=10, min_history=40)
    return p, mask, sg.rank_normalise(sg.momentum(p, 7), mask)


def go(p, mask, score, **kw):
    days = p.close.index
    return backtest(score, p, mask, days[150], days[-1], costs=COSTS, **kw)


@pytest.mark.parametrize("delay", [0, 1])
def test_position_is_the_average_of_past_targets_from_the_day_before_start(setup, delay):
    p, mask, score = setup
    res = go(p, mask, score, hold=5, delay=delay)
    days, targets = p.close.index, build_targets(score, mask, p)
    assert res.daily.index[0] == days[149]
    assert res.daily.gross.iloc[0] == 0 and res.daily.gross.iloc[1] > 0
    d = 200  # traded on day 200, so decided from targets up to day 199, less the delay
    expected = sum(targets.iloc[k - delay] for k in range(195, 200)) / 5 * p.vwap.iloc[d] / p.close.iloc[d - 1]
    before = res.daily.nav.iloc[d - 150]
    traded = res.positions.iloc[d - 149] * res.daily.nav.iloc[d - 149] / before / p.close.iloc[d] * p.vwap.iloc[d]
    np.testing.assert_allclose(traded.fillna(0), expected.fillna(0), atol=1e-9)


def test_later_prices_do_not_change_earlier_returns(setup):
    p, mask, _ = setup
    cut = 210
    rng = np.random.default_rng(0)
    changed = {}
    for f in dataclasses.fields(p):
        x = getattr(p, f.name).copy()
        x.iloc[cut + 1:] *= rng.uniform(0.5, 2.0, x.iloc[cut + 1:].shape)
        changed[f.name] = x
    q = type(p)(**changed)

    def returns(panel):
        m = universe(panel, n=10, min_history=40)
        return go(panel, m, sg.rank_normalise(sg.momentum(panel, 7), m), hold=5).daily.ret

    day = p.close.index[cut]
    a, b = returns(p), returns(q)
    pd.testing.assert_series_equal(a[:day], b[:day])
    assert not np.allclose(a[cut - 149 + 1:], b[cut - 149 + 1:])


def row(name, gross, h1, h2):
    return {"name": name, "gross_sharpe": gross, "gross_sharpe_half1": h1, "gross_sharpe_half2": h2}


def test_signals_need_both_halves_and_only_the_best_variant_counts():
    rows = [row("momentum_7", 1.0, 1.0, 1.0), row("momentum_14", 1.5, 3.0, -0.1),  # best of its family fails: family is out
            row("carry_3", 0.5, 0.4, 0.6), row("carry_7", 0.4, 0.4, 0.4), row("residual_momentum_14", 0.2, 0.1, 0.3)]
    assert choose_signals(rows) == ["carry_3", "residual_momentum_14"]


def test_learned_model_must_clear_the_hurdle():
    t = pd.DataFrame({"name": ["equal", "equal", "ridge", "gbm"], "hold": [7, 14, 7, 28], "sharpe": [0.5, 0.7, 0.85, 0.89]})
    assert choose_model(t)["name"] == "equal" and choose_model(t).hold == 14
    t.loc[3, "sharpe"] = 0.91
    assert choose_model(t)["name"] == "gbm"


def test_default_costs_include_the_spread_rule(setup):
    p, mask, score = setup
    days = p.close.index
    default = backtest(score, p, mask, days[150], days[-1])
    explicit = backtest(score, p, mask, days[150], days[-1], costs=Costs(half_spread_bps=half_spread(p)))
    free = backtest(score, p, mask, days[150], days[-1], costs=Costs(half_spread_bps=0.0))
    pd.testing.assert_frame_equal(default.daily, explicit.daily)
    assert default.daily.slippage.sum() > free.daily.slippage.sum()


def test_before_cost_sharpe_includes_funding():
    d = pd.DataFrame({"price": [0.01, -0.01, 0.02], "funding": [0.002, 0.004, -0.001], "fees": 0.001, "slippage": 0.001, "turnover": 0.1,
                      "gross": 1.0, "net": 0.0}, pd.date_range("2023-01-01", periods=3))
    d["ret"] = d.price + d.funding - d.fees - d.slippage
    out = describe(Result(d, None, None, None, None), "2023-01-01")
    assert out["gross_sharpe"] == pytest.approx(stats.sharpe(pd.Series([0.012, -0.006, 0.019])))


def two_contracts():
    p = make_panel(4, 2, seed=0, late=0, delist=0)
    days = p.close.index
    close = pd.DataFrame({"A": [100.0, 110, 110, 121], "BTCUSDT": [100.0, 100, 50, 50]}, days)
    zero = close * 0
    return type(p)(**{f.name: zero if f.name == "funding" else close for f in dataclasses.fields(p)}), days


def test_legs_use_the_position_held_overnight():
    p, days = two_contracts()
    positions = pd.DataFrame({"A": [0.5, 0.0, 0.5, 0.0], "BTCUSDT": [0.0, -0.5, 0.0, 0.0]}, days)
    out = legs(Result(None, positions, None, None, None), p, days[1])
    assert out["long"]["return_per_year"] == pytest.approx((0.05 + 0 + 0.05) / 3 * 365)
    assert out["short"]["return_per_year"] == pytest.approx(0.25 / 3 * 365)


def test_market_return_uses_the_previous_days_universe():
    p, days = two_contracts()
    mask = pd.DataFrame({"A": True, "BTCUSDT": [False, False, True, True]}, days)
    np.testing.assert_allclose(market_returns(p, mask).market.iloc[1:], [0.10, 0.0, 0.05], atol=1e-12)  # not -0.25 on day 2
