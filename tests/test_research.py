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
from cfb.research import backtest, choose_model, choose_signals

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
