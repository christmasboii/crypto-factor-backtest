"""Funding carry, the trend rule and the hedge, against numbers worked out by hand."""
import numpy as np
import pandas as pd
import pytest
from synth import make_panel

from cfb.data import Panel, universe
from cfb.engine import Costs, run
from cfb.spreads import half_spread
from cfb.strategies import carry_targets, donchian_positions, joint_costs, joint_panel, lazy, multiplier, pairs, trend_targets


def flat(close: dict, start="2021-01-01", volume=1e9, funding=0.0) -> Panel:
    """Every price of a day equals its close."""
    close = pd.DataFrame(close, dtype=float)
    close.index = pd.date_range(start, periods=len(close))
    one = close * 0 + 1
    return Panel(close, close, close, close, close, one * (pd.Series(volume) if isinstance(volume, dict) else volume), one * funding)


def frame(x, start="2021-01-01"):
    return pd.DataFrame({"A": x}, pd.date_range(start, periods=len(x)), dtype=float)


@pytest.mark.parametrize("price, expected", [
    # Stops after each close: 12, 12.5, 13.25, 13.25 (the middle falls to 12.9, the stop does not), out at 13.2,
    # in again at 13.4 with stop 13.3, out. After the crash a new trade starts with a new stop of 6, then 6.5.
    ([10, 11, 14, 12.5, 13, 13.3, 13.2, 13.4, 13.25, 5, 6, 7, 6.5, 6.4], [0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0]),
    ([1, 2, 3, np.nan, 4, 5, 6], [0, 0, 1, 0, 0, 0, 1]),  # a gap closes the trade, and three new closes are needed
    ([10, 11, 14, 12.5, 13, 13.1, 12.9], [0, 0, 1, 1, 1, 1, 1]),  # 13.1 is under the stop but a new high: a new trade, stop 12.8
    ([1, 2], [0, 0]),
])
def test_donchian(price, expected):
    assert donchian_positions(frame(price), 3)["A"].tolist() == expected


@pytest.mark.parametrize("want, ret, band, expected", [
    ([0.1] * 3, [0, 0.1, 0.1], 0.2, [0.1, 0.11, 0.1]),  # 0.121 is 21% too large
    ([0.1] * 3, [0, -0.1, -0.1], 0.2, [0.1, 0.09, 0.081]),  # 19% too small
    ([1, 1, 1], [0, 0.125, 0], 0.25, [1, 1.125, 1.125]),
    ([1, 1], [0, 0.25], 0.25, [1, 1]),  # exactly at the edge: trade
    ([1, 0, 0.01], [0, 0.1, 0.1], 0.25, [1, 0, 0.01]),  # exits and entries are never skipped
    ([1, -1, -1], [0, 0, 0.125], 0.25, [1, -1, -1.125]),
    ([1, 1], [0, np.nan], 0.25, [1, 1]),
])
def test_lazy(want, ret, band, expected):
    np.testing.assert_allclose(lazy(frame(want), frame(ret), band)["A"], expected, atol=1e-12)


def rising(n, low, high):
    return 100 * np.cumprod(np.where(np.arange(n) % 2, 1 + high, 1 + low))


@pytest.mark.parametrize("start, first, share", [("2021-01-01", 364, 1.0), ("2020-01-01", 89, 6 / 9)])  # in 2020 90 days are enough; no 150-day high yet
def test_trend_size(start, first, share):
    n = 370
    p = flat({"WILD": rising(n, 0.01, 0.03), "CALM": rising(n, 0.010, 0.012), "DOWN": 1 / rising(n, 0.01, 0.03), "SMALL": rising(n, 0.01, 0.03)},
             start, {"WILD": 4e9, "CALM": 3e9, "DOWN": 2e9, "SMALL": 1e9})
    w = trend_targets(p, n=3)
    assert (w.iloc[:first] == 0).all(axis=None)
    past = np.where(np.arange(first - 89, first + 1) % 2, 0.03, 0.01)[-min(first, 90):]
    assert w["WILD"].iloc[first] == pytest.approx(share * 0.25 / (past.std(ddof=1) * np.sqrt(365)) / 3)
    assert w["CALM"].iloc[first] == pytest.approx(share * 2 / 3)  # 25% / 1.9% would be a leverage of 13
    assert w["WILD"].iloc[first + 1] == pytest.approx(w["WILD"].iloc[first] * (1.03 if first % 2 == 0 else 1.01))
    assert (w[["DOWN", "SMALL"]] == 0).all(axis=None)


def test_trend_leaves_with_the_universe():
    p = flat({"A": rising(420, 0.01, 0.03), "B": rising(420, 0.01, 0.03)}, volume={"A": 2e9, "B": 1e9})
    p.quote_volume.loc[p.close.index[380]:, "A"] = 1e8
    top, w = universe(p, n=1, min_history=365), trend_targets(p, n=1)
    assert top["A"].iloc[364] and not top["A"].iloc[-1]
    pd.testing.assert_frame_equal(w > 0, top)


@pytest.mark.parametrize("name, k", [("1000SHIBUSDT", 1000), ("1000000MOGUSDT", 10**6), ("1INCHUSDT", 1), ("10XUSDT", 1), ("BTCUSDT", 1), ("1000XUSDT@2", 1000)])
def test_multiplier(name, k):
    assert multiplier(name) == k


def test_pairs():
    n, one = 120, np.ones(120)
    late, gap = np.where(np.arange(n) < 20, np.nan, 1.0), one.copy()
    gap[100:103] = np.exp([0.049, 0.051, -0.051])
    perps = flat({"1000SHIBUSDT": 0.02 * one, "1000000MOGUSDT": 2 * one, "1INCHUSDT": 3 * one, "ABCUSDT": 5 * one, "ABCUSDT@2": 40 * one,
                  "NOSPOT": one, "THIN": one, "LATE": one, "GAP": gap, "UNITS": 1000 * one})
    volume = dict.fromkeys(["SHIBUSDT", "MOGUSDT", "1INCHUSDT", "ABCUSDT", "ABCUSDT@2", "THIN", "LATE", "GAP", "UNITS"], 1e6)
    spot = flat({"SHIBUSDT": 2e-5 * one, "MOGUSDT": 2e-6 * one, "1INCHUSDT": 3 * one, "ABCUSDT": 5 * one, "ABCUSDT@2": 40 * one,
                 "THIN": one, "LATE": late, "GAP": one, "UNITS": one}, volume=volume | {"THIN": 0.99e6})
    ok, _ = pairs(perps, spot)
    assert set(ok) == {"1000SHIBUSDT|SHIBUSDT", "1000000MOGUSDT|MOGUSDT", "1INCHUSDT|1INCHUSDT", "ABCUSDT|ABCUSDT", "ABCUSDT@2|ABCUSDT@2",
                       "LATE|LATE", "GAP|GAP"}  # ABCUSDT and ABCUSDT@2 are different coins; UNITS differs by a factor of 1000
    assert ok["ABCUSDT|ABCUSDT"].tolist() == [False] * 89 + [True] * 31
    assert ok["LATE|LATE"].tolist() == [False] * 109 + [True] * 11
    assert np.flatnonzero(~ok["GAP|GAP"].iloc[89:]).tolist() == [12, 13]
    assert not pairs(perps, spot, n=1)[0].iloc[:, 1:].any(axis=None)


def coins(n_coins, daily):
    """Flat prices, 100 quiet days, then the given funding for every coin."""
    funding = np.r_[np.zeros(100), daily]
    names = [f"C{i}" for i in range(n_coins)]
    perps, spot = (flat({c: np.ones(len(funding)) for c in names}) for _ in range(2))
    perps.funding.loc[:] = funding[:, None]
    return perps, spot


def test_carry_enters_above_the_threshold_and_stays_until_half():
    # A threshold of 36.5% a year is 0.001 a day. Two-day means: 0.0009, 0.0015, 0.0008, 0.0004, 0.0009, 0.0014.
    perps, spot = coins(1, [0.0018, 0.0012, 0.0004, 0.0004, 0.0014, 0.0014])
    w = carry_targets(perps, spot, 2, 0.365)
    np.testing.assert_allclose(w["spot:C0"], np.r_[np.zeros(100), [0, 0.1, 0.1, 0, 0, 0.1]])
    np.testing.assert_allclose(w["C0"], -w["spot:C0"])


@pytest.mark.parametrize("n_coins, each", [(6, 0.1), (8, 1 / 12)])
def test_carry_size(n_coins, each):
    perps, spot = coins(n_coins, [0.01] * 5)
    w = carry_targets(perps, spot, 2, 0.1)
    assert list(w) == list(joint_panel(perps, spot).close)
    np.testing.assert_allclose(w.iloc[-1], [-each] * n_coins + [each] * n_coins)


def test_carry_position_ends_with_the_pair():
    perps, spot = coins(2, [0.01] * 10)
    spot.close.iloc[105:, 0] = np.nan
    w = carry_targets(perps, spot, 2, 0.1)
    assert (w[["C0", "spot:C0"]].iloc[104] != 0).all() and (w[["C0", "spot:C0"]].iloc[105:] == 0).all(axis=None)
    assert (w["spot:C1"].iloc[102:] == 0.1).all()


@pytest.fixture(scope="module")
def market():
    perps = make_panel(420, 12, seed=1, funding_vol=2e-3)
    spot = make_panel(420, 12, seed=1)
    spot.close.loc[:] = perps.close * 1.001
    return perps, spot


@pytest.mark.parametrize("build", [lambda p, s: carry_targets(p, s, 7, 0.1, n=8), lambda p, s: trend_targets(p, n=8)], ids=["carry", "trend"])
def test_no_look_ahead(market, build):
    full = build(*market)
    for cut in (250, 299, 380):
        day = full.index[cut]
        part = build(*(x.slice(end=day) for x in market))
        assert (part.iloc[-1] != 0).any()
        pd.testing.assert_frame_equal(part, full[:day])


def test_carry_legs_are_equal_and_opposite(market):
    w = carry_targets(*market, 7, 0.1, n=8)
    spot = w.filter(like="spot:")
    assert (spot >= 0).all(axis=None) and spot.sum(axis=1).max() > 0.3
    np.testing.assert_allclose(w[[c[5:] for c in spot]], -spot, atol=1e-12)


def test_joint_costs(market):
    perps, spot = market
    base, scaled = joint_costs(perps, spot), joint_costs(perps, spot, spread_factor=3.0, impact=2.0)
    assert (base.fee_bps["S003"], base.fee_bps["spot:S003"]) == (5, 10) and (base.impact_coef, scaled.impact_coef) == (1, 2)
    pd.testing.assert_series_equal(base.half_spread_bps["S003"], half_spread(perps)["S003"])
    np.testing.assert_allclose(base.half_spread_bps["spot:S003"], 2 * half_spread(spot)["S003"])
    pd.testing.assert_frame_equal(scaled.half_spread_bps, base.half_spread_bps * 3)


def test_fee_per_symbol():
    p = flat({"A": np.ones(15), "B": np.ones(15)})
    w = p.close * 0 + [0.5, -0.25]
    res = run(w, p, Costs(pd.Series({"B": 5.0, "A": 10.0}), 0.0, 0.0))
    assert res.daily.fees.iloc[1] == pytest.approx(0.5 * 0.0010 + 0.25 * 0.0005)
    assert res.exit_cost == pytest.approx(0.000625)
    with pytest.raises(ValueError, match="fee_bps"):
        run(w, p, Costs(pd.Series({"A": 10.0}), 0.0, 0.0))


def test_hedged_pair_earns_funding_less_costs_whatever_the_price():
    step = np.exp(np.random.default_rng(0).normal(0, 0.3, 60))
    price = np.cumprod(step)
    perps, spot = flat({"1000X": 1000 * price}, funding=0.002), flat({"X": price})
    panel = joint_panel(perps, spot)
    costs = Costs(joint_costs(perps, spot).fee_bps, pd.DataFrame({"1000X": 1.0, "spot:X": 2.0}, panel.close.index), 0.0)
    d = run(panel.close * 0 + [-0.5, 0.5], panel, costs).daily
    np.testing.assert_allclose(d.price, 0, atol=1e-12)
    old, before = 0.0, 0.0  # value of one leg before trading, and the previous return
    for t in range(1, 60):
        old, new = old * step[t] / (1 + before), 0.5 * step[t]  # both at today's price, over yesterday's NAV
        before = 0.002 * (old + new) / 2 - abs(new - old) * (5 + 10 + 1 + 2) * 1e-4
        assert d.ret.iloc[t] == pytest.approx(before, abs=1e-12)
        old = new
