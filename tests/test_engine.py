import statistics
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cfb.engine import Costs, run
from synth import Panel, make_panel

FREE = Costs(fee_bps=0, half_spread_bps=0, impact_coef=0)


def panel_from(close, vwap=None, funding=None, volume=1e6) -> Panel:
    close = pd.DataFrame(close, dtype=float)
    close.index = pd.date_range("2021-01-01", periods=len(close))
    like = lambda x: pd.DataFrame(x, index=close.index, columns=close.columns, dtype=float).where(close.notna())
    vwap = like(close.to_numpy() if vwap is None else vwap)
    return Panel(close, np.maximum(close, vwap), np.minimum(close, vwap), close, vwap, like(volume), like(0.0 if funding is None else funding))


def random_targets(p: Panel, seed: int = 0, scale: float = 0.15, sparse: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = scale * rng.standard_normal(p.close.shape) * (rng.random(p.close.shape) > sparse)
    return pd.DataFrame(w, index=p.close.index, columns=p.close.columns).where(p.close.notna(), 0.0)


def messy_panel(seed: int = 0, n_days: int = 200) -> Panel:
    """A synthetic panel with listings, a delisting, two suspensions and days with a price but no trades."""
    p = make_panel(n_days=n_days, n_symbols=8, seed=seed)
    rows = np.zeros(p.close.shape, bool)
    rows[90:97, 3] = rows[120, 4] = rows[150:153, 3] = True
    p = replace(p, **{k: v.mask(rows) for k, v in vars(p).items()})
    p.vwap.iloc[60, 2] = np.nan
    return p


# Eleven closes with ten returns of +1%, -1%, ...: volatility is exactly 1% * sqrt(10/9).
HISTORY = np.cumprod([1.0] + [1.01, 0.99] * 5)
HISTORY = HISTORY / HISTORY[-1]


@pytest.fixture
def hand():
    """Three trading days after row 10. A: 100 -> 104, 100, 90. B: 50 -> 48, 51, 52."""
    close = {"A": [*100 * HISTORY, 104, 100, 90], "B": [*50 * HISTORY, 48, 51, 52]}
    vwap = np.array([[*100 * HISTORY, 102, 103, 98], [*50 * HISTORY, 49, 50, 52]]).T
    funding = np.zeros((14, 2))
    funding[11:] = [[0.001, -0.002], [0.001, 0], [0.002, 0.5]]
    volume = np.full((14, 2), 1e6)
    volume[11:] = 9e9  # must not reach the day-1 impact cost
    p = panel_from(close, vwap, funding, volume)
    targets = pd.DataFrame([[0.5, -0.25], [0.5, 0], [-0.2, 0], [0.9, 0.9]], index=p.close.index[10:], columns=["A", "B"])
    return p, targets


def test_hand_worked_three_days(hand):
    p, targets = hand
    r = run(targets, p, Costs(5, 2, 0), capital=100_000)
    prior = r.daily.nav.shift(1).iloc[1:]
    dollars = r.daily[["price", "funding", "fees", "slippage", "turnover"]].iloc[1:].mul(prior, axis=0)
    # Day 1: buy 500 A at 102, sell 500 B at 49.
    #   price 500*2 + 500*1; funding A -250*102*.001, B -250*49*.002; traded 51,000 + 24,500
    # Day 2: hold 0.5*101,397.15/104 = 487.4863 A, buy back B at 50.
    #   price 500*(-1) + 487.4863*(-3) - 500*2; funding -493.7431*103*.001; traded 12.5137*103 + 25,000
    # Day 3: A goes to -0.2*98,365.43/100 = -196.7309 at 98.
    #   price 487.4863*(-2) + 196.7309*8; funding -145.3777*98*.002; traded 684.2172*98
    expected = [
        [1500.00, -50.00, 37.75, 15.10, 75500.00],
        [-2962.458894, -50.855544, 13.144456, 5.257782, 26288.911306],
        [598.874340, -28.494032, 33.526641, 13.410656, 67053.282170],
    ]
    np.testing.assert_allclose(dollars, expected, atol=0.002)
    np.testing.assert_allclose(r.daily.nav, [100_000, 101_397.15, 98_365.433324, 98_888.876335], atol=0.002)
    assert r.daily.iloc[0, 1:].eq(0).all()
    np.testing.assert_allclose(r.positions.iloc[1], [500 * 104 / 101_397.15, -500 * 48 / 101_397.15])
    np.testing.assert_allclose(r.trades.iloc[1], [0.51, -0.245])
    np.testing.assert_allclose(r.daily.gross.iloc[1], 76_000 / 101_397.15)
    np.testing.assert_allclose(r.daily.net.iloc[1], 28_000 / 101_397.15)
    np.testing.assert_allclose(r.exit_cost, 7e-4 * 196.730867 * 90 / 98_888.876335, rtol=1e-6)


def test_hand_worked_impact(hand):
    p, targets = hand
    r = run(targets, p, Costs(0, 2, 1.5), capital=100_000)
    vol = 0.01 * np.sqrt(10 / 9)
    impact = 1.5 * vol * (51_000 * np.sqrt(0.051) + 24_500 * np.sqrt(0.0245))
    assert r.daily.slippage.iloc[1] * 100_000 == pytest.approx(15.10 + impact, abs=1e-6)


def reference(targets, panel, fee_bps, spread, impact, capital, band):
    """Independent version: a cash account and a dictionary of units; equity = cash + units at the last price."""
    days, cash, units, last, navs, lines = list(panel.close.index), capital, {}, {}, [capital], []
    history = {s: ([], []) for s in panel.close}  # daily returns and volumes as they become known, None if no trade
    known = {}
    start = days.index(targets.index[0])
    for i, day in enumerate(days[: start + len(targets)]):
        trading = {s for s in panel.close if panel.close.at[day, s] > 0 and panel.vwap.at[day, s] > 0}
        if i > start:
            nav, order = navs[-1], targets.loc[days[i - 1]]
            fund = fees = slip = traded = 0.0
            for s in panel.close:
                have = units.get(s, 0.0)
                want = have
                if s in trading and s in last and s in known:
                    px, goal = panel.vwap.at[day, s], order[s]
                    now = have * last[s] / nav
                    skip = goal != 0 and goal * now > 0 and abs(goal - now) < band * abs(goal)
                    want = have if skip else goal * nav / last[s]
                elif s not in trading and have:
                    px = last[s]
                    if not any(panel.close.at[x, s] > 0 and panel.vwap.at[x, s] > 0 for x in days[i:]):
                        want = 0.0
                if s in trading and (have or want):
                    f = panel.funding.at[day, s]
                    fund -= (have + want) / 2 * px * (0 if np.isnan(f) else f)
                if want != have:
                    dollars = abs(want - have) * px
                    sd, med = known[s]
                    cash -= (want - have) * px
                    traded += dollars
                    fees += dollars * fee_bps / 10_000
                    slip += dollars * (spread.loc[:days[i - 1], s].dropna().iloc[-1] / 10_000 + impact * sd * (dollars / med) ** 0.5)
                units[s] = want
            cash += fund - fees - slip
        for s in panel.close:
            price = panel.close.at[day, s] if s in trading else None
            yesterday = i > 0 and history[s][1] and history[s][1][-1] is not None
            history[s][0].append(price / last[s] - 1 if price and yesterday else None)
            history[s][1].append(panel.quote_volume.at[day, s] if price else None)
            moves = [x for x in history[s][0][-30:] if x is not None]
            volumes = [x for x in history[s][1][-30:] if x is not None]
            sd_med = known.get(s, (None, None))
            sd = statistics.stdev(moves) if len(moves) >= 10 else sd_med[0]
            med = statistics.median(volumes) if len(volumes) >= 10 else sd_med[1]
            if sd is not None and med is not None:
                known[s] = (sd, med)
            if price:
                last[s] = price
        if i > start:
            navs.append(cash + sum(u * last[s] for s, u in units.items() if u))
            lines.append([fund / nav, fees / nav, slip / nav, traded / nav])
    return np.array(navs), np.array(lines)


@pytest.mark.parametrize("seed,band,start", [(0, 0.0, 0), (1, 0.5, 0), (2, 0.0, 70), (3, 0.3, 100)])
def test_matches_slow_reference(seed, band, start):
    p = messy_panel(seed)
    targets = random_targets(p, seed).iloc[start:]
    if band:
        targets = targets.iloc[::5].reindex(targets.index).ffill().where(p.close.notna().iloc[start:], 0.0)
    spread = pd.DataFrame(np.random.default_rng(seed).uniform(1, 10, p.close.shape), p.close.index, p.close.columns)
    r = run(targets, p, Costs(5, spread, 1.0), capital=1e6, band=band)
    navs, lines = reference(targets, p, 5, spread, 1.0, 1e6, band)
    np.testing.assert_allclose(r.daily.nav, navs, rtol=1e-10)
    np.testing.assert_allclose(r.daily[["funding", "fees", "slippage", "turnover"]].iloc[1:], lines, atol=1e-12)
    assert r.daily.nav.std() > 0


@pytest.mark.parametrize("seed", range(3))
def test_accounting_identity(seed):
    p = messy_panel(seed)
    r = run(random_targets(p, seed), p, Costs(5, 2, 1), capital=1e6)
    d = r.daily
    np.testing.assert_allclose(d.ret, d.price + d.funding - d.fees - d.slippage, atol=1e-15)
    np.testing.assert_allclose(d.nav, 1e6 * (1 + d.ret).cumprod(), rtol=1e-12)
    np.testing.assert_allclose(d.turnover, r.trades.abs().sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(d.gross, r.positions.abs().sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(d.net, r.positions.sum(axis=1), atol=1e-12)
    assert (d[["fees", "slippage"]] >= 0).all().all() and d.fees.sum() > 0


def test_zero_targets_do_nothing():
    p = messy_panel()
    r = run(random_targets(p) * 0, p, Costs())
    assert (r.daily.nav == 1e6).all() and (r.daily.drop(columns="nav") == 0).all().all() and r.blocked == 0


def test_buy_and_hold():
    p = make_panel(n_days=60, n_symbols=1, late=0, delist=0)
    targets = pd.DataFrame(1.0, index=p.close.index[20:], columns=p.close.columns)
    # Any drift is inside the band, so one order is ever filled.
    r = run(targets, p, Costs(5, 2, 0), band=1.0)
    c, v, f = (getattr(p, k)["S000"].iloc[20:] for k in ("close", "vwap", "funding"))
    units = 1e6 / c.iloc[0]
    held = np.r_[0.5, np.ones(len(c) - 2)]
    expected = 1e6 + units * (c.iloc[-1] - v.iloc[1]) - 7e-4 * units * v.iloc[1] - units * (held * v.iloc[1:] * f.iloc[1:]).sum()
    assert (r.trades.iloc[2:] == 0).all().all()
    assert r.daily.nav.iloc[-1] == pytest.approx(expected, rel=1e-12)


def test_doubling_a_cost_doubles_its_line():
    p = messy_panel()
    t = random_targets(p).iloc[:12]  # first trade only, so NAV is the same in every run
    t.iloc[:10] = 0
    one, fee, spread, impact = (run(t, p, Costs(*c)).daily.iloc[-1] for c in [(5, 2, 0), (10, 2, 0), (5, 4, 0), (5, 2, 1)])
    assert one.fees > 0
    assert fee.fees == pytest.approx(2 * one.fees) and fee.slippage == pytest.approx(one.slippage)
    assert spread.slippage == pytest.approx(2 * one.slippage) and spread.fees == pytest.approx(one.fees)
    assert impact.slippage > one.slippage


def test_no_look_ahead():
    p, cut = messy_panel(), 140
    rng = np.random.default_rng(9)
    later = np.broadcast_to(np.arange(len(p.close))[:, None] > cut, p.close.shape)
    changed = replace(p, **{k: v.where(~later, v * rng.uniform(0.5, 2, v.shape)) for k, v in vars(p).items()})
    targets = random_targets(p)
    moved = pd.concat([targets.iloc[:cut], -targets.iloc[cut:]])  # the target of row `cut` trades after it
    spread = p.close * 0 + 3
    a, b = run(targets, p, Costs(5, spread)), run(moved, changed, Costs(5, spread.where(~later, 50)))
    for name in ("daily", "positions", "trades"):
        x, y = getattr(a, name), getattr(b, name)
        pd.testing.assert_frame_equal(x.iloc[: cut + 1], y.iloc[: cut + 1])
        assert not x.iloc[cut + 1].equals(y.iloc[cut + 1])


@pytest.mark.parametrize("field", ["quote_volume", "close", "spread"])
def test_impact_uses_only_the_day_before(field):
    """The trade on row 11 may not see row 11's volume, close or spread, and must see row 10's."""
    p = make_panel(n_days=12, n_symbols=3, late=0, delist=0)
    p = replace(p, close=p.close.copy(), quote_volume=p.quote_volume.copy())
    t = pd.DataFrame(0.1, index=p.close.index[10:], columns=p.close.columns)
    spread = p.close * 0 + 3
    frame = spread if field == "spread" else getattr(p, field)
    base = run(t, p, Costs(5, spread)).daily.slippage.iloc[1]
    frame.iloc[11] *= 3
    assert run(t, p, Costs(5, spread)).daily.slippage.iloc[1] == base
    frame.iloc[10] *= 3
    if field == "close":
        t = t * 3  # same units as before, so only the volatility changes
    assert run(t, p, Costs(5, spread)).daily.slippage.iloc[1] != pytest.approx(base, rel=1e-4)


def test_suspension_and_delisting():
    close = np.full(20, 100.0)
    close[13:15] = np.nan  # suspended, reopens at 80
    close[15:] = 80
    gone = np.full(20, 10.0)
    gone[13:] = np.nan
    p = panel_from({"A": close, "B": gone}, funding=0.01)
    t = pd.DataFrame(0.0, index=p.close.index, columns=["A", "B"])
    t.iloc[10:12] = 0.5  # row 12 asks to close both; neither can trade on row 13
    r = run(t, p, Costs(10, 0, 0), capital=1000)
    assert (r.trades.iloc[13:15]["A"] == 0).all()
    assert (r.daily.price.iloc[13:15] == 0).all() and (r.daily.funding.iloc[13:15] == 0).all()
    # B is closed at 10 on its first missing day, and pays the fee.
    assert r.trades["B"].iloc[13] < -0.4 and (r.positions["B"].iloc[13:] == 0).all()
    assert r.daily.fees.iloc[13] == pytest.approx(10e-4 * -r.trades["B"].iloc[13])
    # A is held through the gap, takes the 20% fall when it reopens, and is closed there.
    assert r.daily.price.iloc[15] == pytest.approx(-0.2 * r.positions["A"].iloc[14])
    assert r.positions["A"].iloc[15] == 0 and r.positions["A"].iloc[14] > 0.4


def test_unfilled_orders_are_counted():
    close = np.full(20, 100.0)
    close[15] = np.nan
    p = panel_from({"A": close, "NEW": [np.nan] * 12 + [5.0] * 8})
    t = pd.DataFrame(0.1, index=p.close.index, columns=["A", "NEW"])
    r = run(t, p, Costs())
    # A: volatility needs ten returns, known on row 10, so rows 1-10 fail; row 15 is untraded. NEW never has ten.
    assert (r.trades["A"].iloc[1:11] == 0).all() and r.trades["A"].iloc[11] != 0
    assert (r.trades["NEW"] == 0).all()
    assert r.blocked == 11 + 19
    assert run(t, p, Costs(5, 2, 0)).trades["A"].iloc[1] == pytest.approx(0.1)  # no impact, no estimate needed


def test_short_through_crash_and_squeeze():
    close = {"A": [100.0] * 12 + [1, 1], "B": [100.0] * 12 + [1000, 1000]}
    p = panel_from(close)
    p.vwap.iloc[12] = 100.0
    t = pd.DataFrame(0.0, index=p.close.index, columns=["A", "B"])
    t.iloc[10:] = [-0.1, 0]
    r = run(t, p, FREE)
    assert r.daily.price.iloc[12] == pytest.approx(0.099)  # a short gains at most its size
    assert r.positions["A"].iloc[12] == pytest.approx(-0.001 / 1.099)
    r = run(t[["B", "A"]].set_axis(["A", "B"], axis=1), p, FREE)
    assert r.daily.price.iloc[12] == pytest.approx(-0.9)  # and loses nine times its size
    assert r.positions["B"].iloc[12] == pytest.approx(-1 / 0.1)


def test_ruin_stops_trading():
    p = panel_from({"A": [100.0] * 12 + [400, 100, 100]})
    t = pd.DataFrame(-0.5, index=p.close.index, columns=["A"])
    with pytest.warns(UserWarning, match="trading stops"):
        r = run(t, p, FREE, capital=1000)
    assert r.daily.ret.iloc[12] == pytest.approx(-1.5) and r.daily.nav.iloc[12] == pytest.approx(-500)
    assert (r.daily.nav.iloc[12:] == r.daily.nav.iloc[12]).all()
    assert (r.daily.iloc[13:, 1:] == 0).all().all() and (r.positions.iloc[12:] == 0).all().all()
    assert np.isfinite(r.daily.to_numpy()).all() and r.exit_cost == 0


def test_band():
    p = panel_from({"A": [100.0] * 20})
    t = pd.DataFrame({"A": [0.0] * 11 + [0.5, 0.45, 0.35, 0.36, -0.36, -0.35, 0.0, 0.0]}, index=p.close.index[:19])
    r = run(t, p, FREE, band=0.2)
    np.testing.assert_allclose(r.positions["A"].iloc[12:], [0.5, 0.5, 0.35, 0.35, -0.36, -0.36, 0.0])


def test_bad_inputs():
    p = messy_panel()
    t = random_targets(p)
    with pytest.raises(ValueError, match="NaN"):
        run(t.where(t != 0), p)
    with pytest.raises(ValueError, match="consecutive"):
        run(t.iloc[::2], p)
    with pytest.raises(ValueError, match="symbols"):
        run(t.assign(ZZZ=0.0), p)
    with pytest.raises(ValueError, match="half_spread"):
        run(t, p, Costs(5, p.close.iloc[:, :3]))
    with pytest.raises(ValueError, match="band"):
        run(t, p, band=1.5)
    a, b = run(t, p).daily, run(t[t.columns[::-1]], p).daily  # column order is irrelevant
    pd.testing.assert_frame_equal(a, b)
