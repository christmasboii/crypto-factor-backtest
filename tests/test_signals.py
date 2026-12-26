import dataclasses

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from cfb import signals as s
from synth import make_panel


@pytest.fixture(autouse=True)
def one_thread():
    """Boosting uses every core in every pytest worker otherwise, which is far slower."""
    with threadpool_limits(1):
        yield


def small(close, funding=None, volume=None):
    """Panel with given columns; the unused fields repeat the close."""
    close = pd.DataFrame(close, dtype=float)
    close.index = pd.date_range("2021-01-01", periods=len(close))
    p = make_panel(len(close), 2, late=0, delist=0)
    other = {k: pd.DataFrame(v, dtype=float).set_index(close.index) for k, v in
             dict(funding=funding, quote_volume=volume).items() if v is not None}
    return dataclasses.replace(p, **{k: close for k in ("open", "high", "low", "close", "vwap")}, **other)


def simple_mask(p, n=8, history=40):
    volume = p.quote_volume.rolling(10).median().where(p.close.notna() & (p.close.notna().cumsum() >= history))
    return volume.rank(axis=1, ascending=False) <= n


def corrupt_after(p, day, seed=1):
    """Every row after `day` replaced by other numbers, and one contract stopped."""
    rng = np.random.default_rng(seed)
    fields = {}
    for f in dataclasses.fields(p):
        x = getattr(p, f.name)
        if not isinstance(x, pd.DataFrame):
            continue
        x = x.copy()
        later = x.index > day
        x.loc[later] = x.loc[later] * rng.uniform(0.3, 3.0, x.loc[later].shape)
        x.loc[later, x.columns[3]] = np.nan
        fields[f.name] = x
    return dataclasses.replace(p, **fields)


def daily_ic(score, p, horizon):
    """Rank correlation of the score with the return over `horizon` days that starts at the close after D."""
    future = p.close.shift(-1 - horizon) / p.close.shift(-1) - 1
    return score.rank(axis=1).corrwith(future.where(score.notna()).rank(axis=1), axis=1).dropna()


# hand-computed examples


def test_momentum_reversal():
    p = small({"A": [100, 110, 121, 60.5, 121], "B": [10, 10, np.nan, 20, 40]})
    m = s.momentum(p, 2)
    np.testing.assert_allclose(m["A"], [np.nan, np.nan, np.log(1.21), np.log(0.55), 0], atol=1e-12)
    assert m["B"].isna().all()  # a missing day inside every window
    assert s.momentum(p, 1)["B"].iloc[4] == pytest.approx(np.log(2))
    skipped = s.momentum(p, 2, skip=1)["A"]
    np.testing.assert_allclose(skipped, [np.nan, np.nan, np.nan, np.log(1.21), np.log(0.55)])
    pd.testing.assert_frame_equal(s.reversal(p, 2), -m)
    stopped = small({"A": [1, 2, 3, np.nan], "B": [1, 2, 3, 4]})
    assert np.isnan(s.momentum(stopped, 1, skip=1)["A"].iloc[3])  # did not trade on D


def test_carry():
    p = small({"A": [1, 1, 1], "B": [1, 1, 1]}, funding={"A": [0.01, 0.03, -0.01], "B": [np.nan, 0, 0.02]})
    c = s.carry(p, 2)
    np.testing.assert_allclose(c["A"], [np.nan, -0.02, -0.01])
    np.testing.assert_allclose(c["B"], [np.nan, np.nan, -0.01])


def test_low_vol():
    p = small({"A": np.exp([0, 0.1, 0.0, 0.1]), "B": np.exp([0, 0.2, 0.0, 0.2])})
    v = s.low_vol(p, 2)
    np.testing.assert_allclose(v["A"].iloc[2:], [-0.1 * np.sqrt(2)] * 2)  # std of (+.1, -.1), ddof 1
    np.testing.assert_allclose(v["B"].iloc[2:], [-0.2 * np.sqrt(2)] * 2)
    assert v.iloc[:2].isna().all(axis=None)


def test_volume_trend():
    p = small({"A": [1] * 4, "B": [1] * 4}, volume={"A": [1, 1, 1, 5], "B": [4, 4, 4, 0]})
    t = s.volume_trend(p, 1, 4)
    assert t["A"].iloc[3] == pytest.approx(-np.log(5 / 2))  # rising volume is bad
    assert np.isnan(t["B"].iloc[3]) and t.iloc[:3].isna().all(axis=None)


def test_residual_momentum_matches_regression():
    p = make_panel(200, 10, seed=3)
    mask = simple_mask(p, n=5)
    simple = p.close / p.close.shift(1) - 1
    logret = np.log(1 + simple)
    for m in (None, mask):
        got = s.residual_momentum(p, 20, 60, m)
        for d, name in [(150, "S004"), (199, "S005")]:
            days = range(d - 59, d + 1)
            # members of the day before earn the return of the day
            market = [np.log1p(simple.iloc[i][m.iloc[i - 1] if m is not None else slice(None)].mean()) for i in days]
            r = logret[name].iloc[d - 59 : d + 1].to_numpy()
            beta = np.polyfit(market, r, 1)[0]
            assert got[name].iloc[d] == pytest.approx(r[-20:].sum() - beta * np.sum(market[-20:]))
    assert got["S004"].iloc[:60].isna().all() and got["S004"].iloc[60:].notna().all()


def test_market_return_before_universe_forms():
    p = make_panel(60, 6, late=0, delist=0)
    mask = simple_mask(p, n=3, history=40)
    everyone = s.market_log_return(p)
    np.testing.assert_allclose(s.market_log_return(p, mask).iloc[1:39], everyone.iloc[1:39])
    assert not np.isclose(s.market_log_return(p, mask).iloc[45], everyone.iloc[45])


def test_rank_normalise():
    x = pd.DataFrame([[3.0, 1, 2, 99, np.nan], [5, 5, 1, 0, 2], [1, 2, 3, 4, 5]], columns=list("abcde"))
    mask = pd.DataFrame([[1, 1, 1, 0, 1], [1, 1, 1, 0, 0], [0, 0, 1, 0, 0]], columns=list("abcde")).astype(bool)
    r = s.rank_normalise(x, mask)
    n = np.nan
    np.testing.assert_allclose(r, [[1, -1, 0, n, n], [0.5, 0.5, -1, n, n], [n, n, 0, n, n]])


def test_combine():
    n = np.nan
    a, b = pd.DataFrame([[1, -1, 0, n]]), pd.DataFrame([[0, 1, n, n]])
    np.testing.assert_allclose(s.combine([a, b]), [[0.5, 0, 0, n]])
    np.testing.assert_allclose(s.combine([a, b], [3, -1]), [[0.75, -1, 0, n]])
    with pytest.raises(ValueError):
        s.combine([a, b], [1])


def test_forward_label():
    p = small({"A": [1, 2, 4, 6, 9], "B": [1, 1, 1, np.nan, np.nan], "C": [1, 5, 1, 1, 1]})
    mask = p.close.notna().assign(C=False)
    label = s.forward_label(p, mask, 2)
    # row 0: close 1 to close 3: A 2 -> 6 = +2; B 1 -> last close 1 = 0; mean 1; C is outside the universe
    np.testing.assert_allclose(label.iloc[0], [1, -1, np.nan])
    # row 1: close 2 to close 4: A 4 -> 9 = +1.25; B 0
    np.testing.assert_allclose(label.iloc[1], [0.625, -0.625, np.nan])
    assert label.iloc[2:].isna().all(axis=None)


# look-ahead


def all_signals(p):
    return {
        "momentum": s.momentum(p, 20, 2),
        "reversal": s.reversal(p, 5),
        "carry": s.carry(p, 7),
        "low_vol": s.low_vol(p, 20),
        "residual": s.residual_momentum(p, 20, 30, simple_mask(p)),
        "residual_all": s.residual_momentum(p, 20, 30),
        "volume": s.volume_trend(p, 5, 20),
    }


@pytest.mark.parametrize("day", ["2020-05-31", "2020-08-14", "2020-10-26"])
def test_signals_do_not_look_ahead(day):
    p = make_panel(330, 12)
    q = corrupt_after(p, day)
    old, new = all_signals(p), all_signals(q)
    for k in old:
        assert old[k].loc[day].notna().sum() > 5
        pd.testing.assert_frame_equal(old[k].loc[:day], new[k].loc[:day], obj=k)
        ranked = [s.rank_normalise(x[k], simple_mask(y)).loc[:day] for x, y in ((old, p), (new, q))]
        pd.testing.assert_frame_equal(*ranked, obj=k)
    pd.testing.assert_frame_equal(*(s.combine(list(x.values())).loc[:day] for x in (old, new)))


# refit days are the first of the month: cut on one, the day before, the day after and in between
@pytest.mark.parametrize("day", ["2020-08-01", "2020-07-31", "2020-08-02", "2020-08-19", "2020-10-01"])
@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_walk_forward_does_not_look_ahead(day, model):
    p = make_panel(330, 12)
    q = corrupt_after(p, day)
    kw = dict(model=model, horizon=5, min_train_days=60)
    a = s.walk_forward_ml(p, all_signals(p), simple_mask(p), **kw).loc[:day]
    b = s.walk_forward_ml(q, all_signals(q), simple_mask(q), **kw).loc[:day]
    assert a.loc[day].notna().sum() == 8
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("horizon", [1, 5])
def test_embargo_is_exact(horizon):
    """With fixed features, scores of refit day R react to the close of R but not to the close of R+1."""
    p = make_panel(330, 12)
    features, mask = all_signals(p), simple_mask(p)
    refit = pd.Timestamp("2020-08-01")
    base = s.walk_forward_ml(p, features, mask, horizon=horizon, min_train_days=60).loc[refit]
    for offset, reacts in ((0, True), (1, False)):
        close = p.close.copy()
        close.loc[refit + pd.Timedelta(days=offset)] *= np.random.default_rng(0).uniform(0.5, 2, close.shape[1])
        q = dataclasses.replace(p, close=close)
        moved = s.walk_forward_ml(q, features, mask, horizon=horizon, min_train_days=60).loc[refit]
        assert (not np.allclose(base.dropna(), moved.dropna(), atol=1e-12, rtol=0)) == reacts


# walk-forward learning


def planted(delay, size=0.01, n_days=700, seed=0):
    """Feature of day D adds `size` times itself to the log return of day D + delay. A second feature is noise."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(-1, 1, (n_days, 30))
    r = 0.03 * rng.standard_normal((n_days, 1)) + 0.03 * rng.standard_normal((n_days, 30))
    r[delay:] += size * f[:-delay]
    p = make_panel(n_days, 30, log_returns=r, late=0, delist=0)
    wide = lambda x: pd.DataFrame(x, p.close.index, p.close.columns)
    return p, {"signal": wide(f), "noise": wide(rng.uniform(-1, 1, f.shape))}, p.close.notna()


@pytest.mark.parametrize("model", ["ridge", "gbm"])
@pytest.mark.parametrize("sign", [1, -1])
def test_planted_signal_is_recovered(model, sign):
    p, features, mask = planted(delay=2, size=0.01 * sign)
    score = s.walk_forward_ml(p, features, mask, model=model, horizon=1, min_train_days=200)
    ic = daily_ic(score, p, 1)
    assert len(ic) > 400 and ic.mean() > 0.12  # the true signal has about 0.19
    fit = [score.corrwith(features[k], axis=1).mean() for k in ("signal", "noise")]
    assert fit[0] * sign > 0.8 and abs(fit[1]) < 0.4


@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_return_of_the_trading_day_is_not_in_the_label(model):
    """A signal that only predicts D+1, before the position exists, cannot be learned."""
    p, features, mask = planted(delay=1, size=0.02)
    score = s.walk_forward_ml(p, features, mask, model=model, horizon=1, min_train_days=200)
    learned = planted(delay=2, size=0.02)
    reference = s.walk_forward_ml(*learned, model=model, horizon=1, min_train_days=200)
    spread = lambda x: x.std(axis=1).mean()
    assert spread(score) < 0.3 * spread(reference)


@pytest.mark.parametrize("model", ["ridge", "gbm"])
def test_nothing_found_in_noise(model):
    ics = []
    for seed in range(4):
        p, features, mask = planted(delay=2, size=0.0, seed=seed)
        ics.append(daily_ic(s.walk_forward_ml(p, features, mask, model=model, horizon=1, min_train_days=200), p, 1))
    ic = pd.concat(ics)
    assert abs(ic.mean() / ic.std() * np.sqrt(len(ic))) < 3 and abs(ic.mean()) < 0.015


def test_first_score_start_and_universe():
    p = make_panel(330, 12)
    mask, features = simple_mask(p), all_signals(p)
    score = s.walk_forward_ml(p, features, mask, min_train_days=60)
    # the universe forms on row 39; 60 training days are rows 39..98, the last label ends on row 104 = 14 April
    assert score.dropna(how="all").index[0] == pd.Timestamp("2020-05-01")
    assert (score.notna() == mask).loc["2020-05-01":].all(axis=None)
    for start, ok in (("2020-04-14", True), ("2020-04-13", False)):
        started = s.walk_forward_ml(p, features, mask, min_train_days=60, start=start)
        assert started.loc[start].notna().any() == ok
        assert started.loc[: pd.Timestamp(start) - pd.Timedelta(days=1)].isna().all(axis=None)
    with pytest.raises(ValueError):
        s.walk_forward_ml(p, features, mask, model="x", min_train_days=60)
