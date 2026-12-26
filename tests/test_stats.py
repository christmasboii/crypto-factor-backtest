import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from cfb import stats
from synth import make_panel


def test_summary_by_hand():
    r = pd.Series([0.10, -0.05, 0.0, -0.10, 0.02])
    s = stats.summary(r)
    wealth = 1.10 * 0.95 * 0.90 * 1.02
    mean, sd = -0.006, np.sqrt((0.106**2 + 0.044**2 + 0.006**2 + 0.094**2 + 0.026**2) / 4)
    assert s["annual_return"] == pytest.approx(wealth**73 - 1)
    assert s["annual_vol"] == pytest.approx(sd * np.sqrt(365))
    assert s["sharpe"] == pytest.approx(mean / sd * np.sqrt(365))
    assert s["max_drawdown"] == pytest.approx(0.95 * 0.90 - 1)
    assert s["longest_drawdown_days"] == 4
    assert s["hit_rate"] == pytest.approx(2 / 4)
    assert s["days"] == 5


def test_summary_edges():
    assert stats.summary([-0.1, 0.05, 0.02])["max_drawdown"] == pytest.approx(-0.1)  # counts from the first day
    up = stats.summary([0.01, 0.02, 0.01])
    assert up["max_drawdown"] == 0 and up["longest_drawdown_days"] == 0 and up["hit_rate"] == 1
    ruined = stats.summary([0.1, -1.5, 0.0, 0.0])
    assert ruined["annual_return"] == -1 and ruined["max_drawdown"] == -1
    assert np.isnan(stats.summary([0.0, 0.0, 0.0])["sharpe"])
    with pytest.raises(ValueError):
        stats.summary([0.1, np.nan, 0.2])


def test_shape_matches_scipy():
    x = np.random.default_rng(0).standard_t(5, 1000)
    s = stats.summary(x / 100)
    assert s["skew"] == pytest.approx(sps.skew(x)) and s["kurtosis"] == pytest.approx(sps.kurtosis(x, fisher=False))


def test_bootstrap_coverage():
    """95% intervals for the mean of an autocorrelated series. Blocks are needed: drawing single days fails."""
    rng = np.random.default_rng(1)
    hit = {20: 0, 1: 0}
    for i in range(200):
        e = rng.standard_normal(700)
        for t in range(1, 700):
            e[t] += 0.5 * e[t - 1]
        for block in hit:
            ci = stats.block_bootstrap(e[200:] + 3, np.mean, block=block, n=200, seed=i)
            hit[block] += ci.low < 3 < ci.high
    assert 0.88 <= hit[20] / 200 <= 0.98
    assert hit[1] / 200 < 0.82


def test_bootstrap_details():
    x = np.random.default_rng(2).normal(0.1, 1, 400)
    ci = stats.block_bootstrap(x, np.mean, block=1, n=4000)
    assert ci.estimate == x.mean()
    se = x.std() / 20  # single-day blocks are the ordinary bootstrap
    np.testing.assert_allclose([ci.low, ci.high], x.mean() + 1.96 * se * np.array([-1, 1]), atol=0.01)
    assert ci.p_value == pytest.approx(2 * sps.norm.sf(x.mean() / se), abs=0.03)
    assert ci == stats.block_bootstrap(x, np.mean, block=1, n=4000)
    # Mean run length of consecutive days equals `block`.
    runs = []
    stats.block_bootstrap(np.arange(400.0), lambda s: runs.append((np.diff(s) % 400 != 1).mean()) or 0.0, block=10, n=500)
    assert np.mean(runs[:-1]) == pytest.approx(0.1, abs=0.005)
    assert stats.block_bootstrap(x, n=200).estimate == pytest.approx(stats.sharpe(x))


def test_paired_bootstrap():
    rng = np.random.default_rng(3)
    common = rng.normal(0, 1, 500)
    a, b = common + rng.normal(0.02, 0.05, 500), common
    paired = stats.paired_bootstrap(a, b, np.mean, n=1000)
    assert paired.estimate == pytest.approx(a.mean() - b.mean())
    assert paired.low > 0 and paired.p_value < 0.01  # invisible unless the same days are drawn
    assert stats.block_bootstrap(a, np.mean, n=1000).low < 0
    same = stats.paired_bootstrap(a, a, n=100)
    assert same[:3] == (0, 0, 0) and same.p_value == 1
    dates = pd.date_range("2020", periods=501)
    with pytest.raises(ValueError):
        stats.paired_bootstrap(pd.Series(a, dates[:-1]), pd.Series(b, dates[1:]))


def test_deflated_sharpe_published_example():
    """Bailey and Lopez de Prado (2014): annual SR 2.5 over 1,250 days (250 a year), skew -3, kurtosis 10, 100 trials
    with annual variance 1/2: SR0 = 0.1132 a day and DSR = 0.9004. It is 0.95 at N = 46, or N = 88 if normal."""
    sr, var = 2.5 / np.sqrt(250), 0.5 / 250
    sr0 = stats.expected_max_sharpe(var, 100)
    assert sr0 == pytest.approx(0.1132, abs=5e-5)
    assert stats.psr_from_moments(sr, sr0, 1250, -3, 10) == pytest.approx(0.9004, abs=5e-5)
    assert stats.psr_from_moments(sr, stats.expected_max_sharpe(var, 46), 1250, -3, 10) == pytest.approx(0.9505, abs=5e-4)
    assert stats.psr_from_moments(sr, stats.expected_max_sharpe(var, 88), 1250, 0, 3) == pytest.approx(0.9505, abs=5e-4)


def test_deflated_sharpe_from_returns():
    x = np.random.default_rng(4).standard_t(6, 800) / 100 + 0.0008
    trials = [0.2, 1.1, -0.4, 0.9, 1.6]
    sr = x.mean() / x.std(ddof=1)
    z = lambda q: sps.norm.ppf(q)
    sr0 = np.std(trials, ddof=1) / np.sqrt(365) * (0.4227843351 * z(0.8) + 0.5772156649 * z(1 - np.exp(-1) / 5))
    se = np.sqrt((1 - sps.skew(x) * sr + (sps.kurtosis(x, fisher=False) - 1) / 4 * sr**2) / 799)
    assert stats.deflated_sharpe(x, trials) == pytest.approx(sps.norm.cdf((sr - sr0) / se), abs=1e-9)
    assert stats.probabilistic_sharpe(x) == pytest.approx(sps.norm.cdf(sr / se))
    assert stats.probabilistic_sharpe(x, benchmark=stats.sharpe(x)) == pytest.approx(0.5)
    assert stats.deflated_sharpe(x, [1.0]) == stats.probabilistic_sharpe(x)


def test_expected_max_sharpe_by_simulation():
    best = np.random.default_rng(5).normal(0, 0.3, (20_000, 50)).max(axis=1).mean()
    assert stats.expected_max_sharpe(0.09, 50) == pytest.approx(best, rel=0.02)


def test_newey_west_direct_formula():
    rng, n, lags = np.random.default_rng(6), 80, 4
    index = pd.date_range("2020", periods=n)
    f = pd.DataFrame(rng.normal(size=(n, 2)), index, ["mkt", "btc"])
    y = 0.05 + f["mkt"] * 0.7 - f["btc"] * 0.2 + pd.Series(rng.normal(size=n), index).rolling(3, min_periods=1).sum()
    X = np.c_[np.ones(n), f]
    b = np.linalg.solve(X.T @ X, X.T @ y)
    e = y.to_numpy() - X @ b
    S = np.zeros((3, 3))
    for i in range(n):
        for j in range(n):
            S += max(0, 1 - abs(i - j) / (lags + 1)) * e[i] * e[j] * np.outer(X[i], X[j])
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    out = stats.newey_west_alpha(y, f, lags)
    assert out["alpha_daily"] == pytest.approx(b[0]) and out["alpha_annual"] == pytest.approx(365 * b[0])
    assert out["alpha_t"] == pytest.approx(b[0] / np.sqrt(V[0, 0]))
    assert out["alpha_p"] == pytest.approx(2 * sps.norm.sf(abs(out["alpha_t"])))
    assert out["betas"]["btc"] == pytest.approx(b[2]) and out["beta_t"]["btc"] == pytest.approx(b[2] / np.sqrt(V[2, 2]))
    assert out["r2"] == pytest.approx(1 - e.var() / y.to_numpy().var())
    mean_only = stats.newey_west_alpha(y, lags=0)
    assert mean_only["alpha_t"] == pytest.approx(y.mean() / (y.std(ddof=0) / np.sqrt(n)))
    with pytest.raises(ValueError):
        stats.newey_west_alpha(y, f.assign(copy=f["mkt"]))


@pytest.mark.parametrize("horizon", [1, 5])
def test_information_coefficient(horizon):
    p = make_panel(n_days=60, n_symbols=10, late=0, delist=1)
    c = p.close.to_numpy()
    mask = p.close.notna()
    mask["S004"] = False
    noise = pd.DataFrame(np.random.default_rng(7).normal(size=c.shape), p.close.index, p.close.columns)
    ic = stats.information_coefficient(noise, p, mask, horizon)
    keep = [j for j in range(10) if j != 4]
    for d in (0, 20):
        assert ic.iloc[d] == pytest.approx(sps.spearmanr(noise.iloc[d, keep], c[d + 1 + horizon, keep] / c[d + 1, keep]).statistic)
    assert ic.iloc[-1 - horizon :].isna().all() and ic.iloc[: -1 - horizon].notna().all()
    # S000 last trades on row 44, the trading day of a score on row 43: it counts, with a return of zero.
    d = 43
    row = np.r_[c[44, 0] / c[44, 0], c[d + 1 + horizon, 1:] / c[d + 1, 1:]][keep]
    assert ic.iloc[d] == pytest.approx(sps.spearmanr(noise.iloc[d, keep], row).statistic)
    assert ic.drop(ic.index[59:]).abs().max() < 1


def test_information_coefficient_few_names():
    p = make_panel(n_days=30, n_symbols=4, late=0, delist=0)
    assert stats.information_coefficient(p.close, p, p.close.notna(), 1).isna().all()
