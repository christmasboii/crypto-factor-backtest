"""Capital in use, the choice of setting, the robustness helpers and the lock on the test period."""
from types import SimpleNamespace

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cfb import research2 as r2
from cfb.data import Panel
from cfb.engine import Costs, Result


def result(ret, positions=None, start="2023-12-31", **daily):
    days = pd.date_range(start, periods=len(ret))
    d = pd.DataFrame({"ret": ret, "price": 0.0, "funding": 0.0, "fees": 0.0, "slippage": 0.0, "turnover": 0.0, "gross": 0.0, "net": 0.0} | daily, days)
    return Result(d, pd.DataFrame(positions if positions is not None else {"A": np.zeros(len(ret))}, days), None, 0, 0.0)


def test_capital_in_use_and_excess():
    res = result([0.01] * 4, {"A": [-0.4, -1.0, 0, 0], "B": [0.2, 0, 0, 0], "spot:A": [0.4, 0.8, 0, 0]})
    used = [0, 0.4 + 0.3, 0.8 + 0.5, 0]  # held overnight, so a day later
    np.testing.assert_allclose(r2.used_capital(res), used)
    x = r2.excess(res, "2024-01-01")
    np.testing.assert_allclose(x, 0.01 - np.array(used[1:]) * 0.0518 / 365)
    np.testing.assert_allclose(r2.excess_strict(res, "2023-12-31", "2024-01-01"), [0.01 - 0.0528 / 365, 0.01 - 0.0518 / 365])


def test_holm():
    p = r2.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert p == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})
    assert r2.holm({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}


@pytest.mark.parametrize("grid, expected", [
    ([[0, 1.5, 3], [0, 0, 1.5], [0, 0, 0]], (3, 0.2)),  # neighbours are half as good, which is enough; diagonals do not count
    ([[0.5, 1, 3], [2, 2, 0], [2, 2, 1]], (14, 0.05)),  # a lone peak; averages with neighbours: peak 1.33, last row 2, 1.75, 1
])
def test_pick(grid, expected):
    rows = [{"lookback": k, "threshold": t, "sharpe_above_bills": grid[i][j]} for i, k in enumerate((3, 7, 14)) for j, t in enumerate((0.05, 0.1, 0.2))]
    win = r2.pick(pd.DataFrame(rows).sample(frac=1, random_state=1))
    assert (win.lookback, win.threshold) == expected


def coin_market(close, funding):
    days = pd.date_range("2022-01-01", periods=5)
    c, f = pd.DataFrame(close, days, dtype=float), pd.DataFrame(funding, days, dtype=float)
    return SimpleNamespace(panel=Panel(c, c, c, c, c, c, f)), days


def test_best_coin_adds_spot_contract_and_relistings():
    jump = [1, 1, 1, 1.5, 1.5]
    names = ["A", "spot:A", "B", "spot:B", "C", "C@2", "spot:C", "D", "E"]
    close = {k: jump if k.endswith("A") else [1] * 5 for k in names}
    funding = {k: 0.0 for k in names} | {"A": 0.001, "B": 0.010, "C": 0.006, "C@2": 0.006, "D": [0, 0.9, 0, 0, 0], "E": [0, 0, 0, 0, 0.9]}
    m, days = coin_market(close, funding)
    held = pd.DataFrame({k: 0.1 if "spot" in k else -0.1 for k in names}, days)
    held.loc[days[:-1], "E"] = 0  # opened at the end of the day on which it would have earned
    res = Result(None, held, None, 0, 0.0)
    assert r2.best_coin(res, m, "2022-01-03") == "C"  # A's legs cancel, D earned before the start
    assert r2.best_coin(res, m, "2022-01-01") == "D"
    held["C@2"] = 0.0
    assert r2.best_coin(res, m, "2022-01-03") == "B"
    left = r2.without(held, "C")
    assert (left[["C", "C@2", "spot:C"]] == 0).all(axis=None) and (held["C"].iloc[0], left["B"].iloc[0]) == (-0.1, -0.1)


def test_best_coin_with_a_multiplier():
    names = ["1000X", "spot:X", "B", "spot:B"]
    m, days = coin_market({"1000X": [1, 1, 1, 2, 2], "spot:X": [1, 1, 1, 2, 2], "B": 1, "spot:B": 1}, dict.fromkeys(names, 0.0) | {"B": 0.001})
    held = pd.DataFrame({k: 0.1 if "spot" in k else -0.1 for k in names}, days)
    assert r2.best_coin(Result(None, held, None, 0, 0.0), m, "2022-01-01") == "B"  # X is hedged and earns nothing
    assert (r2.without(held, r2.spot_name("1000X"))[["1000X", "spot:X"]] == 0).all(axis=None)


def test_by_year():
    res = result([0.5, 0.5, 0.01, 0.03, 0.02, 0.04], start="2022-12-28", turnover=[9, 9, 1, 3, 5, 5])
    out = r2.by_year(res, "2022-12-30")
    assert list(out) == ["2022", "2023"]
    assert out["2023"]["excess_per_year"] == pytest.approx(0.03 * 365) and out["2023"]["turnover_per_day"] == 5


def test_market_starts_the_day_before_and_can_wait_a_day():
    days = pd.date_range("2022-01-01", periods=8)
    c = pd.DataFrame({"A": 1.0, "spot:A": 1.0}, days)
    m = r2.Market.__new__(r2.Market)
    m.panel, m.costs, m.end = Panel(c, c, c, c, c, c, c * 0), Costs(0.0, 0.0, 0.0), "2022-01-07"
    w = pd.DataFrame({"A": np.r_[0, 0, 0, 0.5, np.zeros(4)]}, days)  # decided on 4 January
    for delay in (0, 1):
        res = m.go(w, "2022-01-03", delay=delay)
        assert (res.daily.index[0], res.daily.index[-1]) == (days[1], days[6])
        assert res.positions["A"].idxmax() == days[4 + delay] and (res.positions["A"] > 0).sum() == 1


def test_the_test_period_is_run_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no data and no config here, so nothing can be computed even if the guard fails
    (tmp_path / "test2.json").write_text("first")
    with pytest.raises(SystemExit, match="once"):
        r2.evaluate(str(tmp_path), str(tmp_path))
    assert (tmp_path / "test2.json").read_text() == "first"


def test_spot_name_of_renamed_contracts():
    assert [r2.coin_of(c) for c in ("RAYSOLUSDT", "spot:RAYUSDT", "LUNA2USDT", "1000SATSUSDT")] == ["RAYUSDT", "RAYUSDT", "LUNAUSDT", "1000SATSUSDT"]


def test_committed_mix_is_half_of_each():
    """Without drift between daily resets, the mix earns the average of the two parts."""
    d = pd.read_csv(Path(__file__).parents[1] / "results" / "test2_returns.csv", index_col=0)
    assert (d["mix"] - 0.5 * d.carry - 0.5 * d.trend).abs().mean() < 0.1 * d["mix"].abs().mean()
