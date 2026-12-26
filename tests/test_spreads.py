from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cfb import data, spreads


def test_measure_quotes_is_time_weighted_across_chunks():
    # Spread 2 lasts 10 ms in many updates, spread 1 lasts 90 ms, across a chunk border. A crossed quote is ignored.
    quotes = np.array([[99, 101, t] for t in range(10)] + [[99.5, 100.5, 10], [100, 99, 100], [99, 101, 1000]], float)
    for cut in (5, 11, 12):
        tick, half = spreads.measure_quotes([quotes[:cut], quotes[cut:]])
        assert half == pytest.approx(50.0)
        assert tick == pytest.approx(50.0, rel=0.02)


def test_rule_uses_half_tick_volume_and_no_future():
    days = pd.date_range("2022-12-01", periods=60)
    price = pd.DataFrame({"COARSE": np.where(np.arange(60) % 2, 0.01, 0.011), "FINE": 100 + np.arange(60) / 1000}, days)
    volume = pd.DataFrame({"COARSE": 1e9, "FINE": 1e7}, days)
    p = data.Panel(**{f: volume if f == "quote_volume" else price for f in data.FIELDS})
    h = spreads.half_spread(p)
    assert h["COARSE"].iloc[-1] == spreads.CAP_BPS  # half a tick is 500 bps
    expected = np.exp(spreads.INTERCEPT + spreads.SLOPE * np.log(1e7))
    assert h["FINE"].iloc[-1] == pytest.approx(expected)
    assert h["FINE"].iloc[15] == pytest.approx(expected * spreads.EARLY_YEARS[2022])
    pd.testing.assert_frame_equal(h.iloc[:40], spreads.half_spread(p.slice(days[39])))


def test_half_tick_and_moving_volume():
    days = pd.date_range("2023-06-01", periods=60)
    price = pd.DataFrame({"TICKY": np.where(np.arange(60) % 2, 0.500, 0.501), "FINE": 100 + np.arange(60) / 1000}, days)
    volume = pd.DataFrame({"TICKY": 1e10, "FINE": 1e7 * 1.05 ** np.arange(60)}, days)
    p = data.Panel(**{f: volume if f == "quote_volume" else price for f in data.FIELDS})
    h = spreads.half_spread(p)
    assert h["TICKY"].iloc[-1] == pytest.approx(0.5 * 0.001 / 0.5 * 1e4, rel=0.01)  # 10 bps, well above the volume rule
    trailing = volume["FINE"].iloc[-30:].median()
    assert h["FINE"].iloc[-1] == pytest.approx(np.exp(spreads.INTERCEPT + spreads.SLOPE * np.log(trailing)))
    pd.testing.assert_frame_equal(h.iloc[:40], spreads.half_spread(p.slice(days[39])))


def test_constants_match_the_saved_sample():
    sample = pd.read_csv(Path(__file__).parents[1] / "results" / "spread_sample.csv")
    intercept, slope, _ = spreads.fit_rule(sample)
    assert (intercept, slope) == (pytest.approx(spreads.INTERCEPT, abs=1e-3), pytest.approx(spreads.SLOPE, abs=1e-4))


def test_margin_for_years_before_the_measured_sample():
    days = pd.date_range("2020-01-01", "2023-12-31")
    price = pd.DataFrame({"FINE": 100 + np.arange(len(days)) / 1000}, days)
    p = data.Panel(**{f: price * 0 + 1e7 if f == "quote_volume" else price for f in data.FIELDS})
    h = spreads.half_spread(p)["FINE"]
    base = h["2023-06-01"]
    assert [h[f"{y}-06-01"] / base for y in (2020, 2021, 2022)] == pytest.approx([2.0, 1.5, 1.25])
