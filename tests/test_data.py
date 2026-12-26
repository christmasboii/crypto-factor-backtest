import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cfb import archive, data

ROOT = Path(__file__).parents[1] / "data"
needs_data = pytest.mark.skipif(not (ROOT / "panel.parquet").exists(), reason="dataset not downloaded")
DAY = 86_400_000
T0 = 1_640_995_200_000  # 2022-01-01


def bar(day: int, price: float = 10.0, volume: float = 5.0, vwap: float | None = None) -> list:
    quote = volume * (price if vwap is None else vwap)
    return [T0 + day * DAY, price, price * 1.1, price * 0.9, price, volume, 0, quote, 1, volume / 2, volume / 2 * price, 0]


def write(folder: Path, name: str, rows: list, header: list | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = [",".join(map(str, r)) for r in ([header] if header else []) + rows]
    with zipfile.ZipFile(folder / f"{name}.zip", "w") as z:
        z.writestr(f"{name}.csv", "\n".join(lines))


@pytest.fixture
def root(tmp_path):
    k, f = tmp_path / "raw" / "klines", tmp_path / "raw" / "funding"
    # Header and milliseconds in one file, neither in the other; a duplicated day; frozen bars; a wrong VWAP; a relisting.
    write(k / "AUSDT", "a1", [bar(0), bar(1), bar(1), bar(2, vwap=20.0)], archive.KLINE_COLUMNS)
    micro = [[r[0] * 1000, *r[1:]] for r in (bar(3), bar(4, volume=0.0), bar(20, price=0.1), bar(21, price=0.1))]
    write(k / "AUSDT", "a2", micro)
    write(k / "币USDT", "b", [bar(d) for d in range(5, 22)])
    write(k / "币USDTSETTLED", "b", [bar(4, price=7.0), bar(5, price=7.0, volume=0.0)])
    stamps = [(8, 0.01), (16, 0.02), (24, 0.04), (24.0003, 0.1), (32, 0.08)]
    write(f / "AUSDT", "a", [[int(T0 + h * DAY / 24), 8, r] for h, r in stamps], archive.FUNDING_COLUMNS)
    data.build(tmp_path)
    return tmp_path


def test_cleaning(root):
    p = data.load_panel(root)
    assert list(p.close.columns) == ["AUSDT", "AUSDT@2", "币USDT"]
    assert p.close.index.equals(pd.date_range("2022-01-01", "2022-01-22", name="date"))
    a = p.close["AUSDT"]
    assert a.notna().sum() == 4 and np.isnan(a["2022-01-05"])  # the zero-volume bar is not a trade
    assert p.vwap["AUSDT"].iloc[2] == pytest.approx(10.0)  # 20 is outside [9, 11]
    assert p.close["AUSDT@2"].dropna().index[0] == pd.Timestamp("2022-01-21")
    assert p.close["币USDT"].iloc[4:6].tolist() == [7.0, 10.0]  # earlier life from the SETTLED folder
    q = data.quality_report(p, root)
    assert (q["duplicate_rows"], q["frozen_bars_removed"]) == (1, 1)
    assert q["vwap_outside_range_repaired"] == {"AUSDT": ["2022-01-03"]} and q["vwap_outside_range_left"] == 0
    assert q["relisted"]["AUSDT@2"]["previous_close"] == 10.0


def test_funding_day(root):
    f = data.load_panel(root).funding["AUSDT"]
    assert f.iloc[0] == pytest.approx(0.17)  # 08:00, 16:00 and both stamps at midnight
    assert f.iloc[1] == pytest.approx(0.08)
    assert f.iloc[2] == 0.0 and np.isnan(f.iloc[4])


def test_download_checks_hash_and_resumes(tmp_path, monkeypatch):
    calls = []

    def fetch(key):
        calls.append(key)
        return hashlib.sha256(b"good").hexdigest().encode() + b"  x.zip" if key.endswith("CHECKSUM") else body[0]

    monkeypatch.setattr(archive, "fetch", fetch)
    body = [b"bad"]
    with pytest.raises(ValueError, match="checksum"):
        archive._download_one("a/x.zip", tmp_path)
    assert not list(tmp_path.iterdir())
    body[0] = b"good"
    assert archive._download_one("a/x.zip", tmp_path) and not archive._download_one("a/x.zip", tmp_path)


def test_contract_names():
    good = ["BTCUSDT", "1000SHIBUSDT", "币安人生USDT", "ICPUSDT_SETTLED", "AERGOUSDTSETTLEDSETTLED"]
    assert all(map(archive.is_perpetual, good))
    assert not any(map(archive.is_perpetual, ["BTCUSDT_210326", "BTCUSDC", "BTCBUSD"]))


def panel_of(volume: np.ndarray, names: list[str]) -> data.Panel:
    v = pd.DataFrame(volume, pd.date_range("2022-01-01", periods=len(volume)), names, dtype=float)
    return data.Panel(**{f: v if f == "quote_volume" else v * 0 + 1 for f in data.FIELDS})


def test_universe_is_point_in_time():
    v = np.tile([4.0, 3.0, 2.0, 99.0], (60, 1))
    v[30:, 2] = 50.0
    v[:40, 1] = np.nan  # listed later
    v[59, 0] = np.nan  # not traded on the last day
    p = panel_of(v, ["A", "B", "C", "USDCUSDT"])
    u = data.universe(p, n=1, min_history=10, adv_window=11)
    assert not u.iloc[:9].any().any() and u["A"].iloc[9:35].all()
    assert u["C"].iloc[35:].all() and not u["B"].any() and not u["USDCUSDT"].any()
    assert not data.universe(p, n=3, min_history=10)["A"].iloc[59]
    assert u.iloc[:45].equals(data.universe(p.slice(p.close.index[44]), n=1, min_history=10, adv_window=11))


@pytest.mark.data
@needs_data
def test_real_values_and_crashes():
    p = data.load_panel(ROOT, end="2023-12-31")
    assert p.close.at["2020-01-01", "BTCUSDT"] == 7197.57
    assert p.vwap.at["2020-01-01", "BTCUSDT"] == pytest.approx(409678760.56957 / 56801.329)
    assert p.funding.at["2020-01-01", "BTCUSDT"] == pytest.approx(-0.00012383 - 0.00009664 + 0.00003662)
    assert p.close.at["2022-05-12", "LUNAUSDT"] < 0.01 < 1 < p.close.at["2022-05-11", "LUNAUSDT"]
    assert p.close["LUNAUSDT"].last_valid_index() == pd.Timestamp("2022-05-12")
    assert p.close.at["2022-11-09", "FTTUSDT"] < 2 and p.close["FTTUSDT"].last_valid_index().year == 2022
    assert p.close.loc["2022-02-26":"2022-02-28", "SOLUSDT"].notna().all()  # absent from the monthly file


@pytest.mark.data
@needs_data
def test_real_panel_is_consistent():
    p = data.load_panel(ROOT, end="2023-12-31")
    traded = p.close.notna()
    assert all(getattr(p, f).notna().equals(traded) for f in data.FIELDS)
    assert ((p.vwap <= p.high * 1.000001) & (p.vwap >= p.low * 0.999999)).equals(traded)
    assert (np.log(p.open / p.close.shift()).abs().max() < 0.06).all()  # no rescaling inside a contract
    assert not set(p.close) & set(data.EXCLUDED)
