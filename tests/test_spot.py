"""Spot names and the spot table built from small archives."""
import zipfile

import numpy as np
import pytest

from cfb import archive
from cfb.spot import build_spot, load_spot, spot_name

DAY, T0 = 86_400_000, 1_640_995_200_000  # 2022-01-01


@pytest.mark.parametrize("contract, spot", [
    ("BTCUSDT", "BTCUSDT"), ("1000SHIBUSDT", "SHIBUSDT"), ("1000000MOGUSDT", "MOGUSDT"), ("1INCHUSDT", "1INCHUSDT"), ("10XUSDT", "10XUSDT"),
    ("BNXUSDT@2", "BNXUSDT"), ("1000XUSDT@2", "XUSDT"), ("LUNA2USDT", "LUNAUSDT"), ("C98USDT", "C98USDT"),
])
def test_spot_name(contract, spot):
    assert spot_name(contract) == spot


def bar(day, price, volume=5.0, unit=1):
    return [(T0 + day * DAY) * unit, price, price * 1.1, price * 0.9, price, volume, 0, volume * price * 1.05, 1, 1, price, 0]


def write(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / f"{name}.zip", "w") as z:
        z.writestr(f"{name}.csv", "\n".join(",".join(map(str, r)) for r in rows))


def test_build(tmp_path):
    raw = tmp_path / "raw" / "spot"
    write(raw / "AUSDT", "1", [archive.KLINE_COLUMNS, bar(0, 10.0), bar(1, 11.0), bar(1, 11.0), bar(2, 11.0, volume=0.0)])
    write(raw / "AUSDT", "2", [bar(20, 3.0, unit=1000), bar(21, 4.0, unit=1000)])  # microseconds; another coin after the gap
    write(raw / "BUSDT", "1", [bar(d, 2.0) for d in range(22)])
    build_spot(tmp_path)
    p = load_spot(tmp_path)
    assert list(p.close) == ["AUSDT", "AUSDT@2", "BUSDT"] and len(p.close) == 22
    np.testing.assert_array_equal(p.close["AUSDT"].iloc[:4], [10, 11, np.nan, np.nan])
    assert p.close["AUSDT@2"].dropna().tolist() == [3, 4]
    assert p.vwap["BUSDT"].iloc[0] == pytest.approx(2.1) and p.quote_volume["BUSDT"].iloc[0] == pytest.approx(10.5)
    assert (p.funding["BUSDT"] == 0).all()
    early = load_spot(tmp_path, end="2022-01-05")
    assert str(early.close.index[-1].date()) == "2022-01-05" and "AUSDT@2" not in early.close
