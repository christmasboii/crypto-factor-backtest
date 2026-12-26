"""Quoted half-spreads measured from order book data, and a simple rule that extends them to every contract and day."""

from __future__ import annotations

import hashlib
import tempfile
import urllib.parse
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cfb.archive import BUCKET, connection, fetch
from cfb.data import Panel, universe

BOOK = "data/futures/um/daily/bookTicker/{sym}/{sym}-bookTicker-{day}.zip"
FIRST_DAY, LAST_DAY = "2023-05-16", "2023-12-31"  # the archive starts in May 2023; the test period is not touched
MAX_BYTES = 400_000_000
PRICE_UNIT = 1e-8

# Fit of log(half-spread) on log(30-day median volume in USDT) over results/spread_sample.csv. The fit is loose (R squared
# 0.33) because almost every contract in the sample quotes exactly one tick wide, so the rule also never goes below half a tick.
INTERCEPT, SLOPE = 10.345, -0.5638
FLOOR_BPS, CAP_BPS = 0.2, 100.0
# Order book data starts in 2023. Earlier markets were thinner; these multipliers are a judgement, not a measurement.
EARLY_YEARS = {2020: 2.0, 2021: 1.5, 2022: 1.25}


def tick_bps(panel: Panel, window: int = 10) -> pd.DataFrame:
    """Price step relative to the close: the greatest common divisor of all prices of the last `window` days."""
    daily = np.zeros(panel.close.shape, dtype=np.int64)  # gcd(x, 0) = x, so 0 stands for "no price"
    for prices in (panel.open, panel.high, panel.low, panel.close):
        daily = np.gcd(daily, np.rint(prices.fillna(0.0).to_numpy() / PRICE_UNIT).astype(np.int64))
    step = daily.copy()
    for lag in range(1, window):
        step[lag:] = np.gcd(step[lag:], daily[:-lag])
    return step * PRICE_UNIT / panel.close * 1e4


def half_spread(panel: Panel) -> pd.DataFrame:
    """Estimated half-spread in basis points for each day, using rows up to that day. NaN before the first trade."""
    volume = panel.quote_volume.rolling(30, min_periods=1).median()
    rule = np.exp(INTERCEPT + SLOPE * np.log(volume.clip(lower=1.0)))
    rule = np.fmax(rule, tick_bps(panel) / 2).clip(FLOOR_BPS, CAP_BPS)
    early = pd.Series(rule.index.year, index=rule.index).map(EARLY_YEARS).fillna(1.0)
    return rule.mul(early, axis=0).ffill()


def choose_sample(panel: Panel, n: int = 40, seed: int = 0) -> pd.DataFrame:
    """Contract-days spread evenly over volume ranks 1 to 60, on random days of the development period."""
    volume = panel.quote_volume.rolling(30, min_periods=1).median().where(universe(panel, n=60))
    days = np.random.default_rng(seed).choice(pd.date_range(FIRST_DAY, LAST_DAY), n, replace=False)
    rows = []
    for rank, day in zip(np.linspace(1, 60, n).round().astype(int), days):
        ordered = volume.loc[day].dropna().sort_values(ascending=False)
        sym = ordered.index[rank - 1]
        rows.append((sym, pd.Timestamp(day).date().isoformat(), rank, ordered.iloc[rank - 1]))
    return pd.DataFrame(rows, columns=["symbol", "date", "volume_rank", "median_volume_30d"])


def weighted_median(weights: Counter) -> float:
    values = np.array(sorted(weights))
    cumulative = np.cumsum([weights[v] for v in values])
    return float(values[np.searchsorted(cumulative, cumulative[-1] / 2)])


def measure_quotes(chunks) -> tuple[float, float]:
    """(tick size, time-weighted median half-spread), both in bps, from chunks of (bid, ask, time in ms)."""
    weights: Counter = Counter()
    tick, mid, last = 0, np.nan, None
    for chunk in chunks:
        if last is not None:
            chunk = np.vstack([last, chunk])
        last = chunk[-1:]
        bid, ask, time = chunk.T
        ticks = np.rint(np.concatenate([bid, ask]) / PRICE_UNIT).astype(np.int64)
        tick = int(np.gcd(tick, np.gcd.reduce(ticks)))
        mid = np.median((bid + ask) / 2)
        spread = np.round((ask - bid) / (ask + bid) * 1e4, 4)  # half-spread over mid
        alive = np.clip(np.diff(time), 0, None)  # each quote stands until the next one
        valid = (bid[:-1] > 0) & (ask[:-1] > bid[:-1]) & (alive > 0)
        for value, weight in pd.Series(alive[valid]).groupby(spread[:-1][valid]).sum().items():
            weights[value] += weight
    return tick * PRICE_UNIT / mid * 1e4, weighted_median(weights)


def _stream(key: str, target: Path) -> bool:
    """Download to disk in pieces and check the SHA-256. False when the file is larger than MAX_BYTES."""
    conn = connection()
    conn.request("GET", f"/{BUCKET}/{urllib.parse.quote(key)}")
    response = conn.getresponse()
    if response.status != 200:
        response.read()
        raise FileNotFoundError(f"HTTP {response.status} for {key}")
    if int(response.headers["Content-Length"]) > MAX_BYTES:
        conn.close()
        return False
    digest = hashlib.sha256()
    with target.open("wb") as out:
        while piece := response.read(1 << 20):
            digest.update(piece)
            out.write(piece)
    if digest.hexdigest() != fetch(key + ".CHECKSUM").split()[0].decode():
        raise ValueError(f"checksum mismatch: {key}")
    return True


def measure(job: tuple[str, str]) -> tuple[float, float]:
    sym, day = job
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "book.zip"
        if not _stream(BOOK.format(sym=sym.split("@")[0], day=day), path):
            return np.nan, np.nan
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            columns = ["best_bid_price", "best_ask_price", "transaction_time"]
            reader = pd.read_csv(f, usecols=columns, chunksize=2_000_000)
            return measure_quotes(chunk[columns].to_numpy(float) for chunk in reader)


def sample_spreads(panel: Panel, output: str | Path = "results/spread_sample.csv", workers: int = 4) -> pd.DataFrame:
    """Measure the sample and save it. Raw files are deleted after use."""
    sample = choose_sample(panel)
    with ProcessPoolExecutor(workers) as pool:
        measured = list(pool.map(measure, zip(sample["symbol"], sample["date"])))
    sample[["tick_bps", "half_spread_bps"]] = np.round(measured, 4)
    sample["median_volume_30d"] = sample["median_volume_30d"].round()
    sample.to_csv(output, index=False)
    return sample


def fit_rule(sample: pd.DataFrame) -> tuple[float, float, float]:
    """Least squares of log half-spread on log volume: (intercept, slope, R squared)."""
    done = sample.dropna()
    x, y = np.log(done["median_volume_30d"]), np.log(done["half_spread_bps"])
    slope, intercept = np.polyfit(x, y, 1)
    return float(intercept), float(slope), float(np.corrcoef(x, y)[0, 1] ** 2)
