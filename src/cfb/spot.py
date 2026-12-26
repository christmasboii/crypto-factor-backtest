"""Spot prices for the coins behind the perpetual futures: same archive, same cleaning."""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .archive import FIRST_MONTH, KLINE_COLUMNS, LAST_MONTH, _download_one, list_bucket, read_folder
from .data import FIELDS, Panel, _write_atomic, clean_klines, split_relisted, to_panel

MONTHLY, DAILY = "data/spot/monthly/klines/{sym}/1d/", "data/spot/daily/klines/{sym}/1d/"
RENAMED = {"LUNA2USDT": "LUNAUSDT", "RAYSOLUSDT": "RAYUSDT", "DODOXUSDT": "DODOUSDT"}  # contract name -> spot name
KEEP_PREFIX = {"1000SATSUSDT", "1000CATUSDT", "1000CHEEMSUSDT"}  # sold in thousands on spot too


def spot_name(contract: str) -> str:
    """1000SHIBUSDT -> SHIBUSDT. The multiplier does not matter, because positions are sized in dollars."""
    base = contract.split("@")[0]
    if base in KEEP_PREFIX:
        return base
    return RENAMED.get(base) or re.sub(r"^1(000)+(?=[A-Z])", "", base)


def download_spot(contracts: list[str], root: str | Path = "data", workers: int = 32) -> dict:
    folder = Path(root) / "raw" / "spot"
    listed = {p.split("/")[-2] for p in list_bucket(MONTHLY.split("{")[0])}
    symbols = sorted({spot_name(c) for c in contracts} & listed)
    with ThreadPoolExecutor(workers) as pool:
        listings = pool.map(lambda s: list_bucket(MONTHLY.format(sym=s)), symbols)
        files = [(k, folder / s) for s, keys in zip(symbols, listings) for k in keys
                 if k.endswith(".zip") and FIRST_MONTH <= k[-11:-4] <= LAST_MONTH]
        new = sum(pool.map(lambda f: _download_one(*f), files))

        def gaps(sym: str) -> list[tuple[str, Path]]:
            have = set(read_folder(folder / sym, KLINE_COLUMNS)["time"].astype(str).str[:10])
            return [(k, folder / sym) for k in list_bucket(DAILY.format(sym=sym))
                    if k.endswith(".zip") and FIRST_MONTH <= k[-14:-7] <= LAST_MONTH and k[-14:-4] not in have]

        extra = [f for found in pool.map(gaps, symbols) for f in found]
        new += sum(pool.map(lambda f: _download_one(*f), extra))
    return {"symbols": len(symbols), "monthly_files": len(files), "daily_files_added": len(extra), "downloaded": new}


def _build_one(folder: Path) -> pd.DataFrame:
    df, _ = clean_klines(read_folder(folder, KLINE_COLUMNS))
    df["funding"] = 0.0
    df["symbol"] = split_relisted(df, folder.name)
    return df


def build_spot(root: str | Path = "data") -> None:
    root = Path(root)
    with ProcessPoolExecutor() as pool:
        frames = list(pool.map(_build_one, sorted((root / "raw" / "spot").iterdir()), chunksize=8))
    _write_atomic(root / "spot.parquet", pd.concat(frames, ignore_index=True).to_parquet)


def load_spot(root: str | Path = "data", end=None) -> Panel:
    long = pd.read_parquet(Path(root) / "spot.parquet")
    return to_panel(long[long["date"] <= pd.Timestamp(end or "2200")])
