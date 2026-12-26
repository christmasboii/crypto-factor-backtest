"""Turn the downloaded archives into clean daily panels, and pick the tradable universe."""

from __future__ import annotations

import dataclasses
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cfb.archive import FUNDING_COLUMNS, KLINE_COLUMNS, download, read_folder
from cfb.excluded import EXCLUDED

__all__ = ["EXCLUDED", "Panel", "build", "download", "load_panel", "quality_report", "universe"]

FIELDS = ["open", "high", "low", "close", "vwap", "quote_volume", "funding"]
RELIST_GAP = 5  # days without trading after which a contract had been settled and a new one was opened


@dataclasses.dataclass(frozen=True)
class Panel:
    """Wide daily tables, one column per contract. NaN where the contract did not trade."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    vwap: pd.DataFrame
    quote_volume: pd.DataFrame
    funding: pd.DataFrame

    def slice(self, end=None, start=None) -> Panel:
        """Rows from start to end, both included."""
        return Panel(**{f: getattr(self, f).loc[start:end] for f in FIELDS})


def clean_klines(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per traded day with a repaired VWAP, and counts of what was changed."""
    df = raw.rename(columns={"time": "date"})
    df["date"] = df["date"].dt.normalize()
    traded = df[df["volume"] > 0]  # after settlement the exchange keeps writing bars with a frozen price and no volume
    unique = traded.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    log = {"frozen_bars": len(df) - len(traded), "duplicate_rows": len(traded) - len(unique)}

    def inside(price: pd.Series) -> pd.Series:
        return price.between(unique["low"] * (1 - 1e-6), unique["high"] * (1 + 1e-6))

    vwap = unique["quote_volume"] / unique["volume"]
    taker = unique["taker_quote_volume"] / unique["taker_volume"].where(unique["taker_volume"] > 0)
    typical = unique[["high", "low", "close"]].mean(axis=1)
    log["vwap_outside_range"] = [str(d.date()) for d in unique["date"][~inside(vwap)]]
    unique["vwap"] = vwap.where(inside(vwap), taker.where(inside(taker), typical))
    return unique[["date", "open", "high", "low", "close", "vwap", "quote_volume"]], log


def daily_funding(raw: pd.DataFrame) -> pd.Series:
    """Sum of the rates paid each day. A stamp at 00:00 belongs to the day that has just ended."""
    # Two stamps in the same hour are not duplicates: the second one is a dividend adjustment of a stock contract.
    raw = raw.drop_duplicates("calc_time")
    day = (raw["time"].dt.round("h") - pd.Timedelta(hours=1)).dt.normalize()
    return raw["rate"].astype(float).groupby(day).sum()


def split_relisted(df: pd.DataFrame, sym: str) -> pd.Series:
    """Column name per row: SYM, then SYM@2, ... for contracts opened after the previous one was settled.

    Positions do not survive settlement, and the new contract may be another asset or another unit (BNX was
    redenominated 1:100, LIT and PUMP were reused by other coins, ANT, MDT and NU by stocks).
    """
    number = (df["date"].diff().dt.days > RELIST_GAP).cumsum() + 1
    return number.map(lambda n: sym if n == 1 else f"{sym}@{n}")


def _base(folder: str) -> str:
    return re.sub(r"(_?SETTLED)+$", "", folder)


def _build_symbol(args: tuple[Path, str]) -> tuple[pd.DataFrame, dict]:
    raw, sym = args
    # An old contract archived as e.g. BNXUSDTSETTLED is the earlier life of BNXUSDT; overlapping days are identical.
    folders = sorted(f for f in (raw / "klines").glob(f"{sym}*") if _base(f.name) == sym)
    main, *older = [read_folder(f, KLINE_COLUMNS) for f in folders]
    older = [d[~d["time"].isin(main["time"][main["volume"] > 0])] for d in older]
    df, log = clean_klines(pd.concat([main, *older], ignore_index=True))
    rates = daily_funding(read_folder(raw / "funding" / sym, FUNDING_COLUMNS).astype({"time": "datetime64[ms]"}))
    funding = df["date"].map(rates)
    log["no_funding"] = int(funding.isna().sum())
    df["funding"] = funding.fillna(0.0)
    df["symbol"] = split_relisted(df, sym)
    return df, {"symbol": sym, **log}


def build(root: str | Path = "data") -> None:
    """Parse all archives into root/panel.parquet (long format), with a log of repairs in root/build_log.json."""
    root = Path(root)
    symbols = sorted({_base(f.name) for f in (root / "raw" / "klines").iterdir()})
    with ProcessPoolExecutor() as pool:
        frames, logs = zip(*pool.map(_build_symbol, [(root / "raw", s) for s in symbols], chunksize=8))
    _write_atomic(root / "build_log.json", lambda p: p.write_text(json.dumps(logs, indent=1, ensure_ascii=False)))
    _write_atomic(root / "panel.parquet", pd.concat(frames, ignore_index=True).to_parquet)


def _write_atomic(path: Path, write) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(temporary)
    os.replace(temporary, path)


def to_panel(long: pd.DataFrame) -> Panel:
    """Pivot rows (date, symbol, fields) into wide tables on a gapless daily index."""
    days = pd.date_range(long["date"].min(), long["date"].max(), freq="D", name="date")
    wide = long.pivot(index="date", columns="symbol", values=FIELDS).reindex(days)
    return Panel(**{f: wide[f].sort_index(axis=1).astype(float) for f in FIELDS})


def load_panel(root: str | Path = "data", start=None, end=None, include_excluded: bool = False) -> Panel:
    """Clean panel between two dates (included), without the EXCLUDED contracts unless asked for."""
    cache = Path(root) / "panel.parquet"
    if not cache.exists():
        build(root)
    long = pd.read_parquet(cache)
    keep = long["date"].between(pd.Timestamp(start or "1970"), pd.Timestamp(end or "2200"))
    if not include_excluded:
        keep &= ~long["symbol"].isin(EXCLUDED)
    return to_panel(long[keep])


def universe(panel: Panel, n: int = 50, min_history: int = 90, adv_window: int = 30) -> pd.DataFrame:
    """The n contracts with the largest trailing median quote volume, using only rows up to each day."""
    traded = panel.close.notna()
    volume = panel.quote_volume.rolling(adv_window, min_periods=1).median()
    eligible = traded & (traded.cumsum() >= min_history) & ~traded.columns.isin(EXCLUDED)
    return volume.where(eligible).rank(axis=1, ascending=False, method="first") <= n


def quality_report(panel: Panel, root: str | Path = "data") -> dict:
    """Facts about the dataset for results/data_quality.json. `panel` should include the excluded contracts."""
    logs = json.loads((Path(root) / "build_log.json").read_text())
    traded = panel.close.notna()
    first, last = traded.idxmax(), traded[::-1].idxmax()
    span = (last - first).dt.days + 1
    names = traded.columns
    relisted = {}
    for new in names[names.str.contains("@")]:
        base, number = new.split("@")
        old = base if number == "2" else f"{base}@{int(number) - 1}"
        relisted[new] = {
            "previous_end": str(last[old].date()), "start": str(first[new].date()),
            "previous_close": float(panel.close.at[last[old], old]), "first_open": float(panel.open.at[first[new], new]),
            "excluded": EXCLUDED.get(new),
        }  # fmt: skip
    crypto = ~names.isin(EXCLUDED)
    stopped = last < traded.index[-1]
    move = np.log(panel.close).diff()
    open_jump = np.log(panel.open / panel.close.shift()).abs()
    outside = (panel.vwap > panel.high * (1 + 1e-6)) | (panel.vwap < panel.low * (1 - 1e-6))
    reasons = pd.Series(EXCLUDED).reindex(names[~crypto]).value_counts()
    return {
        "first_day": str(traded.index[0].date()), "last_day": str(traded.index[-1].date()),
        "symbols": len(logs), "contracts_after_splitting_relisted": len(names),
        "crypto_contracts": int(crypto.sum()), "crypto_contracts_that_stopped_trading": int((stopped & crypto).sum()),
        "excluded_contracts": {k: int(v) for k, v in reasons.items()},
        "crypto_traded_by_year_end": {
            str(y): int(g.loc[:, crypto].iloc[-1].sum()) for y, g in traded.groupby(traded.index.year)},
        "contract_days": int(traded.to_numpy().sum()), "missing_days_inside_a_contract": int((span - traded.sum()).sum()),
        "days_filled_from_daily_files": len(list((Path(root) / "raw" / "klines").glob("*/*-1d-????-??-??.zip"))),
        "relisted": relisted,
        "frozen_bars_removed": sum(x["frozen_bars"] for x in logs), "duplicate_rows": sum(x["duplicate_rows"] for x in logs),
        "vwap_outside_range_repaired": {x["symbol"]: x["vwap_outside_range"] for x in logs if x["vwap_outside_range"]},
        "vwap_outside_range_left": int(outside.to_numpy().sum()),
        "traded_days_without_funding": {x["symbol"]: x["no_funding"] for x in logs if x["no_funding"]},
        "overnight_open_jumps_above_5pct": int((open_jump > 0.05).to_numpy().sum()),
        "crypto_daily_moves_above_factor_5": {
            f"{s} {d.date()}": round(float(v), 2) for (d, s), v in move.loc[:, crypto].stack().items() if abs(v) > np.log(5)},
    }  # fmt: skip
