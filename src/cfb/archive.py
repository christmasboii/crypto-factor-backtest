"""Download daily bars and funding rates of Binance USDT perpetual futures from the official public bucket."""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import re
import ssl
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HOST = "s3-ap-northeast-1.amazonaws.com"
BUCKET = "data.binance.vision"
FIRST_MONTH, LAST_MONTH = "2020-01", "2026-11"
KINDS = {"klines": "data/futures/um/monthly/klines/{sym}/1d/", "funding": "data/futures/um/monthly/fundingRate/{sym}/"}
DAILY = "data/futures/um/daily/klines/{sym}/1d/"
KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
                 "taker_volume", "taker_quote_volume", "ignore"]  # fmt: skip
FUNDING_COLUMNS = ["calc_time", "interval_hours", "rate"]

_local = threading.local()


def connection() -> http.client.HTTPSConnection:
    """One keep-alive connection per thread, through HTTPS_PROXY when it is set."""
    if getattr(_local, "conn", None) is None:
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        context = ssl.create_default_context()
        if proxy:
            p = urllib.parse.urlparse(proxy)
            _local.conn = http.client.HTTPSConnection(p.hostname, p.port, timeout=60, context=context)
            _local.conn.set_tunnel(HOST, 443)
        else:
            _local.conn = http.client.HTTPSConnection(HOST, timeout=60, context=context)
    return _local.conn


def fetch(key: str = "", query: dict | None = None, tries: int = 6) -> bytes:
    """GET one object (or a listing when `query` is given), with retries."""
    path = f"/{BUCKET}/{urllib.parse.quote(key)}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
    for attempt in range(tries):
        try:
            conn = connection()
            conn.request("GET", path)
            response = conn.getresponse()
            body = response.read()
            if response.status == 200:
                return body
            error: Exception = OSError(f"HTTP {response.status} for {key or query}")
            if response.status == 404:
                raise FileNotFoundError(key)
        except FileNotFoundError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            error, _local.conn = exc, None
        time.sleep(0.5 * 2**attempt)
    raise error


def list_bucket(prefix: str, delimiter: str = "/") -> list[str]:
    """All keys (and sub-folders, ending in "/") directly under a prefix."""
    found: list[str] = []
    marker = ""
    while True:
        query = {"prefix": prefix, "marker": marker, "delimiter": delimiter}
        root = ET.fromstring(fetch(query=query))
        ns = root.tag.split("}")[0] + "}"
        page = [e.text for path in (f"{ns}Contents/{ns}Key", f"{ns}CommonPrefixes/{ns}Prefix") for e in root.findall(path)]
        found += page
        if root.findtext(f"{ns}IsTruncated") != "true":
            return found
        marker = max(page, key=lambda k: k.encode())


def is_perpetual(folder: str) -> bool:
    """USDT perpetuals, including old contracts that were archived with a SETTLED suffix; no dated futures."""
    return re.fullmatch(r"[^_]+USDT(_?SETTLED)*", folder) is not None


def _download_one(key: str, folder: Path) -> bool:
    """Fetch a zip and its checksum. The checksum is written last, so its presence means the zip was verified."""
    name = key.rsplit("/", 1)[1]
    target, mark = folder / name, folder / f"{name}.CHECKSUM"
    if target.exists() and mark.exists():
        return False
    checksum = fetch(key + ".CHECKSUM")
    for _ in range(3):
        body = fetch(key)
        if hashlib.sha256(body).hexdigest() == checksum.split()[0].decode():
            break
    else:
        raise ValueError(f"checksum mismatch: {key}")
    folder.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    mark.write_bytes(checksum)
    return True


def read_zip(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read one archive. Files before 2022 have no header row; timestamps may be in milli- or microseconds."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, names=columns, skiprows=0 if raw[:1].isdigit() else 1)
    stamp = df[columns[0]]
    df["time"] = pd.to_datetime(stamp.where(stamp < 10**14, stamp // 1000), unit="ms").astype("datetime64[ms]")
    return df


def read_folder(folder: Path, columns: list[str]) -> pd.DataFrame:
    parts = [read_zip(f, columns) for f in sorted(folder.glob("*.zip"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*columns, "time"])


def _missing_days(sym: str, raw: Path) -> list[str]:
    """Days absent from the monthly files that exist as daily files (some monthly archives are incomplete)."""
    have = set(read_folder(raw / "klines" / sym, KLINE_COLUMNS)["time"].astype(str).str[:10])
    keys = [k for k in list_bucket(DAILY.format(sym=sym)) if k.endswith(".zip")]
    return [k for k in keys if FIRST_MONTH <= k[-14:-7] <= LAST_MONTH and k[-14:-4] not in have]


def download(root: str | Path = "data", workers: int = 32) -> dict:
    """Mirror the monthly files of every USDT perpetual, delisted ones included, to root/raw. Resumable."""
    raw = Path(root) / "raw"
    folders = [p.split("/")[-2] for p in list_bucket(KINDS["klines"].split("{")[0])]
    symbols = [s for s in folders if is_perpetual(s)]
    jobs = [(kind, s) for kind in KINDS for s in symbols]
    with ThreadPoolExecutor(workers) as pool:
        listings = pool.map(lambda job: list_bucket(KINDS[job[0]].format(sym=job[1])), jobs)
        files = [
            (key, raw / kind / sym)
            for (kind, sym), keys in zip(jobs, listings)
            for key in keys
            if key.endswith(".zip") and FIRST_MONTH <= key[-11:-4] <= LAST_MONTH
        ]
        new = sum(pool.map(lambda f: _download_one(*f), files))
        gaps = pool.map(lambda s: _missing_days(s, raw), symbols)
        extra = [(key, raw / "klines" / sym) for sym, keys in zip(symbols, gaps) for key in keys]
        new += sum(pool.map(lambda f: _download_one(*f), extra))
    return {"symbols": len(symbols), "monthly_files": len(files), "daily_files_added": len(extra), "downloaded": new}
