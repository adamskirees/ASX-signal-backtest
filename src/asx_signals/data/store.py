"""Local cache of daily price history: one file per ticker under data/daily/.

`update()` only downloads what's new. If Yahoo's adjusted closes for the overlap period
no longer match what's stored (a new dividend or split has re-based history), that
ticker's full history is re-downloaded so the cache stays internally consistent.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from .yahoo import download_daily

log = logging.getLogger(__name__)

try:
    import pyarrow  # noqa: F401
    _EXT = ".parquet"
except ImportError:  # fallback keeps things working without pyarrow
    _EXT = ".pkl"

Downloader = Callable[..., dict[str, pd.DataFrame]]


class DataStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.daily_dir = self.root / "daily"
        self.daily_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, ticker: str) -> Path:
        return self.daily_dir / f"{ticker.replace('^', '_')}{_EXT}"

    def load(self, ticker: str) -> pd.DataFrame | None:
        p = self._path(ticker)
        if not p.exists():
            return None
        return pd.read_parquet(p) if _EXT == ".parquet" else pd.read_pickle(p)

    def save(self, ticker: str, df: pd.DataFrame) -> None:
        p = self._path(ticker)
        df.to_parquet(p) if _EXT == ".parquet" else df.to_pickle(p)

    def tickers(self) -> list[str]:
        return sorted(p.stem.replace("_", "^", 1) if p.stem.startswith("_") else p.stem
                      for p in self.daily_dir.glob(f"*{_EXT}"))

    def update(self, tickers: list[str], full_start: str = "2000-01-01", batch_size: int = 50,
               overlap_days: int = 10, downloader: Downloader = download_daily,
               retries: int = 2, retry_pause: float = 5.0) -> dict[str, str]:
        """Bring the cache up to date. Returns {ticker: status}."""
        status: dict[str, str] = {}
        existing = {t: self.load(t) for t in tickers}
        new = [t for t, df in existing.items() if df is None or df.empty]
        stale = [t for t, df in existing.items() if df is not None and not df.empty]

        for batch in _chunks(new, batch_size):
            got = downloader(batch, start=full_start)
            for t in batch:
                if t in got:
                    self.save(t, got[t])
                    status[t] = f"downloaded {len(got[t])} rows"
                else:
                    status[t] = "no data"

        # Yahoo sometimes wrongly reports a live stock as "possibly delisted" inside a
        # big batch; retry the misses in small batches after a pause.
        for _ in range(retries):
            missing = [t for t in new if status.get(t) == "no data"]
            if not missing:
                break
            time.sleep(retry_pause)
            for batch in _chunks(missing, 5):
                got = downloader(batch, start=full_start)
                for t in batch:
                    if t in got:
                        self.save(t, got[t])
                        status[t] = f"downloaded {len(got[t])} rows (retry)"

        # group stale tickers by last date so each batch uses one start date
        by_start: dict[str, list[str]] = {}
        for t in stale:
            start = (existing[t].index.max() - pd.Timedelta(days=overlap_days)).strftime("%Y-%m-%d")
            by_start.setdefault(start, []).append(t)

        refetch: list[str] = []
        for start, group in by_start.items():
            for batch in _chunks(group, batch_size):
                got = downloader(batch, start=start)
                for t in batch:
                    if t not in got:
                        status[t] = "no new data"
                        continue
                    old, fresh = existing[t], got[t]
                    if _adjustment_changed(old, fresh):
                        refetch.append(t)
                        continue
                    merged = pd.concat([old, fresh])
                    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                    self.save(t, merged)
                    status[t] = f"+{len(merged) - len(old)} rows"

        for batch in _chunks(refetch, batch_size):
            got = downloader(batch, start=full_start)
            for t in batch:
                if t in got:
                    self.save(t, got[t])
                    status[t] = "re-downloaded (adjustments changed)"
        return status


def _adjustment_changed(old: pd.DataFrame, fresh: pd.DataFrame, tol: float = 1e-4) -> bool:
    common = old.index.intersection(fresh.index)
    if len(common) == 0:
        return False
    a = old.loc[common, "AdjClose"] / old.loc[common, "Close"]
    b = fresh.loc[common, "AdjClose"] / fresh.loc[common, "Close"]
    return bool(((a - b).abs() / a.abs()).max() > tol)


def _chunks(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]


class CachedStore:
    """Read-only wrapper that keeps loaded tickers in memory (for many backtests over the same data)."""

    def __init__(self, store: DataStore):
        self._store, self._cache = store, {}

    def load(self, ticker: str) -> pd.DataFrame | None:
        if ticker not in self._cache:
            self._cache[ticker] = self._store.load(ticker)
        return self._cache[ticker]
