"""The latest fundamental scores, for the daily alerts, the radar and the Sheet.

The fundamentals workflow writes analysis/fundamental_scores.csv on the backtest-results branch; the
daily scan copies it to live/fundamental_scores.csv. Missing file = no fundamentals shown.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_PATH = "live/fundamental_scores.csv"
LEGEND = ("fund = fundamentals score 0-100 vs the other scored stocks (Q quality, G growth, S safety, "
          "V value; F = Piotroski health checks out of 9)")


@dataclass
class FundInfo:
    total: float
    quality: float | None
    growth: float | None
    safety: float | None
    value: float | None
    fscore: float | None
    stale: bool
    fy_end: pd.Timestamp | None

    def detail(self) -> str:
        parts = [f"{k}{v:.0f}" for k, v in (("Q", self.quality), ("G", self.growth), ("S", self.safety),
                                               ("V", self.value)) if v is not None and v == v]
        if self.fscore is not None and self.fscore == self.fscore:
            parts.append(f"F{self.fscore:.0f}/9")
        return " ".join(parts)

    def short(self) -> str:
        """e.g. 'fund 33/100 (Q49 G27 S22 V33 F4/9)'"""
        s = f"fund {self.total:.0f}/100"
        d = self.detail()
        if d:
            s += f" ({d})"
        if self.stale:
            s += " - results overdue, update the download"
        return s


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def load(path: Path | str | None = None) -> dict[str, FundInfo]:
    p = Path(path or DEFAULT_PATH)
    if not p.exists() or p.stat().st_size == 0:
        return {}
    try:
        df = pd.read_csv(p)
    except Exception:  # noqa: BLE001 - a bad file must never stop the scan
        return {}
    out = {}
    for r in df.to_dict("records"):
        total = _f(r.get("total"))
        if total is None:
            continue
        stale = str(r.get("stale", "")).strip().lower() in ("true", "1")
        fy = pd.to_datetime(r.get("fy_end"), errors="coerce")
        out[str(r["ticker"])] = FundInfo(total, _f(r.get("quality")), _f(r.get("growth")), _f(r.get("safety")),
                                         _f(r.get("value")), _f(r.get("fscore")), stale,
                                         None if pd.isna(fy) else fy)
    return out


def short(fund: dict[str, FundInfo] | None, ticker: str) -> str:
    if not fund:
        return ""
    f = fund.get(ticker)
    return f.short() if f else "fund: no file yet"
