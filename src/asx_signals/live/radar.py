"""Reversal radar: stocks already set up for the oversold-reversal BUY, but not triggered yet.

A stock is "set up" when the reversal strategy's conditions are all in place except the trigger:
  * it closed far enough below its long-term average (e.g. 25% below the 200-day) within the lookback window
  * it is still below that average
  * it was in a long-term uptrend before the fall (the "quality" check)
  * it trades enough to buy $10k comfortably

For each one the radar works out the trigger price: the close tomorrow that would put it back
above its 20-day average, which is the strategy's "turning" signal. With an SMA, that is exactly
the average of the last 19 closes; with an EMA, it is today's EMA.

The strategy only BUYs while the market filter agrees (for the live sell-off strategy, the ASX 200
below its 40-week average), so the radar also reports the market filter's state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from ..config import StrategyConfig
from ..data.bars import adjust, make_bars, to_weekly
from ..data.store import DataStore
from ..signals.indicators import moving_average
from ..signals.reversal import oversold_reversal


@dataclass
class RadarRow:
    ticker: str
    close: float
    trigger: float | None     # close above this on the next bar = reversal trigger
    gap: float | None         # trigger / close - 1
    vs_slow: float            # close vs the long-term average, e.g. -0.31
    off_high: float           # close vs the 1-year high close, e.g. -0.45
    low_vs_slow: float        # deepest point vs the long-term average within the lookback
    days_left: int            # bars until the setup expires (unless it falls that deep again)
    above_fast: bool          # already above the 20-day avg: needs a dip and reclaim to trigger
    turnover: float           # median daily $ turnover
    triggered: bool = False   # crossed back above the 20-day avg today, but the market filter blocked the BUY

    def row(self) -> dict:
        return asdict(self)


@dataclass
class Market:
    ok: bool | None           # market filter currently passes (None = strategy has no market filter)
    pct: float | None         # benchmark close vs its N-week average
    ma_weeks: int | None
    below: bool


def market_state(cfg: StrategyConfig, bench_daily: pd.DataFrame | None, as_of: pd.Timestamp) -> Market:
    mt = (cfg.filters or {}).get("market_trend")
    if mt is None:
        return Market(None, None, None, False)
    mt = dict(mt or {})
    n, below = int(mt.get("ma_weeks", 40)), bool(mt.get("below", False))
    if bench_daily is None or bench_daily.empty:
        return Market(None, None, n, below)
    d = adjust(bench_daily)
    d = d[d.index <= as_of]
    w = to_weekly(d)
    # same rule as the BUY filter: only completed weeks count (a week is labelled by its Friday, so
    # midweek the market state is still last Friday's)
    w = w[w.index <= as_of]
    ma = moving_average(w["Close"], n, "sma")
    if ma.dropna().empty:
        return Market(None, None, n, below)
    pct = float(w["Close"].iloc[-1] / ma.iloc[-1] - 1)
    return Market((pct < 0) if below else (pct > 0), pct, n, below)


def trigger_price(close: pd.Series, fast: int, ma_type: str) -> float | None:
    """Next close above which the close would be back above its fast MA."""
    c = close.dropna()
    if len(c) < fast:
        return None
    if ma_type == "ema":
        return float(moving_average(c, fast, "ema").iloc[-1])
    return float(c.iloc[-(fast - 1):].mean()) if fast > 1 else None


def radar(store: DataStore, tickers: list[str], cfg: StrategyConfig, as_of: pd.Timestamp,
          held: set[str] | frozenset = frozenset(), max_age_days: int = 7,
          market_ok: bool | None = None) -> list[RadarRow]:
    """market_ok=False keeps stocks that triggered today (the market filter blocked the BUY)."""
    if cfg.kind != "oversold_reversal":
        raise ValueError(f"{cfg.name} is not an oversold_reversal strategy")
    p = {"min_discount": 0.25, "lookback": 60, "trigger": "reclaim"}
    p.update({k: v for k, v in (cfg.reversal or {}).items() if k in p})
    rows: list[RadarRow] = []
    for t in tickers:
        if t in held:
            continue
        daily = store.load(t)
        if daily is None or daily.empty:
            continue
        bars = make_bars(daily, cfg.timeframe, as_of)
        if len(bars) < cfg.slow + 2 or (as_of - bars.index[-1]).days > max_age_days:
            continue
        sig = oversold_reversal(bars, cfg)
        last = sig.iloc[-1]
        triggered = bool(last["long_entry"])
        if not (bool(last["up_ok"]) and bool(last["liquid"])) or (triggered and market_ok is not False):
            continue  # not set up, too thin, or it triggered today (then it's a BUY, not radar)
        close = float(bars["Close"].iloc[-1])
        deep = sig["discount"] <= -float(p["min_discount"])
        last_deep = int(deep.to_numpy().nonzero()[0][-1]) if deep.any() else len(sig) - 1
        days_left = int(p["lookback"]) - (len(sig) - 1 - last_deep)
        trig = trigger_price(bars["Close"], cfg.fast, cfg.ma_type) if p["trigger"] in ("reclaim", "either") else None
        high = float(bars["Close"].iloc[-250:].max())
        rows.append(RadarRow(
            ticker=t, close=close, trigger=trig, gap=(trig / close - 1) if trig else None,
            vs_slow=float(last["discount"]), off_high=close / high - 1,
            low_vs_slow=float(sig["discount"].iloc[-int(p["lookback"]):].min()),
            days_left=max(days_left, 0), above_fast=bool(close > last["fast_ma"]),
            turnover=float(last["turnover"]), triggered=triggered))
    # closest to triggering first; stocks already above the 20-day avg (need a dip first) last
    rows.sort(key=lambda r: (not r.triggered, r.above_fast, r.gap if r.gap is not None else 9.9))
    return rows


def format_radar(cfg: StrategyConfig, rows: list[RadarRow], market: Market, bar_date: pd.Timestamp | None,
                 top: int = 15, extras: dict | None = None) -> tuple[str, str]:
    """extras = {ticker: (fundamentals score or None, 12-month yield or None)} adds Fund / Yield columns."""
    when = bar_date.strftime("%a %d %b %Y") if bar_date is not None else "n/a"
    title = f"Reversal radar: {len(rows)} stock(s) set up - {when}"
    lines = []
    if market.ok is not None:
        side = "below" if market.pct < 0 else "above"
        state = "LIVE - a trigger is a BUY" if market.ok else "PAUSED - watch only until the market sells off"
        lines.append(f"Market: ASX 200 is {abs(market.pct):.1%} {side} its {market.ma_weeks}-week avg -> reversal BUYs {state}")
    disc = (cfg.reversal or {}).get("min_discount", 0.25)
    lines.append(f"Set up = fell {disc:.0%}+ below its {cfg.slow}-day avg in the last "
                 f"{(cfg.reversal or {}).get('lookback', 60)} days, after a long uptrend. "
                 f"Trigger = a close above its {cfg.fast}-day avg.")
    if not rows:
        lines.append("\nNothing set up right now.")
        return title, "\n".join(lines)
    lines.append("")
    head = f"{'Ticker':<8}{'Close':>9}{'Trigger':>9}{'Gap':>7}{'vs ' + str(cfg.slow) + 'd':>8}{'off hi':>8}{'left':>6}"
    if extras is not None:
        head += f"{'Fund':>6}{'Yield':>7}"
    lines.append(head)
    for r in rows[:top]:
        trig = f"{r.trigger:9.3f}" if r.trigger else f"{'-':>9}"
        gap = f"{r.gap:+7.1%}" if r.gap is not None else f"{'-':>7}"
        flag = "  !" if r.triggered else "  *" if r.above_fast else ""
        ext = ""
        if extras is not None:
            fs, yld = extras.get(r.ticker, (None, None))
            ext = (f"{fs:6.0f}" if fs is not None else f"{'-':>6}") + (f"{yld:7.1%}" if yld is not None else f"{'-':>7}")
        lines.append(f"{r.ticker:<8}{r.close:9.3f}{trig}{gap}{r.vs_slow:8.0%}{r.off_high:8.0%}{r.days_left:5d}d{ext}{flag}")
    if len(rows) > top:
        lines.append(f"... and {len(rows) - top} more in the sheet (Radar tab)")
    if any(r.triggered for r in rows[:top]):
        lines.append("! turned up today, but the market filter blocked the BUY")
    if any(r.above_fast and not r.triggered for r in rows[:top]):
        lines.append("* already above its 20-day avg: it needs to dip back below, then reclaim it, to trigger")
    lines.append("Gap = rise needed from today's close. 'left' = days until the setup lapses.")
    if extras is not None:
        lines.append("Fund = fundamentals score 0-100 (- = no file yet). Yield = cash dividends, last 12 months: "
                     "payers have done far better on reversal trades.")
    return title, "\n".join(lines)
