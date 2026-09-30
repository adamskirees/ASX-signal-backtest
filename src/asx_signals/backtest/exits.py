"""Price-based exits that depend on the trade itself (so they live in the simulators, not the signals).

Checked on each bar's close while a long position is open; if hit, the position is sold at the
next bar's open (same as signal exits, so there is no look-ahead):

    stop_loss_pct       close has fallen this far below the entry price, e.g. 0.15 = -15%
    trailing_stop_pct   close has fallen this far below the highest close since entry
    max_hold_bars       position has been held this many bars
"""
from __future__ import annotations


def risk_exit(close: float, entry_px: float, peak_close: float, bars_held: int, rules: dict) -> str | None:
    sl = rules.get("stop_loss_pct") or 0
    ts = rules.get("trailing_stop_pct") or 0
    mh = rules.get("max_hold_bars") or 0
    if sl and close <= entry_px * (1 - sl):
        return "stop loss"
    if ts and close <= peak_close * (1 - ts):
        return "trailing stop"
    if mh and bars_held >= mh:
        return "time limit"
    return None
