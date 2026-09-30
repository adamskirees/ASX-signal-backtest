"""Candlestick pattern library.

Every pattern is a True/False Series that uses only the current bar and the bars before it
(never later ones), so it can be used as a signal on the bar's close. Works on daily or weekly bars.

Shape only: "bullish" patterns are defined by their candles. Most traders only trust them
after a decline (and bearish ones after a rise), so `detect_all(context=True)` also requires
the prior `trend_bars` return to be down (bullish) or up (bearish).

Definitions (body = |close - open|, range = high - low):
  doji                 body <= 10% of range
  hammer               small body in the top third, lower shadow >= 2x body, tiny upper shadow
  inverted_hammer      small body in the bottom third, upper shadow >= 2x body, tiny lower shadow
  shooting_star        inverted-hammer shape (bearish when it comes after a rise)
  hanging_man          hammer shape (bearish when it comes after a rise)
  bullish_engulfing    red bar, then a green bar whose body covers the red body
  bearish_engulfing    green bar, then a red bar whose body covers the green body
  bullish_harami       big red bar, then a small green body inside it
  bearish_harami       big green bar, then a small red body inside it
  piercing_line        red bar, then a green bar opening below its low and closing above its midpoint
  dark_cloud_cover     green bar, then a red bar opening above its high and closing below its midpoint
  morning_star         big red, small-bodied bar, big green closing above the first bar's midpoint
  evening_star         big green, small-bodied bar, big red closing below the first bar's midpoint
  three_white_soldiers three green bars, each closing higher, each opening inside the prior body
  three_black_crows    three red bars, each closing lower, each opening inside the prior body
  inside_bar           high/low inside the previous bar's high/low
  outside_bar          high above and low below the previous bar's
"""
from __future__ import annotations

import pandas as pd

BULLISH = ["hammer", "inverted_hammer", "bullish_engulfing", "bullish_harami", "piercing_line",
           "morning_star", "three_white_soldiers"]
BEARISH = ["shooting_star", "hanging_man", "bearish_engulfing", "bearish_harami", "dark_cloud_cover",
           "evening_star", "three_black_crows"]
NEUTRAL = ["doji", "inside_bar", "outside_bar"]
ALL = BULLISH + BEARISH + NEUTRAL


def _parts(b: pd.DataFrame):
    o, h, l, c = b["Open"], b["High"], b["Low"], b["Close"]
    body = (c - o).abs()
    rng = (h - l).where(h > l)
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    return o, h, l, c, body, rng, upper, lower


def detect_all(bars: pd.DataFrame, context: bool = True, trend_bars: int = 10,
               big_body: float = 0.6) -> pd.DataFrame:
    """One boolean column per pattern. `big_body` = body/range ratio that counts as a 'big' candle."""
    o, h, l, c, body, rng, upper, lower = _parts(bars)
    green, red = c > o, c < o
    small = body <= 0.3 * rng
    big = body >= big_body * rng
    o1, h1, l1, c1, body1, rng1 = o.shift(1), h.shift(1), l.shift(1), c.shift(1), body.shift(1), rng.shift(1)
    green1, red1 = c1 > o1, c1 < o1
    mid1 = (o1 + c1) / 2
    top1, bot1 = pd.concat([o1, c1], axis=1).max(axis=1), pd.concat([o1, c1], axis=1).min(axis=1)

    hammer_shape = small & (lower >= 2 * body) & (upper <= 0.25 * rng) & (body > 0)
    inv_shape = small & (upper >= 2 * body) & (lower <= 0.25 * rng) & (body > 0)

    p = pd.DataFrame(index=bars.index)
    p["doji"] = body <= 0.1 * rng
    p["hammer"] = hammer_shape
    p["hanging_man"] = hammer_shape
    p["inverted_hammer"] = inv_shape
    p["shooting_star"] = inv_shape
    p["bullish_engulfing"] = red1 & green & (o <= c1) & (c >= o1) & (body > body1)
    p["bearish_engulfing"] = green1 & red & (o >= c1) & (c <= o1) & (body > body1)
    p["bullish_harami"] = red1 & (body1 >= big_body * rng1) & green & (o > bot1) & (c < top1) & (body < 0.5 * body1)
    p["bearish_harami"] = green1 & (body1 >= big_body * rng1) & red & (o < top1) & (c > bot1) & (body < 0.5 * body1)
    p["piercing_line"] = red1 & green & (o < l1) & (c > mid1) & (c < o1)
    p["dark_cloud_cover"] = green1 & red & (o > h1) & (c < mid1) & (c > o1)

    o2, c2, body2, rng2 = o.shift(2), c.shift(2), body.shift(2), rng.shift(2)
    mid2 = (o2 + c2) / 2
    small1 = body1 <= 0.3 * rng1
    p["morning_star"] = (c2 < o2) & (body2 >= big_body * rng2) & small1 & green & big & (c > mid2)
    p["evening_star"] = (c2 > o2) & (body2 >= big_body * rng2) & small1 & red & big & (c < mid2)

    g = green & green1 & (c.shift(2) > o.shift(2))
    r = red & red1 & (c.shift(2) < o.shift(2))
    p["three_white_soldiers"] = (g & (c > c1) & (c1 > c2) & (o > o1) & (o < c1) & (o1 > o2) & (o1 < c2))
    p["three_black_crows"] = (r & (c < c1) & (c1 < c2) & (o < o1) & (o > c1) & (o1 < o2) & (o1 > c2))
    p["inside_bar"] = (h < h1) & (l > l1)
    p["outside_bar"] = (h > h1) & (l < l1)
    p = p.fillna(False).astype(bool)

    if context:
        prior = c.shift(1) / c.shift(1 + trend_bars) - 1   # trend BEFORE the pattern's last bar
        # 3-bar patterns: measure the trend before the first bar of the pattern
        prior3 = c.shift(3) / c.shift(3 + trend_bars) - 1
        down, up = prior < 0, prior > 0
        down3, up3 = prior3 < 0, prior3 > 0
        for name in ["hammer", "inverted_hammer", "bullish_engulfing", "bullish_harami", "piercing_line"]:
            p[name] &= down.fillna(False)
        for name in ["hanging_man", "shooting_star", "bearish_engulfing", "bearish_harami", "dark_cloud_cover"]:
            p[name] &= up.fillna(False)
        p["morning_star"] &= down3.fillna(False)
        p["three_white_soldiers"] &= down3.fillna(False)
        p["evening_star"] &= up3.fillna(False)
        p["three_black_crows"] &= up3.fillna(False)
    return p


def candle_score(patterns: pd.DataFrame) -> pd.Series:
    """Bullish patterns firing minus bearish patterns firing on each bar."""
    return patterns[[c for c in BULLISH if c in patterns]].sum(axis=1) - \
        patterns[[c for c in BEARISH if c in patterns]].sum(axis=1)
