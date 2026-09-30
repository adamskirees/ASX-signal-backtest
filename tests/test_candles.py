import numpy as np
import pandas as pd

from asx_signals.signals.candles import ALL, candle_score, detect_all


def bars(rows):
    """rows: list of (open, high, low, close), preceded by a 12-bar decline or rise set by the caller."""
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], dtype=float)
    df["Volume"] = 1e6
    df.index = pd.bdate_range("2024-01-01", periods=len(df))
    return df


def decline(n=12, start=20.0):
    return [(start - i * 0.5 + 0.1, start - i * 0.5 + 0.2, start - i * 0.5 - 0.6, start - i * 0.5 - 0.4) for i in range(n)]


def rise(n=12, start=10.0):
    return [(start + i * 0.5 - 0.1, start + i * 0.5 + 0.6, start + i * 0.5 - 0.2, start + i * 0.5 + 0.4) for i in range(n)]


def last(df, context=True):
    return detect_all(df, context=context).iloc[-1]


def test_hammer_after_decline_only():
    h = (14.0, 14.2, 12.0, 14.15)                        # tiny body at the top, long lower shadow
    assert last(bars(decline() + [h]))["hammer"]
    assert not last(bars(rise() + [h]))["hammer"]         # same candle after a rise isn't a hammer...
    assert last(bars(rise(start=10) + [(16, 16.2, 14, 16.15)]))["hanging_man"]   # ...it's a hanging man


def test_engulfing_patterns():
    bull = decline() + [(14.5, 14.6, 13.8, 13.9), (13.8, 14.9, 13.7, 14.8)]
    assert last(bars(bull))["bullish_engulfing"]
    bear = rise() + [(15.5, 16.2, 15.4, 16.1), (16.2, 16.3, 15.2, 15.3)]
    assert last(bars(bear))["bearish_engulfing"]
    assert not last(bars(bull))["bearish_engulfing"]


def test_morning_and_evening_star():
    ms = decline() + [(15.0, 15.1, 13.0, 13.1), (13.0, 13.2, 12.8, 13.05), (13.2, 14.6, 13.1, 14.5)]
    assert last(bars(ms))["morning_star"]
    es = rise() + [(15.0, 17.1, 14.9, 17.0), (17.1, 17.3, 16.9, 17.15), (17.0, 17.1, 15.4, 15.5)]
    assert last(bars(es))["evening_star"]


def test_doji_inside_outside():
    d = bars(rise() + [(15.0, 15.5, 14.5, 15.02)])
    assert last(d)["doji"]
    ib = bars(rise() + [(14, 16, 13, 15), (14.5, 15.5, 13.5, 15.2)])
    assert last(ib)["inside_bar"] and not last(ib)["outside_bar"]
    ob = bars(rise() + [(14.5, 15.5, 13.5, 15.2), (14, 16, 13, 15)])
    assert last(ob)["outside_bar"]


def test_three_soldiers_and_crows():
    ts = decline() + [(10.0, 10.9, 9.9, 10.8), (10.5, 11.6, 10.4, 11.5), (11.2, 12.3, 11.1, 12.2)]
    assert last(bars(ts))["three_white_soldiers"]
    tc = rise() + [(17.0, 17.1, 16.1, 16.2), (16.5, 16.6, 15.5, 15.6), (15.9, 16.0, 14.9, 15.0)]
    assert last(bars(tc))["three_black_crows"]


def test_patterns_are_causal_and_complete():
    rng = np.random.default_rng(0)
    c = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    o = c * (1 + rng.normal(0, 0.01, 400))
    df = pd.DataFrame({"Open": o, "Close": c, "High": np.maximum(o, c) * (1 + rng.uniform(0, 0.02, 400)),
                       "Low": np.minimum(o, c) * (1 - rng.uniform(0, 0.02, 400)), "Volume": 1e6},
                      index=pd.bdate_range("2020-01-01", periods=400))
    full = detect_all(df)
    assert set(full.columns) == set(ALL)
    for cut in (100, 250, 399):
        pd.testing.assert_frame_equal(detect_all(df.iloc[:cut]), full.iloc[:cut])
    assert candle_score(full).abs().max() >= 1
