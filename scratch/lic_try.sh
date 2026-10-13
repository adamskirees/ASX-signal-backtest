#!/bin/bash
python - > all.txt 2>&1 <<'PY'
import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.data.bars import make_bars
from asx_signals.signals.indicators import moving_average
st = DataStore("data")
for t in ["REA.AX", "DHG.AX", "^AXJO", "STW.AX"]:
    d = st.load(t)
    if d is None: print(t, "none"); continue
    b = make_bars(d, "daily", pd.Timestamp("2026-10-13"))
    c = b["Close"]
    e20, e50, s200 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema"), moving_average(c, 200, "sma")
    w = make_bars(d, "weekly", pd.Timestamp("2026-10-13"))["Close"]
    w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    hi = c.iloc[-250:].max(); hid = c.iloc[-250:].idxmax()
    print(f"== {t}: close {c.iloc[-1]:.2f} on {c.index[-1].date()}")
    print(f"   20d EMA {e20.iloc[-1]:.2f}  50d EMA {e50.iloc[-1]:.2f}  200d SMA {s200.iloc[-1]:.2f}  vs 200d {c.iloc[-1]/s200.iloc[-1]-1:+.1%}")
    print(f"   weekly 10 {w10.iloc[-1]:.2f}  40 {w40.iloc[-1]:.2f}  ({'up' if w10.iloc[-1] > w40.iloc[-1] else 'DOWN'}); 40w slope 4w {w40.iloc[-1]/w40.iloc[-5]-1:+.1%}")
    print(f"   1y high {hi:.2f} on {hid.date()} ({c.iloc[-1]/hi-1:+.1%});  returns 1m {c.iloc[-1]/c.iloc[-22]-1:+.1%}  3m {c.iloc[-1]/c.iloc[-64]-1:+.1%}  6m {c.iloc[-1]/c.iloc[-127]-1:+.1%}  1y {c.iloc[-1]/c.iloc[-253]-1:+.1%}")
    m = c.resample("ME").last().iloc[-8:]
    print("   month-ends:", ", ".join(f"{i:%b} {v:.1f}" for i, v in m.items()))
PY
