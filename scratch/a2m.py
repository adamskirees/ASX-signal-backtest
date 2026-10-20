import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average
st = DataStore("data")
for t in ("A2M.AX", "JBH.AX"):
    d = adjust(st.load(t)); c = d.Close
    e20, e50, s200 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema"), moving_average(c, 200, "sma")
    w = to_weekly(d).Close; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    print(t, "close", round(c.iloc[-1], 3), "e20", round(e20.iloc[-1], 3), "e50", round(e50.iloc[-1], 3), "s200", round(s200.iloc[-1], 3))
    print("  weekly close/10/40 last 6:"); print(pd.DataFrame({"w": w, "w10": w10, "w40": w40}).tail(6).round(3).to_string())
    print("  6m", round(c.iloc[-1] / c.iloc[-127] - 1, 3), "1m", round(c.iloc[-1] / c.iloc[-22] - 1, 3), "52w hi", round(c.tail(252).max(), 3), c.tail(252).idxmax().date(), "lo", round(c.tail(252).min(), 3), c.tail(252).idxmin().date())
    # 10-week avg needed: sum of last 9 weekly closes + x = 10 * w40 approx
    need = 10 * w40.iloc[-1] - w.iloc[-9:].sum()
    print("  weekly close needed this week to lift 10wk to 40wk (approx):", round(need, 3))
