import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average
st = DataStore("data"); d0 = st.load("WTC.AX"); d = adjust(d0); c = d.Close; v = d0.Volume
e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema"); s200 = moving_average(c, 200, "sma")
w = to_weekly(d).Close; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
x = pd.DataFrame({"close": c, "chg": c.pct_change(), "volx": v / v.rolling(20).median().shift(1), "e20": e20, "e50": e50, "s200": s200}).tail(8)
print(x.round(3).to_string())
print("weekly 10/40:", round(w10.iloc[-1], 2), round(w40.iloc[-1], 2))
print("52w high/low:", c.tail(252).max(), c.tail(252).idxmax().date(), c.tail(252).min(), c.tail(252).idxmin().date())
for lvl in (40, 45, 50):
    hit = c[c >= lvl]
    print(f"last close >= {lvl}:", hit.index[-1].date() if len(hit) else None)
