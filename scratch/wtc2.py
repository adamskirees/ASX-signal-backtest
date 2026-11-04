import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average
st = DataStore("data"); d0 = st.load("WTC.AX"); d = adjust(d0); c = d.Close; v = d0.Volume
e20, e50, s200 = moving_average(c,20,"ema"), moving_average(c,50,"ema"), moving_average(c,200,"sma")
w = to_weekly(d).Close; w10, w40 = moving_average(w,10,"sma"), moving_average(w,40,"sma")
x = pd.DataFrame({"c": c, "h": d.High, "chg": c.pct_change(), "volx": v / v.rolling(20).median().shift(1), "e20": e20, "e50": e50, "s200": s200}).tail(10)
print(x.round(3).to_string()); print("w10", round(w10.iloc[-1],2), "w40", round(w40.iloc[-1],2), "w40 4wk ago", round(w40.iloc[-5],2))
print("max close since 1 Oct", c.loc["2026-10-01":].max(), c.loc["2026-10-01":].idxmax().date())
