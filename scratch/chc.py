import pandas as pd
from asx_signals import dividends as divs
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average
st = DataStore("data"); d0 = st.load("CHC.AX"); d = adjust(d0); c = d.Close; v = d0.Volume
e20, e50, s200 = moving_average(c,20,"ema"), moving_average(c,50,"ema"), moving_average(c,200,"sma")
w = to_weekly(d).Close; w10, w40 = moving_average(w,10,"sma"), moving_average(w,40,"sma")
x = pd.DataFrame({"c": c, "chg": c.pct_change(), "volx": v / v.rolling(20).median().shift(1), "e20": e20, "e50": e50, "s200": s200}).tail(8)
print(x.round(3).to_string())
print("weekly 10/40:", round(w10.iloc[-1],3), round(w40.iloc[-1],3), "40w 4wk ago", round(w40.iloc[-5],3))
print("weekly last 8:", w.tail(8).round(2).to_dict())
for k in (21, 63, 126, 252): print(f"{k}d", round(c.iloc[-1]/c.iloc[-1-k]-1, 3))
print("52w hi", round(c.tail(252).max(),2), c.tail(252).idxmax().date(), "lo", round(c.tail(252).min(),2), c.tail(252).idxmin().date())
dv = divs.dividend_history(d0); print("div 12m:", round(dv[dv.index > c.index[-1] - pd.Timedelta(days=365)].sum(), 3), "yield", round(dv[dv.index > c.index[-1] - pd.Timedelta(days=365)].sum() / d0.Close.iloc[-1], 3))
