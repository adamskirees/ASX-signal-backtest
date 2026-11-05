import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average
st = DataStore("data"); st.update(["WTC.AX"]); d0 = st.load("WTC.AX"); c = d0.Close; v = d0.Volume
x = pd.DataFrame({"o": d0.Open, "h": d0.High, "l": d0.Low, "c": c, "chg": c.pct_change(), "volx": v / v.rolling(20).median().shift(1)}).tail(4)
print(x.round(3).to_string())
d = adjust(d0); w = to_weekly(d).Close; print("w10", round(moving_average(w,10,"sma").iloc[-1],2), "w40", round(moving_average(w,40,"sma").iloc[-1],2))
print("200d", round(moving_average(d.Close,200,"sma").iloc[-1],2))
