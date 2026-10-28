import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average
st = DataStore("data"); d = adjust(st.load("QBE.AX")); c = d.Close
e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
x = pd.DataFrame({"o": d.Open, "h": d.High, "l": d.Low, "c": c, "e20": e20, "e50": e50}).loc["2026-10-01":]
print(x.round(3).to_string())
w = to_weekly(d).Close; print("w10/w40", moving_average(w,10,"sma").iloc[-1].round(2), moving_average(w,40,"sma").iloc[-1].round(2))
sw = d.Low.loc["2026-07-01":]; print("swing lows since Jul:", sw[(sw == sw.rolling(21, center=True).min())].round(2).to_dict())
