import pandas as pd
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average
st = DataStore("data"); st.update(["WTC.AX"])
d = adjust(st.load("WTC.AX")); c = d.Close
e20, e50, s200 = (moving_average(c, 20, "ema"), moving_average(c, 50, "ema"), moving_average(c, 200, "sma"))
w = to_weekly(d).Close; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
v = d.Volume; vm = v.rolling(20).median()
print("date        close   high    low   vol(x med)   e20    e50")
for i in range(-20, 0):
    print(f"{c.index[i].date()} {c.iloc[i]:7.2f} {d.High.iloc[i]:7.2f} {d.Low.iloc[i]:7.2f} {v.iloc[i]/vm.iloc[i]:5.1f}x   {e20.iloc[i]:6.2f} {e50.iloc[i]:6.2f}")
print(f"\n200-day {s200.iloc[-1]:.2f} | weekly 10 {w10.iloc[-1]:.2f} 40 {w40.iloc[-1]:.2f} (40wk 4 wks ago {w40.iloc[-5]:.2f})")
print("last 8 weekly closes:", " ".join(f"{x:.2f}" for x in w.iloc[-8:]))
# swing levels in last 60 days
r = d.iloc[-60:]
print(f"60d high {r.High.max():.2f} on {r.High.idxmax().date()}, 60d low {r.Low.min():.2f}")
gap_days = d.iloc[-15:]
print("days in last 15 with close < open:", int((gap_days.Close < gap_days.Open).sum()))
