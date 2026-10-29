import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average, median_turnover
st = DataStore("data"); st.update(["CAT.AX"]); d0 = st.load("CAT.AX"); d = adjust(d0); c = d.Close
e20, e50, s200 = moving_average(c,20,"ema"), moving_average(c,50,"ema"), moving_average(c,200,"sma")
w = to_weekly(d).Close; w10, w40 = moving_average(w,10,"sma"), moving_average(w,40,"sma")
print("close", c.iloc[-1], c.index[-1].date(), "e20", round(e20.iloc[-1],3), "e50", round(e50.iloc[-1],3), "s200", round(s200.iloc[-1],3))
print("w10", round(w10.iloc[-1],3), "w40", round(w40.iloc[-1],3), "w40 4wk ago", round(w40.iloc[-5],3))
print("turnover med $", round(median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})).iloc[-1]))
for k in (5, 21, 63, 126, 252): print(f"ret {k}d", round(c.iloc[-1]/c.iloc[-1-k]-1, 3))
print("52w hi", round(c.tail(252).max(),3), c.tail(252).idxmax().date(), "lo", round(c.tail(252).min(),3), c.tail(252).idxmin().date())
print("month-end:", ", ".join(f"{i:%b%y} {v:.2f}" for i, v in c.resample("ME").last().loc["2025-06":].items()))
r = c.pct_change(); vx = d0.Volume / d0.Volume.rolling(20).median().shift(1)
big = pd.DataFrame({"chg": r, "volx": vx}).loc["2026-01-01":]; print(big[(big.chg.abs() > 0.07)].round(3).to_string())
