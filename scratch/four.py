import pandas as pd
from asx_signals import dividends as divs
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average, median_turnover
st = DataStore("data"); st.update(["SDR.AX", "MP1.AX", "JHX.AX", "REH.AX"])
for t in ("SDR.AX", "MP1.AX", "JHX.AX", "REH.AX"):
    d0 = st.load(t); d = adjust(d0); c = d.Close; v = d0.Volume
    e20, e50, s200 = moving_average(c,20,"ema"), moving_average(c,50,"ema"), moving_average(c,200,"sma")
    w = to_weekly(d).Close; w10, w40 = moving_average(w,10,"sma"), moving_average(w,40,"sma")
    print(f"== {t} close {c.iloc[-1]:.3f} ({c.index[-1].date()})  e20 {e20.iloc[-1]:.3f} e50 {e50.iloc[-1]:.3f} s200 {s200.iloc[-1]:.3f} | w10 {w10.iloc[-1]:.3f} w40 {w40.iloc[-1]:.3f} (4wk ago {w40.iloc[-5]:.3f})")
    print("   ret 5d/1m/3m/6m/1y:", [round(c.iloc[-1]/c.iloc[-1-k]-1, 3) for k in (5, 21, 63, 126, 252)],
          "| 52w hi", round(c.tail(252).max(),2), c.tail(252).idxmax().date(), "lo", round(c.tail(252).min(),2), c.tail(252).idxmin().date(),
          "| turnover $m", round(median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})).iloc[-1]/1e6, 2))
    x = pd.DataFrame({"c": c, "chg": c.pct_change(), "volx": v / v.rolling(20).median().shift(1)}).tail(8)
    print(x.round(3).to_string())
    big = x  # noqa
    r = c.pct_change(); vx = v / v.rolling(20).median().shift(1)
    b = pd.DataFrame({"chg": r, "volx": vx}).loc["2026-09-01":]; print("   big days since Sep:", b[b.chg.abs() > 0.06].round(3).to_dict("index"))
