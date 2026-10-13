import pandas as pd
from asx_signals.config import load_settings
from asx_signals.data.bars import default_as_of, adjust, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.strategy import build_signals
from asx_signals.signals.indicators import moving_average, median_turnover
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
S = load_settings(); st = DataStore("data")
T = "EGL.AX"
st.update([T, S.benchmark])
d0 = st.load(T); as_of = default_as_of(); bench = st.load(S.benchmark)
print("as_of", as_of, "rows", len(d0), "first", d0.index[0].date(), "last", d0.index[-1].date())
d = adjust(d0); c = d["Close"]
x = d0[["Open", "High", "Low", "Close", "Volume"]].copy()
x["turnover$"] = (x.Close * x.Volume).round(0)
x["vol_x20"] = (x.Volume / x.Volume.rolling(20).median().shift(1)).round(1)
x["chg%"] = (x.Close.pct_change() * 100).round(1)
x["ema20"] = moving_average(c, 20, "ema").round(4); x["ema50"] = moving_average(c, 50, "ema").round(4)
x["sma200"] = moving_average(c, 200, "sma").round(4)
x["med_turn20"] = median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})).round(0)
print(x.tail(30).to_string())
w = to_weekly(d)["Close"]; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
print(pd.DataFrame({"w": w, "w10": w10, "w40": w40, "w40_4wk_ago": w40.shift(4)}).tail(12).round(4).to_string())
print("52w high", c.tail(252).max(), "low", c.tail(252).min(), "1y ago", c.iloc[-253] if len(c) > 253 else None)
for name in ("daily_fast_wk_state", "reversal_daily_selloff", "weekly_long_state", "daily_fast", "weekly_long"):
    cfg = S.strategies[name]
    bars, sig = build_signals(d0, cfg, as_of, bench)
    print(f"\n== {name}: columns {list(sig.columns)}")
    print(sig.tail(8).to_string())
    e = sig["long_entry"].fillna(False).astype(bool)
    print("   recent BUY dates:", [str(i.date()) for i in sig.index[e]][-6:])
