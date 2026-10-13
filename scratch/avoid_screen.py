import numpy as np, pandas as pd
from asx_signals import dividends as divs
from asx_signals.config import load_watchlist
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
st = DataStore("data")
sc = pd.read_csv("scores.csv").set_index("ticker")
log = pd.read_csv("log.csv")
held = set()
for (s, t), g in log.sort_values("bar_date").groupby(["strategy", "ticker"]):
    a = g[g["action"].isin(["BUY", "SELL"])]
    if len(a) and a["action"].iloc[-1] == "BUY":
        held.add(t)
rows = []
for t in load_watchlist():
    d0 = st.load(t)
    if d0 is None or len(d0) < 300:
        continue
    d = adjust(d0); c = d["Close"]
    w = to_weekly(d)["Close"]; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    if len(w40.dropna()) < 5:
        continue
    wk_down = w10.iloc[-1] < w40.iloc[-1]
    w40_fall = w40.iloc[-1] < w40.iloc[-5]
    y = divs.dividend_history(d0)
    y12 = y[y.index > c.index[-1] - pd.Timedelta(days=365)].sum()
    nonpay = y12 <= 0
    turn = median_turnover(pd.DataFrame({"Close": d0["Close"], "Volume": d0["Volume"]})).iloc[-1]
    e20, e50 = moving_average(c, 20, "ema").iloc[-1], moving_average(c, 50, "ema").iloc[-1]
    s200 = moving_average(c, 200, "sma").iloc[-1]
    hi = c.iloc[-250:].max()
    f = sc.loc[t] if t in sc.index else None
    rows.append({"t": t[:-3], "close": d0["Close"].iloc[-1], "wk_down": wk_down, "w40_fall": w40_fall, "nonpay": nonpay,
                 "daily_down": e20 < e50, "vs200": c.iloc[-1] / s200 - 1, "off_hi": c.iloc[-1] / hi - 1,
                 "m6": c.iloc[-1] / c.iloc[-127] - 1, "fund": round(f["total"]) if f is not None else None,
                 "q": round(f["quality"]) if f is not None and f["quality"] == f["quality"] else None,
                 "roe": f["roe"] if f is not None else None, "held": t in held, "turn_k": turn / 1e3})
R = pd.DataFrame(rows)
full = R[R.wk_down & R.w40_fall & R.nonpay].sort_values("m6")
pd.set_option("display.width", 250)
cols = ["t", "close", "m6", "vs200", "off_hi", "daily_down", "fund", "q", "roe", "held", "turn_k"]
print(f"FULL STACK (weekly 10<40, 40-week falling, no dividend 12m): {len(full)} stocks")
print(full[cols].round(3).to_string(index=False))
print("\nNEAR MISS - payers with weekly down + 40w falling (only the dividend saves them):")
near = R[R.wk_down & R.w40_fall & ~R.nonpay].sort_values("m6")
print(near[cols].round(3).head(25).to_string(index=False))
print("\nHELD (paper) in full stack:", list(full[full.held].t))
print("Held, weekly down + 40w falling (any dividend):", list(R[R.held & R.wk_down & R.w40_fall].t))
