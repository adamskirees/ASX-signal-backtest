"""Stocks set up like QBE was on 6 Oct: weekly 10/40 up, daily 20/50 EMA just crossed up or about to,
pays a dividend, good fundamentals. Plus fresh trend BUYs and what QBE looked like at the buy."""
import numpy as np, pandas as pd
from asx_signals import dividends as divs
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals.signals.filters import align_to
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
S = load_settings(); st = DataStore("data"); as_of = default_as_of()
fund = pd.read_csv("fund.csv").set_index("ticker")
rows = []
for t in load_watchlist():
    d0 = st.load(t)
    if d0 is None or len(d0) < 300: continue
    d0 = d0[d0.index <= as_of]; d = adjust(d0); c = d.Close
    e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
    w = to_weekly(d).Close; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    wk_up = bool(w10.iloc[-1] > w40.iloc[-1]); w40_rising = bool(w40.iloc[-1] > w40.iloc[-5])
    gap = e20 / e50 - 1
    up = e20 > e50
    cross_days = None
    if up.iloc[-1]:
        k = 0
        while k + 1 < len(up) and up.iloc[-1 - k - 1]: k += 1
        cross_days = k
    turn = median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})).iloc[-1]
    dv = divs.dividend_history(d0); y = dv[dv.index > c.index[-1] - pd.Timedelta(days=365)].sum() / c.iloc[-1]
    f = fund.loc[t] if t in fund.index else None
    rows.append({"t": t[:-3], "close": round(c.iloc[-1], 3), "gap20_50": gap.iloc[-1], "gap_5d_ago": gap.iloc[-6],
                 "days_up": cross_days, "wk_up": wk_up, "w40_rising": w40_rising, "m1": c.iloc[-1] / c.iloc[-22] - 1,
                 "m6": c.iloc[-1] / c.iloc[-127] - 1, "off_hi": c.iloc[-1] / c.tail(252).max() - 1, "yield": y,
                 "fund": f["total"] if f is not None else np.nan, "Q": f["quality"] if f is not None else np.nan,
                 "turn_m": turn / 1e6})
D = pd.DataFrame(rows)
fmt = lambda v: f"{v:+.3f}" if isinstance(v, float) else str(v)
base = D[D.wk_up & D.w40_rising & (D.turn_m >= 0.5)]
print("== A. Fresh daily trend (crossed up in the last 15 days), weekly up + 40w rising")
a = base[base.days_up.notna() & (base.days_up <= 15)].sort_values(["fund"], ascending=False)
print(a.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\n== B. About to cross: 20 EMA below 50 but within 2% and closing the gap, weekly up + 40w rising (QBE on 6 Oct)")
b = base[base.days_up.isna() & (base.gap20_50 > -0.02) & (base.gap20_50 > base.gap_5d_ago)].sort_values("fund", ascending=False)
print(b.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\n== QBE now"); print(D[D.t == "QBE"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
q = st.load("QBE.AX"); qa = adjust(q[q.index <= "2026-10-06"]).Close
g = moving_average(qa, 20, "ema") / moving_average(qa, 50, "ema") - 1
print("QBE on 6 Oct: gap20_50", round(g.iloc[-1], 4), "5d before", round(g.iloc[-6], 4))
