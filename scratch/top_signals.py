import pandas as pd
from asx_signals.data.store import DataStore
st = DataStore("data")
log = pd.read_csv("log.csv"); log["bar_date"] = pd.to_datetime(log.bar_date)
b = log[(log.bar_date >= "2026-10-12") & log.action.isin(["BUY", "BUY_SKIPPED"])].copy()
st.update(sorted(set(b.ticker)))
rows = []
for r in b.itertuples():
    d = st.load(r.ticker)
    if d is None or d.empty: continue
    c = d.Close; last = c.iloc[-1]; after = c[c.index > r.bar_date]
    rows.append({"date": r.bar_date.date(), "strategy": r.strategy.split("_")[0], "ticker": r.ticker[:-3], "action": r.action,
                 "signal": r.price, "last": round(last, 3), "ret": last / r.price - 1,
                 "max_since": (after.max() / r.price - 1) if len(after) else float("nan"), "last_date": c.index[-1].date()})
D = pd.DataFrame(rows).sort_values("ret", ascending=False)
pd.set_option("display.width", 200)
print(D.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
