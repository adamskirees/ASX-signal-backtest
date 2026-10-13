import pandas as pd
from asx_signals.data.store import DataStore
from asx_signals.live import holdings as hw
st = DataStore("data"); st.update(["PXA.AX", "EGL.AX"])
for t in ("PXA.AX", "CCP.AX", "QBE.AX", "WTC.AX", "SEK.AX", "ASB.AX", "AEL.AX", "EGL.AX"):
    d = st.load(t)
    hits = []
    for day in d.loc["2025-10-01":].index:
        s = hw.check(d, day)
        if s["alert"]:
            hits.append(f"  {day.date()} {s['alert']:<5} {s['last']:.3f} {s['detail']}")
    print(f"{t}: {len(hits)} alerts since Oct 2025"); print("\n".join(hits))
h = hw.parse_holdings([["STOCK", "ACCOUNT"], ["PXA", "Super"], ["CCP", "Portfolio"], ["WTC", "Portfolio"]])
for day in ("2026-03-31", "2026-04-01", "2026-04-02", "2026-04-07"):
    df = hw.evaluate(h, st, pd.Timestamp(day)); print("\n".join(hw.format_message(df, pd.Timestamp(day)))); print("-----")
