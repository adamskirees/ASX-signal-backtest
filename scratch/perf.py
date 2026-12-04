"""Live signal quality since go-live: every BUY / BUY_SKIPPED / BUY_FILTERED in signal_log, return from the
signal close to the latest close (hold-to-today), vs the ASX 200 over the same days."""
import subprocess, io
import numpy as np, pandas as pd
from asx_signals.config import load_settings
from asx_signals.data.bars import adjust
from asx_signals.data.store import DataStore
S = load_settings(); st = DataStore("data")
log = pd.read_csv(io.StringIO(subprocess.run("git fetch -q --depth 1 origin backtest-results && git show FETCH_HEAD:live/signal_log.csv",
                  shell=True, capture_output=True, text=True).stdout), parse_dates=["bar_date"])
L = log[(log.bar_date >= "2026-09-25") & log.action.isin(["BUY", "BUY_SKIPPED", "BUY_FILTERED"])].copy()
st.update(sorted(set(L.ticker)) + [S.benchmark])
bc = st.load(S.benchmark)["Close"]
px = {t: st.load(t) for t in set(L.ticker)}
rows = []
for r in L.itertuples():
    d = px.get(r.ticker)
    if d is None or d.empty: continue
    c = d["Close"]; c0 = c[c.index <= r.bar_date]
    if c0.empty: continue
    e = c0.iloc[-1]; last = c.iloc[-1]
    b0 = bc[bc.index <= r.bar_date].iloc[-1]
    ret = last / e - 1; idx = bc.iloc[-1] / b0 - 1
    why = r.reason if r.action == "BUY_FILTERED" else ""
    rows.append(dict(strategy=r.strategy, action=r.action, t=r.ticker, date=r.bar_date, ret=ret, idx=idx, x=ret - idx,
                     why=why, days=(c.index[-1] - r.bar_date).days))
D = pd.DataFrame(rows)
print(f"prices to {bc.index[-1].date()}  ASX200 since 25 Sep: {bc.iloc[-1]/bc[bc.index<='2026-09-25'].iloc[-1]-1:+.1%}\n")
def line(lab, g):
    print(f"  {lab:<44} n={len(g):3d} win {(g.ret>0).mean():4.0%} avg {g.ret.mean():+6.1%} med {g.ret.median():+6.1%} "
          f"beat index {(g.x>0).mean():4.0%} avg vs index {g.x.mean():+6.1%}")
for s, g in D.groupby("strategy"):
    print(s)
    for a, gg in g.groupby("action"): line(a, gg)
    f = g[g.action == "BUY_FILTERED"].copy()
    if len(f):
        f["k"] = f.why.fillna("?").astype(str).str.split(",").map(lambda xs: "+".join(sorted(x.strip().split(" ")[0] for x in xs)))
        for k, gg in f.groupby("k"):
            if len(gg) >= 3: line("  filtered by " + k[:30], gg)
    for per, gg in (("Sep-Oct", g[g.date < "2026-11-01"]), ("Nov-Dec", g[g.date >= "2026-11-01"])):
        tk = gg[gg.action.isin(["BUY", "BUY_SKIPPED"])]
        if len(tk): line(f"taken+skipped signals, {per}", tk)
    print()
# fairness check: same entry month, taken vs skipped (trend)
g = D[(D.strategy == "daily_fast_wk_state") & D.action.isin(["BUY", "BUY_SKIPPED"])].copy()
g["m"] = g.date.dt.to_period("M")
print("trend, taken vs skipped by signal month:")
for (m, a), gg in g.groupby(["m", "action"]): print(f"   {m} {a:<12} n={len(gg):3d} avg {gg.ret.mean():+6.1%} vs index {gg.x.mean():+6.1%}")
