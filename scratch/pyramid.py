"""Pyramiding test on the live trend strategy (daily_fast_wk_state). Same entries/exits as the backtest
(buy next open after the signal, sell next open after the 20/50 EMA cross down). Add-on rules:
  A  pullback-then-new-high: after a 3%+ pullback from the trade's highest close that stays above the 50-day EMA,
     add at the next open once the stock closes at a new high for the trade
  B  profit steps: add when the trade is +10% (and again at +20%) on the first buy
  C  new 20-day closing high while in the trade (breakout continuation)
Add size 0.5 or 1.0 of the first position, at most 2 adds. Whole position exits together. 0.2% cost per buy/sell side.
Results per trade (trade-level, no portfolio cash/slot limits)."""
import numpy as np, pandas as pd
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import default_as_of
from asx_signals.data.store import DataStore
from asx_signals.signals.strategy import build_signals
S = load_settings(); st = DataStore("data"); as_of = default_as_of(); bench = st.load(S.benchmark)
cfg = S.strategies["daily_fast_wk_state"]; SPLIT = pd.Timestamp("2018-01-01"); COST = 0.002
trades = []
for t in load_watchlist():
    d = st.load(t)
    if d is None or d.empty: continue
    bars, sig = build_signals(d, cfg, as_of, bench)
    if len(bars) < 300: continue
    O, C = bars.Open.to_numpy(), bars.Close.to_numpy(); n = len(C)
    e50 = sig["slow_ma"].to_numpy() if "slow_ma" in sig else None
    E, X = sig.long_entry.fillna(False).to_numpy(), sig.long_exit.fillna(False).to_numpy()
    hi20 = bars.Close.rolling(20).max().to_numpy()
    p = 0
    while p < n - 2:
        if not E[p]: p += 1; continue
        i0 = p + 1; e = O[i0]
        if not np.isfinite(e) or e <= 0: p += 1; continue
        q = i0; xi = None
        while q < n - 1:
            if X[q]: xi = q + 1; break
            q += 1
        is_open = xi is None
        xi = xi if xi is not None else n - 1
        xpx = O[xi] if not is_open else C[xi]
        trades.append({"t": t, "i0": i0, "xi": xi, "e": e, "x": xpx, "open": is_open, "date": bars.index[i0],
                       "C": C, "O": O, "e50": e50, "hi20": hi20})
        p = xi
print(f"{len(trades)} trend trades")

def adds_for(tr, rule):
    """list of add indices (bar where the add is bought at the open)"""
    C, O, e50, hi20 = tr["C"], tr["O"], tr["e50"], tr["hi20"]; i0, xi, e = tr["i0"], tr["xi"], tr["e"]
    out = []; hi = C[i0]; in_pb = False; valid = True; steps = [0.10, 0.20]
    for q in range(i0, xi - 1):
        if len(out) >= 2: break
        c = C[q]
        if rule == "A":
            if c > hi:
                if in_pb and valid: out.append(q + 1)
                hi = c; in_pb = False; valid = True
            else:
                if c <= hi * 0.97: in_pb = True
                if e50 is not None and np.isfinite(e50[q]) and c < e50[q]: valid = False
        elif rule == "B":
            if c >= e * (1 + steps[len(out)]): out.append(q + 1)
        elif rule == "C":
            if q > i0 + 5 and c >= hi20[q] and C[q - 1] < hi20[q - 1] and (not out or q + 1 - out[-1] >= 10): out.append(q + 1)
    return [a for a in out if a < xi]

def evaluate(rule, size):
    rows = []
    for tr in trades:
        base = tr["x"] / tr["e"] - 1 - 2 * COST
        if rule is None:
            rows.append({"date": tr["date"], "pnl": base, "cap": 1.0, "base": base, "adds": 0, "add_pnl": 0.0}); continue
        a = adds_for(tr, rule); add_pnl = 0.0
        for ai in a:
            add_pnl += size * (tr["x"] / tr["O"][ai] - 1 - 2 * COST)
        rows.append({"date": tr["date"], "pnl": base + add_pnl, "cap": 1 + size * len(a), "base": base, "adds": len(a), "add_pnl": add_pnl})
    return pd.DataFrame(rows)

pf = lambda r: r[r > 0].sum() / -r[r < 0].sum()
print(f"\n{'rule':<38} {'period':<6} {'trades':>6} {'w/ adds':>8} | {'P&L per trade (units)':>22} | {'PF':>5} | {'P&L / capital':>13} | add tranches: n, win, avg, PF")
for lab, rule, size in (("no pyramiding (current)", None, 0), ("A pullback + new high, add 0.5", "A", 0.5), ("A pullback + new high, add 1.0", "A", 1.0),
                        ("B at +10% / +20%, add 0.5", "B", 0.5), ("B at +10% / +20%, add 1.0", "B", 1.0),
                        ("C new 20-day high, add 0.5", "C", 0.5), ("C new 20-day high, add 1.0", "C", 1.0)):
    r = evaluate(rule, size)
    for per, m in (("train", r.date < SPLIT), ("test", r.date >= SPLIT)):
        z = r[m]
        addz = z[z.adds > 0]
        ap = addz.add_pnl / (addz.cap - 1).replace(0, np.nan)   # average return of the added money
        print(f"{lab:<38} {per:<6} {len(z):6d} {int((z.adds > 0).sum()):8d} | {z.pnl.mean():+22.2%} | {pf(z.pnl):5.2f} | {z.pnl.sum() / z.cap.sum():+13.2%} | "
              + (f"{len(addz)} trades, add money avg {ap.mean():+.1%}, win {(ap > 0).mean():.0%}" if rule else ""))
# who gets the adds: big winners vs losers
r0 = evaluate(None, 0); rA = evaluate("A", 0.5)
d = pd.DataFrame({"base": r0.pnl, "adds": rA.adds, "date": r0.date})
d["bucket"] = pd.cut(d.base, [-1, -0.05, 0.05, 0.25, 10], labels=["loser <-5%", "flat", "+5-25%", "big >25%"])
print("\nRule A: share of trades that got an add, by how the trade ended (all years):")
print(d.groupby("bucket", observed=True).agg(trades=("adds", "size"), got_add=("adds", lambda x: (x > 0).mean())).to_string())
