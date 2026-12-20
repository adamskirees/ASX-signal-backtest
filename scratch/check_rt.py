"""Read-only check of the REAL LIFE TRADES and MY HOLDINGS tabs (no sheet writes, no Discord)."""
import os, subprocess
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.store import DataStore
from asx_signals.live import real_trades as rt
creds = os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]; sid = os.environ["GOOGLE_SHEET_ID"]
vals = rt.read_tab(sid, creds)
print(f"REAL LIFE TRADES: {0 if vals is None else len(vals)} rows read")
hdr = next((r for r in vals if {"stock", "buy price"} <= {str(c).strip().lower() for c in r}), None)
print("header:", hdr)
st = DataStore("data")
known = set(load_watchlist()) | set(st.tickers())
T = rt.parse_rows(vals, known)
st.update(sorted({t.ticker for t in T if t.ticker}))
known |= set(st.tickers()); T = rt.parse_rows(vals, known)
print(f"{len(T)} trades: {sum(t.is_open for t in T)} open, {sum(not t.is_open for t in T)} closed\n")
for t in T:
    print(f"row {t.row:3d} {t.stock:<6} {str(t.date.date()) if t.date is not None else '??':<10} {t.strategy_text:<10} "
          f"buy {t.buy} {t.account:<14} {t.status:<7} sell {t.sell} sell_date {t.sell_date.date() if t.sell_date is not None else ''} "
          f"shares {t.shares} {'<< ' + '; '.join(t.problems) if t.problems else ''}")
mh = rt.read_tab(sid, creds, name="MY HOLDINGS")
print("\nMY HOLDINGS tab:", "NOT FOUND" if mh is None else f"{len(mh)} rows: {mh[:40]}")
from asx_signals.live import holdings as hw
if mh is not None:
    H = hw.parse_holdings(mh)
    print(f"\nparsed {len(H)} holdings:")
    for h in H: print(f"   {h.stock:<12} {h.ticker} acct={getattr(h,'account','')} shares={h.shares} buy={h.buy} notes={h.notes} {h.problems or ''}")
