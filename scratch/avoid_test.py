"""Does the avoid / sell-early flag help?
Flag (daily, point-in-time): daily 20 EMA < 50 EMA, weekly 10 < 40 SMA, 40-week falling (vs 4 weeks ago),
no dividend in the last 12 months. 'healthy' version also needs the ASX 200 at/above its 40-week avg.
Part A: the three live strategies' portfolios with the flag as an extra exit and/or an entry skip.
Part B: long-term holder view - when the flag trips, what does the stock do next vs the index?"""
import numpy as np
import pandas as pd

from asx_signals import dividends as divs
from asx_signals.backtest.portfolio import simulate_portfolio, summarise_portfolio
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of, make_bars, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.ranking import rank_panel
from asx_signals.signals.filters import align_to
from asx_signals.signals.indicators import median_turnover, moving_average
from asx_signals.signals.strategy import build_signals

S = load_settings(); store = DataStore("data"); as_of = default_as_of()
SPLIT = pd.Timestamp(S.train_test_split)
bench_daily = store.load(S.benchmark)
bd = adjust(bench_daily); bc = bd["Close"]; bw = to_weekly(bd)["Close"]
b40 = moving_average(bw, 40, "sma")
idx_ok_w = (bw >= b40).astype(float)
pf = lambda r: r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() and (r > 0).any() else np.nan

daily_raw = {t: store.load(t) for t in load_watchlist()}
daily_raw = {t: d for t, d in daily_raw.items() if d is not None and not d.empty}

FLAG, FLAGH, NEAR, LIQ, IDXOK = {}, {}, {}, {}, {}
for t, d0 in daily_raw.items():
    d0 = d0[d0.index <= as_of]
    d = adjust(d0); c = d["Close"]
    if len(c) < 300:
        continue
    e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
    w = to_weekly(d)["Close"]; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    wk_dn = align_to(c.index, ((w10 < w40) & w40.notna()).astype(float)).fillna(0).astype(bool)
    w40f = align_to(c.index, ((w40 < w40.shift(4)) & w40.notna()).astype(float)).fillna(0).astype(bool)
    dv = divs.dividend_history(d0).reindex(c.index).fillna(0.0)
    nonpay = dv.rolling("365D").sum() <= 0
    trend = (e20 < e50) & wk_dn & w40f
    idx_ok = align_to(c.index, idx_ok_w).fillna(0).astype(bool)
    FLAG[t] = trend & nonpay
    FLAGH[t] = trend & nonpay & idx_ok
    NEAR[t] = trend & ~nonpay
    IDXOK[t] = idx_ok
    LIQ[t] = median_turnover(pd.DataFrame({"Close": d0["Close"], "Volume": d0["Volume"]})) >= 500_000

def on(idx, flags):
    """daily flag -> strategy's bar index (weekly bars carry the value at their Friday label)"""
    return pd.DataFrame({t: s.reindex(idx.union(s.index)).ffill().reindex(idx) for t, s in flags.items()}
                        ).reindex(index=idx).fillna(False).astype(bool)

print(__doc__)
print(f"Split {SPLIT.date()}. Watchlist stocks only (today's listed stocks, so collapses that delisted are missing:"
      " this understates how badly flagged stocks can end).\n")

# ---------------- Part A ----------------
for name in ("daily_fast_wk_state", "reversal_daily_selloff", "weekly_long_state"):
    cfg = S.strategies[name]
    P = {k: {} for k in ("Open", "Close", "long_entry", "long_exit")}
    for t, daily in daily_raw.items():
        bars, sig = build_signals(daily, cfg, as_of, bench_daily)
        if len(bars) < cfg.slow + 2:
            continue
        P["Open"][t], P["Close"][t] = bars["Open"], bars["Close"]
        P["long_entry"][t], P["long_exit"][t] = sig["long_entry"], sig["long_exit"]
    panels = {k: pd.DataFrame(v).sort_index() for k, v in P.items()}
    bench = make_bars(bench_daily, cfg.timeframe, as_of)
    start = max(panels["Close"].index[0], bench["Close"].first_valid_index())
    start = panels["Close"].index[min(panels["Close"].index.searchsorted(start) + cfg.slow, len(panels["Close"]) - 1)]
    panels = {k: v.loc[start:] for k, v in panels.items()}
    idx = panels["Close"].index; cols = panels["Close"].columns
    F = on(idx, FLAG).reindex(columns=cols, fill_value=False)
    FH = on(idx, FLAGH).reindex(columns=cols, fill_value=False)
    E = panels["long_entry"].fillna(False).astype(bool); X = panels["long_exit"].fillna(False).astype(bool)
    wk = cfg.timeframe == "weekly"
    rp = rank_panel(panels["Close"], cfg.timeframe, S.ranking)
    variants = {
        "current rules": (E, X),
        "sell early when flagged (healthy market only)": (E, X | FH),
        "sell early when flagged (any market)": (E, X | F),
        "don't buy flagged": (E & ~F, X),
        "don't buy + sell early (any market)": (E & ~F, X | F),
    }
    print(f"################ {name} ({cfg.timeframe}), {S.max_positions} slots")
    base = None
    for vname, (e, x) in variants.items():
        res = simulate_portfolio({**panels, "long_entry": e, "long_exit": x}, S.costs, S.trade_size, S.max_positions,
                                 sizing=S.sizing, risk_bars=26 if wk else 60, momentum_bars=26 if wk else 126,
                                 exits=cfg.exits, rank_panel=rp)
        summ, _ = summarise_portfolio(res, bench["Close"], S.train_test_split, cfg.timeframe)
        tr = res.trades
        if base is None:
            base = tr.copy()
        print(f"== {vname}")
        for per in summ["period"].unique():
            s = summ[(summ["period"] == per) & (summ["series"] == "strategy")].iloc[0]
            t_ = tr[tr.entry_date < SPLIT] if "train" in per else (tr[tr.entry_date >= SPLIT] if "test" in per else tr)
            print(f"   {per:<20} cagr {s['cagr']:+.1%}  maxDD {s['max_drawdown']:.0%}  trades {len(t_):4d}  "
                  f"win {(t_.ret > 0).mean():.0%}  avg {t_.ret.mean():+.1%}  pf {pf(t_.ret):.2f}")
    # trade level: which current-rule trades got flagged while held, and what happened after the flag?
    O, C = panels["Open"], panels["Close"]
    rows = []
    for r in base.itertuples():
        f = F[r.ticker].loc[r.entry_date:r.exit_date].iloc[:-1]
        hit = f[f]
        if hit.empty:
            continue
        fd = hit.index[0]; p = idx.get_loc(fd)
        if p + 1 >= len(idx):
            continue
        sell = O[r.ticker].iloc[p + 1]
        if not np.isfinite(sell) or sell <= 0:
            continue
        rows.append({"ticker": r.ticker, "entry": r.entry_date, "flag": fd, "exit": r.exit_date,
                     "at_flag": sell / r.entry_price - 1, "after_flag": r.exit_price / sell - 1,
                     "final": r.ret, "healthy": bool(FH[r.ticker].loc[fd]), "why": r.exit_reason})
    A = pd.DataFrame(rows)
    print(f"-- current-rule trades flagged while held: {len(A)} of {len(base)}")
    if len(A):
        for lab, m in (("all", A.index == A.index), ("market healthy at flag", A.healthy), ("market weak at flag", ~A.healthy)):
            a = A[m]
            if len(a):
                print(f"   {lab:<23} n={len(a):3d}  after the flag, holding to the normal exit: avg {a.after_flag.mean():+.1%} "
                      f"median {a.after_flag.median():+.1%}  rose {(a.after_flag > 0).mean():.0%} | fell 20%+ "
                      f"{(a.after_flag < -0.2).mean():.0%} | rose 20%+ {(a.after_flag > 0.2).mean():.0%}")
        print(A.sort_values("flag").tail(25).to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    print()

# ---------------- Part B: long-term holder ----------------
print("################ Long-term holder: the day the flag first trips (liquid stocks, 2005+). Return from next open,"
      " vs the ASX 200 over the same days")
H = (63, 126, 252)
def events(flags):
    out = []
    for t, f in flags.items():
        d = adjust(daily_raw[t][daily_raw[t].index <= as_of]); o, c = d["Open"], d["Close"]
        ib = bc.reindex(c.index).ffill(); ok = IDXOK[t]
        start = f & ~f.shift(1, fill_value=True)
        last = -10**9
        for p in np.flatnonzero(start.to_numpy()):
            if p - last < 63 or p + 1 >= len(c) or c.index[p] < pd.Timestamp("2005-01-01") or not LIQ[t].iloc[p]:
                continue
            last = p
            e = o.iloc[p + 1]
            if not np.isfinite(e) or e <= 0:
                continue
            row = {"t": t, "date": c.index[p], "healthy": bool(ok.iloc[p])}
            for h in H:
                q = p + 1 + h
                if q < len(c):
                    row[f"r{h}"] = c.iloc[q] / e - 1
                    row[f"x{h}"] = row[f"r{h}"] - (ib.iloc[q] / ib.iloc[p + 1] - 1)
            out.append(row)
    return pd.DataFrame(out)

def show(lab, D):
    for per, m in (("train", D.date < SPLIT), ("test ", D.date >= SPLIT)):
        d = D[m]
        bits = []
        for h in H:
            r, x = d[f"r{h}"].dropna(), d[f"x{h}"].dropna()
            if len(r):
                bits.append(f"{h // 21:>2}m: avg {r.mean():+6.1%} med {r.median():+6.1%} vs index {x.median():+6.1%} "
                            f"lagged {(x < 0).mean():.0%} fell20+ {(r < -0.2).mean():.0%}")
        print(f"   {lab:<34} {per} n={len(d):4d} | " + " | ".join(bits))

FE = events(FLAG)
NE = events(NEAR)
# reference: the same trend breakdown but the stock pays a dividend; and any daily death cross
DC = {}
for t, d0 in daily_raw.items():
    c = adjust(d0[d0.index <= as_of])["Close"]
    if t not in IDXOK:
        continue
    dn = moving_average(c, 20, "ema") < moving_average(c, 50, "ema")
    DC[t] = dn
DE = events(DC)
show("flagged (no dividend)", FE)
show("  ...market healthy", FE[FE.healthy])
show("  ...market weak", FE[~FE.healthy])
show("same breakdown but pays a dividend", NE)
show("any daily death cross (reference)", DE)
print()
fe = FE.copy(); fe["year"] = fe.date.dt.year
print("   flagged, 6m median vs index by year:", ", ".join(f"{y}: {g['x126'].median():+.0%} (n={len(g)})"
                                                    for y, g in fe.groupby("year") if g['x126'].notna().any()))
print("\n   most recent flags (6m result where known):")
print(FE.sort_values("date").tail(30)[["t", "date", "healthy", "r63", "r126", "x126"]]
      .to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
