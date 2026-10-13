import numpy as np, pandas as pd
from asx_signals import dividends as divs
from asx_signals.backtest.portfolio import simulate_portfolio
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import default_as_of, adjust, to_weekly, make_bars
from asx_signals.data.store import DataStore
from asx_signals.ranking import rank_panel
from asx_signals.signals.strategy import build_signals
from asx_signals.signals.indicators import moving_average
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
S = load_settings(); st = DataStore("data"); as_of = default_as_of(); bench = st.load(S.benchmark)
T = "CCP.AX"; d0 = st.load(T); d = adjust(d0); c = d["Close"]
m = c.resample("ME").last()
print("month-end closes:", ", ".join(f"{i:%b%y} {v:.2f}" for i, v in m.loc["2025-06":].items()))
print("low since Jan 2026:", c.loc["2026-01":].min(), c.loc["2026-01":].idxmin().date(), " last", c.iloc[-1], c.index[-1].date(),
      " 52w high", c.tail(252).max(), c.tail(252).idxmax().date())
e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema"); s200 = moving_average(c, 200, "sma")
w = to_weekly(d)["Close"]; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
x = pd.DataFrame({"close": c, "e20": e20, "e50": e50, "s200": s200, "disc200": c / s200 - 1}).loc["2026-02":]
print(x.iloc[::5].round(3).to_string())
print(pd.DataFrame({"w": w, "w10": w10, "w40": w40, "w40_rising": w40 > w40.shift(4)}).loc["2026-01":].round(3).to_string())
dv = divs.dividend_history(d0); print("dividends since 2025:", dv[dv > 0].loc["2025":].round(3).to_dict())
names = ("daily_fast_wk_state", "reversal_daily_selloff", "weekly_long_state")
for name in names:
    cfg = S.strategies[name]
    bars, sig = build_signals(d0, cfg, as_of, bench)
    s = sig.loc["2025-06":]
    cols = [k for k in ("long_entry", "long_exit", "cross_entry") if k in s]
    ev = s[s[cols].fillna(False).astype(bool).any(axis=1)]
    print(f"\n== {name}: entries/exits since Jun 2025")
    print(ev[[k for k in s.columns if k in ("fast_ma", "slow_ma", "state", "long_entry", "long_exit", "liquid", "f_weekly_trend", "f_market_trend", "f_momentum_cap", "discount")]].round(3).to_string())
    blocked = s[(s.get("cross_entry", False) == True) & ~s["long_entry"].fillna(False).astype(bool)] if "cross_entry" in s else s.iloc[:0]
    if len(blocked):
        print("   crosses blocked by filters:", [str(i.date()) for i in blocked.index])
# did the portfolio sim (25 slots) actually take it?
tick = load_watchlist()
for name in names:
    cfg = S.strategies[name]
    P = {k: {} for k in ("Open", "Close", "long_entry", "long_exit")}
    for t in tick:
        dd = st.load(t)
        if dd is None or dd.empty: continue
        bars, sig = build_signals(dd, cfg, as_of, bench)
        if len(bars) < cfg.slow + 2: continue
        P["Open"][t], P["Close"][t] = bars["Open"], bars["Close"]
        P["long_entry"][t], P["long_exit"][t] = sig["long_entry"], sig["long_exit"]
    panels = {k: pd.DataFrame(v).sort_index() for k, v in P.items()}
    b = make_bars(bench, cfg.timeframe, as_of)
    start = max(panels["Close"].index[0], b["Close"].first_valid_index())
    start = panels["Close"].index[min(panels["Close"].index.searchsorted(start) + cfg.slow, len(panels["Close"]) - 1)]
    panels = {k: v.loc[start:] for k, v in panels.items()}
    wk = cfg.timeframe == "weekly"
    res = simulate_portfolio(panels, S.costs, S.trade_size, S.max_positions, sizing=S.sizing,
                             risk_bars=26 if wk else 60, momentum_bars=26 if wk else 126, exits=cfg.exits,
                             rank_panel=rank_panel(panels["Close"], cfg.timeframe, S.ranking))
    tr = res.trades; sk = res.skipped if hasattr(res, "skipped") else None
    print(f"\n== portfolio {name}: CCP trades since 2024")
    print(tr[(tr.ticker == T) & (tr.exit_date >= "2024-01-01")].round(3).to_string())
    for attr in ("skipped", "skips"):
        if hasattr(res, attr):
            s_ = getattr(res, attr)
            if len(s_): print("   skipped:", s_[(s_.ticker == T) & (s_.signal_date >= "2025-06-01")].to_string())
    # who held slots then
