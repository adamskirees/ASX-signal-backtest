"""Current watchlist vs expanded (adds the ASX 300 members and other liquid stocks that are missing).
Same three live strategies, same slots, same rules. Train/test as usual."""
import numpy as np
import pandas as pd

from asx_signals.backtest.portfolio import simulate_portfolio, summarise_portfolio
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import default_as_of, make_bars
from asx_signals.data.store import DataStore
from asx_signals.ranking import rank_panel
from asx_signals.signals.strategy import build_signals

S = load_settings(); store = DataStore("data"); as_of = default_as_of()
SPLIT = pd.Timestamp(S.train_test_split)
OLD = load_watchlist()
ADD = [t for t in open("scratch/universe_add.txt").read().split() if t not in OLD]
st = store.update(ADD + OLD + [S.benchmark])
print("download:", pd.Series(st).value_counts().to_dict())
bench_daily = store.load(S.benchmark)
raw = {t: store.load(t) for t in OLD + ADD}
raw = {t: d for t, d in raw.items() if d is not None and not d.empty}
print(f"old {len([t for t in OLD if t in raw])}  added {len([t for t in ADD if t in raw])} with data\n")
pf = lambda r: r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() and (r > 0).any() else np.nan

for name in ("daily_fast_wk_state", "reversal_daily_selloff", "weekly_long_state"):
    cfg = S.strategies[name]
    P = {k: {} for k in ("Open", "Close", "long_entry", "long_exit")}
    for t, daily in raw.items():
        bars, sig = build_signals(daily, cfg, as_of, bench_daily)
        if len(bars) < cfg.slow + 2:
            continue
        P["Open"][t], P["Close"][t] = bars["Open"], bars["Close"]
        P["long_entry"][t], P["long_exit"][t] = sig["long_entry"], sig["long_exit"]
    full = {k: pd.DataFrame(v).sort_index() for k, v in P.items()}
    bench = make_bars(bench_daily, cfg.timeframe, as_of)
    wk = cfg.timeframe == "weekly"
    print(f"################ {name} ({cfg.timeframe}), {S.max_positions} slots")
    for lab, cols in (("current list", [c for c in full["Close"].columns if c in OLD]),
                      ("expanded list", list(full["Close"].columns))):
        panels = {k: v[cols] for k, v in full.items()}
        start = max(panels["Close"].index[0], bench["Close"].first_valid_index())
        start = panels["Close"].index[min(panels["Close"].index.searchsorted(start) + cfg.slow, len(panels["Close"]) - 1)]
        panels = {k: v.loc[start:] for k, v in panels.items()}
        E = panels["long_entry"].fillna(False).astype(bool)
        rp = rank_panel(panels["Close"], cfg.timeframe, S.ranking)
        res = simulate_portfolio({**panels, "long_entry": E, "long_exit": panels["long_exit"].fillna(False).astype(bool)},
                                 S.costs, S.trade_size, S.max_positions, sizing=S.sizing,
                                 risk_bars=26 if wk else 60, momentum_bars=26 if wk else 126,
                                 exits=cfg.exits, rank_panel=rp)
        summ, _ = summarise_portfolio(res, bench["Close"], S.train_test_split, cfg.timeframe)
        tr = res.trades
        sig_yr = E.loc[pd.Timestamp("2023-01-01"):].sum().sum() / max(1, (E.index[-1] - pd.Timestamp("2023-01-01")).days / 365)
        print(f"== {lab}: {len(cols)} stocks, raw buy signals/yr since 2023: {sig_yr:.0f}")
        for per in summ["period"].unique():
            s = summ[(summ["period"] == per) & (summ["series"] == "strategy")].iloc[0]
            t_ = tr[tr.entry_date < SPLIT] if "train" in per else (tr[tr.entry_date >= SPLIT] if "test" in per else tr)
            new = t_[t_.ticker.isin(ADD)]
            print(f"   {per:<20} cagr {s['cagr']:+.1%}  maxDD {s['max_drawdown']:.0%}  trades {len(t_):4d}  "
                  f"win {(t_.ret > 0).mean():.0%}  avg {t_.ret.mean():+.1%}  pf {pf(t_.ret):.2f}"
                  + (f"  | in added stocks: {len(new)} avg {new.ret.mean():+.1%} win {(new.ret > 0).mean():.0%}" if len(new) else ""))
    print()
