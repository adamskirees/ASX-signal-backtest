import pandas as pd
from asx_signals.config import load_settings
from asx_signals.data.store import DataStore
from asx_signals.data.bars import default_as_of
from asx_signals.signals.strategy import build_signals
S = load_settings(); st = DataStore("data"); bench = st.load(S.benchmark)
for t in ("REH.AX", "MFF.AX"):
    d = st.load(t); bars, sig = build_signals(d, S.strategies["daily_fast_wk_state"], default_as_of(), bench)
    x = pd.concat([bars.Close, sig[[c for c in ("fast_ma", "slow_ma", "state", "f_weekly_trend", "long_entry", "long_exit") if c in sig]]], axis=1)
    ch = x[(x.state != x.state.shift(1)) | x.long_entry | x.long_exit].loc["2026-05-01":]
    print(t); print(ch.round(3).to_string()); print(x.tail(3).round(3).to_string()); print()
