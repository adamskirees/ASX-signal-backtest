import pandas as pd
from asx_signals.config import load_settings
from asx_signals.data.store import DataStore
from asx_signals.data.bars import make_bars, default_as_of, adjust
from asx_signals.live.levels import exit_plan
from asx_signals.signals.indicators import moving_average
S = load_settings(); st = DataStore("data"); d = st.load("TNE.AX"); as_of = default_as_of()
cfg = S.strategies["daily_fast_wk_state"]
bars = make_bars(d, "daily", as_of)
p = exit_plan(cfg, bars, 31.30, pd.Timestamp("2026-10-19"))
print("exit plan:", p)
c = adjust(d).Close
print(pd.DataFrame({"close": c, "e20": moving_average(c, 20, "ema"), "e50": moving_average(c, 50, "ema")}).tail(6).round(3).to_string())
# result-day moves: biggest absolute daily moves in Nov / May each year (results months)
r = c.pct_change()
for y in range(2019, 2026):
    for m in (5, 11):
        s = r[(r.index.year == y) & (r.index.month == m)]
        if len(s): print(y, m, s.idxmax().date(), f"{s.max():+.1%}", s.idxmin().date(), f"{s.min():+.1%}")
