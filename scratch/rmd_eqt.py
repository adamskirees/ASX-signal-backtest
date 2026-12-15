import numpy as np, pandas as pd
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals import dividends as divs
st = DataStore("data"); st.update(["RMD.AX", "EQT.AX"])
SIG = {"RMD.AX": 35.66, "EQT.AX": 21.69}
for t, sp in SIG.items():
    raw = st.load(t); d = adjust(raw); c = d.Close
    e20, e50, s200 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema"), moving_average(c, 200, "sma")
    w = to_weekly(d).Close; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    r = np.log(c).diff()
    dv = divs.dividend_history(raw); dv12 = dv[dv.index > c.index[-1] - pd.Timedelta(days=365)].sum()
    hi52, lo52 = c.iloc[-252:].max(), c.iloc[-252:].min()
    print(f"== {t}  last {c.iloc[-1]:.2f} ({c.index[-1].date()})  since signal close {sp}: {c.iloc[-1]/sp-1:+.1%}")
    print("   last 6 closes:", " ".join(f"{x:.2f}" for x in c.iloc[-6:]))
    for n, lab in ((21, "1m"), (63, "3m"), (126, "6m"), (252, "1y"), (756, "3y")):
        print(f"   {lab} {c.iloc[-1]/c.iloc[-1-n]-1:+.1%}", end="")
    print(f"\n   e20 {e20.iloc[-1]:.2f} e50 {e50.iloc[-1]:.2f} 200d {s200.iloc[-1]:.2f} | wk10 {w10.iloc[-1]:.2f} wk40 {w40.iloc[-1]:.2f} (4wk ago {w40.iloc[-5]:.2f})")
    print(f"   52w hi {hi52:.2f} lo {lo52:.2f} (now {c.iloc[-1]/hi52-1:+.1%} from high) | all-time hi {c.max():.2f} on {c.idxmax().date()}")
    print(f"   vol 60d {r.iloc[-60:].std()*np.sqrt(252):.0%} 1y {r.iloc[-252:].std()*np.sqrt(252):.0%} | worst 1y drawdown {(c.iloc[-252:]/c.iloc[-252:].cummax()-1).min():.0%}")
    print(f"   dividends last 12m {dv12:.3f} = yield {dv12/c.iloc[-1]:.1%} | turnover ${median_turnover(pd.DataFrame({'Close': raw.Close, 'Volume': raw.Volume})).iloc[-1]/1e6:.1f}m/day")
