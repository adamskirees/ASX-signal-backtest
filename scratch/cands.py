import io, subprocess, numpy as np, pandas as pd
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals import dividends as divs
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
sh("git fetch -q --depth 1 origin backtest-results")
log = pd.read_csv(io.StringIO(sh("git show FETCH_HEAD:live/signal_log.csv")), parse_dates=["bar_date"])
fs = pd.read_csv(io.StringIO(sh("git show FETCH_HEAD:analysis/fundamental_scores.csv"))).set_index("ticker")
L = log[(log.bar_date >= "2026-12-01") & log.action.isin(["BUY", "BUY_SKIPPED"]) & log.strategy.isin(["daily_fast_wk_state", "weekly_long_state"])].copy()
L["score"] = L.reason.str.extract(r"score ([0-9.]+)").astype(float)
G = L.sort_values("bar_date").groupby("ticker").agg(first=("bar_date", "min"), p0=("price", "first"), n=("action", "size"),
        strats=("strategy", lambda x: "+".join(sorted(set("W" if "weekly" in s else "T" for s in x)))), best=("score", "max"))
st = DataStore("data"); st.update(list(G.index))
rows = []
for t, g in G.iterrows():
    raw = st.load(t)
    if raw is None or raw.empty: continue
    d = adjust(raw); c = d.Close
    e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
    w = to_weekly(d).Close; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    dv = divs.dividend_history(raw); y = dv[dv.index > c.index[-1] - pd.Timedelta(days=365)].sum() / c.iloc[-1]
    r = np.log(c).diff()
    rows.append(dict(t=t[:-3], first=g["first"].date(), sig=g.p0, last=round(c.iloc[-1], 3), since=c.iloc[-1] / g.p0 - 1, n=g.n, st=g.strats, score=g.best,
        fund=fs.total.get(t, np.nan), ext20=c.iloc[-1] / e20.iloc[-1] - 1, d_up=e20.iloc[-1] > e50.iloc[-1], w_up=w10.iloc[-1] > w40.iloc[-1],
        w40r=w40.iloc[-1] > w40.iloc[-5], m6=c.iloc[-1] / c.iloc[-127] - 1, hi=c.iloc[-1] / c.iloc[-252:].max() - 1,
        vol=r.iloc[-60:].std() * np.sqrt(252), yld=y, to=median_turnover(pd.DataFrame({"Close": raw.Close, "Volume": raw.Volume})).iloc[-1] / 1e6))
R = pd.DataFrame(rows).sort_values(["fund", "score"], ascending=False)
pd.set_option("display.width", 250)
print(R.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
