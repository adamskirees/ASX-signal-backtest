import numpy as np
import pandas as pd

from asx_signals.backtest.portfolio import simulate_portfolio, summarise_portfolio
from asx_signals.config import Costs

NO_COSTS = Costs(commission_pct=0, commission_min=0, slippage_pct=0)


def panel(closes: dict[str, list[float]], entry_at: dict[str, list[int]], exit_at: dict[str, list[int]] | None = None):
    n = len(next(iter(closes.values())))
    idx = pd.bdate_range("2020-01-06", periods=n)
    C = pd.DataFrame(closes, index=idx, dtype=float)
    O = C.shift(1).fillna(C.iloc[0])  # open = previous close
    E = pd.DataFrame(False, index=idx, columns=C.columns)
    X = pd.DataFrame(False, index=idx, columns=C.columns)
    for t, bars in entry_at.items():
        E.iloc[bars, E.columns.get_loc(t)] = True
    for t, bars in (exit_at or {}).items():
        X.iloc[bars, X.columns.get_loc(t)] = True
    return {"Open": O, "Close": C, "long_entry": E, "long_exit": X}


def test_slots_limit_and_momentum_ranking():
    n = 40
    closes = {"UP": list(np.linspace(10, 20, n)),        # strongest momentum
              "MID": list(np.linspace(10, 12, n)),
              "FLAT": [10.0] * n}
    p = panel(closes, {"UP": [30], "MID": [30], "FLAT": [30]})
    res = simulate_portfolio(p, NO_COSTS, trade_size=1000, max_positions=2, momentum_bars=10)
    assert set(res.trades["ticker"]) == {"UP", "MID"}
    assert list(res.skipped["ticker"]) == ["FLAT"] and res.skipped["reason"].iloc[0] == "no free slot"
    assert res.trades["entry_date"].iloc[0] == p["Close"].index[31]  # filled at the next bar's open


def test_cash_accounting_and_exit():
    closes = {"A": [10, 10, 10, 20, 20, 20]}
    p = panel(closes, {"A": [1]}, {"A": [3]})
    res = simulate_portfolio(p, NO_COSTS, trade_size=1000, max_positions=2)  # starts with $2,000
    t = res.trades.iloc[0]
    assert t["entry_price"] == 10 and t["exit_price"] == 20 and not t["open"]
    assert np.isclose(res.equity["equity"].iloc[-1], 3000)       # +$1,000 profit
    assert res.equity["positions"].iloc[-1] == 0


def test_costs_reduce_equity():
    closes = {"A": [10, 10, 10, 20, 20, 20]}
    p = panel(closes, {"A": [1]}, {"A": [3]})
    costed = simulate_portfolio(p, Costs(commission_pct=0.001, commission_min=6, slippage_pct=0.001), 1000, 2)
    assert costed.equity["equity"].iloc[-1] < 3000


def test_stopped_trading_position_is_closed():
    closes = {"A": [10.0] * 5 + [np.nan] * 30}
    p = panel(closes, {"A": [1]})
    res = simulate_portfolio(p, NO_COSTS, 1000, 1, stale_bars=5)
    assert res.trades["exit_reason"].iloc[0] == "stopped trading"
    assert np.isclose(res.equity["equity"].iloc[-1], 1000)


def test_summary_has_train_test_and_benchmark():
    n = 600
    closes = {"A": list(np.linspace(10, 30, n))}
    p = panel(closes, {"A": [5]})
    res = simulate_portfolio(p, NO_COSTS, 1000, 1)
    bench = pd.Series(np.linspace(100, 110, n), index=p["Close"].index)
    summary, yearly = summarise_portfolio(res, bench, "2021-01-01", "daily")
    assert set(summary["series"]) == {"strategy", "benchmark"}
    assert {"all", "train (<2021-01-01)", "test (>=2021-01-01)"} <= set(summary["period"])
    assert summary.query("period == 'all' and series == 'strategy'")["cagr"].iloc[0] > 0
    assert "difference" in yearly


def test_sleeves_keep_their_own_exits_and_priority():
    from asx_signals.backtest.portfolio import Sleeve
    closes = {"A": [10.0] * 12, "B": [10.0] * 12}
    p = panel(closes, {})
    idx, cols = p["Close"].index, p["Close"].columns
    f = lambda: pd.DataFrame(False, index=idx, columns=cols)
    e1, x1, e2, x2 = f(), f(), f(), f()
    e1.loc[idx[1], "A"] = True          # trend sleeve buys A
    e2.loc[idx[1], "B"] = True          # reversal sleeve buys B
    x1.loc[idx[4], "B"] = True          # trend sleeve's exit on B must NOT close the reversal position
    x2.loc[idx[6], "B"] = True          # reversal sleeve's own exit does
    res = simulate_portfolio(p, NO_COSTS, 1000, 2, sleeves=[Sleeve("trend", e1, x1), Sleeve("rev", e2, x2, priority=1)])
    b = res.trades.set_index("ticker").loc["B"]
    assert b["sleeve"] == "rev" and b["exit_date"] == idx[7]
    # one slot, both signal together: priority 0 wins
    e2.loc[idx[1], "A"] = True
    res1 = simulate_portfolio(p, NO_COSTS, 1000, 1, sleeves=[Sleeve("trend", e1, x1), Sleeve("rev", e2, x2, priority=1)])
    assert res1.trades.iloc[0]["sleeve"] == "trend"


def test_weekly_flags_land_on_last_trading_day_of_week():
    from asx_signals.backtest.runner import _to_daily
    days = pd.bdate_range("2024-03-25", "2024-04-05").drop(pd.Timestamp("2024-03-29"))  # Good Friday
    weekly = pd.Series([True, True], index=pd.to_datetime(["2024-03-29", "2024-04-05"]))
    out = _to_daily(weekly, days)
    assert list(out[out].index) == [pd.Timestamp("2024-03-28"), pd.Timestamp("2024-04-05")]



def test_risk_sizing_gives_calm_stocks_more_money():
    rng = np.random.default_rng(0)
    n = 80
    path = lambda vol: list(10 * np.cumprod(1 + vol * rng.standard_normal(n)))  # noqa: E731
    p = panel({"CALM": path(0.005), "MID": path(0.010), "WILD": path(0.040)},
              {"CALM": [70], "MID": [70], "WILD": [70]})

    def sizes(sizing):
        res = simulate_portfolio(p, NO_COSTS, max_positions=6, initial_cash=6000, sizing=sizing, risk_bars=40)
        tr = res.trades.set_index("ticker")
        return (tr["pnl"] / tr["ret"]).to_dict()   # cost basis of each position

    eq, rk = sizes("equal_weight"), sizes("risk")
    assert all(np.isclose(v, 1000) for v in eq.values())
    # MID has the median volatility -> normal size; CALM ~half the volatility -> ~2x; WILD hits the 0.5x floor
    assert np.isclose(rk["MID"], 1000) and 1500 < rk["CALM"] <= 2000 and np.isclose(rk["WILD"], 500)
