import numpy as np
import pandas as pd

from asx_signals.config import StrategyConfig
from asx_signals.data.bars import adjust
from asx_signals.data.store import DataStore
from asx_signals.fundamentals.live import load
from asx_signals.live.radar import Market, RadarRow, format_radar
from asx_signals.live.scan import format_report, scan
from asx_signals.live.sheets import radar_tab
from asx_signals.signals.golden_cross import golden_cross
from conftest import make_daily, v_shape


def _scores(tmp_path):
    p = tmp_path / "fundamental_scores.csv"
    pd.DataFrame([{"ticker": "AAA.AX", "total": 33.4, "quality": 49, "growth": 27, "safety": 22, "value": 33,
                   "fscore": 4, "stale": False, "fy_end": "2026-06-30"},
                  {"ticker": "OLD.AX", "total": 70, "quality": 70, "growth": "", "safety": 70, "value": 70,
                   "fscore": "", "stale": True, "fy_end": "2025-06-30"}]).to_csv(p, index=False)
    return p


def test_load_and_text(tmp_path):
    f = load(_scores(tmp_path))
    assert f["AAA.AX"].short() == "fund 33/100 (Q49 G27 S22 V33 F4/9)"
    assert f["OLD.AX"].short().endswith("results overdue, update the download") and "G" not in f["OLD.AX"].detail()
    assert load(tmp_path / "missing.csv") == {}


def test_trend_buy_shows_fund_and_dividend_lines(tmp_path):
    daily = make_daily(v_shape())
    cfg = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20)
    i = int(np.flatnonzero(golden_cross(adjust(daily), cfg)["cross"] == 1)[0])
    store = DataStore(tmp_path)
    store.save("AAA.AX", daily.iloc[: i + 1])
    alerts, _ = scan(store, ["AAA.AX"], cfg, daily.index[i], held={}, fund=load(_scores(tmp_path)))
    _, body = format_report(cfg, alerts, daily.index[i], 1, 0, 25)
    assert "fund 33/100 (Q49 G27 S22 V33 F4/9)" in body and "no dividend in the last 12 months" in body
    assert "fund = fundamentals score" in body
    # without a scores file nothing about fundamentals is shown
    alerts, _ = scan(store, ["AAA.AX"], cfg, daily.index[i], held={})
    assert "fund" not in format_report(cfg, alerts, daily.index[i], 1, 0, 25)[1]


def test_radar_columns(tmp_path):
    cfg = StrategyConfig(name="r", timeframe="daily", fast=20, slow=200, kind="oversold_reversal",
                         reversal={"min_discount": 0.25})
    rows = [RadarRow(ticker="AAA.AX", close=1.0, trigger=1.1, gap=0.1, vs_slow=-0.3, off_high=-0.5,
                     low_vs_slow=-0.4, days_left=20, above_fast=False, turnover=1e6, triggered=False),
            RadarRow(ticker="BBB.AX", close=2.0, trigger=2.1, gap=0.05, vs_slow=-0.3, off_high=-0.5,
                     low_vs_slow=-0.4, days_left=20, above_fast=False, turnover=1e6, triggered=False)]
    _, body = format_radar(cfg, rows, Market(ok=True, pct=-0.01, ma_weeks=40, below=True), pd.Timestamp("2026-10-05"),
                           extras={"AAA.AX": (33.4, 0.052), "BBB.AX": (None, None)})
    line = next(ln for ln in body.splitlines() if ln.startswith("AAA.AX"))
    assert line.rstrip().endswith("33   5.2%") and "Fund" in body
    tab = radar_tab(rows, ["t"], fund=load(_scores(tmp_path)))
    hdr = tab.rows[tab.header_row]
    assert tab.rows[tab.header_row + 1][hdr.index("Fund score")] == 33
    assert tab.rows[tab.header_row + 2][hdr.index("Fund score")] == "no file"
