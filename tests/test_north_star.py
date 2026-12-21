import pandas as pd

from asx_signals.config import StrategyConfig
from asx_signals.live.scan import Alert, format_report, tag_north_stars
from asx_signals.live.tracker import COLUMNS

T, W = "daily_fast_wk_state", "weekly_long_state"
DAY = pd.Timestamp("2026-12-11")


def buy(ticker, strategy, date=DAY, **kw):
    a = Alert(ticker=ticker, strategy=strategy, action="BUY", bar_date=date, close=10.0, fast_ma=9.0, slow_ma=8.0, **kw)
    a.rank, a.score = 1, 0.9
    return a


def log_rows(rows):
    return pd.DataFrame([dict(zip(COLUMNS, r)) for r in rows], columns=COLUMNS).assign(
        bar_date=lambda d: pd.to_datetime(d["bar_date"]))


def test_partner_buy_in_the_log_within_four_weeks():
    log = log_rows([("x", "2026-12-01", W, "AAA.AX", "BUY_SKIPPED", 9.5, "no free slot (rank 3, score 0.8)"),
                    ("x", "2026-10-30", W, "BBB.AX", "BUY", 9.5, "rank 1, score 0.8"),          # 6 weeks back
                    ("x", "2026-12-04", W, "CCC.AX", "BUY_FILTERED", 9.5, "40-week avg not rising"),
                    ("x", "2026-12-04", T, "DDD.AX", "BUY", 9.5, "rank 1, score 0.8")])          # same strategy
    batch = {T: [buy("AAA.AX", T), buy("BBB.AX", T), buy("CCC.AX", T), buy("DDD.AX", T)]}
    assert tag_north_stars(batch, log) == 1
    a = batch[T][0]
    assert a.north_star == "weekly BUY 01 Dec as well"
    assert [x.north_star for x in batch[T][1:]] == ["", "", ""]


def test_same_day_pair_tags_both_and_skipped_counts():
    t, w = buy("SHL.AX", T, skipped=True), buy("SHL.AX", W)
    other = buy("ZZZ.AX", W)
    assert tag_north_stars({T: [t], W: [w, other]}, None) == 2
    assert t.north_star.startswith("weekly BUY 11 Dec") and w.north_star.startswith("daily trend BUY 11 Dec")
    assert other.north_star == ""


def test_report_shows_the_star_and_legend():
    a = buy("GMD.AX", W)
    a.north_star = "daily trend BUY 07 Dec as well"
    cfg = StrategyConfig(name=W, timeframe="weekly", fast=10, slow=40)
    _, body = format_report(cfg, [a], DAY, 1)
    assert "NORTH STAR" in body.splitlines()[0] and "daily trend BUY 07 Dec" in body
    assert "both gave this stock a BUY within 4 weeks" in body
    _, plain = format_report(cfg, [buy("XYZ.AX", W)], DAY, 1)
    assert "NORTH STAR" not in plain
