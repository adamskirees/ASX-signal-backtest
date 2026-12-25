import numpy as np
import pandas as pd

from asx_signals.data.store import DataStore
from asx_signals.fundamentals.live import FundInfo
from asx_signals.live import best
from asx_signals.live.tracker import COLUMNS
from conftest import make_daily

T, W = "daily_fast_wk_state", "weekly_long_state"
DAY = pd.Timestamp("2026-12-25")


def log_rows(rows):
    return pd.DataFrame([dict(zip(COLUMNS, r)) for r in rows], columns=COLUMNS).assign(
        bar_date=lambda d: pd.to_datetime(d["bar_date"]))


def fund(total):
    return FundInfo(total, 60, 60, 60, 60, 7, False, None)


def test_star_first_skipped_included_and_partner_shown(tmp_path):
    log = log_rows([
        ("x", "2026-12-11", T, "EBO.AX", "BUY_SKIPPED", 17.97, "no free slot (rank 3, score 0.73)"),   # last week
        ("x", "2026-12-25", W, "EBO.AX", "BUY_SKIPPED", 18.88, "no free slot (rank 6, score 0.73), north star"),
        ("x", "2026-12-24", T, "HIGH.AX", "BUY", 5.00, "rank 1, score 0.99"),       # great score, no star
        ("x", "2026-12-21", T, "PENY.AX", "BUY_SKIPPED", 0.50, "no free slot (rank 2, score 0.90)"),
        ("x", "2026-12-24", T, "OLD.AX", "BUY_FILTERED", 5.00, "weekly_trend"),     # filtered: not a BUY
        ("x", "2026-12-10", W, "GONE.AX", "BUY", 5.00, "rank 1, score 0.99"),       # outside the week
        ("x", "2026-12-24", "reversal_daily_selloff", "REV.AX", "BUY", 5.00, "rank 1, score 0.99"),
    ])
    st = DataStore(tmp_path)
    st.save("EBO.AX", make_daily(np.linspace(15, 19, 300), start="2025-11-10"))
    st.save("PENY.AX", make_daily(np.linspace(0.4, 0.55, 300), start="2025-11-10"))
    ps = best.picks(log, DAY, {"EBO.AX": fund(55), "HIGH.AX": fund(80)}, st, lics=set())
    assert [p.ticker for p in ps] == ["HIGH.AX", "EBO.AX", "PENY.AX"]   # points: 89.5, 79, 52.5
    ebo = ps[1]
    assert ebo.star and not ebo.in_paper and ebo.signals == ["trend 11 Dec", "weekly #6 25 Dec"]
    assert ebo.first_price == 18.88 and ebo.close is not None
    title, body = best.format_message(ps, DAY)
    assert title.startswith("Best signals this week: top 3 of 3 (1 \u2b50)")
    assert "2. \u2b50 EBO.AX" in body and body.startswith("1. HIGH.AX") and "paper full" in body and "in paper portfolio" in body
    assert "under $1, speculative" in body.split("3. PENY.AX")[1]
    assert "HIGH.AX ?" in body          # no price data: still listed
    assert best.LEGEND in body


def test_holiday_friday_weekly_row_and_no_future_star():
    log = log_rows([("x", "2026-12-08", T, "NEM.AX", "BUY_SKIPPED", 160.0, "no free slot (rank 2, score 0.80)"),
                    ("x", "2026-12-24", T, "NEM.AX", "BUY_SKIPPED", 167.0, "no free slot (rank 1, score 0.82)"),
                    ("x", "2026-12-25", W, "NEM.AX", "BUY_SKIPPED", 167.0, "no free slot (rank 4, score 0.80)"),
                    ("x", "2027-01-08", W, "LATE.AX", "BUY", 5.0, "rank 1, score 0.9")])
    ps = best.picks(log, pd.Timestamp("2026-12-24"), lics=set())       # bar is Thursday, weekly row is Friday
    assert [p.ticker for p in ps] == ["NEM.AX"]
    assert ps[0].star and ps[0].signals == ["trend #1 24 Dec", "weekly #4 25 Dec"]
    # on Thursday itself (no Friday row yet) the later weekly row must not make a star
    ps2 = best.picks(log[log["bar_date"] < "2026-12-25"], pd.Timestamp("2026-12-24"), lics=set())
    assert not ps2[0].star


def test_empty_week():
    title, body = best.format_message(best.picks(log_rows([]), DAY), DAY)
    assert "none" in title and "No trend or weekly BUY" in body
