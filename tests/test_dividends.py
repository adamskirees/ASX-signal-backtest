import numpy as np
import pandas as pd

from asx_signals import dividends as divs


def _daily_with_dividends(divs_at: dict[str, float], start="2024-01-01", end="2025-10-15", price=10.0):
    idx = pd.bdate_range(start, end)
    close = pd.Series(price, index=idx)
    f = pd.Series(1.0, index=idx)
    for d, amt in divs_at.items():                  # Yahoo scales every price BEFORE the ex-date
        ex = idx[idx.searchsorted(pd.Timestamp(d))]
        f[f.index < ex] *= 1 - amt / price
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                         "AdjClose": close * f, "Volume": 1e6})


def test_history_yield_and_next_ex_date():
    daily = _daily_with_dividends({"2024-02-20": 0.20, "2024-08-20": 0.25, "2025-02-20": 0.22, "2025-08-20": 0.28})
    h = divs.dividend_history(daily)
    assert len(h) == 4 and np.allclose(h.values, [0.20, 0.25, 0.22, 0.28], atol=1e-9)
    i = divs.info(daily, pd.Timestamp("2025-10-10"), franking=1.0)
    assert np.isclose(i.trailing_yield, 0.05)                      # 0.22 + 0.28 on a $10 price
    assert np.isclose(i.gross_yield, 0.05 / 0.7)                   # fully franked, 30% company tax
    assert i.next_ex.month == 2 and i.next_ex.year == 2026 and np.isclose(i.next_amount, 0.22)
    assert not i.in_window and i.payments_per_year == 2
    j = divs.info(daily, pd.Timestamp("2025-06-01"))
    assert j.next_ex.month == 8 and j.in_window and j.gross_yield is None
    assert "yield 5.0%" in i.short() and "Feb 2026" in i.short() and "*window*" in j.short()


def test_no_dividends_and_franking_file(tmp_path):
    daily = _daily_with_dividends({})
    i = divs.info(daily, pd.Timestamp("2025-10-10"))
    assert i.trailing_yield == 0.0 and i.next_ex is None and "no dividend" in i.short()
    p = tmp_path / "franking.csv"
    p.write_text("# comment\nticker,franking_pct\nCBA.AX,100\nANZ,70%\nXYZ.AX,\n")
    assert divs.load_franking(p) == {"CBA.AX": 1.0, "ANZ.AX": 0.7}
