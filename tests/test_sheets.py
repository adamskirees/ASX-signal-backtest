import math

import pandas as pd

from asx_signals.live.sheets import (CLOSED, OPEN, SIGNALS, SUMMARY, _cell, _col, build_tabs, explain_error,
                                     formats_for, sheet_id_from, write_tabs)
from asx_signals.live.tracker import COLUMNS, track_record


def _log():
    rows = [
        ("2026-09-01 08:40", "2026-09-01", "trend", "AAA.AX", "BUY", 10.0, "rank 1, score 0.95"),
        ("2026-09-01 08:40", "2026-09-01", "trend", "BBB.AX", "BUY", 20.0, "rank 2, score 0.90"),
        ("2026-09-01 08:40", "2026-09-01", "trend", "CCC.AX", "BUY_SKIPPED", 5.0, "no free slot"),
        ("2026-09-01 08:40", "2026-09-01", "trend", "DDD.AX", "BUY_FILTERED", 7.0, "weekly_trend"),
        ("2026-09-15 08:40", "2026-09-15", "trend", "BBB.AX", "SELL", 18.0, "stop loss"),
        ("2026-09-10 08:40", "2026-09-10", "reversal", "EEE.AX", "BUY", 2.0, "signal"),
    ]
    log = pd.DataFrame(rows, columns=COLUMNS)
    log["bar_date"] = pd.to_datetime(log["bar_date"])
    return log


def _bench():
    return pd.Series(100.0 + pd.RangeIndex(30) * 0.1, index=pd.bdate_range("2026-08-25", periods=30))


def _tabs():
    log = _log()
    rec = track_record(log, {"AAA.AX": 11.0, "EEE.AX": 2.5}, _bench())
    levels = {("trend", "AAA.AX"): (9.9, "20/50 EMA cross"), ("reversal", "EEE.AX"): (1.7, "stop loss")}
    return {t.name: t for t in build_tabs(log, rec, "Thu 01 Oct 2026", "STW.AX", levels)}


def test_tabs_and_contents():
    tabs = _tabs()
    assert list(tabs) == [SUMMARY, OPEN, CLOSED, SIGNALS]

    op = tabs[OPEN]
    assert op.rows[0][:2] == ["Strategy", "Ticker"]
    body = op.rows[1:]
    assert sorted(r[1] for r in body) == ["AAA.AX", "EEE.AX"]
    aaa = next(r for r in body if r[1] == "AAA.AX")
    assert math.isclose(aaa[op.rows[0].index("Return")], 0.10)
    h = op.rows[0]
    assert aaa[h.index("Sells if close below")] == 9.9 and aaa[h.index("Exit rule")] == "20/50 EMA cross"
    assert math.isclose(aaa[h.index("Distance to exit")], 9.9 / 11.0 - 1)

    cl = tabs[CLOSED]
    assert len(cl.rows) == 2 and cl.rows[1][1] == "BBB.AX"
    assert math.isclose(cl.rows[1][cl.rows[0].index("Return")], -0.10)
    assert cl.rows[1][cl.rows[0].index("Exit reason")] == "stop loss"
    assert cl.rows[1][cl.rows[0].index("Days held")] == 14

    sig = tabs[SIGNALS]
    assert len(sig.rows) == 1 + 6
    assert sig.rows[1][0] == "2026-09-15"          # newest first

    sm = tabs[SUMMARY]
    head = sm.rows[sm.header_row]
    by = {r[0]: dict(zip(head, r)) for r in sm.rows[sm.header_row + 1:]}
    assert set(by) == {"trend", "reversal", "All strategies"}
    assert by["trend"]["Open positions"] == 1 and by["trend"]["Closed trades"] == 1
    assert by["trend"]["Closed: win rate"] == 0 and by["trend"]["Skipped (no slot)"] == 1
    assert by["trend"]["Blocked by filters"] == 1 and by["trend"]["BUY signals"] == 2
    assert by["All strategies"]["Open positions"] == 2
    assert by["reversal"]["Closed: win rate"] == ""   # no closed trades -> blank, not NaN


def test_empty_log_still_builds():
    log = pd.DataFrame(columns=COLUMNS)
    log["bar_date"] = pd.to_datetime(log["bar_date"])
    tabs = {t.name: t for t in build_tabs(log, pd.DataFrame(), "now", "STW.AX")}
    assert tabs[OPEN].rows[1] == ["No open paper positions yet."]
    assert tabs[SIGNALS].rows[1] == ["No signals logged yet."]


def test_helpers():
    assert _col(0) == "A" and _col(25) == "Z" and _col(26) == "AA"
    assert _cell(float("nan")) == "" and _cell(pd.NaT) == "" and _cell(pd.Timestamp("2026-01-02")) == "2026-01-02"
    url = "https://docs.google.com/spreadsheets/d/1AbC-d_9xYz/edit#gid=0"
    assert sheet_id_from(url) == "1AbC-d_9xYz" and sheet_id_from(" 1AbC ") == "1AbC"
    fm = formats_for(_tabs()[OPEN])
    assert fm[0]["range"].startswith("A1:")
    assert any(f["format"].get("numberFormat", {}).get("type") == "PERCENT" for f in fm)
    assert "Share the sheet" in explain_error(Exception("APIError: [403]: PERMISSION_DENIED"),
                                              '{"client_email": "bot@x.iam.gserviceaccount.com"}')


class FakeWS:
    def __init__(self, title, values=None):
        self.title, self.values, self.calls = title, values or [], []

    def clear(self):
        self.values = []
        self.calls.append("clear")

    def resize(self, rows, cols):
        self.calls.append(("resize", rows, cols))

    def update(self, values, range_name, value_input_option):
        assert range_name == "A1" and value_input_option == "USER_ENTERED"
        assert len({len(r) for r in values}) == 1     # rectangular
        self.values = values

    def batch_format(self, f):
        self.calls.append("format")

    def freeze(self, rows):
        self.calls.append(("freeze", rows))

    def get_all_values(self):
        return self.values


class FakeSheet:
    url = "https://example/sheet"

    def __init__(self):
        self.tabs = [FakeWS("Sheet1"), FakeWS("My notes", [["keep me"]]), FakeWS(SIGNALS, [["old"]])]

    def worksheets(self):
        return list(self.tabs)

    def add_worksheet(self, title, rows, cols):
        ws = FakeWS(title)
        self.tabs.append(ws)
        return ws

    def del_worksheet(self, ws):
        self.tabs.remove(ws)

    def reorder_worksheets(self, order):
        self.tabs = list(order)


class FakeClient:
    def __init__(self):
        self.sheet = FakeSheet()

    def open_by_key(self, key):
        assert key == "abc123"
        return self.sheet


def test_write_tabs_rebuilds_ours_and_keeps_yours():
    client = FakeClient()
    url = write_tabs(list(_tabs().values()), "https://docs.google.com/spreadsheets/d/abc123/edit", {}, client=client)
    titles = [w.title for w in client.sheet.tabs]
    assert titles == [SUMMARY, OPEN, CLOSED, SIGNALS, "My notes"]     # blank Sheet1 removed, yours kept last
    sig = next(w for w in client.sheet.tabs if w.title == SIGNALS)
    assert sig.calls[0] == "clear" and sig.values[0][0] == "Bar date"
    assert next(w for w in client.sheet.tabs if w.title == "My notes").values == [["keep me"]]
    assert url == "https://example/sheet"


def test_summary_splits_live_from_seeded():
    log = _log()
    extra = pd.DataFrame([("2026-10-02 09:00", "2026-08-01", "trend", "ZZZ.AX", "BUY", 5.0, "seeded from backtest")],
                         columns=COLUMNS)
    extra["bar_date"] = pd.to_datetime(extra["bar_date"])
    log = pd.concat([log, extra], ignore_index=True)
    rec = track_record(log, {"AAA.AX": 11.0, "EEE.AX": 2.5, "ZZZ.AX": 6.0}, _bench())
    sm = {t.name: t for t in build_tabs(log, rec, "now", "STW.AX")}[SUMMARY]
    head = sm.rows[sm.header_row]
    by = {r[0]: dict(zip(head, r)) for r in sm.rows[sm.header_row + 1:]}
    assert by["trend"]["Open positions"] == 2 and by["trend - live signals only"]["Open positions"] == 1
    assert "reversal - live signals only" not in by and "All strategies - live signals only" in by
