"""Fundamentals import, on small made-up files in the broker export formats (never real data)."""
import json
from types import SimpleNamespace

import pandas as pd

from asx_signals.fundamentals import drive
from asx_signals.fundamentals.coverage import coverage, coverage_tabs, report_text, sanity_issues
from asx_signals.fundamentals.parse import known_by_dates, parse_folder, ticker_from_name
from asx_signals.fundamentals.readers import read_workbook

PERIODS = ["06/22", "06/23", "06/24", "06/25", "06/26"]


def _ssml(sheets: dict) -> str:
    """Excel 2003 XML, like the broker's '.xls' downloads."""
    ws = []
    for name, rows in sheets.items():
        body = "".join("<Row>" + "".join(f'<Cell><Data ss:Type="String">{c}</Data></Cell>' for c in r) + "</Row>"
                       for r in rows)
        ws.append(f'<Worksheet ss:Name="{name}"><Table>{body}</Table></Worksheet>')
    return ('<?xml version="1.0"?>\n<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" '
            'xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">' + "".join(ws) + "</Workbook>")


def _grid(code, items, periods=PERIODS):
    rows = [["ASX Code", "Company Name", "Item"] + periods]
    rows += [[code, "Test Co", item] + [str(v) for v in vals] for item, vals in items.items()]
    return rows


def _financials(code="TST", periods=PERIODS, revenue=(100, 110, 1210, 130, 140), dps=(5, 5, 6, 6, 7),
                first="Operating Revenue", price_row="Share Price - Year End"):
    n = len(periods)
    return _ssml({
        "Profit Loss": _grid(code, {first: revenue[:n], "Reported NPAT After Abnormals": [10] * n}, periods),
        "Balance Sheet": _grid(code, {"Total Assets": [500] * n, "Total Equity": [300] * n}, periods),
        "Cash Flow": _grid(code, {"Operating Cashflow": [20] * n}, periods),
        "Per Share Statisticts": _grid(code, {"DPS (cents)": dps[:n]}, periods),
        "Ratio Analysis": _grid(code, {price_row: ["1.00"] * n}, periods),
    })


def _xlsx(path, rows, sheet="Sheet1"):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    for r in rows:
        ws.append(r)
    wb.save(path)


def _folder(tmp_path):
    (tmp_path / "financialdownload_-_1.xls").write_text(_financials())
    _xlsx(tmp_path / "TST_dividends.xlsx",
          [["Dividend Ex Date", "Pay Date", "Balance Date", "Dividend Type", "Cent Per Share", "Currency",
            "Franked %", "Note"],
           ["01/09/2025", "20/09/2025", "30/06/2025", "Final", "6", "AUD", "100", ""],
           ["01/03/2026", "20/03/2026", "31/12/2025", "Interim", "6", "AUD", "50", ""]], sheet="Dividend History")
    _xlsx(tmp_path / "TST_announcements.xlsx",
          [["", "20/08/2026", "08:00", "12", "!", "", "Full Year Results Announcement"],
           ["", "21/08/2026", "09:00", "3", "", "", "Change of Director's Interest Notice"]])
    _xlsx(tmp_path / "dividendhistory.xlsx", [["Dividend Ex Date", "Cent Per Share"], ["01/09/2025", "3"]],
          sheet="Dividend History")
    # a nil payer: financials only, no dividends
    (tmp_path / "financialdownload_-_2.xls").write_text(_financials("NIL", dps=(0, 0, 0, 0, 0)))
    return tmp_path


def test_reads_spreadsheetml_and_xlsx(tmp_path):
    p = tmp_path / "x.xls"
    p.write_text(_financials())
    wb = read_workbook(p)
    assert wb["Profit Loss"][0][:4] == ["ASX Code", "Company Name", "Item", "06/22"]
    q = tmp_path / "y.xlsx"
    _xlsx(q, [["a", 1], ["b", 2]])
    assert read_workbook(q)["Sheet1"] == [["a", "1"], ["b", "2"]]


def test_ticker_from_name():
    known = {"WTC.AX", "QBE.AX"}
    assert ticker_from_name("WTC_dividends.xls", known) == "WTC.AX"
    assert ticker_from_name("qbe announcements.xlsx", known) == "QBE.AX"
    assert ticker_from_name("WTECH_announcement.xlsx", known) is None
    assert ticker_from_name("dividendhistory_1.xls", known) is None


def test_parse_folder_and_coverage(tmp_path):
    folder = _folder(tmp_path)
    known = {"TST.AX", "NIL.AX", "WTC.AX"}
    parsed = parse_folder(sorted(folder.iterdir()), known)
    fin = parsed.financials
    assert set(fin["ticker"]) == {"TST.AX", "NIL.AX"}
    assert set(fin["period_type"]) == {"FY"} and set(fin["layout"]) == {"industrial"}
    assert fin["period_end"].max() == pd.Timestamp("2026-06-30")
    assert len(parsed.dividends) == 2 and parsed.dividends["franked"].tolist() == [1.0, 0.5]
    assert parsed.announcements["price_sensitive"].tolist() == [True, False]
    notes = {f["file"]: f["note"] for f in parsed.files}
    assert "rename e.g. WTC_dividends.xls" in notes["dividendhistory.xlsx"]

    kb = known_by_dates(fin, parsed.announcements)
    k = kb[(kb["ticker"] == "TST.AX") & (kb["period_end"] == pd.Timestamp("2026-06-30"))].iloc[0]
    assert k["known_by"] == pd.Timestamp("2026-08-20") and k["known_by_source"] == "announcement"
    k = kb[(kb["ticker"] == "TST.AX") & (kb["period_end"] == pd.Timestamp("2025-06-30"))].iloc[0]
    assert k["known_by"] == pd.Timestamp("2025-08-30") and k["known_by_source"].startswith("estimated")

    issues = [i for i in sanity_issues(fin) if i["ticker"] == "TST.AX"]
    assert len(issues) == 1 and issues[0]["period_end"] == pd.Timestamp("2024-06-30")

    cov = coverage(parsed, ["TST.AX", "NIL.AX", "WTC.AX"], today=pd.Timestamp("2026-10-05")).set_index("ticker")
    assert cov.loc["TST.AX", "dividend_file"].startswith("yes, 2 dividends")
    assert "no half-year file" in cov.loc["TST.AX", "status"]
    assert "Operating Revenue looks 10x" in cov.loc["TST.AX", "issues"]
    assert cov.loc["NIL.AX", "dividend_file"] == "none (pays nil)"
    assert cov.loc["WTC.AX", "status"] == "no financial file yet"
    # a year later both are stale
    later = coverage(parsed, ["TST.AX"], today=pd.Timestamp("2027-10-05")).set_index("ticker")
    assert "FY stale" in later.loc["TST.AX", "status"]

    text = report_text(coverage(parsed, ["TST.AX", "NIL.AX", "WTC.AX"]), parsed.files)
    assert "TST.AX" in text and "dividendhistory.xlsx" in text and "1210" not in text   # no figures
    tabs = coverage_tabs(coverage(parsed, ["TST.AX", "WTC.AX"]), parsed.files, [], "now")
    assert [t.name for t in tabs] == ["Fundamentals", "Fundamentals files"]
    assert tabs[0].rows[-1][0] == "WTC.AX"    # stocks without files last


def test_half_year_bank_and_missing_dividends(tmp_path):
    (tmp_path / "a.xls").write_text(_financials("BNK", periods=["12/24", "12/25"], first="Net Interest Income",
                                                price_row="Share Price - Interim", dps=(10, 11)))
    parsed = parse_folder([tmp_path / "a.xls"], {"BNK.AX"})
    assert set(parsed.financials["period_type"]) == {"HY"} and set(parsed.financials["layout"]) == {"bank"}
    cov = coverage(parsed, ["BNK.AX"], today=pd.Timestamp("2026-10-05")).set_index("ticker")
    assert cov.loc["BNK.AX", "dividend_file"].startswith("MISSING")


def test_newest_download_wins(tmp_path):
    (tmp_path / "old.xls").write_text(_financials(periods=["06/24", "06/25"], revenue=(100, 999)))
    (tmp_path / "new.xls").write_text(_financials(periods=["06/25", "06/26"], revenue=(120, 130)))
    fin = parse_folder([tmp_path / "old.xls", tmp_path / "new.xls"], {"TST.AX"}).financials
    rev = fin[(fin["item"] == "Operating Revenue")].set_index("period_end")["value"]
    assert rev[pd.Timestamp("2025-06-30")] == 120 and len(rev) == 3     # restated value from the newer file


def test_drive_download_with_fake_session(tmp_path):
    files = {"root": [{"id": "f1", "name": "WTC_dividends.xls", "mimeType": "application/vnd.ms-excel",
                       "modifiedTime": "2026-10-01T00:00:00Z"},
                      {"id": "d1", "name": "old", "mimeType": drive.FOLDER},
                      {"id": "p1", "name": "notes.pdf", "mimeType": "application/pdf"}],
             "d1": [{"id": "g1", "name": "QBE fin", "mimeType": drive.GSHEET, "modifiedTime": "2025-01-01T00:00:00Z"}]}

    class Sess:
        def get(self, url, params=None, timeout=None):
            if url == drive.API:
                fid = params["q"].split("'")[1]
                return SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                                       json=lambda: {"files": files[fid]})
            return SimpleNamespace(status_code=200, content=url.encode())

    paths, modified, skipped = drive.download({}, "https://drive.google.com/drive/folders/root?usp=x", tmp_path,
                                              sess=Sess())
    names = sorted(p.name for p in paths)
    assert names == ["QBE fin.xlsx", "WTC_dividends.xls"]
    assert skipped == [{"path": "notes.pdf", "reason": "not a spreadsheet"}]
    gs = next(p for p in paths if p.name == "QBE fin.xlsx")
    assert gs.read_bytes().endswith(b"/g1/export") and modified[str(gs)] == "2025-01-01T00:00:00Z"
    assert drive.folder_id_from("abc123") == "abc123"
    assert "Enable the Google Drive API" in drive.explain_error(Exception("SERVICE_DISABLED"), json.dumps({}))


def test_off_watchlist_file_names_and_no_false_units_flags(tmp_path):
    # profit swings are normal; only slow-moving lines with steady neighbours are checked
    (tmp_path / "f.xls").write_text(_financials("OFF", revenue=(100, 110, 120, 130, 140)))
    _xlsx(tmp_path / "OFF_announcements.xlsx", [["", "20/08/2026", "08:00", "12", "!", "", "Annual Report"]])
    parsed = parse_folder(sorted(tmp_path.iterdir()), {"WTC.AX"})       # OFF is not on the watchlist
    assert parsed.announcements["ticker"].tolist() == ["OFF.AX"]
    assert sanity_issues(parsed.financials) == []


def _fin_rows(t, pe, ptype, items, layout="industrial"):
    return [{"ticker": t, "period_end": pd.Timestamp(pe), "period_type": ptype, "layout": layout, "sheet": sh,
             "item": it, "value": v, "source": "x", "modified": ""} for (sh, it), v in items.items()]


def _co(t, roe, eps_prev, eps, gearing, hy=None):
    from asx_signals.fundamentals import score as fs
    base = {(fs.RA, "ROE (%)"): roe, (fs.PL, "EPS Adjusted (cents/share)"): eps, (fs.RA, "Net Gearing (%)"): gearing,
            (fs.RA, "BV per Share ($)"): 1.0, (fs.GR, "EPS Adj 1 Year (%)"): (eps / eps_prev - 1) * 100,
            (fs.BS, "Total Assets"): 100, (fs.BS, "Total Equity"): 50, (fs.PL, "Operating Revenue"): 80,
            (fs.PL, "EBIT"): 10 + roe / 10, (fs.PL, "Net Profit after Tax Before Abnormals"): roe / 2,
            (fs.CF, "Net Operating Cashflows"): roe}
    prev = {**base, (fs.PL, "EPS Adjusted (cents/share)"): eps_prev, (fs.RA, "ROE (%)"): roe - 1,
            (fs.PL, "Net Profit after Tax Before Abnormals"): roe / 2 - 1, (fs.PL, "EBIT"): 10}
    rows = _fin_rows(t, "2024-06-30", "FY", prev) + _fin_rows(t, "2025-06-30", "FY", base)
    if hy:
        rows += _fin_rows(t, "2024-12-31", "HY", {(fs.PL, "EPS Adjusted (cents/share)"): hy[0]})
        rows += _fin_rows(t, "2025-12-31", "HY", {(fs.PL, "EPS Adjusted (cents/share)"): hy[1]})
    return rows


def test_score_ranks_point_in_time_and_ttm():
    from asx_signals.fundamentals import score as fs
    rows = []
    for i, t in enumerate(["A.AX", "B.AX", "C.AX", "D.AX", "E.AX"]):
        rows += _co(t, roe=5 + 5 * i, eps_prev=10, eps=10 + i, gearing=50 - 10 * i, hy=(5, 5 + 2 * i))
    w = fs.wide(pd.DataFrame(rows))
    prices = {t: 1.0 for t in ["A.AX", "B.AX", "C.AX", "D.AX", "E.AX"]}
    # before the Dec-25 half is known (period end + 2 months = end Feb 26): FY EPS only
    m = fs.metrics_at(w, pd.Timestamp("2026-01-15"), prices).set_index("ticker")
    assert abs(m.loc["E.AX", "earn_yield"] - 14) < 1e-9 and m["hy_eps_g"].isna().all()
    # after: TTM EPS = FY 14 + new half 13 - old half 5 = 22 -> 22% earnings yield at $1
    m = fs.metrics_at(w, pd.Timestamp("2026-03-15"), prices).set_index("ticker")
    assert abs(m.loc["E.AX", "earn_yield"] - 22) < 1e-9 and abs(m.loc["E.AX", "hy_eps_g"] - 160) < 1e-9
    s = fs.current_scores(w, prices, pd.Timestamp("2026-03-15"))
    assert list(s["ticker"])[0] == "E.AX" and list(s["ticker"])[-1] == "A.AX"
    assert s[fs.SUBSCORES + ["total"]].max().max() <= 100 and s["fscore"].between(0, 9).all()
    # nothing is known before the first annual result
    assert fs.metrics_at(w, pd.Timestamp("2024-07-01"), prices).empty
    h = fs.history(w, pd.DataFrame({t: [1.0] for t in prices}, index=[pd.Timestamp("2024-01-01")]),
                   start="2025-06-30", end="2026-03-31")
    assert h["date"].min() == pd.Timestamp("2025-06-30") and set(h["ticker"]) == set(prices)
    tab = fs.score_tab(s, "now", {"E.AX": "held trend"})
    assert tab.rows[tab.header_row + 1][:2] == ["E.AX", "held trend"]
    assert "ROE 25%" in fs.reasons(s.iloc[0])


def test_banks_with_few_peers_use_shared_measures_only():
    from asx_signals.fundamentals import score as fs
    rows = []
    for i, t in enumerate(["A.AX", "B.AX", "C.AX", "D.AX", "E.AX"]):
        rows += _co(t, roe=5 + 5 * i, eps_prev=10, eps=10 + i, gearing=20)
    rows += _co("BNK.AX", roe=12, eps_prev=10, eps=11, gearing=0)
    df = pd.DataFrame(rows)
    df.loc[df["ticker"] == "BNK.AX", "layout"] = "bank"
    s = fs.score(fs.metrics_at(fs.wide(df), pd.Timestamp("2026-01-15"), {})).set_index("ticker")
    assert s.loc["BNK.AX", "quality"] == s.loc["BNK.AX", "quality"]      # ROE ranked against everyone
    assert pd.isna(s.loc["BNK.AX", "safety"])                            # no bank peers for equity/assets
