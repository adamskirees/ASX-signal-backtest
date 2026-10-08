import numpy as np
import pandas as pd

from asx_signals.lic import nta

SAMPLES = {
    "afi_weekly": ("Estimated net tangible asset (NTA) backing per share\nPre-Tax NTA per share (estimated)  $7.74\n"
                   "The Pre-Tax NTA is unaudited and indicative only.", (7.74, None)),
    "afi_monthly": ("Monthly net tangible asset (NTA) backing per share\nBefore Tax* After Tax*\n$8.03 $7.05\n"
                    "* The before and after tax numbers relate to the provision for deferred tax", (8.03, 7.05)),
    "arg_monthly": ("Net tangible asset (NTA) backing per share 30 September 31 August\nNTA per share1 $10.80 $10.96\n"
                    "NTA per share after unrealised tax provision2 $9.22 $9.29\nMarket commentary", (10.80, 9.22)),
    "arg_weekly": ("Pre-tax1 NTA per share $10.70 $10.65\nIn the table below, Argo provides its estimated pre-tax net",
                   (10.70, None)),
    "bki": ("Net Tangible Assets (NTA)\nPre-Tax NTA        $2.03\nPost Tax NTA         $1.84", (2.03, 1.84)),
    "mff": ("Net tangible assets (\"NTA\") per share\nNTA per share (pre-tax)3 $5.016 $4.999\n"
            "NTA per share (post-tax)4 $4.272 $4.254", (5.016, 4.272)),
    "mff_weekly": ("MFF advises its group weekly NTA per share as at Friday 2 October 2026 approximates $5.000\n"
                   "pre-tax (cum 11.0 cent per share fully franked final dividend) (30 June 2026 $4.999), and $4.261\n"
                   "post-tax.", (5.000, None)),
    "pic": ("NET TANGIBLE ASSET BACKING PER ORDINARY SHARE^\nNTA before tax $1.127\nNTA after tax $1.135", (1.127, 1.135)),
    "bki_monthly": ("Market Capitalisation     $1,461m\nDebt                $0\nNet Tangible Assets (NTA)\nBKI Share Price      $1.81\n"
                    "Pre-Tax NTA        $2.03\nPost Tax NTA         $1.84", (2.03, 1.84)),
    "wam": ("Net tangible assets (NTA) before tax\nper share\nSeptember 2026 131.08c\nAugust 2026 134.62c\n"
            "dividend of 4.8 cents per", (1.3108, None)),
    "cents": ("Net tangible assets before tax 175.36c\nNet tangible assets after tax 168.10c", (1.7536, 1.681)),
}


def test_parse_samples():
    for name, (text, (pre, post)) in SAMPLES.items():
        p, q = nta.parse_nta(text)
        assert (p is None if pre is None else abs(p - pre) < 1e-9), (name, p)
        assert (q is None if post is None else abs(q - post) < 1e-9), (name, q)


def test_as_at_dates():
    rel = pd.Timestamp("2026-10-08")
    assert nta.as_at_date("Weekly Estimated NTA as at 2 October 2026", rel) == pd.Timestamp("2026-10-02")
    assert nta.as_at_date("Weekly NTA estimate - Fri 2.10.26", rel) == pd.Timestamp("2026-10-02")
    assert nta.as_at_date("Weekly NTA - 02-10-26", rel) == pd.Timestamp("2026-10-02")
    assert nta.as_at_date("BKI September 2026 NTA and Monthly Report", rel) == pd.Timestamp("2026-09-30")
    assert nta.as_at_date("Daily Net Tangible Asset Statement", rel) == rel


def _hist(rows):
    return pd.DataFrame(rows, columns=nta.NTA_COLUMNS)


def test_states_discount_roll_forward_and_wide():
    idx = pd.bdate_range("2026-01-01", "2026-10-08")
    index = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    afi = pd.Series(6.82, index=idx)
    h = _hist([["AFI", pd.Timestamp("2026-10-02"), pd.Timestamp("2026-10-04"), 7.74, None, "w", "k1"]])
    s = nta.states(h, {"AFI": afi}, index, pd.Timestamp("2026-10-08"))[0]
    i0, i1 = index[index.index <= "2026-10-02"].iloc[-1], index.iloc[-1]
    assert abs(s.nta_est - 7.74 * i1 / i0) < 1e-9 and s.discount < -0.11 and not s.wide
    assert "below pre-tax NTA ($7.74 at 02 Oct" in s.short()
    # a 20% gap is wide
    s = nta.states(h, {"AFI": afi * 0.9}, None, pd.Timestamp("2026-10-08"))[0]
    assert s.wide and "below NTA" in s.reason
    # usual gap ~5%, now 12% -> wider than usual
    rows = [["X", d, d, 1.0, None, "m", f"k{i}"] for i, d in enumerate(pd.date_range("2026-01-31", periods=8, freq="ME"))]
    rows.append(["X", pd.Timestamp("2026-10-02"), pd.Timestamp("2026-10-03"), 1.0, None, "w", "kz"])
    px = pd.Series(0.95, index=idx)
    px.loc["2026-10-05":] = 0.88
    s = nta.states(_hist(rows), {"X": px}, None, pd.Timestamp("2026-10-08"))[0]
    assert s.avg is not None and abs(s.avg + 0.05) < 0.01 and s.wide and "wider than usual" in s.reason
    # a parse slip (NTA 10x the price) is ignored
    bad = _hist([["Y", pd.Timestamp("2026-10-02"), pd.Timestamp("2026-10-03"), 77.4, None, "w", "kb"],
                 ["Y", pd.Timestamp("2026-09-25"), pd.Timestamp("2026-09-26"), 7.70, None, "w", "ka"]])
    s = nta.states(bad, {"Y": afi}, None, pd.Timestamp("2026-10-08"))[0]
    assert s.nta_pre == 7.70


def test_newly_wide_and_message():
    d0, d1 = pd.Timestamp("2026-10-07"), pd.Timestamp("2026-10-08")
    prev = pd.DataFrame({"date": [d0, d0], "code": ["A", "B"], "wide": [True, False]})
    today = pd.DataFrame({"date": [d1, d1], "code": ["A", "B"], "wide": [True, True]})
    assert nta.newly_wide(today, prev) == ["B"]
    st = [nta.LicState("A", 6.82, d1, 7.74, None, pd.Timestamp("2026-10-02"), 7.80, -0.126, None, None, 1, False, ""),
          nta.LicState("B", 0.8, d1, 1.0, None, pd.Timestamp("2026-10-02"), 1.0, -0.2, None, None, 1, True, "20% below NTA")]
    title, body = nta.format_message(st, ["B"], d1)
    assert title.startswith("LIC discounts: 1 newly wide") and "<- NEW" in body
    tab = nta.sheet_tab(st, "now")
    assert tab.rows[tab.header_row + 1][0] == "B"


def test_fetch_new_with_fake_session():
    class R:
        def __init__(self, js=None, content=b"", code=200):
            self._js, self.content, self.status_code = js, content, code
        def json(self):
            return self._js
    items = [{"documentKey": "k1", "headline": "Weekly Estimated NTA as at 2 October 2026", "date": "2026-10-04T00:00:00Z"},
             {"documentKey": "k2", "headline": "Notification of buy-back", "date": "2026-10-07T00:00:00Z"},
             {"documentKey": "old", "headline": "NTA as at 25 September 2026", "date": "2026-09-27T00:00:00Z"}]
    class S:
        def get(self, url, headers=None, timeout=None):
            return R(content=b"pdf") if "file" in url else R({"data": {"items": items}})
    hist = _hist([["AFI", pd.Timestamp("2026-09-25"), pd.Timestamp("2026-09-27"), 7.7, None, "x", "old"]])
    new = nta.fetch_new(["AFI"], hist, session=S(), log=lambda m: None, reader=lambda data: SAMPLES["afi_weekly"][0])
    assert list(new["doc_key"]) == ["k1"] and new["pre_tax"].iloc[0] == 7.74
    assert new["as_at"].iloc[0] == pd.Timestamp("2026-10-02")


def test_alert_text_from_saved_rows():
    rows = pd.DataFrame([{"date": pd.Timestamp("2026-10-07"), "code": "AFI", "price": 6.8, "nta_pre": 7.74,
                          "nta_est": 7.70, "as_at": pd.Timestamp("2026-10-02"), "discount": -0.10, "discount_post": None,
                          "avg": None, "wide": False, "reason": ""},
                         {"date": pd.Timestamp("2026-10-08"), "code": "AFI", "price": 6.82, "nta_pre": 7.74,
                          "nta_est": 7.80, "as_at": pd.Timestamp("2026-10-02"), "discount": -0.126, "discount_post": None,
                          "avg": -0.09, "wide": False, "reason": ""}])
    t = nta.alert_text(rows)["AFI.AX"]
    assert t == "LIC: 13% below pre-tax NTA ($7.74 at 02 Oct, usually 9% below)"
