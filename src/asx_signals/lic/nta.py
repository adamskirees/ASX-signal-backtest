"""Listed investment companies (LICs): discount or premium of the share price to NTA.

An LIC has a fixed number of shares, so its price can drift well away from the value of what it owns
(its NTA, net tangible assets per share). LICs must publish their NTA on the ASX every month, and
most also publish a weekly (some a daily) estimate. Each day this module:

  1. reads each LIC's latest ASX announcements and parses any NTA report it hasn't seen yet
     (pre-tax NTA, and post-tax NTA when given), keeping a history in live/lic_nta.csv
  2. works out today's discount: price / NTA - 1, with the last reported pre-tax NTA rolled forward by
     the ASX 200's move since its "as at" date (an estimate until the next report)
  3. flags a WIDE gap: 15%+ below pre-tax NTA, or 5+ points wider than its own average
     (once there is enough history), and records it in live/lic_discounts.csv

The ASX feed only lists each company's latest five announcements, so checking daily (and keeping the
history) is what catches every report.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LIST_URL = "https://asx.api.markitdigital.com/asx-research/1.0/companies/{code}/announcements"
FILE_URL = "https://cdn-api.markitdigital.com/apiman-gateway/ASX/asx-research/1.0/file/{key}"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) asx-signals/1.0 (personal research; daily)"}
NTA_HEADLINE = re.compile(r"\bNTA\b|net tangible|net asset|investment update", re.I)
WIDE_DISCOUNT = -0.15          # 15%+ below pre-tax NTA
WIDER_THAN_USUAL = 0.05        # or 5 points wider than its own average...
MIN_HISTORY = 8                # ...once it has this many NTA reports
NTA_COLUMNS = ["code", "as_at", "released", "pre_tax", "post_tax", "headline", "doc_key"]

PRE = re.compile(r"pre[- ]?tax|before tax|before the provision|before (?:provision for )?(?:deferred )?tax", re.I)
POST = re.compile(r"post[- ]?tax|after tax|after (?:the )?(?:unrealised )?tax|after (?:provision|all) tax|after unrealised", re.I)
NTAWORD = re.compile(r"\bNTA\b|net tangible|net asset", re.I)
MONEY = re.compile(r"\$\s?(\d{1,4}(?:\.\d{1,4})?)|(\d{1,4}(?:\.\d{1,3})?)\s?(?:c\b|cents\b|cps\b)", re.I)
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def load_codes(path: Path | str) -> list[str]:
    out = []
    for line in Path(path).read_text().splitlines():
        c = line.split("#", 1)[0].strip().upper()
        if c:
            out.append(c.replace(".AX", ""))
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------ parsing

def as_at_date(headline: str, released: pd.Timestamp) -> pd.Timestamp:
    """'... as at 2 October 2026' / '30 September 2026' / 'Fri 2.10.26' / '02-10-26' -> date; else the release date."""
    h = headline or ""
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{4})", h)
    if m and m.group(2).lower() in MONTHS:
        return pd.Timestamp(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    m = re.search(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{2}|\d{4})\b", h)
    if m:
        y = int(m.group(3))
        y += 2000 if y < 100 else 0
        try:
            return pd.Timestamp(y, int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    m = re.search(r"\b([A-Za-z]+)\s+(\d{4})\b", h)            # 'September 2026' -> month end
    if m and m.group(1).lower() in MONTHS:
        return pd.Timestamp(int(m.group(2)), MONTHS[m.group(1).lower()], 1) + pd.offsets.MonthEnd(0)
    return pd.Timestamp(released).normalize()


def _money(m: re.Match) -> float:
    return float(m.group(1)) if m.group(1) else float(m.group(2)) / 100


PRICE_WORD = re.compile(r"share price|price|market cap|dividend|yield|portfolio|cash|debt", re.I)
MONTH_ROW = re.compile(r"^(January|February|March|April|May|June|July|August|September|October|November|December)"
                       r"\s+\d{4}\s+(.*)$", re.I)


def parse_nta(text: str) -> tuple[float | None, float | None]:
    """(pre-tax NTA, post-tax NTA) per share in dollars from a report's text.

    Pass 1: figures explicitly labelled pre-/post-tax (the nearest label on the line, or a
    'Before tax  After tax' table header on the line above). Pass 2, only for what is still missing:
    an unlabelled 'NTA per share $x' counts as pre-tax, and a 'Month YYYY 131.08c' row in a report
    that talks about NTA before tax (the WAM layout). The first figure of each kind wins (tables put
    the current period first); share prices, dividends and portfolio totals are never used."""
    pre = post = None
    lines = [ln.strip() for ln in text.splitlines()]
    for i, line in enumerate(lines):
        moneys = list(MONEY.finditer(line))
        if not moneys:
            continue
        ctx_prev = lines[i - 1] if i else ""
        if PRE.search(ctx_prev) and POST.search(ctx_prev) and not MONEY.search(ctx_prev) and len(moneys) >= 2 \
                and PRE.search(ctx_prev).start() < POST.search(ctx_prev).start():
            pre = pre if pre is not None else _money(moneys[0])
            post = post if post is not None else _money(moneys[1])
            continue
        if not (NTAWORD.search(line) or NTAWORD.search(ctx_prev)) or \
                (PRICE_WORD.search(line) and not (PRE.search(line) or POST.search(line))):
            continue
        nxt = lines[i + 1][:25] if i + 1 < len(lines) else ""
        for m in moneys:
            before, after = line[:m.start()], line[m.end():]
            if not after.strip():           # figure ends the line: its label may start the next line
                after = " " + nxt[:12]
            cands = [(m.start() - x.end(), "pre") for x in PRE.finditer(before)] + \
                    [(m.start() - x.end(), "post") for x in POST.finditer(before)]
            lab = min(cands)[1] if cands else None
            if lab is None:
                a = [(x.start(), "pre") for x in PRE.finditer(after)] + [(x.start(), "post") for x in POST.finditer(after)]
                lab = min(a)[1] if a and min(a)[0] < 30 else None
            v = _money(m)
            if lab is None or not (0.05 <= v <= 500):
                continue
            if lab == "pre" and pre is None:
                pre = v
                break
            if lab == "post" and post is None:
                post = v
                break
        if pre is not None and post is not None:
            return pre, post
    if pre is None:
        talks_pre = bool(PRE.search(text)) and bool(NTAWORD.search(text))
        for i, line in enumerate(lines):
            moneys = list(MONEY.finditer(line))
            if not moneys or PRICE_WORD.search(line) or POST.search(line):
                continue
            ctx_prev = lines[i - 1] if i else ""
            v = _money(moneys[0])
            if not (0.05 <= v <= 500):
                continue
            if NTAWORD.search(line[:moneys[0].start()]) or (NTAWORD.search(ctx_prev) and not MONEY.search(ctx_prev)
                                                             and not PRICE_WORD.search(ctx_prev)):
                pre = v
                break
            if talks_pre and MONTH_ROW.match(line):
                pre = v
                break
    return pre, post


def pdf_text(data: bytes, pages: int = 3) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages[:pages])


# ------------------------------------------------------------------ fetching

def fetch_new(codes: list[str], history: pd.DataFrame, session=None, log=print, reader=None) -> pd.DataFrame:
    """Parse NTA reports not yet in `history`. Returns the new rows."""
    import requests
    s = session or requests.Session()
    reader = reader or pdf_text
    seen = set(history["doc_key"]) if not history.empty else set()
    rows = []
    for code in codes:
        try:
            r = s.get(LIST_URL.format(code=code.lower()), headers=UA, timeout=30)
            items = r.json().get("data", {}).get("items", []) if r.status_code == 200 else []
        except Exception as exc:  # noqa: BLE001 - one LIC must not stop the rest
            log(f"{code}: announcements not reachable ({type(exc).__name__})")
            continue
        for it in items:
            key, head = it.get("documentKey", ""), it.get("headline", "")
            if not key or key in seen or not NTA_HEADLINE.search(head):
                continue
            released = pd.Timestamp(it.get("date", "")[:10]) if it.get("date") else pd.Timestamp.today().normalize()
            try:
                data = s.get(FILE_URL.format(key=key), headers=UA, timeout=60).content
                pre, post = parse_nta(reader(data))
            except Exception as exc:  # noqa: BLE001
                log(f"{code}: could not read '{head}' ({type(exc).__name__})")
                continue
            seen.add(key)
            if pre is None and post is None:
                log(f"{code}: no NTA figure found in '{head}'")
                continue
            rows.append({"code": code, "as_at": as_at_date(head, released), "released": released,
                         "pre_tax": pre, "post_tax": post, "headline": head, "doc_key": key})
            log(f"{code}: {head} -> pre-tax {pre}, post-tax {post}")
    return pd.DataFrame(rows, columns=NTA_COLUMNS)


def load_history(path: Path | str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=NTA_COLUMNS)
    return pd.read_csv(p, parse_dates=["as_at", "released"])


# ------------------------------------------------------------------ discounts

@dataclass
class LicState:
    code: str
    price: float | None
    price_date: pd.Timestamp | None
    nta_pre: float | None            # latest reported pre-tax NTA
    nta_post: float | None
    as_at: pd.Timestamp | None
    nta_est: float | None            # pre-tax NTA rolled forward by the index to the price date
    discount: float | None           # price / estimated pre-tax NTA - 1 (negative = discount)
    discount_post: float | None      # vs the latest post-tax NTA (not rolled forward)
    avg: float | None                # average discount at its past report dates
    n_reports: int
    wide: bool
    reason: str

    def short(self) -> str:
        """e.g. 'LIC: 12% below pre-tax NTA ($7.74 at 2 Oct, avg 9% below) WIDE'"""
        if self.discount is None:
            return "LIC: no NTA report found yet"
        word = "below" if self.discount < 0 else "above"
        s = f"LIC: {abs(self.discount):.0%} {word} pre-tax NTA (${self.nta_pre:.2f} at {self.as_at:%d %b}"
        if self.avg is not None:
            s += f", usually {abs(self.avg):.0%} {'below' if self.avg < 0 else 'above'}"
        s += ")"
        if self.wide:
            s += " - WIDE GAP"
        return s


def _close_on(close: pd.Series, d) -> float | None:
    c = close[close.index <= pd.Timestamp(d)]
    return float(c.iloc[-1]) if len(c) else None


def states(history: pd.DataFrame, closes: dict[str, pd.Series], index_close: pd.Series | None,
           as_of: pd.Timestamp) -> list[LicState]:
    out = []
    for code in sorted(set(history["code"])) if not history.empty else []:
        h = history[history["code"] == code].sort_values(["as_at", "released"])
        close = closes.get(code)
        price = _close_on(close, as_of) if close is not None else None
        pdate = close[close.index <= as_of].index[-1] if close is not None and price is not None else None
        pre_rows = h[h["pre_tax"].notna()]
        if close is not None:      # drop parse slips: NTA wildly away from the share price on its date
            ok = [(lambda px: px is None or 0.4 <= px / r.pre_tax <= 2.5)(_close_on(close, r.as_at))
                  for r in pre_rows.itertuples()]
            pre_rows = pre_rows[ok]
        last = pre_rows.iloc[-1] if len(pre_rows) else None
        post_rows = h[h["post_tax"].notna()]
        nta_post = float(post_rows.iloc[-1]["post_tax"]) if len(post_rows) else None
        nta_pre = float(last["pre_tax"]) if last is not None else None
        as_at = pd.Timestamp(last["as_at"]) if last is not None else None
        est = nta_pre
        if est is not None and index_close is not None and pdate is not None:
            i0, i1 = _close_on(index_close, as_at), _close_on(index_close, pdate)
            if i0 and i1 and pdate > as_at:
                est = nta_pre * i1 / i0
        disc = price / est - 1 if price and est else None
        dpost = price / nta_post - 1 if price and nta_post else None
        past = []
        if close is not None:
            for r in pre_rows.itertuples():
                px = _close_on(close, r.as_at)
                if px and r.pre_tax:
                    past.append(px / r.pre_tax - 1)
        avg = float(np.mean(past)) if len(past) >= MIN_HISTORY else None
        wide, reason = False, ""
        if disc is not None and disc <= WIDE_DISCOUNT:
            wide, reason = True, f"{abs(disc):.0%} below NTA"
        elif disc is not None and avg is not None and disc <= avg - WIDER_THAN_USUAL:
            wide, reason = True, f"{abs(disc - avg) * 100:.0f} points wider than usual"
        out.append(LicState(code, price, pdate, nta_pre, nta_post, as_at, est, disc, dpost, avg, len(pre_rows),
                            wide, reason))
    return out


def discount_rows(st: list[LicState], as_of: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame([{"date": pd.Timestamp(as_of).normalize(), "code": s.code, "price": s.price,
                          "nta_pre": s.nta_pre, "nta_est": s.nta_est, "as_at": s.as_at, "discount": s.discount,
                          "discount_post": s.discount_post, "avg": s.avg, "wide": s.wide, "reason": s.reason}
                         for s in st])


def newly_wide(today: pd.DataFrame, previous: pd.DataFrame) -> list[str]:
    """Codes that are WIDE today but weren't on the last recorded day before today."""
    if today.empty:
        return []
    prev = previous[previous["date"] < today["date"].max()] if not previous.empty else previous
    last = prev.sort_values("date").groupby("code").tail(1).set_index("code")["wide"] if not prev.empty else pd.Series(dtype=bool)
    return [r.code for r in today.itertuples() if r.wide and not bool(last.get(r.code, False))]


def format_message(st: list[LicState], new_wide: list[str], as_of: pd.Timestamp) -> tuple[str, str]:
    when = pd.Timestamp(as_of).strftime("%a %d %b %Y")
    wide = [s for s in st if s.wide]
    title = (f"LIC discounts: {len(new_wide)} newly wide - {when}" if new_wide
             else f"LIC discounts: {len(wide)} wide - {when}")
    lines = [f"{'Code':<5}{'Price':>8}{'NTA est':>9}{'vs NTA':>8}{'usual':>7}  as at"]
    for s in sorted(st, key=lambda x: x.discount if x.discount is not None else 9):
        if s.discount is None:
            lines.append(f"{s.code:<5}{'':>8}{'':>9}{'-':>8}{'':>7}  no NTA report yet")
            continue
        usual = f"{s.avg:+7.0%}" if s.avg is not None else f"{'-':>7}"
        flag = "  <- NEW" if s.code in new_wide else ("  wide" if s.wide else "")
        lines.append(f"{s.code:<5}{s.price:8.3f}{s.nta_est:9.3f}{s.discount:+8.1%}{usual}  "
                     f"{s.as_at:%d %b}{flag}")
    lines.append(f"\nWide = {abs(WIDE_DISCOUNT):.0%}+ below pre-tax NTA, or {WIDER_THAN_USUAL * 100:.0f}+ points wider than its "
                 f"usual gap ('usual' appears after {MIN_HISTORY} reports). NTA est = last report moved with the ASX 200.")
    return title, "\n".join(lines)


TAB = "LIC discounts"
TAB_COLUMNS = {"code": "Code", "price": "Price", "nta_pre": "Pre-tax NTA (reported)", "as_at": "NTA as at",
               "nta_est": "Pre-tax NTA (est. today)", "discount": "Price vs pre-tax NTA",
               "nta_post": "Post-tax NTA", "discount_post": "Price vs post-tax NTA", "avg": "Usual gap",
               "n_reports": "Reports collected", "reason": "Wide because"}


def sheet_tab(st: list[LicState], updated: str):
    from ..live.sheets import _table
    df = pd.DataFrame([s.__dict__ for s in st]) if st else pd.DataFrame(columns=list(TAB_COLUMNS))
    if not df.empty:
        df = df.sort_values("discount", na_position="last")
    pre = [["LIC discounts to NTA"], [f"Updated {updated}"],
           [f"Negative = share price below the value of the portfolio. Wide = {abs(WIDE_DISCOUNT):.0%}+ below pre-tax NTA "
            f"or {WIDER_THAN_USUAL * 100:.0f}+ points wider than usual. NTA is read from each LIC's ASX reports."]]
    return _table(TAB, df, TAB_COLUMNS, pct=["discount", "discount_post", "avg"],
                  price=["price", "nta_pre", "nta_est", "nta_post"], preamble=pre,
                  empty_note="No NTA reports collected yet.")


def load_discounts(path: Path | str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=["date", "code", "price", "nta_pre", "nta_est", "as_at", "discount",
                                     "discount_post", "avg", "wide", "reason"])
    return pd.read_csv(p, parse_dates=["date", "as_at"])


def alert_text(discounts: pd.DataFrame) -> dict[str, str]:
    """{ticker: 'LIC: ...'} from the latest recorded day, for the BUY alert lines."""
    if discounts.empty:
        return {}
    last = discounts.sort_values("date").groupby("code").tail(1)
    out = {}
    for r in last.itertuples():
        f = lambda v: None if v is None or (isinstance(v, float) and v != v) else v  # noqa: E731
        st = LicState(r.code, f(r.price), r.date, f(r.nta_pre), None, r.as_at if pd.notna(r.as_at) else None,
                      f(r.nta_est), f(r.discount), f(r.discount_post), f(r.avg), 0, bool(r.wide),
                      r.reason if isinstance(r.reason, str) else "")
        out[f"{r.code}.AX"] = st.short()
    return out
