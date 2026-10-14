import io, re, calendar, requests, pandas as pd
from pypdf import PdfReader
from asx_signals.data.store import DataStore
from asx_signals.data.bars import adjust
st = DataStore("data"); st.update(["BTI.AX", "SDR.AX"])
px = st.load("BTI.AX")["Close"]; sdr = st.load("SDR.AX")["Close"]
print("BTI price month-ends:", ", ".join(f"{i:%b%y} {v:.3f}" for i, v in px.resample("ME").last().loc["2015":].items()))
print("BTI low/high since 2015:", px.loc["2015":].min(), px.loc["2015":].idxmin().date(), px.max(), px.idxmax().date())
print("BTI last 10:", px.tail(10).round(3).to_dict())
print("SDR last:", sdr.tail(5).round(3).to_dict(), " 30 Sep:", sdr.loc[:"2026-09-30"].iloc[-1])
rows = []
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0"
for y in range(2015, 2027):
    for m in range(1, 13):
        if (y, m) > (2026, 9): break
        name = calendar.month_name[m]
        got = None
        for url in (f"https://bailador.com.au/assets/downloads/BTI_Monthly_Report_{name}_{y}.pdf",
                    f"https://bailador.com.au/assets/downloads/BTI_Monthly_Report_{name[:3]}_{y}.pdf",
                    f"https://bailador.com.au/assets/downloads/BTI_Monthly_Update_{name}_{y}.pdf"):
            try:
                r = S.get(url, timeout=20)
            except Exception:
                continue
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                got = (url, r.content); break
        if not got:
            rows.append({"month": f"{y}-{m:02d}", "found": False}); continue
        text = " ".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(got[1])).pages[:2])
        t = re.sub(r"\s+", " ", text)
        pre = re.search(r"\$?(\d\.\d{2,3})\s*(?:per share\s*)?\(?pre[- ]tax", t, re.I) or re.search(r"pre[- ]tax[^$\d]{0,60}\$?(\d\.\d{2,3})", t, re.I)
        disc = re.search(r"(\d{1,2}(?:\.\d)?)%\s*discount", t, re.I)
        snip = [t[max(0, k.start() - 80): k.start() + 80] for k in re.finditer(r"pre[- ]tax", t, re.I)][:2]
        rows.append({"month": f"{y}-{m:02d}", "found": True, "nta_pre": float(pre.group(1)) if pre else None,
                     "disc_txt": disc.group(1) if disc else None, "snip": " || ".join(snip)[:260]})
D = pd.DataFrame(rows)
f = D[D.found]
print(f"\nreports found: {len(f)} of {len(D)}")
me = px.resample("ME").last()
f = f.copy(); f["price"] = [me.get(pd.Period(mm).end_time.normalize(), None) if True else None for mm in f.month]
f["price"] = [me[me.index.to_period("M") == pd.Period(mm)].iloc[0] if (me.index.to_period("M") == pd.Period(mm)).any() else None for mm in f.month]
f["disc"] = f.price / f.nta_pre - 1
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 200)
print(f[["month", "nta_pre", "price", "disc", "disc_txt"]].to_string(index=False))
print("\nsnippets (first 6 and last 3):")
for r in pd.concat([f.head(6), f.tail(3)]).itertuples():
    print(r.month, "|", r.snip)
