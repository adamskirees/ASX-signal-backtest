"""Universe check: which liquid ASX stocks are missing from config/watchlist.txt?
Sources: S&P/ASX 300 constituents (FNArena, Nov 2026) + the full ASX listed-company directory (if reachable).
Liquidity = median daily $ turnover (Close x Volume), the same measure the strategies' $500k filter uses."""
import io
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from asx_signals.config import load_watchlist

ASX300 = """360 4DX A2M A4N AAI ABB ABG ACL AEF AEL AGL AIA ALD ALK ALL ALQ ALX AMC AMP ANN ANZ AOV APA APE APZ ARB ARF ARU
ASB ASX AUB AYA AZJ BC8 BEN BGA BGL BHP BMN BNZ BOE BOQ BPT BRE BRG BSL BVS BWP BXB CAR CAT CBA CBO CCL CCP CDA CGF CHC
CHN CIA CIP CKF CLW CMM CMW CNI CNU COH COL CPU CQE CQR CSC CSL CU6 CUV CWY CXO CYL DBI DDR DGT DMP DNL DOW DPM DRO DRR
DTL DVP DXI DXS DYL EBO EDV EIQ ELD ELS ELV EMR EOS EQR EQT EVN EVT FBU FFM FLT FMG FPH FPR GDG GGP GLF GMD GMG GNC GNG
GNP GOZ GPT GQG GWA GYG HDN HLI HMC HSN HUB HVN IAG IDX IEL IFT IGO ILU IMD IMR INA ING IPH IPX IRE JBH JDO JHX KAR KCN
KLS L1G LIC LIN LLC LNW LOV LTR LYC MAF MAH MAQ MFG MGH MGR MI6 MIN MLX MMS MND MP1 MPL MQG MSB MTS MYS NAB NAN NCK NEC
NEM NEU NGI NHC NHF NIC NST NUF NWH NWL NWS NXG NXT OBM OML ORA ORG ORI PDI PDN PLS PME PMT PMV PNI PNR PNV PPT PRN PRU
PWH PXA PYC QAN QBE QRI RDX REA REG REH RFF RGN RHC RIC RIO RMD RMS RPL RRL RSG RWC S32 SBM SCG SDF SDR SEK SFR SGH SGM
SGP SHL SHV SIG SIQ SKG SKS SLC SLX SMI SMR SNL SOL SPK SRG SRL SSM STO SUL SUN SX2 SXE TAH TCG TCL TEA TLC TLS TLX TNE
TPG TPW TUA TWE TYR UNI VAU VCX VEA VGN VNT VSL VUL WA1 WAF WBC WBT WDS WEB WES WGX WHC WOR WOW WPR WTC XRO XYZ YAL ZIP""".split()
MIN_T = 500_000
WATCH = {t.replace(".AX", "") for t in load_watchlist()}
A300 = set(ASX300)


def directory():
    """Full list of ASX-listed companies (code, name, industry). Tries the ASX's own files."""
    urls = ["https://asx.api.markitdigital.com/asx-research/1.0/companies/directory/file?access_token=83ff96335c2d45a094df02a206a39ff4",
            "https://www.asx.com.au/asx/research/ASXListedCompanies.csv"]
    for u in urls:
        try:
            r = requests.get(u, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            txt = r.text
            lines = txt.splitlines()
            start = next(i for i, l in enumerate(lines) if "ASX code" in l or "ASX Code" in l or l.lower().startswith("asx code") or "Company name" in l)
            df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
            df.columns = [c.strip().lower() for c in df.columns]
            code = next(c for c in df.columns if "code" in c)
            name = next((c for c in df.columns if "name" in c), None)
            ind = next((c for c in df.columns if "industry" in c or "gics" in c), None)
            out = pd.DataFrame({"code": df[code].astype(str).str.strip().str.upper(),
                                "name": df[name] if name else "", "industry": df[ind] if ind else ""})
            out = out[out.code.str.fullmatch(r"[A-Z0-9]{3}")]
            print(f"directory: {len(out)} companies from {u.split('?')[0]}")
            return out
        except Exception as e:  # noqa: BLE001
            print(f"directory failed ({u.split('?')[0]}): {type(e).__name__} {e}"[:200])
    return pd.DataFrame(columns=["code", "name", "industry"])


D = directory()
names = dict(zip(D.code, D.name)) if len(D) else {}
inds = dict(zip(D.code, D.industry)) if len(D) else {}
codes = sorted(set(D.code) | A300 | WATCH | {"ART"})
print(f"checking {len(codes)} codes (watchlist {len(WATCH)}, ASX 300 {len(A300)}, in both {len(WATCH & A300)})\n")

rows = []
for i in range(0, len(codes), 100):
    chunk = codes[i:i + 100]
    tick = [c + ".AX" for c in chunk]
    for attempt in range(3):
        try:
            data = yf.download(tick, period="2y", interval="1d", auto_adjust=False, group_by="ticker",
                               threads=True, progress=False)
            break
        except Exception as e:  # noqa: BLE001
            print("retry", i, e); time.sleep(5)
    else:
        continue
    for c, t in zip(chunk, tick):
        try:
            d = data[t].dropna(subset=["Close"])
        except Exception:  # noqa: BLE001
            d = pd.DataFrame()
        if d.empty or len(d) < 5:
            rows.append({"code": c, "price": np.nan, "t20": np.nan, "t120": np.nan, "days": 0, "first": None})
            continue
        tv = d["Close"] * d["Volume"]
        rows.append({"code": c, "price": d["Close"].iloc[-1], "t20": tv.tail(20).median(), "t120": tv.tail(120).median(),
                     "days": len(d), "first": d.index[0].date(), "last": d.index[-1].date(),
                     "ret1y": d["Close"].iloc[-1] / d["Close"].iloc[max(0, len(d) - 252)] - 1})
    time.sleep(1)

R = pd.DataFrame(rows)
R["name"] = R.code.map(names).fillna("")
R["industry"] = R.code.map(inds).fillna("")
R["watch"] = R.code.isin(WATCH)
R["a300"] = R.code.isin(A300)
R["liquid"] = (R.t20 >= MIN_T) & (R.t120 >= MIN_T)
R = R.sort_values("t120", ascending=False).reset_index(drop=True)
R["rank"] = np.arange(1, len(R) + 1)
latest = R["last"].dropna().max() if "last" in R else None
stale = R["last"].notna() & (R["last"] < latest - pd.Timedelta(days=10)) if latest else False
R.loc[stale, "liquid"] = False
R.to_csv("universe.csv", index=False)
fm = lambda v: "" if not np.isfinite(v) else (f"${v / 1e6:,.1f}m" if v >= 1e6 else f"${v / 1e3:,.0f}k")


def table(df, n=None):
    df = df if n is None else df.head(n)
    for r in df.itertuples():
        print(f"  {r.rank:5d} {r.code:<4} {str(r.name)[:34]:<34} {str(r.industry)[:26]:<26} px {r.price:9.3f}  "
              f"turnover 20d {fm(r.t20):>9} 6m {fm(r.t120):>9}  1y {r.ret1y:+5.0%}  hist {r.days:3d}d"
              f"{'  ASX300' if r.a300 else ''}{'  [watch]' if r.watch else ''}")


print(f"latest bar {latest}; liquid = median daily turnover >= {fm(MIN_T)} over both 20 days and 6 months\n")
print("=== Summary")
print(f"  liquid stocks on the ASX: {R.liquid.sum()}  (on watchlist {(R.liquid & R.watch).sum()})")
print(f"  ASX 300 members liquid: {(R.a300 & R.liquid).sum()} of {R.a300.sum()}; on watchlist {(R.a300 & R.watch).sum()}")
print(f"  watchlist stocks NOT liquid now: {(R.watch & ~R.liquid).sum()}")
print(f"  watchlist codes with no data: {sorted(R[R.watch & (R.days == 0)].code)}")
print("\n=== A. ASX 300 members missing from the watchlist (by 6m turnover)")
table(R[R.a300 & ~R.watch])
print("\n=== B. Outside the ASX 300, liquid, missing from the watchlist")
table(R[~R.a300 & ~R.watch & R.liquid])
print("\n=== C. Just below the line ($250k-$500k 6m turnover), not on the watchlist (first 60)")
table(R[~R.watch & (R.t120 >= 250_000) & (R.t120 < MIN_T)], 60)
print("\n=== D. Airtasker and friends")
table(R[R.code.isin(["ART", "SDR", "CAT", "MP1", "BTI"])])
print("\n=== E. Watchlist stocks below the liquidity line now (still scanned, but the $500k filter blocks their signals)")
table(R[R.watch & ~R.liquid])
