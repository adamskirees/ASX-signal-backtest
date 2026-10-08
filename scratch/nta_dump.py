import re, requests
from asx_signals.lic.nta import LIST_URL, FILE_URL, UA, pdf_text
for code, pat in (("wle", "Investment Update"), ("cin", "NTA|Tangible"), ("bki", "Monthly Report")):
    items = requests.get(LIST_URL.format(code=code), headers=UA, timeout=30).json()["data"]["items"]
    for it in items:
        if re.search(pat, it["headline"], re.I):
            data = requests.get(FILE_URL.format(key=it["documentKey"]), headers=UA, timeout=60).content
            t = pdf_text(data)
            print(f"===== {code} {it['headline']}  chars={len(t)}")
            for ln in t.splitlines():
                if re.search(r"\d", ln) and re.search(r"NTA|tangible|asset|tax|\$|cents|\dc\b", ln, re.I):
                    print("   ", ln[:170])
            break
