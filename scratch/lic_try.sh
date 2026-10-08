#!/bin/bash
printf 'BTI\nCAM\n' > /tmp/codes.txt
python -m asx_signals lic-nta --codes /tmp/codes.txt --history /tmp/h.csv --discounts /tmp/d.csv --update --as-of 2026-10-08 > all.txt 2>&1 || true
python - >> all.txt 2>&1 <<'PY'
import requests, re
from asx_signals.lic.nta import LIST_URL, FILE_URL, UA, pdf_text
for c in ("bti", "cam"):
    items = requests.get(LIST_URL.format(code=c), headers=UA, timeout=30).json().get("data", {}).get("items", [])
    print(c, [(i["date"][:10], i["headline"]) for i in items])
    for it in items:
        if re.search(r"NTA|tangible|net asset|investment update|monthly", it["headline"], re.I):
            t = pdf_text(requests.get(FILE_URL.format(key=it["documentKey"]), headers=UA, timeout=60).content)
            for ln in t.splitlines():
                if re.search(r"\d", ln) and re.search(r"NTA|tangible|net asset|tax", ln, re.I):
                    print("    ", ln[:160])
            break
PY
