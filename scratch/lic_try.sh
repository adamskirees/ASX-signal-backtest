git fetch -q origin north-star && git checkout FETCH_HEAD -- src tests
git fetch -q --depth 1 origin backtest-results && git show FETCH_HEAD:live/signal_log.csv > /tmp/full.csv
python - <<'PY'
import pandas as pd
L = pd.read_csv("/tmp/full.csv"); L[L.bar_date < "2026-12-11"].to_csv("/tmp/log.csv", index=False)
PY
printf "GMD.AX\nEMR.AX\nSHL.AX\nTCG.AX\nWGX.AX\nRMD.AX\n" > /tmp/wl.txt
{ python -c "from asx_signals.data.store import DataStore; print(DataStore('data').update(['GMD.AX','EMR.AX','SHL.AX','TCG.AX','WGX.AX','RMD.AX','STW.AX']))"
  python -m asx_signals --watchlist /tmp/wl.txt scan --strategy daily_fast_wk_state,weekly_long_state --as-of 2026-12-11 --log /tmp/log.csv; } > all.txt 2>&1 || true
