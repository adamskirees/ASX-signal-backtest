git fetch -q origin north-star && git checkout FETCH_HEAD -- src tests
git fetch -q --depth 1 origin backtest-results && git show FETCH_HEAD:live/signal_log.csv > /tmp/full.csv
python - <<'PY'
import pandas as pd
L = pd.read_csv("/tmp/full.csv"); L[L.bar_date < "2026-12-11"].to_csv("/tmp/log.csv", index=False)
PY
{ python -m pytest -q tests/test_north_star.py 2>&1 | tail -2
  python -m asx_signals scan --strategy daily_fast_wk_state,weekly_long_state --as-of 2026-12-11 --log /tmp/log.csv --update
  echo "===== logged rows with north star ====="; grep -i "north star" /tmp/log.csv; } > all.txt 2>&1
