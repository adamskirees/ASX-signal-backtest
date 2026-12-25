git fetch -q origin best-of-week && git checkout FETCH_HEAD -- src tests
git fetch -q --depth 1 origin backtest-results && git show FETCH_HEAD:live/signal_log.csv > /tmp/log.csv
mkdir -p live && git show FETCH_HEAD:analysis/fundamental_scores.csv > live/fundamental_scores.csv
{ python -m pytest -q tests/test_best_week.py tests/test_ranking.py 2>&1 | tail -1
  python -c "from asx_signals.data.store import DataStore; import pandas as pd; L=pd.read_csv('/tmp/log.csv'); t=sorted(set(L[L.bar_date>='2026-12-18'].ticker)); print(len(t),'updated'); DataStore('data').update(t+['STW.AX'])" >/dev/null 2>&1
  python -m asx_signals best-week --log /tmp/log.csv --as-of 2026-12-24; } > all.txt 2>&1 || true
