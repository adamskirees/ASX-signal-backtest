git fetch -q --depth 1 origin backtest-results && git show FETCH_HEAD:live/signal_log.csv > /tmp/log.csv
{ python scratch/check_rt.py; echo; echo "===== tracker message (read-only) ====="; python -m asx_signals real-trades --log /tmp/log.csv; echo; echo "===== holdings watch (read-only) ====="; python -m asx_signals holdings; } > all.txt 2>&1
