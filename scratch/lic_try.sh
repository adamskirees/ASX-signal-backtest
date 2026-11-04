#!/bin/bash
git fetch --depth 1 origin backtest-results
git show FETCH_HEAD:live/signal_log.csv > log.csv
python scratch/top_signals.py > all.txt 2>&1 || true
