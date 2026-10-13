#!/bin/bash
git fetch --depth 1 origin backtest-results
git show FETCH_HEAD:analysis/fundamental_scores.csv > scores.csv
git show FETCH_HEAD:live/signal_log.csv > log.csv
python scratch/avoid_screen.py > all.txt 2>&1 || true
