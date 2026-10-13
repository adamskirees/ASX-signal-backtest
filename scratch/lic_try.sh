#!/bin/bash
git fetch --depth 1 origin backtest-results
git show FETCH_HEAD:analysis/fundamental_score_history.csv > fund_history.csv
python scratch/short_study.py > all.txt 2>&1 || true
