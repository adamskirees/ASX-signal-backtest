#!/bin/bash
git fetch --depth 1 origin backtest-results
git show FETCH_HEAD:analysis/fundamental_scores.csv > fund.csv
python scratch/like_qbe.py > all.txt 2>&1 || true
