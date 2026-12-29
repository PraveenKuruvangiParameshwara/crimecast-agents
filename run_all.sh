#!/bin/sh
# Full rebuild. Run from the project folder with the virtual environment active.
# Pass --download to fetch fresh data first. Takes a few hours on a 2019-class Intel Mac.
set -e
set -o pipefail  # a failed step must stop the run, even when piped into tee
mkdir -p reports/logs
[ "$1" = "--download" ] && python -m crimecast.download
python -m crimecast.prepare
python -u -m crimecast.forecast       2>&1 | tee reports/logs/forecast.log
python -u -m crimecast.arima_stage    2>&1 | tee reports/logs/daily_arima.log
python -u -m crimecast.classify       2>&1 | tee reports/logs/classify.log
for m in rf knn lightgbm; do python -u -m crimecast.zoo $m 2>&1 | tee reports/logs/$m.log; done
python -u -m crimecast.zoo ann --trials 12   2>&1 | tee reports/logs/ann.log
python -u -m crimecast.zoo tabnet --trials 6 2>&1 | tee reports/logs/tabnet.log
python -u -m crimecast.evaluate       2>&1 | tee reports/logs/evaluate.log
echo ALL DONE
