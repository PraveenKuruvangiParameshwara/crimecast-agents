#!/bin/sh
# Resume an interrupted training run: skips classifiers that already have results, then
# scores everything. Needs the forecast steps of run_all.sh to have completed.
set -e
set -o pipefail  # a failed step must stop the run, even when piped into tee
cd "$(dirname "$0")"
. .venv/bin/activate
if pgrep -f "run_all.sh|crimecast\.(zoo|forecast)" >/dev/null; then
  echo "A training run is already going. Wait for it, or stop it first."; exit 1
fi
[ -f reports/forecast.json ] && [ -f reports/daily_arima.json ] && [ -f data/processed/classifier.txt ] \
  || { echo "Earlier steps are missing: run ./run_all.sh instead."; exit 1; }
mkdir -p reports/logs
for job in "rf 20" "knn 20" "lightgbm 20" "ann 12" "tabnet 6"; do
  set -- $job
  if [ -f "data/processed/pred_$1_tuned.npz" ]; then echo "$1: already done"; continue; fi
  python -u -m crimecast.zoo "$1" --trials "$2" 2>&1 | tee "reports/logs/$1.log"
done
python -u -m crimecast.evaluate 2>&1 | tee reports/logs/evaluate.log
python -u -m crimecast.stress   2>&1 | tee reports/logs/stress.log
echo ALL DONE
