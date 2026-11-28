#!/bin/bash
# Trains both transformer variants on all 12 decision times, then compares them with the 15:30-only versions.
cd "$(dirname "$0")/.."
D=/tmp/snp500_data
LOG=$D/logs
rm -f $LOG/status.txt
for v in transformer_all transformer_cross_all; do
  echo "$(date '+%H:%M:%S') start $v" >> $LOG/status.txt
  uv run python scripts/deep_all_times.py fit --variant $v --dataset $D/dataset_all --models $D/models --epochs 4 --seeds 3 > $LOG/$v.log 2>&1 \
    && echo "$(date '+%H:%M:%S') finished $v" >> $LOG/status.txt \
    || echo "$(date '+%H:%M:%S') FAILED $v" >> $LOG/status.txt
done
echo "$(date '+%H:%M:%S') start eval" >> $LOG/status.txt
uv run python scripts/deep_all_times.py eval --dataset $D/dataset_all --data-dir $D/ingested --models $D/models > $LOG/eval.log 2>&1 \
  && echo "$(date '+%H:%M:%S') finished eval" >> $LOG/status.txt \
  || echo "$(date '+%H:%M:%S') FAILED eval" >> $LOG/status.txt
echo "ALL DONE" >> $LOG/status.txt
