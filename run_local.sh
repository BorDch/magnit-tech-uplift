#!/usr/bin/env bash
set -e

python -m src.train \
  --train data/train.parquet \
  --model artifacts/model.joblib \
  --metrics-out artifacts/metrics.json

python -m src.predict \
  --test data/test.parquet \
  --model artifacts/model.joblib \
  --out predictions.csv
