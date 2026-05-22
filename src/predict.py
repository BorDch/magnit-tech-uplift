from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import ID_COL, SCORE_COL
from .io_utils import read_table, write_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", required=True, help="Path to test.parquet/csv")
    parser.add_argument("--model", required=True, help="Path to model.joblib")
    parser.add_argument("--out", required=True, help="Output predictions.csv path")
    args = parser.parse_args()

    test_df = read_table(args.test)

    if ID_COL not in test_df.columns:
        raise ValueError(f"Missing required id column in test: {ID_COL}")

    package = joblib.load(args.model)
    feature_builder = package["feature_builder"]
    model = package["model"]

    X_test = feature_builder.transform(test_df)
    score = model.predict_uplift(X_test)

    score = np.asarray(score, dtype=float)
    score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)

    out = pd.DataFrame({
        ID_COL: test_df[ID_COL].values,
        SCORE_COL: score,
    })

    if out[SCORE_COL].isna().any():
        raise RuntimeError("NaN values found in UPLIFT_SCORE")

    write_predictions(out, args.out)

    print(f"[INFO] Test shape: {test_df.shape}")
    print(f"[INFO] Saved predictions to: {args.out}")
    print("[INFO] Prediction preview:")
    print(out.head())


if __name__ == "__main__":
    main()
