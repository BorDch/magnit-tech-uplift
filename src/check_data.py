from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import ID_COL, TARGET_COL, TREATMENT_COL
from .io_utils import read_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--description", default=None)
    args = parser.parse_args()

    train = read_table(args.train)
    test = read_table(args.test)

    print("=== SHAPES ===")
    print(f"train: {train.shape}")
    print(f"test:  {test.shape}")

    print("\n=== REQUIRED COLUMNS ===")
    for col in [ID_COL, "communication_type", TREATMENT_COL, TARGET_COL]:
        print(f"{col}: train={col in train.columns}, test={col in test.columns}")

    print("\n=== COLUMN DIFF ===")
    print("train - test:", sorted(set(train.columns) - set(test.columns)))
    print("test - train:", sorted(set(test.columns) - set(train.columns)))

    if TREATMENT_COL in train.columns and TARGET_COL in train.columns:
        print("\n=== TARGET/TREATMENT ===")
        print(f"treatment rate: {train[TREATMENT_COL].mean():.6f}")
        print(f"target mean: {train[TARGET_COL].mean():.6f}")
        print(f"zero rate: {(train[TARGET_COL] == 0).mean():.6f}")

        stats = train.groupby(TREATMENT_COL)[TARGET_COL].agg(["count", "mean", "std"])
        stats["purchase_rate"] = train.groupby(TREATMENT_COL)[TARGET_COL].apply(lambda s: (s > 0).mean())
        print(stats)

        nonzero = train.loc[train[TARGET_COL] > 0, TARGET_COL]
        if len(nonzero):
            print("\nnonzero target quantiles:")
            print(nonzero.quantile([0.5, 0.75, 0.9, 0.95, 0.99, 0.999]))

    if "communication_type" in train.columns:
        print("\n=== COMMUNICATION TYPE ===")
        print("train:")
        print(train["communication_type"].value_counts(normalize=True, dropna=False))
        print("test:")
        print(test["communication_type"].value_counts(normalize=True, dropna=False))

    print("\n=== MISSING TOP 20 TRAIN ===")
    print(train.isna().mean().sort_values(ascending=False).head(20))

    if args.description:
        path = Path(args.description)
        if path.exists():
            try:
                desc = pd.read_excel(path)
                print("\n=== DATA DESCRIPTION ===")
                print(desc.head(10))
                print(f"description shape: {desc.shape}")
            except Exception as exc:
                print(f"Could not read description: {exc}")


if __name__ == "__main__":
    main()
