from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    RANDOM_STATE,
    ID_COL,
    TARGET_COL,
    TREATMENT_COL,
    SCORE_COL,
    DEFAULT_VALID_SIZE,
    DEFAULT_TOP_FRACTION,
    DEFAULT_BOOTSTRAP_ITERS,
)
from .features import FeatureBuilder
from .io_utils import read_table
from .metrics import uplift_at_k, bootstrap_uplift_at_k, uplift_curve_points
from .models import HurdleTLearner, DirectTLearner


def make_strata(df: pd.DataFrame) -> pd.Series:
    """Strata for stable validation split."""
    is_purchase = (df[TARGET_COL] > 0).astype(int).astype(str)
    treatment = df[TREATMENT_COL].astype(int).astype(str)

    if "communication_type" in df.columns:
        comm = df["communication_type"].astype(str)
        strata = treatment + "_" + comm + "_" + is_purchase
    else:
        strata = treatment + "_" + is_purchase

    # Rare strata can break stratified split.
    counts = strata.value_counts()
    rare = strata.map(counts) < 2
    if rare.any():
        strata = treatment + "_" + is_purchase

    return strata


def build_model(args):
    if args.model_type == "hurdle_t":
        return HurdleTLearner(
            iterations=args.iterations,
            learning_rate=args.learning_rate,
            depth=args.depth,
            l2_leaf_reg=args.l2_leaf_reg,
            random_state=args.random_state,
            thread_count=args.thread_count,
        )

    if args.model_type == "direct_t":
        return DirectTLearner(
            iterations=args.iterations,
            learning_rate=args.learning_rate,
            depth=args.depth,
            l2_leaf_reg=args.l2_leaf_reg,
            random_state=args.random_state,
            thread_count=args.thread_count,
        )

    raise ValueError(f"Unknown model_type: {args.model_type}")


def evaluate_model(model, feature_builder, valid_df: pd.DataFrame, args) -> dict:
    X_valid = feature_builder.transform(valid_df)
    valid_score = model.predict_uplift(X_valid)

    eval_df = valid_df[[TARGET_COL, TREATMENT_COL]].copy()
    eval_df[SCORE_COL] = valid_score

    uplift10 = uplift_at_k(
        eval_df,
        score_col=SCORE_COL,
        top_fraction=args.top_fraction,
    )

    boot = bootstrap_uplift_at_k(
        eval_df,
        score_col=SCORE_COL,
        top_fraction=args.top_fraction,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )

    curve = uplift_curve_points(eval_df, score_col=SCORE_COL)

    metrics = {
        "model_type": args.model_type,
        "valid_size": args.valid_size,
        "top_fraction": args.top_fraction,
        "uplift_at_10": uplift10,
        "bootstrap": {
            "mean": boot["mean"],
            "lower": boot["lower"],
            "upper": boot["upper"],
            "n_bootstrap": boot["n_bootstrap"],
        },
        "uplift_curve": curve.to_dict(orient="records"),
    }

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Path to train.parquet/csv")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional row sample for quick smoke tests")
    parser.add_argument("--model", required=True, help="Output path to model.joblib")
    parser.add_argument("--metrics-out", default="artifacts/metrics.json")
    parser.add_argument("--model-type", default="hurdle_t", choices=["hurdle_t", "direct_t"])

    parser.add_argument("--valid-size", type=float, default=DEFAULT_VALID_SIZE)
    parser.add_argument("--top-fraction", type=float, default=DEFAULT_TOP_FRACTION)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_ITERS)

    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--l2-leaf-reg", type=float, default=3.0)
    parser.add_argument("--thread-count", type=int, default=-1)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)

    parser.add_argument(
        "--no-refit-full",
        action="store_true",
        help="If set, save validation-trained model instead of refitting on full train",
    )

    args = parser.parse_args()

    train_df = read_table(args.train)

    if args.sample_size is not None and args.sample_size < len(train_df):
        train_df = train_df.sample(n=args.sample_size, random_state=args.random_state).reset_index(drop=True)
        print(f"[INFO] Using sample_size={args.sample_size}")

    required = {TARGET_COL, TREATMENT_COL, ID_COL}
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in train: {sorted(missing)}")

    print(f"[INFO] Train shape: {train_df.shape}")
    print(f"[INFO] Target mean: {train_df[TARGET_COL].mean():.6f}")
    print(f"[INFO] Purchase rate: {(train_df[TARGET_COL] > 0).mean():.6f}")
    print(f"[INFO] Treatment rate: {train_df[TREATMENT_COL].mean():.6f}")

    strata = make_strata(train_df)

    train_part, valid_part = train_test_split(
        train_df,
        test_size=args.valid_size,
        random_state=args.random_state,
        stratify=strata,
    )

    print(f"[INFO] Train part: {train_part.shape}")
    print(f"[INFO] Valid part: {valid_part.shape}")

    feature_builder = FeatureBuilder()
    X_train = feature_builder.fit_transform(train_part)
    cat_features = feature_builder.get_cat_features(X_train)

    model = build_model(args)
    model.fit(
        X_train,
        treatment=train_part[TREATMENT_COL].values,
        y=train_part[TARGET_COL].values,
        cat_features=cat_features,
    )

    metrics = evaluate_model(model, feature_builder, valid_part, args)
    print("[INFO] Validation metrics:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.no_refit_full:
        final_model = model
        final_feature_builder = feature_builder
        print("[INFO] Saving validation-trained model because --no-refit-full is set")
    else:
        print("[INFO] Refitting model on full train...")
        final_feature_builder = FeatureBuilder()
        X_full = final_feature_builder.fit_transform(train_df)
        final_cat_features = final_feature_builder.get_cat_features(X_full)

        final_model = build_model(args)
        final_model.fit(
            X_full,
            treatment=train_df[TREATMENT_COL].values,
            y=train_df[TARGET_COL].values,
            cat_features=final_cat_features,
        )

    package = {
        "feature_builder": final_feature_builder,
        "model": final_model,
        "config": {
            "id_col": ID_COL,
            "target_col": TARGET_COL,
            "treatment_col": TREATMENT_COL,
            "score_col": SCORE_COL,
            "model_type": args.model_type,
            "random_state": args.random_state,
        },
        "metrics": metrics,
    }

    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(package, model_path)

    print(f"[INFO] Saved model to: {model_path}")
    print(f"[INFO] Saved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
