from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGET_COL, TREATMENT_COL


def uplift_at_k(
    df: pd.DataFrame,
    score_col: str,
    target_col: str = TARGET_COL,
    treatment_col: str = TREATMENT_COL,
    top_fraction: float = 0.10,
) -> float:
    """Compute treatment-control difference in target among top-K by score."""
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")

    n_top = max(1, int(np.ceil(len(df) * top_fraction)))
    top = df.sort_values(score_col, ascending=False).head(n_top)

    treat = top[top[treatment_col] == 1][target_col]
    ctrl = top[top[treatment_col] == 0][target_col]

    if len(treat) == 0 or len(ctrl) == 0:
        return float("nan")

    return float(treat.mean() - ctrl.mean())


def bootstrap_uplift_at_k(
    df: pd.DataFrame,
    score_col: str,
    target_col: str = TARGET_COL,
    treatment_col: str = TREATMENT_COL,
    top_fraction: float = 0.10,
    n_bootstrap: int = 200,
    ci: float = 0.80,
    random_state: int = 42,
) -> dict:
    """Bootstrap uplift@K.

    Returns mean, lower/upper CI bounds and raw values.
    For 80% CI, lower bound is 10th percentile.
    """
    rng = np.random.default_rng(random_state)
    values = []

    n = len(df)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        sample = df.iloc[idx]
        value = uplift_at_k(
            sample,
            score_col=score_col,
            target_col=target_col,
            treatment_col=treatment_col,
            top_fraction=top_fraction,
        )
        if not np.isnan(value):
            values.append(value)

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return {
            "mean": float("nan"),
            "lower": float("nan"),
            "upper": float("nan"),
            "n_bootstrap": 0,
            "values": [],
        }

    alpha = 1.0 - ci
    lower = np.quantile(values, alpha / 2.0)
    upper = np.quantile(values, 1.0 - alpha / 2.0)

    return {
        "mean": float(np.mean(values)),
        "lower": float(lower),
        "upper": float(upper),
        "n_bootstrap": int(len(values)),
        "values": values.tolist(),
    }


def uplift_curve_points(
    df: pd.DataFrame,
    score_col: str,
    target_col: str = TARGET_COL,
    treatment_col: str = TREATMENT_COL,
    fractions: list[float] | None = None,
) -> pd.DataFrame:
    if fractions is None:
        fractions = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00]

    rows = []
    for frac in fractions:
        rows.append({
            "top_fraction": frac,
            "uplift": uplift_at_k(
                df,
                score_col=score_col,
                target_col=target_col,
                treatment_col=treatment_col,
                top_fraction=frac,
            ),
        })

    return pd.DataFrame(rows)
