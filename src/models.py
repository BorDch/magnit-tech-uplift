from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import RANDOM_STATE


class ConstantClassifier:
    def __init__(self, value: float):
        self.value = float(value)

    def fit(self, X, y=None, **kwargs):
        return self

    def predict_proba(self, X):
        p1 = np.full(len(X), self.value, dtype=float)
        p0 = 1.0 - p1
        return np.vstack([p0, p1]).T


class ConstantRegressor:
    def __init__(self, value: float):
        self.value = float(value)

    def fit(self, X, y=None, **kwargs):
        return self

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def _import_catboost():
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
        return CatBoostClassifier, CatBoostRegressor
    except Exception as exc:
        raise ImportError(
            "CatBoost is required for this starter. Install it with: pip install catboost"
        ) from exc


@dataclass
class HurdleTLearner:
    """Hurdle T-learner for continuous zero-inflated target.

    It estimates:

    E[Y(1)|X] = P(Y(1)>0|X) * E[Y(1)|Y(1)>0, X]
    E[Y(0)|X] = P(Y(0)>0|X) * E[Y(0)|Y(0)>0, X]

    uplift(X) = E[Y(1)|X] - E[Y(0)|X]
    """

    iterations: int = 600
    learning_rate: float = 0.05
    depth: int = 6
    l2_leaf_reg: float = 3.0
    random_state: int = RANDOM_STATE
    thread_count: int = -1

    clf_treat: Any = field(default=None, init=False)
    clf_ctrl: Any = field(default=None, init=False)
    reg_treat: Any = field(default=None, init=False)
    reg_ctrl: Any = field(default=None, init=False)

    def _make_classifier(self):
        CatBoostClassifier, _ = _import_catboost()
        return CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=self.random_state,
            verbose=False,
            allow_writing_files=False,
            thread_count=self.thread_count,
        )

    def _make_regressor(self):
        _, CatBoostRegressor = _import_catboost()
        return CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=self.random_state,
            verbose=False,
            allow_writing_files=False,
            thread_count=self.thread_count,
        )

    @staticmethod
    def _fit_classifier(model, X: pd.DataFrame, y: np.ndarray, cat_features: list[int]):
        y = np.asarray(y).astype(int)
        unique = np.unique(y)
        if len(unique) == 1:
            return ConstantClassifier(float(unique[0]))

        model.fit(X, y, cat_features=cat_features)
        return model

    @staticmethod
    def _fit_regressor(model, X: pd.DataFrame, y: np.ndarray, cat_features: list[int]):
        y = np.asarray(y).astype(float)
        if len(y) == 0:
            return ConstantRegressor(0.0)

        if np.nanstd(y) < 1e-12:
            return ConstantRegressor(float(np.nanmean(y)))

        model.fit(X, y, cat_features=cat_features)
        return model

    def fit(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        y: np.ndarray,
        cat_features: list[int] | None = None,
    ) -> "HurdleTLearner":
        cat_features = cat_features or []

        treatment = np.asarray(treatment).astype(int)
        y = np.asarray(y).astype(float)

        mask_t = treatment == 1
        mask_c = treatment == 0

        if mask_t.sum() == 0 or mask_c.sum() == 0:
            raise ValueError("Both treatment and control groups must be present")

        is_purchase = (y > 0).astype(int)

        self.clf_treat = self._fit_classifier(
            self._make_classifier(),
            X.loc[mask_t],
            is_purchase[mask_t],
            cat_features,
        )

        self.clf_ctrl = self._fit_classifier(
            self._make_classifier(),
            X.loc[mask_c],
            is_purchase[mask_c],
            cat_features,
        )

        pos_t = mask_t & (y > 0)
        pos_c = mask_c & (y > 0)

        self.reg_treat = self._fit_regressor(
            self._make_regressor(),
            X.loc[pos_t],
            np.log1p(y[pos_t]),
            cat_features,
        )

        self.reg_ctrl = self._fit_regressor(
            self._make_regressor(),
            X.loc[pos_c],
            np.log1p(y[pos_c]),
            cat_features,
        )

        return self

    @staticmethod
    def _positive_proba(model, X: pd.DataFrame) -> np.ndarray:
        proba = model.predict_proba(X)
        return np.asarray(proba)[:, 1].astype(float)

    @staticmethod
    def _safe_expm1(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        values = np.nan_to_num(values, nan=0.0, posinf=20.0, neginf=0.0)
        values = np.clip(values, 0.0, 20.0)
        return np.expm1(values)

    def predict_potential_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p_treat = self._positive_proba(self.clf_treat, X)
        p_ctrl = self._positive_proba(self.clf_ctrl, X)

        y_treat_log = np.asarray(self.reg_treat.predict(X), dtype=float)
        y_ctrl_log = np.asarray(self.reg_ctrl.predict(X), dtype=float)

        expected_treat = p_treat * self._safe_expm1(y_treat_log)
        expected_ctrl = p_ctrl * self._safe_expm1(y_ctrl_log)

        expected_treat = np.nan_to_num(expected_treat, nan=0.0, posinf=0.0, neginf=0.0)
        expected_ctrl = np.nan_to_num(expected_ctrl, nan=0.0, posinf=0.0, neginf=0.0)

        return expected_treat, expected_ctrl

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        expected_treat, expected_ctrl = self.predict_potential_outcomes(X)
        score = expected_treat - expected_ctrl
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        return score.astype(float)


@dataclass
class DirectTLearner:
    """Simple direct T-learner baseline on log1p(rec_spend)."""

    iterations: int = 600
    learning_rate: float = 0.05
    depth: int = 6
    l2_leaf_reg: float = 3.0
    random_state: int = RANDOM_STATE
    thread_count: int = -1

    model_treat: Any = field(default=None, init=False)
    model_ctrl: Any = field(default=None, init=False)

    def _make_regressor(self):
        _, CatBoostRegressor = _import_catboost()
        return CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=self.random_state,
            verbose=False,
            allow_writing_files=False,
            thread_count=self.thread_count,
        )

    def fit(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        y: np.ndarray,
        cat_features: list[int] | None = None,
    ) -> "DirectTLearner":
        cat_features = cat_features or []

        treatment = np.asarray(treatment).astype(int)
        y_log = np.log1p(np.asarray(y).astype(float))

        mask_t = treatment == 1
        mask_c = treatment == 0

        self.model_treat = self._make_regressor()
        self.model_ctrl = self._make_regressor()

        self.model_treat.fit(X.loc[mask_t], y_log[mask_t], cat_features=cat_features)
        self.model_ctrl.fit(X.loc[mask_c], y_log[mask_c], cat_features=cat_features)

        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        pred_t = np.expm1(np.clip(self.model_treat.predict(X), 0.0, 20.0))
        pred_c = np.expm1(np.clip(self.model_ctrl.predict(X), 0.0, 20.0))
        score = pred_t - pred_c
        return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).astype(float)
