"""Logistic regression and LightGBM failure models per stage, under row-level and student-grouped repeated K-fold."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.stdpf_config import MODEL_NAMES, STAGES, StdpfModelConfig
from src.features.student_features import build_stage_features

LOGIT, LGBM = MODEL_NAMES
PROTOCOLS: tuple[str, ...] = ("Stratified K-fold over rows", "Grouped K-fold over students")
ROWS, GROUPED = PROTOCOLS


def build_models(config: StdpfModelConfig) -> dict:
    """Fresh, unfitted models keyed by name."""
    return {
        LOGIT: make_pipeline(StandardScaler(), LogisticRegression(C=config.logit_c, max_iter=2000)),
        LGBM: lgb.LGBMClassifier(
            n_estimators=config.lgbm_rounds, learning_rate=config.lgbm_learning_rate, num_leaves=config.lgbm_num_leaves,
            min_child_samples=config.lgbm_min_child_samples, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=config.seed, verbose=-1,
        ),
    }


def protocol_splits(enrolments: pd.DataFrame, protocol: str, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds over rows, or stratified folds that keep each student's enrolments together."""
    config = StdpfModelConfig()
    labels = enrolments["failed"]
    if protocol == ROWS:
        return list(StratifiedKFold(config.n_folds, shuffle=True, random_state=seed).split(enrolments, labels))
    folds = StratifiedGroupKFold(config.n_folds, shuffle=True, random_state=seed)
    return list(folds.split(enrolments, labels, groups=enrolments["student_group"]))


def out_of_fold_probabilities(features: pd.DataFrame, labels: pd.Series, splits: list) -> dict[str, np.ndarray]:
    """Out-of-fold failure probabilities of each model."""
    config = StdpfModelConfig()
    probabilities = {name: np.zeros(len(labels)) for name in MODEL_NAMES}
    for train_idx, test_idx in splits:
        for name, model in build_models(config).items():
            model.fit(features.iloc[train_idx], labels.iloc[train_idx])
            probabilities[name][test_idx] = model.predict_proba(features.iloc[test_idx])[:, 1]
    return probabilities


def run_stage_protocols(enrolments: pd.DataFrame, config: StdpfModelConfig) -> pd.DataFrame:
    """Probabilities for every stage, protocol, repeat, and model, in long format."""
    parts = []
    for stage in STAGES:
        features = build_stage_features(enrolments, stage)
        for protocol in PROTOCOLS:
            parts += [
                pd.DataFrame({"stage": stage, "protocol": protocol, "repeat": repeat, "model": name,
                              "row": np.arange(len(enrolments)), "failed": enrolments["failed"].to_numpy(), "probability": probs})
                for repeat in range(config.n_repeats)
                for name, probs in out_of_fold_probabilities(features, enrolments["failed"],
                                                             protocol_splits(enrolments, protocol, config.seed + repeat)).items()
            ]
    return pd.concat(parts, ignore_index=True)


def estimate_enrolment_drivers(enrolments: pd.DataFrame, config: StdpfModelConfig) -> pd.DataFrame:
    """Standardized logistic coefficients at enrolment (log-odds of failing per standard deviation)."""
    features = build_stage_features(enrolments, "At enrolment")
    model = build_models(config)[LOGIT].fit(features, enrolments["failed"])
    coefficients = model[-1].coef_[0]
    table = pd.DataFrame({"feature": features.columns, "log_odds_per_sd": coefficients})
    return table.assign(abs_effect=table["log_odds_per_sd"].abs()).sort_values("abs_effect", ascending=False).reset_index(drop=True)
