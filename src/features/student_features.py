"""Model inputs per information stage: background at enrolment, then period grades and absences."""

from __future__ import annotations

import pandas as pd

from src.core.stdpf_config import BINARY_COLUMNS, NOMINAL_COLUMNS, NUMERIC_COLUMNS, STAGES


def build_background_features(enrolments: pd.DataFrame) -> pd.DataFrame:
    """Binary flags, one-hot nominal fields, ordinal numerics, and the subject flag."""
    flags = pd.DataFrame({f"{c}_{v}": (enrolments[c] == v).astype(float) for c, v in BINARY_COLUMNS.items()})
    nominal = pd.get_dummies(enrolments[list(NOMINAL_COLUMNS)], dtype=float)
    numeric = enrolments[list(NUMERIC_COLUMNS)].astype(float)
    subject = (enrolments["subject"] == "Mathematics").astype(float).rename("subject_math")
    return pd.concat([flags, nominal, numeric, subject], axis=1)


def build_stage_features(enrolments: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Background plus whatever the school knows at the given stage."""
    background = build_background_features(enrolments)
    known = enrolments[list(STAGES[stage])].astype(float)
    return pd.concat([background, known], axis=1)
