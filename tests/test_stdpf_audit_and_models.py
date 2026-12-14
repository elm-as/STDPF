"""Unit tests for STDPF student grouping, stage features, grouped splits, and capacity recall."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.stdpf_config import STUDENT_KEY
from src.core.stdpf_contracts import StdpfDataError
from src.evaluation.failure_evaluation import recall_at_share
from src.features.student_features import build_stage_features
from src.ingestion.student_loader import assign_student_groups, load_student_records, read_subject_csv
from src.modeling.failure_models import GROUPED, ROWS, protocol_splits

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def _enrolments() -> pd.DataFrame:
    """All pooled enrolments from the real files."""
    records = load_student_records(RAW)
    return records.enrolments


def test_missing_file_raises() -> None:
    with pytest.raises(StdpfDataError):
        read_subject_csv(Path("nope.csv"), "Mathematics")


def test_groups_link_the_same_student_across_subjects() -> None:
    base = {k: ["x", "y"] for k in STUDENT_KEY}
    frame = pd.concat([pd.DataFrame(base).assign(subject="Mathematics"), pd.DataFrame(base).assign(subject="Portuguese")],
                      ignore_index=True)
    grouped = assign_student_groups(frame)
    assert grouped["student_group"].nunique() == 2
    assert grouped["in_both_subjects"].all()


def test_recall_at_share() -> None:
    group = pd.DataFrame({"probability": [0.9, 0.8, 0.1, 0.2], "failed": [1, 0, 1, 0]})
    assert recall_at_share(group, 0.25) == 50.0
    assert recall_at_share(group, 1.0) == 100.0


@pytest.mark.skipif(not (RAW / "student-mat.csv").exists(), reason="raw files not present")
def test_real_files_and_zero_grades() -> None:
    enrolments = _enrolments()
    assert len(enrolments) == 1044
    zeros = enrolments[enrolments["G3"] == 0]
    assert len(zeros) == 53 and (zeros["absences"] == 0).all()


@pytest.mark.skipif(not (RAW / "student-mat.csv").exists(), reason="raw files not present")
def test_stage_features_add_information_in_order() -> None:
    enrolments = _enrolments()
    enrol = build_stage_features(enrolments, "At enrolment")
    period1 = build_stage_features(enrolments, "After period 1")
    assert not {"G1", "G2", "G3", "absences", "failed"} & set(enrol.columns)
    assert set(period1.columns) - set(enrol.columns) == {"G1", "absences"}
    assert not enrol.isna().any().any()


@pytest.mark.skipif(not (RAW / "student-mat.csv").exists(), reason="raw files not present")
def test_grouped_splits_never_share_a_student() -> None:
    enrolments = _enrolments()
    for train, test in protocol_splits(enrolments, GROUPED, 0):
        assert not set(enrolments["student_group"].iloc[train]) & set(enrolments["student_group"].iloc[test])
    shared = [len(set(enrolments["student_group"].iloc[tr]) & set(enrolments["student_group"].iloc[te]))
              for tr, te in protocol_splits(enrolments, ROWS, 0)]
    assert np.sum(shared) > 0
