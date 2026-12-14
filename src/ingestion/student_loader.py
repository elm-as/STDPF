"""Student performance ingestion: schema checks, subject pooling, cross-file student groups, and zero-grade audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.stdpf_config import PASS_MARK, STUDENT_KEY, SUBJECT_FILES
from src.core.stdpf_contracts import StdpfDataError, StudentRecords

SOURCE_HINT = "UCI 'Student Performance' (id 320), files student-mat.csv and student-por.csv."
N_COLUMNS = 33


def read_subject_csv(path: Path, subject: str) -> pd.DataFrame:
    """Read one subject file (semicolon separated, grades possibly quoted) and tag the subject."""
    if not path.exists():
        raise StdpfDataError(f"Missing {path.name}. Source: {SOURCE_HINT}")
    frame = pd.read_csv(path, sep=";")
    if frame.shape[1] != N_COLUMNS or not {"G1", "G2", "G3", *STUDENT_KEY} <= set(frame.columns):
        raise StdpfDataError(f"Unexpected columns in {path.name}: {list(frame.columns)}")
    grades = {g: pd.to_numeric(frame[g]) for g in ("G1", "G2", "G3")}
    return frame.assign(**grades, subject=subject)


def assign_student_groups(enrolments: pd.DataFrame) -> pd.DataFrame:
    """Rows sharing the 13 matching attributes form one group, across and within subjects."""
    group = enrolments.groupby(list(STUDENT_KEY), sort=False).ngroup()
    subjects = enrolments.groupby(group)["subject"].transform("nunique")
    return enrolments.assign(student_group=group, in_both_subjects=subjects > 1)


def audit_students(enrolments: pd.DataFrame) -> pd.DataFrame:
    """Zero final grades, their absences, cross-subject students, and ambiguous keys."""
    zero = enrolments["G3"] == 0
    rows = [
        {"check": f"{subject}: final grade 0", "count": int((zero & (enrolments["subject"] == subject)).sum()),
         "action": "kept as a fail (no final exam)"}
        for subject in SUBJECT_FILES
    ]
    within = enrolments.duplicated(["subject", *STUDENT_KEY], keep=False)
    rows += [
        {"check": "Final grade 0 with absences above 0", "count": int((zero & (enrolments["absences"] > 0)).sum()),
         "action": "none: every 0 has 0 absences, a sign of a missing exam"},
        {"check": "Final grade 0 with a period-2 grade above 0", "count": int((zero & (enrolments["G2"] > 0)).sum()),
         "action": "dropped out after period 2"},
        {"check": "Enrolments of students present in both subjects", "count": int(enrolments["in_both_subjects"].sum()),
         "action": "grouped so a student is never in train and test"},
        {"check": "Rows whose matching key is not unique in its subject", "count": int(within.sum()),
         "action": "grouped together (conservative)"},
    ]
    return pd.DataFrame(rows)


def load_student_records(raw_dir: Path) -> StudentRecords:
    """Read both subjects, pool, group students, and audit."""
    parts = [read_subject_csv(raw_dir / name, subject) for subject, name in SUBJECT_FILES.items()]
    pooled = pd.concat(parts, ignore_index=True)
    enrolments = assign_student_groups(pooled).assign(failed=lambda f: (f["G3"] < PASS_MARK).astype(int))
    return StudentRecords(enrolments=enrolments, audit_df=audit_students(enrolments))
