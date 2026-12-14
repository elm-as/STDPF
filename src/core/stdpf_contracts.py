"""Immutable domain contracts and custom exception for STDPF."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class StdpfDataError(ValueError):
    """Raised when a subject file is missing or fails schema checks."""


@dataclass(frozen=True)
class StudentRecords:
    """Pooled enrolments of both subjects with student groups, and the audit table."""

    enrolments: pd.DataFrame
    audit_df: pd.DataFrame


@dataclass(frozen=True)
class StdpfEvaluationReport:
    """Discrimination per stage and protocol, recall at capacity, and enrolment drivers."""

    discrimination_df: pd.DataFrame
    capacity_df: pd.DataFrame
    drivers_df: pd.DataFrame
    fail_rate_pct: float
