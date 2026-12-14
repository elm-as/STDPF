"""AUC and PR-AUC per stage, protocol, and model; recall when tutoring capacity is limited."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.core.stdpf_config import CAPACITY_SHARES
from src.core.stdpf_contracts import StdpfEvaluationReport
from src.modeling.failure_models import GROUPED


def score_repeat(group: pd.DataFrame) -> pd.Series:
    """AUC and average precision of one repeat."""
    return pd.Series({"auc": float(roc_auc_score(group["failed"], group["probability"])),
                      "pr_auc": float(average_precision_score(group["failed"], group["probability"]))})


def build_discrimination_table(probabilities: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over repeats of AUC and PR-AUC."""
    keys = ["stage", "protocol", "model"]
    per_repeat = probabilities.groupby([*keys, "repeat"]).apply(score_repeat, include_groups=False).reset_index()
    table = per_repeat.groupby(keys)[["auc", "pr_auc"]].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    return table.reset_index()


def recall_at_share(group: pd.DataFrame, share: float) -> float:
    """Share of failing students among the top share of predicted risk."""
    flagged = group["probability"].rank(ascending=False, method="first") <= np.ceil(share * len(group))
    return 100 * float(group.loc[flagged, "failed"].sum() / group["failed"].sum())


def build_capacity_table(probabilities: pd.DataFrame) -> pd.DataFrame:
    """Mean recall over repeats when the school can support a given share of students, grouped protocol."""
    grouped = probabilities[probabilities["protocol"] == GROUPED]
    rows = [
        {"stage": stage, "model": model, "capacity_pct": 100 * share,
         "recall_pct": float(np.mean([recall_at_share(g, share) for _, g in part.groupby("repeat")]))}
        for (stage, model), part in grouped.groupby(["stage", "model"])
        for share in CAPACITY_SHARES
    ]
    return pd.DataFrame(rows)


def build_stdpf_evaluation_report(probabilities: pd.DataFrame, drivers: pd.DataFrame) -> StdpfEvaluationReport:
    """Assemble the evaluation tables."""
    return StdpfEvaluationReport(discrimination_df=build_discrimination_table(probabilities),
                                 capacity_df=build_capacity_table(probabilities), drivers_df=drivers,
                                 fail_rate_pct=100 * float(probabilities.groupby("row")["failed"].first().mean()))
