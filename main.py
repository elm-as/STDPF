"""End-to-end CLI orchestrator for STDPF: zero-grade audit, staged failure warnings, grouped validation, and capacity."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.stdpf_config import StdpfPipelineConfig
from src.core.stdpf_contracts import StdpfEvaluationReport
from src.evaluation.failure_evaluation import build_stdpf_evaluation_report
from src.ingestion.student_loader import load_student_records
from src.modeling.failure_models import GROUPED, LGBM, LOGIT, ROWS, estimate_enrolment_drivers, run_stage_protocols
from src.visualization.stdpf_static_figures import FIGURE_FILES, render_stdpf_figures


def _auc(report: StdpfEvaluationReport, key: tuple[str, str, str]) -> float:
    """Mean AUC of one (stage, protocol, model)."""
    stage, protocol, model = key
    table = report.discrimination_df
    row = table[(table["stage"] == stage) & (table["protocol"] == protocol) & (table["model"] == model)]
    return round(float(row["auc_mean"].iloc[0]), 4)


def _primary_kpis(report: StdpfEvaluationReport, enrolments: pd.DataFrame) -> dict:
    """Headline numbers quoted in the README and the hub."""
    capacity = report.capacity_df.set_index(["stage", "model", "capacity_pct"])["recall_pct"]
    kpis = {f"{stage}|{model}|{proto}": _auc(report, (stage, proto, model))
            for stage in ("At enrolment", "After period 1", "After period 2") for model in (LOGIT, LGBM) for proto in (ROWS, GROUPED)}
    kpis.update({
        "fail_rate_pct": round(100 * float(enrolments["failed"].mean()), 1),
        "recall_top20_enrolment_logit": round(float(capacity[("At enrolment", LOGIT, 20.0)]), 1),
        "recall_top20_period1_logit": round(float(capacity[("After period 1", LOGIT, 20.0)]), 1),
        "top_driver": str(report.drivers_df["feature"].iloc[0]),
    })
    return kpis


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows with rounded floats."""
    return json.loads(table.round(4).to_json(orient="records"))


def execute_stdpf_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = StdpfPipelineConfig.create_default(root_dir)
    records = load_student_records(config.paths.raw_dir)
    probabilities = run_stage_protocols(records.enrolments, config.model)
    drivers = estimate_enrolment_drivers(records.enrolments, config.model)
    report = build_stdpf_evaluation_report(probabilities, drivers)
    enrolments = records.enrolments
    results = {
        "dataset": {"enrolments": len(enrolments), "students": int(enrolments["student_group"].nunique()),
                    "mathematics": int((enrolments["subject"] == "Mathematics").sum()),
                    "portuguese": int((enrolments["subject"] == "Portuguese").sum())},
        "audit": _records(records.audit_df),
        "kpis": _primary_kpis(report, enrolments),
        "discrimination": _records(report.discrimination_df),
        "capacity": _records(report.capacity_df),
        "drivers": _records(report.drivers_df.head(15)),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_stdpf_figures(report, config.paths.images_dir, config.theme)
    return results


if __name__ == "__main__":
    output = execute_stdpf_pipeline(Path(__file__).parent)
    print(json.dumps({"dataset": output["dataset"], "audit": output["audit"], "kpis": output["kpis"]}, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
