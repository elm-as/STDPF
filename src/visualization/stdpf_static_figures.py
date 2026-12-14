"""Static 300 DPI figures: AUC by stage, recall at limited capacity, and enrolment risk factors."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.stdpf_config import MODEL_NAMES, STAGES, PlotThemeConfig
from src.core.stdpf_contracts import StdpfEvaluationReport
from src.modeling.failure_models import GROUPED

FIGURE_FILES: tuple[str, ...] = ("stdpf_auc_by_stage.png", "stdpf_recall_at_capacity.png", "stdpf_enrolment_drivers.png")
N_DRIVERS = 12


def _style_axis(axis, theme: PlotThemeConfig) -> None:
    """Shared axis styling."""
    axis.set_facecolor(theme.surface_bg)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_auc_by_stage(report: StdpfEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Grouped-protocol AUC per stage and model, with repeat standard deviation."""
    table = report.discrimination_df[report.discrimination_df["protocol"] == GROUPED]
    fig, axis = plt.subplots(figsize=(9, 4.8), facecolor=theme.page_bg)
    stages = list(STAGES)
    for offset, (name, color) in zip((-0.18, 0.18), zip(MODEL_NAMES, (theme.navy, theme.teal))):
        part = table[table["model"] == name].set_index("stage").loc[stages]
        bars = axis.bar([i + offset for i in range(len(stages))], part["auc_mean"], width=0.34, yerr=part["auc_std"],
                        color=color, label=name, capsize=3)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    axis.set_xticks(range(len(stages)), stages)
    axis.set_ylim(0.5, 1.02)
    axis.set_ylabel("AUC, failing the year (grade < 10/20)")
    axis.set_title("What the school knows decides how early it can warn", loc="left", fontweight="bold", color=theme.navy)
    axis.legend(frameon=False, loc="upper left")
    _style_axis(axis, theme)
    return fig


def plot_recall_at_capacity(report: StdpfEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Share of failing students reached when tutoring the top x% by risk, best model per stage."""
    fig, axis = plt.subplots(figsize=(9, 4.8), facecolor=theme.page_bg)
    colors = dict(zip(STAGES, (theme.amber, theme.teal, theme.navy)))
    for stage in STAGES:
        part = report.capacity_df[report.capacity_df["stage"] == stage]
        best = part.groupby("model")["recall_pct"].mean().idxmax()
        line = part[part["model"] == best]
        axis.plot(line["capacity_pct"], line["recall_pct"], marker="o", linewidth=2.2, color=colors[stage], label=f"{stage} ({best})")
    rate = report.fail_rate_pct
    axis.plot([0, rate, 50], [0, 100, 100], color=theme.slate, linestyle=":", linewidth=1, label=f"Perfect ranking ({rate:.0f}% fail)")
    axis.plot([0, 50], [0, 50], color=theme.slate, linestyle="--", linewidth=1, label="Random")
    axis.set_xlim(0, 52)
    axis.set_ylim(0, 102)
    axis.set_xlabel("Students the school can support (% of enrolments, highest risk first)")
    axis.set_ylabel("Failing students reached (%)")
    axis.set_title("Recall at limited tutoring capacity", loc="left", fontweight="bold", color=theme.navy)
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    _style_axis(axis, theme)
    return fig


def plot_enrolment_drivers(report: StdpfEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Largest standardized logistic coefficients at enrolment."""
    top = report.drivers_df.head(N_DRIVERS).iloc[::-1]
    fig, axis = plt.subplots(figsize=(9, 5.5), facecolor=theme.page_bg)
    colors = [theme.crimson if v > 0 else theme.teal for v in top["log_odds_per_sd"]]
    axis.barh(top["feature"], top["log_odds_per_sd"], color=colors)
    axis.axvline(0, color=theme.slate, linewidth=0.8)
    axis.set_xlabel("Log-odds of failing per standard deviation (red raises the risk)")
    axis.set_title("Risk factors known at enrolment", loc="left", fontweight="bold", color=theme.navy)
    _style_axis(axis, theme)
    return fig


def render_stdpf_figures(report: StdpfEvaluationReport, images_dir: Path, theme: PlotThemeConfig) -> list[Path]:
    """Write the three figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_auc_by_stage, plot_recall_at_capacity, plot_enrolment_drivers)):
        fig = builder(report, theme)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=theme.dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
