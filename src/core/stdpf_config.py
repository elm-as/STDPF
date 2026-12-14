"""Frozen configuration dataclasses, column registry, information stages, and model names for STDPF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUBJECT_FILES: dict[str, str] = {"Mathematics": "student-mat.csv", "Portuguese": "student-por.csv"}
# Attributes used by the dataset authors (student-merge.R) to match students across the two files.
STUDENT_KEY: tuple[str, ...] = (
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
)
BINARY_COLUMNS: dict[str, str] = {
    "school": "MS", "sex": "M", "address": "U", "famsize": "GT3", "Pstatus": "T", "schoolsup": "yes", "famsup": "yes",
    "paid": "yes", "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "yes",
}
NOMINAL_COLUMNS: tuple[str, ...] = ("Mjob", "Fjob", "reason", "guardian")
NUMERIC_COLUMNS: tuple[str, ...] = (
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc", "health",
)
PASS_MARK: int = 10
# Absences are counted over the whole school year, so they are not known at enrolment.
STAGES: dict[str, tuple[str, ...]] = {
    "At enrolment": (),
    "After period 1": ("G1", "absences"),
    "After period 2": ("G1", "G2", "absences"),
}
MODEL_NAMES: tuple[str, ...] = ("Logistic regression", "LightGBM")
CAPACITY_SHARES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)


@dataclass(frozen=True)
class StdpfPathConfig:
    """Filesystem paths for the two subject files, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path


@dataclass(frozen=True)
class StdpfModelConfig:
    """Cross-validation and model settings."""

    n_folds: int = 5
    n_repeats: int = 5
    logit_c: float = 0.3
    lgbm_rounds: int = 300
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 15
    lgbm_min_child_samples: int = 20
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """School palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class StdpfPipelineConfig:
    """Master immutable configuration for STDPF."""

    paths: StdpfPathConfig
    model: StdpfModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> StdpfPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = StdpfPathConfig(project_root=root, raw_dir=root / "data" / "raw", artifacts_dir=artifacts,
                                images_dir=root / "images", results_json_path=artifacts / "results.json")
        return cls(paths=paths, model=StdpfModelConfig(), theme=PlotThemeConfig())
