"""GridironDFS -- an NFL DraftKings DFS projection model.

The pipeline is::

    Raw Data -> Normalized Data -> Feature Engineering -> Projection Engine
             -> Probability Engine -> Ranking -> Presentation / Excel

Data ingestion (:mod:`gridiron.sources`) is kept separate from the projection
engine (:mod:`gridiron.model`), so the salary source, Vegas source or stat
source can be swapped without touching the model.

Typical use::

    from gridiron import ModelConfig, run_pipeline, export_to_excel
    result = run_pipeline(ModelConfig(season=2026, week=1))
    export_to_excel(result["display"], result["validation"], result["inputs"])
"""

from .config import ModelConfig
from .display import format_projection_table
from .excel import export_snap_workbook, export_to_csv, export_to_excel
from .model import (
    apply_model,
    calculate_probabilities,
    calculate_projected_points,
    calculate_projected_value,
    calculate_thresholds,
    calculate_vegas_multiplier,
    run_pipeline,
    to_display_frame,
)
from .rankings import estimate_baselines, fit_ecr_curve, fit_std_curve
from .scoring import dk_points
from .snaps import SnapConfig, run_snap_pipeline, sort_projections
from .teams import CANONICAL_TEAMS, normalize_team

__all__ = [
    "CANONICAL_TEAMS",
    "ModelConfig",
    "SnapConfig",
    "apply_model",
    "calculate_probabilities",
    "calculate_projected_points",
    "calculate_projected_value",
    "calculate_thresholds",
    "calculate_vegas_multiplier",
    "dk_points",
    "estimate_baselines",
    "export_snap_workbook",
    "export_to_csv",
    "export_to_excel",
    "fit_ecr_curve",
    "fit_std_curve",
    "format_projection_table",
    "normalize_team",
    "run_pipeline",
    "run_snap_pipeline",
    "sort_projections",
    "to_display_frame",
]

__version__ = "0.1.0"
