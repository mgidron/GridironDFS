"""Notebook presentation: the conditional-formatted projection table."""

from __future__ import annotations

import pandas as pd

#: Higher is better -> green.
HEATMAP_COLUMNS = ("Projected Points", "Projected Value", "%2x", "%3x", "%4x")
#: Centred on 1.00, where >1.00 is a favourable matchup/environment.
CENTERED_COLUMNS = ("DVP", "DIFF")

NUMBER_FORMATS = {
    "PPG": "{:.2f}", "2x": "{:.2f}", "3x": "{:.2f}", "4x": "{:.2f}",
    "DVP": "{:.3f}", "TmTot": "{:.2f}", "AvgTmTot": "{:.2f}", "DIFF": "{:.2f}",
    "Projected Points": "{:.2f}", "Projected Value": "{:.2f}",
    "Mean": "{:.2f}", "StdDev": "{:.2f}",
    "%2x": "{:.2%}", "%3x": "{:.2%}", "%4x": "{:.2%}",
    "Salary": "${:,.0f}",
}

#: An ECR-derived baseline is an estimate, not a measurement -- tint it so it
#: is never read as a real game log at a glance.
BASELINE_STYLES = {
    "ECR est": "background-color: #e7f1ff; color: #0b4a8f; font-style: italic;",
}

STATUS_STYLES = {
    "Q": "background-color: #fff3cd; color: #7a5c00;",
    "QUESTIONABLE": "background-color: #fff3cd; color: #7a5c00;",
    "D": "background-color: #ffe0b2; color: #8a4b00;",
    "DOUBTFUL": "background-color: #ffe0b2; color: #8a4b00;",
    "O": "background-color: #f8d7da; color: #842029;",
    "OUT": "background-color: #f8d7da; color: #842029;",
    "IR": "background-color: #e2d9f3; color: #4a2f7a;",
}


def _style_status(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return STATUS_STYLES.get(str(value).strip().upper(), "")


def _style_baseline(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return BASELINE_STYLES.get(str(value).strip(), "")


def format_projection_table(display_df: pd.DataFrame, max_rows: int | None = 100):
    """Return a Pandas ``Styler`` mirroring the reference spreadsheet.

    Green-positive gradients on the model outputs; DVP and DIFF are centred
    on 1.00 so that "favourable" reads green in both directions.
    """
    df = display_df if max_rows is None else display_df.head(max_rows)
    styler = df.style

    for col in HEATMAP_COLUMNS:
        if col in df.columns and df[col].notna().any():
            styler = styler.background_gradient(subset=[col], cmap="RdYlGn")

    for col in CENTERED_COLUMNS:
        if col in df.columns and df[col].notna().any():
            series = df[col].astype(float)
            spread = max(abs(series.min() - 1.0), abs(series.max() - 1.0), 1e-6)
            styler = styler.background_gradient(
                subset=[col], cmap="RdYlGn", vmin=1.0 - spread, vmax=1.0 + spread
            )

    if "Status" in df.columns:
        styler = styler.map(_style_status, subset=["Status"])
    if "Baseline" in df.columns:
        styler = styler.map(_style_baseline, subset=["Baseline"])

    formats = {k: v for k, v in NUMBER_FORMATS.items() if k in df.columns}
    return (
        styler.format(formats, na_rep="—")
        .set_properties(**{"font-size": "11px"})
        .set_table_styles(
            [{"selector": "th", "props": [("font-size", "11px"), ("text-align", "center")]}]
        )
        .hide(axis="index")
    )
