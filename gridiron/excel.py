"""File exports.

:func:`export_to_excel` writes the formatted four-sheet workbook;
:func:`export_to_csv` writes the same projection table as a single flat CSV
for feeding a lineup optimiser or another spreadsheet.
:func:`export_snap_workbook` writes the snap model's own workbook.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Column -> (width, number format) for the Projections sheet.
COLUMN_SPECS: dict[str, tuple[int, str | None]] = {
    "Pos": (6, None),
    "Name": (22, None),
    "Status": (8, None),
    "Injury": (14, None),
    "PPG": (8, "0.00"),
    "Salary": (10, "$#,##0"),
    "2x": (8, "0.00"),
    "3x": (8, "0.00"),
    "4x": (8, "0.00"),
    "Team": (7, None),
    "Opponent": (9, None),
    "DVP": (8, "0.000"),
    "TmTot": (9, "0.00"),
    "AvgTmTot": (10, "0.00"),
    "DIFF": (8, "0.00"),
    "Projected Points": (16, "0.00"),
    "Projected Value": (15, "0.00"),
    "%2x": (9, "0.00%"),
    "%3x": (9, "0.00%"),
    "%4x": (9, "0.00%"),
    "Mean": (9, "0.00"),
    "StdDev": (9, "0.00"),
    "Baseline": (11, None),
}

#: Higher-is-better columns get a 3-colour scale.
HEATMAP_COLUMNS = ("Projected Points", "Projected Value", "%2x", "%3x", "%4x")
#: Centred on 1.00.
CENTERED_COLUMNS = ("DVP", "DIFF")

_RED, _YELLOW, _GREEN = "#F8696B", "#FFEB84", "#63BE7B"


def export_to_csv(
    display_df: pd.DataFrame,
    path: Path | str = "output/nfl_dfs_projections.csv",
    float_format: str | None = "%.4f",
) -> Path:
    """Write the projection table to a single flat CSV.

    Values stay machine-readable rather than display-formatted: probabilities
    are 0-1 fractions (not "69.80%") and salary is a bare integer, so the file
    can be read straight back into pandas or a lineup optimiser.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    display_df.to_csv(path, index=False, float_format=float_format)
    return path


def _write_sheet(writer, df: pd.DataFrame, sheet: str, widths: dict[str, int] | None = None):
    df.to_excel(writer, sheet_name=sheet, index=False)
    worksheet = writer.sheets[sheet]
    worksheet.freeze_panes(1, 0)
    if len(df.columns):
        worksheet.autofilter(0, 0, max(len(df), 1), len(df.columns) - 1)
    for idx, col in enumerate(df.columns):
        width = (widths or {}).get(col)
        if width is None:
            longest = df[col].astype(str).str.len().max() if len(df) else 0
            width = int(min(max(len(str(col)) + 2, (longest or 0) + 2), 50))
        worksheet.set_column(idx, idx, width)
    return worksheet


def export_to_excel(
    display_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    inputs_df: pd.DataFrame,
    raw: dict[str, pd.DataFrame] | None = None,
    path: Path | str = "output/nfl_dfs_projections.xlsx",
    ecr_fits: pd.DataFrame | None = None,
) -> Path:
    """Write the formatted workbook and return the path it landed at."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        book = writer.book

        # --- Sheet 1: Projections ---------------------------------------
        display_df.to_excel(writer, sheet_name="Projections", index=False)
        sheet = writer.sheets["Projections"]
        header_fmt = book.add_format(
            {"bold": True, "bg_color": "#4472C4", "font_color": "white",
             "align": "center", "valign": "vcenter", "border": 1, "text_wrap": True}
        )
        for idx, col in enumerate(display_df.columns):
            sheet.write(0, idx, col, header_fmt)
            width, num_fmt = COLUMN_SPECS.get(col, (14, None))
            sheet.set_column(idx, idx, width, book.add_format({"num_format": num_fmt}) if num_fmt else None)

        n_rows = len(display_df)
        sheet.freeze_panes(1, 0)
        if display_df.columns.size:
            sheet.autofilter(0, 0, max(n_rows, 1), len(display_df.columns) - 1)

        if n_rows:
            for col in HEATMAP_COLUMNS:
                if col in display_df.columns:
                    i = display_df.columns.get_loc(col)
                    sheet.conditional_format(
                        1, i, n_rows, i,
                        {"type": "3_color_scale", "min_color": _RED,
                         "mid_color": _YELLOW, "max_color": _GREEN},
                    )
            for col in CENTERED_COLUMNS:
                if col in display_df.columns:
                    i = display_df.columns.get_loc(col)
                    sheet.conditional_format(
                        1, i, n_rows, i,
                        {"type": "3_color_scale",
                         "min_type": "num", "min_value": 0.75, "min_color": _RED,
                         "mid_type": "num", "mid_value": 1.0, "mid_color": _YELLOW,
                         "max_type": "num", "max_value": 1.25, "max_color": _GREEN},
                    )
            # Injury designations stand out without needing the Status column sorted.
            if "Status" in display_df.columns:
                i = display_df.columns.get_loc("Status")
                for text, colors in (
                    ("Q", ("#FFF3CD", "#7A5C00")),
                    ("D", ("#FFE0B2", "#8A4B00")),
                    ("O", ("#F8D7DA", "#842029")),
                    ("IR", ("#E2D9F3", "#4A2F7A")),
                ):
                    sheet.conditional_format(
                        1, i, n_rows, i,
                        {"type": "cell", "criteria": "==", "value": f'"{text}"',
                         "format": book.add_format({"bg_color": colors[0], "font_color": colors[1]})},
                    )
            # Mark estimated baselines so they cannot be read as measured ones.
            if "Baseline" in display_df.columns:
                i = display_df.columns.get_loc("Baseline")
                sheet.conditional_format(
                    1, i, n_rows, i,
                    {"type": "cell", "criteria": "==", "value": '"ECR est"',
                     "format": book.add_format(
                         {"bg_color": "#E7F1FF", "font_color": "#0B4A8F", "italic": True}
                     )},
                )

        # --- Sheets 2-4 --------------------------------------------------
        _write_sheet(writer, validation_df, "Data Validation")

        # Model Inputs carries the config, then the fitted ECR/StdDev curves
        # underneath it so a weak fit is visible rather than buried.
        inputs_out = inputs_df
        if ecr_fits is not None and not ecr_fits.empty:
            spacer = pd.DataFrame([{"Parameter": "", "Value": ""},
                                   {"Parameter": "-- fitted baseline curves --", "Value": ""}])
            fit_rows = pd.DataFrame(
                {
                    "Parameter": ecr_fits["position"] + " " + ecr_fits["curve"],
                    "Value": ecr_fits.apply(
                        lambda r: f"slope={r['slope']}, intercept={r['intercept']}, "
                                  f"R2={r['r_squared']}, n={r['n_players']}",
                        axis=1,
                    ),
                }
            )
            inputs_out = pd.concat([inputs_df, spacer, fit_rows], ignore_index=True)

        _write_sheet(writer, inputs_out, "Model Inputs", widths={"Parameter": 30, "Value": 60})

        if raw:
            frames = []
            for name, frame in raw.items():
                if isinstance(frame, pd.DataFrame) and not frame.empty:
                    frames.append(pd.DataFrame({"__table__": [name]}))
                    frames.append(frame)
                    frames.append(pd.DataFrame({"__table__": [""]}))
            if frames:
                _write_sheet(writer, pd.concat(frames, ignore_index=True), "Raw Data")

    return path


# ---------------------------------------------------------------------------
# Snap-based model workbook
# ---------------------------------------------------------------------------

#: Column -> (width, number format) for the snap model's Projections sheet.
#: Snap % is stored as a 0-1 fraction so Excel's percent format is real
#: rather than a "%" glued onto a number that is already 0-100.
SNAP_COLUMN_SPECS: dict[str, tuple[int, str | None]] = {
    "Name": (22, None),
    "Team": (7, None),
    "Position": (9, None),
    "Week": (6, "0"),
    "Opponent": (10, None),
    "Salary": (10, "$#,##0"),
    "Snap %": (9, "0.0%"),
    "Team Snaps": (11, "0.0"),
    "Opponent Snaps": (15, "0.0"),
    "Proj Snap": (10, "0.0"),
    "FPs/Snap": (10, "0.000"),
    "Proj Pts": (10, "0.00"),
    "Proj Value": (11, "0.00"),
    "Spread": (9, "0.0"),
    "O/U": (8, "0.0"),
    "Implied Team Total": (18, "0.00"),
    "Opp Weight": (11, "0.000"),
}

#: Higher is better -> green.
SNAP_HEATMAP_COLUMNS = ("Snap %", "Proj Snap", "Proj Pts", "Proj Value")
#: Centred on 1.00, where >1.00 is a favourable matchup.
SNAP_CENTERED_COLUMNS = ("Opp Weight",)


def export_snap_workbook(
    display_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    inputs_df: pd.DataFrame,
    raw: dict[str, pd.DataFrame] | None = None,
    path: Path | str = "output/NFL Projections Live.xlsx",
) -> Path:
    """Write the snap model's workbook and return the path it landed at.

    The ``Projections`` sheet carries the section 19 columns with filterable
    headers, a frozen header row and colour scales on the projection metrics.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        book = writer.book

        display_df.to_excel(writer, sheet_name="Projections", index=False)
        sheet = writer.sheets["Projections"]
        header_fmt = book.add_format(
            {"bold": True, "bg_color": "#4472C4", "font_color": "white",
             "align": "center", "valign": "vcenter", "border": 1, "text_wrap": True}
        )
        for idx, col in enumerate(display_df.columns):
            sheet.write(0, idx, col, header_fmt)
            width, num_fmt = SNAP_COLUMN_SPECS.get(col, (14, None))
            sheet.set_column(
                idx, idx, width,
                book.add_format({"num_format": num_fmt}) if num_fmt else None,
            )

        n_rows = len(display_df)
        sheet.freeze_panes(1, 0)
        if display_df.columns.size:
            sheet.autofilter(0, 0, max(n_rows, 1), len(display_df.columns) - 1)

        if n_rows:
            for col in SNAP_HEATMAP_COLUMNS:
                if col in display_df.columns:
                    i = display_df.columns.get_loc(col)
                    sheet.conditional_format(
                        1, i, n_rows, i,
                        {"type": "3_color_scale", "min_color": _RED,
                         "mid_color": _YELLOW, "max_color": _GREEN},
                    )
            for col in SNAP_CENTERED_COLUMNS:
                if col in display_df.columns:
                    i = display_df.columns.get_loc(col)
                    sheet.conditional_format(
                        1, i, n_rows, i,
                        {"type": "3_color_scale",
                         "min_type": "num", "min_value": 0.85, "min_color": _RED,
                         "mid_type": "num", "mid_value": 1.0, "mid_color": _YELLOW,
                         "max_type": "num", "max_value": 1.15, "max_color": _GREEN},
                    )

        _write_sheet(writer, validation_df, "Data Validation")
        _write_sheet(writer, inputs_df, "Model Inputs", widths={"Parameter": 30, "Value": 60})

        for name, frame in (raw or {}).items():
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                _write_sheet(writer, frame, name[:31])

    return path
