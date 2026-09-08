"""CSV export: the flat, machine-readable version of the projection table."""

from __future__ import annotations

import pandas as pd
import pytest

from gridiron import export_to_csv
from gridiron.model import DISPLAY_COLUMNS


@pytest.fixture
def display_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Pos": "QB", "Name": "Derek Carr", "Status": None, "Salary": 7300,
             "Projected Points": 31.7175, "Projected Value": 4.3449, "%2x": 0.697952,
             "Mean": 19.08, "StdDev": 8.64},
            {"Pos": "WR", "Name": "No Baseline", "Status": "Q", "Salary": 4000,
             "Projected Points": float("nan"), "Projected Value": float("nan"),
             "%2x": float("nan"), "Mean": float("nan"), "StdDev": float("nan")},
        ]
    )


def test_writes_a_single_file(tmp_path, display_df):
    path = export_to_csv(display_df, tmp_path / "proj.csv")
    assert path.exists()
    assert path.suffix == ".csv"


def test_creates_missing_parent_directory(tmp_path, display_df):
    path = export_to_csv(display_df, tmp_path / "nested" / "out" / "proj.csv")
    assert path.exists()


def test_round_trips_back_into_pandas(tmp_path, display_df):
    path = export_to_csv(display_df, tmp_path / "proj.csv")
    back = pd.read_csv(path)

    assert list(back.columns) == list(display_df.columns)
    assert len(back) == len(display_df)
    assert back.loc[0, "Name"] == "Derek Carr"
    assert back.loc[0, "Projected Points"] == pytest.approx(31.7175, abs=1e-4)
    assert back.loc[0, "Projected Value"] == pytest.approx(4.3449, abs=1e-4)


def test_probabilities_stay_numeric_fractions(tmp_path, display_df):
    """CSV is for machines: 0.698, not "69.80%"."""
    back = pd.read_csv(export_to_csv(display_df, tmp_path / "proj.csv"))
    assert back.loc[0, "%2x"] == pytest.approx(0.698, abs=1e-3)
    assert pd.api.types.is_numeric_dtype(back["%2x"])


def test_salary_stays_a_bare_number(tmp_path, display_df):
    back = pd.read_csv(export_to_csv(display_df, tmp_path / "proj.csv"))
    assert back.loc[0, "Salary"] == 7300
    assert pd.api.types.is_numeric_dtype(back["Salary"])


def test_missing_values_stay_empty_not_placeholder_text(tmp_path, display_df):
    """The Styler renders NaN as an em dash; the CSV must not."""
    path = export_to_csv(display_df, tmp_path / "proj.csv")
    assert "—" not in path.read_text()
    back = pd.read_csv(path)
    assert pd.isna(back.loc[1, "Projected Points"])


def test_no_index_column_is_written(tmp_path, display_df):
    back = pd.read_csv(export_to_csv(display_df, tmp_path / "proj.csv"))
    assert not any(str(c).startswith("Unnamed") for c in back.columns)


def test_accepts_the_full_reference_layout(tmp_path):
    """Every column the model can emit survives the round trip."""
    full = pd.DataFrame([{name: 1.0 for name in DISPLAY_COLUMNS.values()}])
    back = pd.read_csv(export_to_csv(full, tmp_path / "proj.csv"))
    assert list(back.columns) == list(DISPLAY_COLUMNS.values())
