"""Load and aggregate NYC middle-school directory data for SHSAT analysis.

This module loads raw middle-school directory Excel files, extracts a fixed set
of per-school features, and joins them to feeder-school data by DBN + year.
The 2022 directory is known to have unusually low coverage; missing values are
recorded but never imputed for that year.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


# Explicit file map: year -> filename. Updated as new vintages become available.
DIRECTORY_FILE_MAP: dict[int, str] = {
    2021: "fall-2021---ms-directory-data.xlsx",
    2022: "fall-2022---ms-directory-data.xlsx",
    2023: "fall-2023---ms-directory-data28c188a7f62444909781f5cf92c12c89.xlsx",
    2024: "fall-2024---ms-directory-data.xlsx",
    2025: "fall-2025-middle-school-data.xlsx",
}

# Features extracted per school. All are static or yearly; none are
# SHSAT-specific outcomes.
_EXTRACTED_FEATURES = [
    "district",
    "totalstudents",
    "coursepassrate",
    "sharedbuilding",
    "gradespan",
    "has_tophs1",
    "has_tophs2",
    "is_shared",
    "is_pk8",
]


def _extract_year_from_filename(filename: str) -> int | None:
    """Extract the calendar year from a directory filename.

    Handles both 'fall-2022---ms-directory-data.xlsx' and
    'fall-2025-middle-school-data.xlsx' patterns.  Returns None when no
    year is found, which the caller should treat as a blocker.
    """
    m = re.search(r"(\d{4})", filename)
    return int(m.group(1)) if m else None


def load_directory_workbook(path: str | Path) -> pd.DataFrame:
    """Load the 'Data' sheet from one directory workbook.

    Normalises DBN to the canonical format (2-digit + letter + 3-digit)
    and extracts a fixed set of per-school features.

    Returns a DataFrame with columns:
      - school_dbn (str, valid format)
      - directory_year (int, from filename)
      - district (int, 1-32)
      - totalstudents (int or NaN)
      - coursepassrate (float or NaN)
      - sharedbuilding (int 0/1 or NaN)
      - gradespan (str or NaN)
      - has_tophs1 (int 0/1, NaN when unknown)
      - has_tophs2 (int 0/1, NaN when unknown)
      - is_shared (bool, derived from sharedbuilding)
      - is_pk8 (bool)
    """
    path = Path(path)
    year = _extract_year_from_filename(path.name)
    if year is None:
        raise ValueError(f"Cannot extract year from directory filename: {path.name}")

    raw = pd.read_excel(path, sheet_name="Data", header=0)

    if "schooldbn" not in raw.columns:
        raise ValueError(f"'schooldbn' not found in {path.name}")

    out = pd.DataFrame()
    out["school_dbn"] = (
        raw["schooldbn"].astype(str).str.strip().str.upper()
    )

    # Basic DBN validation
    valid_dbns = out["school_dbn"].str.fullmatch(r"[0-9]{2}[A-Z][0-9]{3}")
    if not valid_dbns.fillna(False).all():
        malformed = out[~valid_dbns]["school_dbn"].unique()[:5]
        raise ValueError(
            f"Malformed DBNs in {path.name}: {list(malformed)[:5]}"
        )

    out["directory_year"] = year

    # District (always present)
    out["district"] = raw.get("district").dropna().astype(float).astype(int)

    # Reindex to match DBN order (some cols may be shorter due to missing data)
    dbn_idx = out.index.copy()
    out["totalstudents"] = raw.get("totalstudents")
    out["coursepassrate"] = raw.get("coursepassrate")
    out["gradespan"] = raw.get("gradespan")

    # sharedbuilding: mixed types (0/1 ints, "Yes-XXX" strings, NaN)
    sb = raw.get("sharedbuilding")
    if sb is not None:
        out["sharedbuilding"] = sb.apply(
            lambda x: (
                1 if (isinstance(x, (int, float)) and x == 1)
                or (isinstance(x, str) and x.startswith("Yes"))
                else (0 if (isinstance(x, (int, float)) and x == 0) else None)
            )
        )
    else:
        out["sharedbuilding"] = None

    # has_tophs1 / has_tophs2: 1 if the top high school name is non-null, 0 otherwise
    tophs1 = raw.get("tophs1")
    tophs2 = raw.get("tophs2")
    out["has_tophs1"] = tophs1.apply(lambda x: 0 if (x is not None and str(x).strip() != "") else 1)
    out["has_tophs2"] = tophs2.apply(lambda x: 0 if (x is not None and str(x).strip() != "") else 1)

    # Derived features
    out["is_shared"] = (out["sharedbuilding"] == 1)
    out["is_pk8"] = out["gradespan"].apply(
        lambda x: (
            False if pd.isna(x) else bool(re.search(r"PK", str(x), re.I))
        )
    )

    return out[["school_dbn", "directory_year"] + _EXTRACTED_FEATURES].reset_index(
        drop=True
    )


def load_all_directory_workbooks(data_dir: str | Path) -> pd.DataFrame:
    """Load all directory workbooks via explicit file map.

    Only the five 2021-2025 filenames mapped in DIRECTORY_FILE_MAP are read.
    Returns a single concatenated DataFrame with all available years.
    """
    data_dir = Path(data_dir)
    frames: list[pd.DataFrame] = []

    for admissions_year, filename in sorted(DIRECTORY_FILE_MAP.items()):
        path = data_dir / filename
        if not path.exists():
            print(f"Warning: directory file not found: {path.name}, skipping.")
            continue
        try:
            frames.append(load_directory_workbook(path))
        except ValueError as e:
            print(f"Warning: could not load {path.name}: {e}, skipping.")

    if not frames:
        return pd.DataFrame(columns=["school_dbn", "directory_year"] + _EXTRACTED_FEATURES)

    return pd.concat(frames, ignore_index=True).reset_index(drop=True)


def impute_directory_features(
    enriched_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    bool_cols: list[str] | None = None,
    string_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Impute missing directory features before dropping rows (Option B).

    For each missing directory feature, fills NaN values using the
    median (for numeric) or mode (for string/boolean) within the same
    district.  Schools without a district value retain NaN.

    Parameters
    ----------
    enriched_df : DataFrame with 'dir_' prefix features and 'district' column.
    numeric_cols : Columns imputed by district median (default:
        ['dir_totalstudents', 'dir_coursepassrate']).
    bool_cols : Columns imputed by district mode (default:
        ['dir_is_shared', 'dir_is_pk8', 'dir_has_tophs1', 'dir_has_tophs2']).
    string_cols : Columns imputed by district mode (default:
        ['dir_gradespan', 'dir_district']).

    Returns
    -------
    enriched_df with missing values imputed by district.
    """
    if numeric_cols is None:
        numeric_cols = ['dir_totalstudents', 'dir_coursepassrate']
    if bool_cols is None:
        bool_cols = ['dir_is_shared', 'dir_is_pk8', 'dir_has_tophs1', 'dir_has_tophs2']
    if string_cols is None:
        string_cols = ['dir_gradespan', 'dir_district']

    out = enriched_df.copy()

    # Determine the grouping column (prefixed if dir_ prefix exists)
    group_col = 'dir_district' if 'dir_district' in out.columns else 'district'

    # Numeric: impute by district median
    for col in numeric_cols:
        if col in out.columns:
            district_medians = (
                out.groupby(group_col, dropna=False)[col]
                .median()
                .to_dict()
            )
            out[col] = out[col].fillna(
                out[group_col].map(district_medians)
            )

    # String/boolean: impute by district mode (most common value)
    for col in bool_cols + string_cols:
        if col in out.columns:
            district_modes = (
                out.groupby(group_col, dropna=False)[col]
                .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
                .to_dict()
            )
            out[col] = out[col].fillna(
                out[group_col].map(district_modes)
            )

    return out.reset_index(drop=True)


def extract_directory_features(
    feeder_df: pd.DataFrame,
    directory_df: pd.DataFrame,
    max_gap_years: int = 3,
) -> pd.DataFrame:
    """Join directory features to feeder data by DBN + nearest year.

    For each feeder row with admission year Y, finds the directory record
    with the same DBN and the closest directory year where |year - Y| <=
    max_gap_years.  When multiple directory years are equally close, the
    earliest is used.

    Parameters
    ----------
    feeder_df : DataFrame with columns 'school_dbn' and 'admissions_year'.
    directory_df : DataFrame from load_all_directory_workbooks().
    max_gap_years : Maximum allowed year gap between feeder and directory data.

    Returns
    -------
    feeder_df with additional columns for each extracted feature.
    """
    if directory_df.empty or feeder_df.empty:
        out = feeder_df.copy()
        for f in _EXTRACTED_FEATURES:
            if f in ["has_tophs1", "has_tophs2"]:
                out[f"dir_{f}"] = None
            elif f == "is_shared" or f == "is_pk8":
                out[f"dir_{f}"] = None
            else:
                out[f"dir_{f}"] = None
        return out

    out = feeder_df.copy()

    # Pre-compute hs_admissions_numeric from raw value (NaN when suppressed)
    out["hs_admissions_numeric"] = pd.to_numeric(
        out["hs_admissions_raw"], errors="coerce"
    )

    for feature in _EXTRACTED_FEATURES:
        out[f"dir_{feature}"] = None

    # Build lookup: (dbn, year) -> feature values
    dir_lookup = directory_df.set_index(["school_dbn", "directory_year"])

    for idx, row in out.iterrows():
        dbn = row["school_dbn"]
        fyear = row["admissions_year"]

        # Check if DBN exists in directory at all
        if dbn not in dir_lookup.index.get_level_values(0):
            continue

        # Get all directory records for this DBN
        dbn_records = dir_lookup.loc[dbn]

        # Handle case where .loc returns a Series (single match) vs DataFrame (multiple)
        if isinstance(dbn_records, pd.Series):
            dbn_records = dbn_records.to_frame().T

        # Filter by year gap (directory year <= admissions year, within max_gap_years)
        year_mask = dbn_records.index.get_level_values("directory_year")
        year_mask = (year_mask >= (fyear - max_gap_years)) & (year_mask <= fyear)

        candidates = dbn_records.loc[year_mask]

        if candidates.empty:
            continue

        # Pick closest directory year (earliest if tied)
        best_year = candidates.index.get_level_values("directory_year").min()
        best = candidates[candidates.index.get_level_values("directory_year") == best_year].iloc[0]

        for feature in _EXTRACTED_FEATURES:
            out.at[idx, f"dir_{feature}"] = best.get(feature, None)

    return out.reset_index(drop=True)
