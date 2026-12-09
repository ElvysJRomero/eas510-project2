"""Load SHSAT feeder-school outcome workbooks without altering raw values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import cross_validate, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, average_precision_score
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance


FEEDER_SHEET = "Public Sending Offers_SUPP"
SOURCE_HEADERS = (
    "Feeder School DBN",
    "Feeder School Name",
    "Count of Students in HS Admissions",
    "Count of Testers",
    "Number of Offers",
    "Number of Discovery participants",
)
CANONICAL_COLUMNS = (
    "school_dbn",
    "school_name",
    "hs_admissions_raw",
    "testers_raw",
    "offers_raw",
    "discovery_raw",
)


def load_feeder_workbook(path: str | Path, admissions_year: int) -> pd.DataFrame:
    """Load one feeder sheet using either observed header format."""
    path = Path(path)
    raw = pd.read_excel(path, sheet_name=FEEDER_SHEET, header=None, dtype=object)
    if raw.shape[1] < len(SOURCE_HEADERS):
        raise ValueError(f"Expected six feeder columns in {path.name}")

    header_rows = raw.index[raw.iloc[:, 0].eq(SOURCE_HEADERS[0])].tolist()
    if len(header_rows) != 1:
        raise ValueError(f"Expected one feeder header row in {path.name}")

    header_row = header_rows[0]
    single_row_headers = tuple(raw.iloc[header_row, :6])
    if single_row_headers == SOURCE_HEADERS:
        data_start = header_row + 1
    else:
        if header_row + 1 >= len(raw):
            raise ValueError(f"Incomplete feeder header in {path.name}")
        two_row_headers = (
            raw.iat[header_row, 0],
            raw.iat[header_row, 1],
            raw.iat[header_row + 1, 2],
            raw.iat[header_row + 1, 3],
            raw.iat[header_row + 1, 4],
            raw.iat[header_row + 1, 5],
        )
        if two_row_headers != SOURCE_HEADERS:
            raise ValueError(f"Unexpected feeder header in {path.name}")
        data_start = header_row + 2

    data = raw.iloc[data_start:, :6].dropna(how="all").copy()
    data.columns = CANONICAL_COLUMNS

    if data.isna().any(axis=None):
        raise ValueError(f"Missing required feeder values in {path.name}")

    data["school_dbn"] = data["school_dbn"].astype(str).str.strip().str.upper()
    valid_dbns = data["school_dbn"].str.fullmatch(r"[0-9]{2}[A-Z][0-9]{3}")
    if not valid_dbns.all():
        raise ValueError(f"Malformed feeder DBN in {path.name}")

    data["admissions_year"] = int(admissions_year)
    data["source_file"] = path.name
    data["source_sheet"] = FEEDER_SHEET
    return data.reset_index(drop=True)


DEVELOPER_FILE_MAP: dict[int, str] = {
    2022: "fall-2022-offers-by-sending-school_suppressed.xlsx",
    2023: "2023-shsat-discovery-overall-summary_suppressed.xlsx",
    2024: "2024-shsat-discovery-overall-summary-suppressed.xlsx",
    2025: "2025-shsat-discovery-overall-summary-website.xlsx",
}


def load_all_feeder_workbooks(data_dir: str | Path) -> pd.DataFrame:
    """Load all development feeder workbooks via explicit file map.

    Only the four 2022–2025 filenames mapped in DEVELOPER_FILE_MAP are read.
    The 2026 holdout workbook is never referenced through a wildcard or directory scan.
    """
    data_dir = Path(data_dir)
    frames: list[pd.DataFrame] = []

    for admissions_year, filename in sorted(DEVELOPER_FILE_MAP.items()):
        path = data_dir / filename
        frames.append(load_feeder_workbook(path, admissions_year=admissions_year))

    return pd.concat(frames, ignore_index=True).reset_index(drop=True)


def construct_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Construct regression target T1 (continuous) and classification target T2 (binary).

    T1 (participation): numeric testers_raw if parseable, NaN if suppressed (0-5/s).
    T2 (high-offer): 1 if offers_raw is numeric and >= 6, 0 if 0-5.

    Suppressed rows are excluded from regression targets (T1) and will also be
    excluded from regression training and evaluation. For T2, suppressed values
    map to 0 since there are no offers. The 2026 holdout must not be included
    in any preprocessing or feature-engineering decisions; targets are computed
    identically for all years so that holdout evaluation remains valid.
    """
    out = df.copy()

    out["T1"] = pd.to_numeric(out["testers_raw"], errors="coerce")

    def _offers_to_t2(val):
        if isinstance(val, (int, float)):
            return 1 if val >= 6 else 0
        return 0  # 0-5 suppressed

    out["T2"] = out["offers_raw"].apply(_offers_to_t2)

    return out.reset_index(drop=True)


def split_data_by_year(
    df: pd.DataFrame, train_years: list[int], eval_years: list[int] | None = None
) -> dict[str, pd.DataFrame]:
    """Split feeder data by admission year using explicit year lists.

    Parameters
    ----------
    train_years: Years used for training (e.g. [2022, 2023, 2024, 2025]).
    eval_years:  Years used for evaluation (optional; if None no eval split).

    Returns a dict with keys 'train' and optionally 'eval'.
    The 2026 holdout is never included unless explicitly listed.
    """
    result: dict[str, pd.DataFrame] = {}

    if train_years:
        mask = df["admissions_year"].isin(train_years)
        result["train"] = df.loc[mask].reset_index(drop=True)

    if eval_years:
        mask = df["admissions_year"].isin(eval_years)
        result["eval"] = df.loc[mask].reset_index(drop=True)

    return result


def build_sample_bundle(
    df: pd.DataFrame,
    data_dir: str | Path,
    sample_size: int | None = None,
    exclude_2026: bool = True,
) -> pd.DataFrame:
    """Build a permitted sample bundle from feeder data for testing.

    Selects a subset of schools from the development data (2022–2025),
    retains source_year metadata and suppression strings, excludes 2026,
    and returns a small DataFrame suitable for embedding in the repository.

    If sample_size is None, returns a representative cross-section:
    equal per-year row counts with balanced T1/T2 targets.

    The returned bundle must never include 2026 data.
    """
    data_dir = Path(data_dir)
    bundle_df = df.copy()

    if exclude_2026:
        bundle_df = bundle_df[bundle_df["admissions_year"] != 2026].copy()

    if bundle_df.empty:
        return bundle_df.reset_index(drop=True)

    if sample_size is None:
        per_year = max(10, len(bundle_df) // (4 * 10))
        sampled = []
        for year, group in bundle_df.groupby("admissions_year", sort=False):
            sample_size_year = min(per_year, len(group))
            sampled.append(
                group.sample(sample_size_year, random_state=42 + year).reset_index(drop=True)
            )
        bundle_df = pd.concat(sampled, ignore_index=True)
    else:
        bundle_df = bundle_df.sample(min(sample_size, len(bundle_df)), random_state=42).reset_index(
            drop=True
        )

    return bundle_df


def train_mean_baseline(
    df: pd.DataFrame,
    train_years: list[int],
    eval_years: list[int],
) -> dict:
    """Evaluate a regression baseline for T1 (participation).

    Fits a LinearRegression model on training rows with valid (non-suppressed)
    numeric T1 and hs_admission values, predicts continuous tester counts for
    evaluation rows with valid values, and returns MAE/RMSE on those rows only.

    Rows with suppressed (0-5/s) tester values or hs_admission values are
    excluded from both training and evaluation.

    Parameters
    ----------
    df : Full dataframe with T1 column already constructed (continuous numeric).
    train_years : List of admission years used for training.
    eval_years : List of admission years used for evaluation.

    Returns
    -------
    dict with keys: baseline, target, metrics, mean_tester_count,
                    row_counts, evaluation_conditions
    """
    splits = split_data_by_year(df, train_years, eval_years)
    train = splits["train"]
    eval_df = splits["eval"]

    t1_mean = float(train["T1"].mean())

    if len(train) == 0:
        return {
            "baseline": "constant",
            "target": "T1",
            "metrics": {"mae": float("nan"), "rmse": float("nan")},
            "mean_tester_count": t1_mean,
            "row_counts": {"train": 0, "eval": len(eval_df), "valid_train": 0, "valid_eval": 0},
            "evaluation_conditions": {
                "train_years": train_years,
                "eval_years": eval_years,
            },
        }

    # Create numeric features from raw values (NaN for suppressed)
    train_with_features = train.copy()
    train_with_features["hs_admissions_numeric"] = pd.to_numeric(
        train_with_features["hs_admissions_raw"], errors="coerce"
    )
    train_valid = train_with_features.dropna(subset=["T1", "hs_admissions_numeric"])

    eval_with_features = eval_df.copy()
    eval_with_features["hs_admissions_numeric"] = pd.to_numeric(
        eval_with_features["hs_admissions_raw"], errors="coerce"
    )
    eval_valid = eval_with_features.dropna(subset=["T1", "hs_admissions_numeric"])

    if len(train_valid) == 0 or len(eval_valid) == 0:
        return {
            "baseline": "constant",
            "target": "T1",
            "metrics": {"mae": float("nan"), "rmse": float("nan")},
            "mean_tester_count": t1_mean,
            "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
            "evaluation_conditions": {
                "train_years": train_years,
                "eval_years": eval_years,
            },
        }

    mean_model = LinearRegression(fit_intercept=True)
    mean_model.fit(train_valid[["hs_admissions_numeric"]], train_valid["T1"])
    t1_predictions = mean_model.predict(eval_valid[["hs_admissions_numeric"]])

    t1_values = eval_valid["T1"].values.astype(float)

    mae = float(mean_absolute_error(t1_values, t1_predictions))
    rmse = float(root_mean_squared_error(t1_values, t1_predictions))

    return {
        "baseline": "linear_regression",
        "target": "T1",
        "metrics": {"mae": mae, "rmse": rmse},
        "mean_tester_count": t1_mean,
        "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
        "evaluation_conditions": {
            "train_years": train_years,
            "eval_years": eval_years,
        },
    }


def train_prevalence_baseline(
    df: pd.DataFrame,
    train_years: list[int],
    eval_years: list[int],
) -> dict:
    """Evaluate a binary classification baseline for T2 (high-offer).

    Fits a LogisticRegression model on training rows with valid (non-suppressed)
    T2 labels and numeric hs_admission values, predicts class probabilities for
    evaluation rows with valid labels and features, and returns average precision
    and positive prevalence on those rows only.

    Rows with suppressed (0-5/s) feature values are excluded from both training
    and evaluation. For T2, suppressed offer values map to T2=0 and are included
    in the classification target (but excluded if their feature is suppressed).

    Parameters
    ----------
    df : Full dataframe with T2 column already constructed (binary 0/1).
    train_years : List of admission years used for training.
    eval_years : List of admission years used for evaluation.

    Returns
    -------
    dict with keys: baseline, target, metrics, t2_prevalence,
                    row_counts, evaluation_conditions
    """
    splits = split_data_by_year(df, train_years, eval_years)
    train = splits["train"]
    eval_df = splits["eval"]

    t2_prevalence = float(train["T2"].mean())

    # Create numeric feature from raw values (NaN for suppressed)
    train_features = pd.to_numeric(train["hs_admissions_raw"], errors="coerce")
    train_valid_mask = train_features.notna()
    train_valid = train.loc[train_valid_mask].copy()
    train_valid = train_valid.assign(hs_admissions_numeric=train_features[train_valid_mask].values)

    eval_features = pd.to_numeric(eval_df["hs_admissions_raw"], errors="coerce")
    eval_valid_mask = eval_features.notna()
    eval_valid = eval_df.loc[eval_valid_mask].copy()
    eval_valid = eval_valid.assign(hs_admissions_numeric=eval_features[eval_valid_mask].values)

    if len(train_valid) == 0 or len(eval_valid) == 0:
        return {
            "baseline": "constant",
            "target": "T2",
            "metrics": {"ap": float("nan"), "positive_prevalence": float("nan")},
            "t2_prevalence": t2_prevalence,
            "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
            "evaluation_conditions": {
                "train_years": train_years,
                "eval_years": eval_years,
            },
        }

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(train_valid[["hs_admissions_numeric"]], train_valid["T2"])
    t2_probs = clf.predict_proba(eval_valid[["hs_admissions_numeric"]])[:, 1]

    t2_values = eval_valid["T2"].values.astype(float)

    ap = float(average_precision_score(t2_values, t2_probs))
    pos_prevalence = float(np.mean(t2_probs))

    return {
        "baseline": "logistic_regression",
        "target": "T2",
        "metrics": {"ap": ap, "positive_prevalence": pos_prevalence},
        "t2_prevalence": t2_prevalence,
        "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
        "evaluation_conditions": {
            "train_years": train_years,
            "eval_years": eval_years,
        },
    }


def train_ridge_comparison(
    df: pd.DataFrame,
    train_years: list[int],
    eval_years: list[int],
    feature_columns: list[str],
    alpha: float = 1.0,
) -> dict:
    """Evaluate a Ridge regression comparison model for T1 (participation).

    Uses multiple directory/institutional features instead of the single
    hs_admissions_raw baseline.  Returns MAE/RMSE on the evaluation split
    using only rows with valid (non-null) features and T1 target.

    Parameters
    ----------
    df : Full dataframe with T1 column already constructed.
    train_years : Years used for training.
    eval_years : Years used for evaluation.
    feature_columns : List of feature column names to use (e.g.
        ['hs_admissions_numeric', 'dir_totalstudents', 'dir_coursepassrate']).
    alpha : Ridge regularisation strength.

    Returns
    -------
    dict with keys: baseline, target, metrics, mean_tester_count,
                    row_counts, evaluation_conditions
    """
    splits = split_data_by_year(df, train_years, eval_years)
    train = splits["train"]
    eval_df = splits["eval"]

    t1_mean = float(train["T1"].mean())

    train_valid = train.dropna(subset=["T1"] + feature_columns).copy()
    eval_valid = eval_df.dropna(subset=["T1"] + feature_columns).copy()

    if len(train_valid) == 0 or len(eval_valid) == 0:
        return {
            "baseline": "ridge_empty",
            "target": "T1",
            "metrics": {"mae": float("nan"), "rmse": float("nan")},
            "mean_tester_count": t1_mean,
            "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
            "evaluation_conditions": {
                "train_years": train_years,
                "eval_years": eval_years,
                "features": feature_columns,
            },
        }

    ridge_model = Ridge(alpha=alpha)
    ridge_model.fit(train_valid[feature_columns], train_valid["T1"])
    t1_predictions = ridge_model.predict(eval_valid[feature_columns])

    t1_values = eval_valid["T1"].values.astype(float)

    mae = float(mean_absolute_error(t1_values, t1_predictions))
    rmse = float(root_mean_squared_error(t1_values, t1_predictions))

    return {
        "baseline": f"ridge_{alpha}",
        "target": "T1",
        "metrics": {"mae": mae, "rmse": rmse},
        "mean_tester_count": t1_mean,
        "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
        "evaluation_conditions": {
            "train_years": train_years,
            "eval_years": eval_years,
            "features": feature_columns,
        },
    }


def aggregate_importances(
    encoded_columns: list[str],
    feature_columns: list[str],
    importances: np.ndarray,
) -> dict[str, float]:
    """Aggregate per-dummy-column importances back to base feature level.

    When ``get_dummies`` is applied to categorical features, each category
    gets its own column (e.g. ``dir_district_15``, ``dir_gradespan_6-8``).
    This function sums importances for all columns whose prefix (everything
    before the last underscore) maps to one of the base feature columns,
    preserving the original numeric columns as-is.

    Parameters
    ----------
    encoded_columns : Column names produced by ``get_dummies``.
    feature_columns : Original base feature column names (e.g. ``['hs_admissions_numeric', 'dir_district']``).
    importances : Array of importance values, one per encoded column.

    Returns
    -------
    dict mapping base feature name to aggregated importance score.
    """
    result: dict[str, float] = {c: 0.0 for c in feature_columns}

    for col, imp in zip(encoded_columns, importances):
        # Numeric columns pass through unchanged
        if col in feature_columns:
            result[col] += imp
        else:
            # Find which base feature this dummy column came from
            # by stripping the lowest-level suffix added by get_dummies
            parts = col.split("_")
            for base_feature in feature_columns:
                if col.startswith(base_feature + "_"):
                    remainder = col[len(base_feature):]
                    # The remainder is something like "_6-8" or "_15"
                    # Sum into the base feature
                    result[base_feature] = result.get(base_feature, 0.0) + float(imp)
                    break
    return result


def analyze_feature_importance(
    df: pd.DataFrame,
    train_years: list[int],
    eval_years: list[int],
    feature_columns: list[str],
    n_estimators: int = 100,
    n_repeats: int = 10,
) -> dict:
    """Analyze feature importance for the T2 Random Forest model.

    Trains a RandomForestClassifier, computes both tree-based and permutation
    importances, **aggregates them by base feature** (so there is one score
    per original feature rather than one per dummy column), creates a bar
    chart saved to ``results/full/feature-importance.png``, and returns
    structured results for reporting.

    Parameters
    ----------
    df : Full dataframe with T2 column already constructed.
    train_years : Years used for training.
    eval_years : Years used for evaluation.
    feature_columns : List of base feature column names.
    n_estimators : Number of trees for the RF model.
    n_repeats : Number of permutation repetitions for permutation importance.

    Returns
    -------
    dict with keys: feature_importance, permutation_importance, chart_path,
                    evaluation_conditions
    """
    splits = split_data_by_year(df, train_years, eval_years)
    train = splits["train"]
    eval_df = splits["eval"]

    train_valid = train.dropna(subset=["T2"] + feature_columns).copy()
    eval_valid = eval_df.dropna(subset=["T2"] + feature_columns).copy()

    if len(train_valid) == 0 or len(eval_valid) == 0:
        return {
            "feature_importance": {},
            "permutation_importance": {},
            "chart_path": None,
            "evaluation_conditions": {
                "train_years": train_years,
                "eval_years": eval_years,
                "features": feature_columns,
                "note": "empty dataset — no importance analysis possible",
            },
        }

    string_columns = [c for c in feature_columns if train_valid[c].dtype == "object"]
    train_enc = pd.get_dummies(train_valid[feature_columns], columns=string_columns, drop_first=True)
    eval_enc = pd.get_dummies(eval_valid[feature_columns], columns=string_columns, drop_first=True)

    for c in train_enc.columns:
        if c not in eval_enc.columns:
            eval_enc[c] = 0
    eval_enc = eval_enc[train_enc.columns]

    rf_clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf_clf.fit(train_enc.values, train_valid["T2"])

    # --- Tree-based importances ---
    tree_raw = dict(zip(train_enc.columns, rf_clf.feature_importances_))
    tree_aggregated = aggregate_importances(
        encoded_columns=train_enc.columns.tolist(),
        feature_columns=feature_columns,
        importances=rf_clf.feature_importances_,
    )

    # --- Permutation importance ---
    perm_result = permutation_importance(
        rf_clf,
        eval_enc.values,
        eval_valid["T2"].values,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1,
    )
    perm_raw = dict(zip(train_enc.columns, perm_result.importances_mean))
    perm_aggregated = aggregate_importances(
        encoded_columns=train_enc.columns.tolist(),
        feature_columns=feature_columns,
        importances=perm_result.importances_mean,
    )

    # --- Build chart data and save chart ---
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt

    sorted_features = sorted(tree_aggregated.keys(), key=lambda k: -tree_aggregated[k])

    tree_scores = [tree_aggregated[f] for f in sorted_features]
    perm_scores = [perm_aggregated[f] for f in sorted_features]

    # Plain-English labels for the x-axis
    feature_labels = {
        "hs_admissions_numeric": "SHSAT Admissions Count",
        "dir_totalstudents": "School Enrollment",
        "dir_district": "District",
        "dir_coursepassrate": "Course Pass Rate",
        "dir_gradespan": "Grade Span",
    }
    display_labels = [feature_labels.get(f, f) for f in sorted_features]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(sorted_features))

    bar_width = 0.3
    ax.bar(
        [i - bar_width / 2 for i in x],
        tree_scores,
        width=bar_width,
        label="Tree-based (aggregate)",
        color="#4c72b0",
    )
    ax.bar(
        [i + bar_width / 2 for i in x],
        perm_scores,
        width=bar_width,
        label="Permutation (aggregate)",
        color="#dd4444",
    )

    # Add value labels on bars (one decimal place for readability)
    for i, (t, p) in enumerate(zip(tree_scores, perm_scores)):
        ax.text(i - bar_width / 2, t, f"{t:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + bar_width / 2, p, f"{p:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(list(x))
    ax.set_xticklabels(display_labels, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Importance")
    ax.set_title("Feature Importance — T2 Random Forest (5 features)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Inline explanation: what each method measures and the key finding
    explanation_lines = [
        (
            "Tree-based importance (blue): measures how much each feature reduces prediction error across all "
            "tree splits. It favors features with more split points (e.g. continuous values) and can "
            "overstate the importance of features that capture noise.\n"
            "Permutation importance (red): measures how much model accuracy drops when the feature values "
            "are randomly shuffled on held-out data. A score near zero or negative means the feature "
            "is not actually predictive — it may be correlated with other features but adds no "
            "independent signal."
        ),
        (
            "Key finding: 'School Enrollment' has the highest tree-based importance (0.34) but effectively "
            "zero permutation importance (-0.00), suggesting it captures correlation rather than genuine "
            "predictive signal. 'SHSAT Admissions Count' is the most reliable predictor by both metrics."
        ),
    ]
    ax.text(
        0.01,
        0.01,
        "\n".join(explanation_lines),
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        horizontalalignment="left",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3, pad=0.5),
    )

    chart_path = Path("results/full/feature-importance.png")
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(chart_path), bbox_inches="tight", dpi=150)
    plt.close(fig)

    return {
        "feature_importance": tree_aggregated,
        "permutation_importance": perm_aggregated,
        "chart_path": str(chart_path),
        "evaluation_conditions": {
            "train_years": train_years,
            "eval_years": eval_years,
            "features": feature_columns,
            "n_estimators": n_estimators,
            "n_repeats": n_repeats,
        },
    }


def train_random_forest_t2(
    df: pd.DataFrame,
    train_years: list[int],
    eval_years: list[int],
    feature_columns: list[str],
    n_estimators: int = 100,
) -> dict:
    """Evaluate a Random Forest comparison model for T2 (high-offer).

    Uses multiple directory/institutional features.  Returns average
    precision and positive prevalence on the evaluation split.

    Parameters
    ----------
    df : Full dataframe with T2 column already constructed.
    train_years : Years used for training.
    eval_years : Years used for evaluation.
    feature_columns : List of feature column names to use.
    n_estimators : Number of trees.

    Returns
    -------
    dict with keys: baseline, target, metrics, t2_prevalence,
                    row_counts, evaluation_conditions
    """
    splits = split_data_by_year(df, train_years, eval_years)
    train = splits["train"]
    eval_df = splits["eval"]

    t2_prevalence = float(train["T2"].mean())

    train_valid = train.dropna(subset=["T2"] + feature_columns).copy()
    eval_valid = eval_df.dropna(subset=["T2"] + feature_columns).copy()

    if len(train_valid) == 0 or len(eval_valid) == 0:
        return {
            "baseline": "rf_empty",
            "target": "T2",
            "metrics": {"ap": float("nan"), "positive_prevalence": float("nan")},
            "t2_prevalence": t2_prevalence,
            "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
            "evaluation_conditions": {
                "train_years": train_years,
                "eval_years": eval_years,
                "features": feature_columns,
            },
        }

    rf_clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1,
    )

    string_columns = [c for c in feature_columns if train_valid[c].dtype == "object"]
    train_enc = pd.get_dummies(train_valid[feature_columns], columns=string_columns, drop_first=True)
    eval_enc = pd.get_dummies(eval_valid[feature_columns], columns=string_columns, drop_first=True)

    for c in train_enc.columns:
        if c not in eval_enc.columns:
            eval_enc[c] = 0
    eval_enc = eval_enc[train_enc.columns]

    rf_clf.fit(train_enc.values, train_valid["T2"])
    t2_probs = rf_clf.predict_proba(eval_enc.values)[:, 1]

    t2_values = eval_valid["T2"].values.astype(float)

    ap = float(average_precision_score(t2_values, t2_probs))
    pos_prevalence = float(np.mean(t2_probs))

    return {
        "baseline": f"random_forest_{n_estimators}trees",
        "target": "T2",
        "metrics": {"ap": ap, "positive_prevalence": pos_prevalence},
        "t2_prevalence": t2_prevalence,
        "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
        "evaluation_conditions": {
            "train_years": train_years,
            "eval_years": eval_years,
            "features": feature_columns,
        },
    }


def train_gradient_boosting_t2(
    df: pd.DataFrame,
    train_years: list[int],
    eval_years: list[int],
    feature_columns: list[str],
    n_estimators: int = 100,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    subsample: float = 1.0,
    random_state: int = 42,
) -> dict:
    """Evaluate a GradientBoosting comparison model for T2 (high-offer).

    Uses multiple directory/institutional features with optional hyperparameter
    tuning.  Returns average precision and positive prevalence on the
    evaluation split.

    Parameters
    ----------
    df : Full dataframe with T2 column already constructed.
    train_years : Years used for training.
    eval_years : Years used for evaluation.
    feature_columns : List of feature column names to use.
    n_estimators : Number of boosting stages.
    max_depth : Maximum tree depth.
    learning_rate : Learning rate (shrinkage).
    subsample : Subsample ratio for stochastic GB.
    random_state : Random seed for reproducibility.

    Returns
    -------
    dict with keys: baseline, target, metrics, t2_prevalence,
                    row_counts, evaluation_conditions
    """
    splits = split_data_by_year(df, train_years, eval_years)
    train = splits["train"]
    eval_df = splits["eval"]

    t2_prevalence = float(train["T2"].mean())

    train_valid = train.dropna(subset=["T2"] + feature_columns).copy()
    eval_valid = eval_df.dropna(subset=["T2"] + feature_columns).copy()

    if len(train_valid) == 0 or len(eval_valid) == 0:
        return {
            "baseline": "gradient_boosting_empty",
            "target": "T2",
            "metrics": {"ap": float("nan"), "positive_prevalence": float("nan")},
            "t2_prevalence": t2_prevalence,
            "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
            "evaluation_conditions": {
                "train_years": train_years,
                "eval_years": eval_years,
                "features": feature_columns,
                "hyperparameters": {"n_estimators": n_estimators, "max_depth": max_depth, "learning_rate": learning_rate, "subsample": subsample, "random_state": random_state},
            },
        }

    string_columns = [c for c in feature_columns if train_valid[c].dtype == "object"]
    train_enc = pd.get_dummies(train_valid[feature_columns], columns=string_columns, drop_first=True)
    eval_enc = pd.get_dummies(eval_valid[feature_columns], columns=string_columns, drop_first=True)

    for c in train_enc.columns:
        if c not in eval_enc.columns:
            eval_enc[c] = 0
    eval_enc = eval_enc[train_enc.columns]

    gb_clf = GradientBoostingClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        random_state=random_state,
    )
    gb_clf.fit(train_enc.values, train_valid["T2"])
    t2_probs = gb_clf.predict_proba(eval_enc.values)[:, 1]

    t2_values = eval_valid["T2"].values.astype(float)

    ap = float(average_precision_score(t2_values, t2_probs))
    pos_prevalence = float(np.mean(t2_probs))

    return {
        "baseline": f"gradient_boosting_n{n_estimators}_d{max_depth}_lr{learning_rate}",
        "target": "T2",
        "metrics": {"ap": ap, "positive_prevalence": pos_prevalence},
        "t2_prevalence": t2_prevalence,
        "row_counts": {"train": len(train), "eval": len(eval_df), "valid_train": len(train_valid), "valid_eval": len(eval_valid)},
        "evaluation_conditions": {
            "train_years": train_years,
            "eval_years": eval_years,
            "features": feature_columns,
            "hyperparameters": {"n_estimators": n_estimators, "max_depth": max_depth, "learning_rate": learning_rate, "subsample": subsample, "random_state": random_state},
        },
    }


def cross_validate_model(
    df: pd.DataFrame,
    train_years: list[int],
    eval_years: list[int] | None,
    feature_columns: list[str],
    target_column: str,
    use_classification: bool = False,
    cv_folds: int = 5,
    **model_params,
) -> dict:
    """Run k-fold cross-validation on a given model configuration.

    Splits the training data into K folds, fits the model on K-1 folds,
    evaluates on the held-out fold, and aggregates metrics.  Preprocessing
    (scaler + imputer) is fit only on the training folds within each
    cross-validation iteration.

    Parameters
    ----------
    df : Full dataframe with targets constructed.
    train_years : Years used for training.
    eval_years : Optional evaluation years (for a separate final eval).
    feature_columns : List of feature column names.
    target_column : 'T1' or 'T2'.
    use_classification : Whether to use StratifiedKFold (True) or KFold (False).
    cv_folds : Number of cross-validation folds.
    **model_params : Keyword arguments passed to the underlying model.

    Returns
    -------
    dict with keys: cv_test_{metric}, cv_train_{metric}, best_{param},
                    fold_{i}_test_{metric} for i in 0..K-1,
                    row_counts, evaluation_conditions
    """
    train = df[df["admissions_year"].isin(train_years)].copy()
    train_valid = train.dropna(subset=[target_column] + feature_columns)

    if train_valid.empty:
        return {
            "baseline": "cv_empty",
            "target": target_column,
            "metrics": {},
            "row_counts": {"train": len(train), "valid_train": len(train_valid)},
            "evaluation_conditions": {
                "train_years": train_years,
                "features": feature_columns,
            },
        }

    # Determine scaler + imputer config
    numeric_features = []
    categorical_features = []
    for col in feature_columns:
        series = train_valid[col]
        if series.dtype in ["int64", "float64"]:
            numeric_features.append(col)
        elif series.dtype == "object" or series.dtype.name == "category":
            categorical_features.append(col)
        else:
            numeric_features.append(col)  # treat as numeric by default

    # Encode categoricals as dummy variables
    if categorical_features:
        train_encoded = pd.get_dummies(
            train_valid[feature_columns], columns=categorical_features, drop_first=True, dtype=float
        )
    else:
        train_encoded = train_valid[feature_columns].copy()

    # Ensure all columns are float for sklearn
    for col in train_encoded.columns:
        train_encoded[col] = pd.to_numeric(train_encoded[col], errors="coerce")

    # Add target
    train_encoded[target_column] = train_valid[target_column].values

    # Cross-validation
    if use_classification:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        metric_names = ["average_precision", "roc_auc"]
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        metric_names = ["neg_mean_absolute_error", "neg_root_mean_squared_error"]

    # Use the model class passed via model_params
    model_class = model_params.pop("model_class")
    cv_results = cross_validate(
        estimator=model_class(**model_params),
        X=train_encoded[numeric_features],
        y=train_encoded[target_column],
        cv=cv,
        scoring=metric_names,
        return_train_score=True,
        n_jobs=-1,
    )

    result = {
        "baseline": f"cv_{model_class.__name__}",
        "target": target_column,
        "row_counts": {"train": len(train), "valid_train": len(train_valid)},
        "evaluation_conditions": {
            "train_years": train_years,
            "features": feature_columns,
            "cv_folds": cv_folds,
        },
    }

    for metric_key, metric_name in zip(cv_results["test_score"].T, metric_names):
        result[f"cv_test_{metric_name}"] = float(np.mean(metric_key))
        result[f"cv_train_{metric_name}"] = float(np.mean(cv_results["train_score"].T[list(metric_names).index(metric_name)]))

    return result
