"""Document and export verified pipeline configuration constants.

This module records the split, random seed, target construction,
baseline settings, and directory integration parameters used in the
pipeline. It is the single source of truth for reproducing the
documented chronological boundaries and model configurations.
"""

from __future__ import annotations

from src.shsat import (
    CANONICAL_COLUMNS,
    DEVELOPER_FILE_MAP,
    FEEDER_SHEET,
)
from src.directory import (
    DIRECTORY_FILE_MAP,
)

# ---------------------------------------------------------------------------
# Chronological boundaries
# ---------------------------------------------------------------------------

#: Years used for training (development data only).
TRAIN_YEARS: list[int] = [2022, 2023, 2024]

#: Evaluation years (chronological holdout from training; 2026 is separate holdout).
EVAL_YEARS: list[int] | None = [2025]

#: Chronological holdout year excluded from all training and evaluation.
HOLDOUT_YEAR: int = 2026

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

#: Random seed for all stochastic operations (e.g. sample selection).
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Target definitions
# ---------------------------------------------------------------------------

#: T1 (participation) positive threshold: testers_raw > 0 maps to 1.
T1_POSITIVE_THRESHOLD: int = 0

#: T2 (high-offer) positive threshold: offers_raw >= 6 maps to 1.
T2_HIGH_OFFER_THRESHOLD: int = 6

# ---------------------------------------------------------------------------
# Baseline configurations
# ---------------------------------------------------------------------------

#: T1 baseline: Linear regression predicting continuous tester count.
T1_BASELINE: dict[str, str | float] = {
    "method": "linear_regression",
    "metrics": "MAE / RMSE",
    "description": "Predict continuous numeric T1 (tester count) using linear regression on hs_admissions_raw.",
}

#: T2 baseline: Logistic regression predicting binary high-offer flag (1 if offers >= 6, 0 if 0-5).
T2_BASELINE: dict[str, str | float] = {
    "method": "logistic_regression",
    "metrics": "Average Precision / positive_prevalence",
    "description": "Binary classification predicting high-offer status (offers >= 6) using logistic regression on hs_admissions_raw.",
}

# ---------------------------------------------------------------------------
# Data ingestion constants (imported from shsat for single-source clarity)
# ---------------------------------------------------------------------------

#: Excel sheet name containing feeder data.
FEEDER_SHEET_NAME: str = FEEDER_SHEET

#: Canonical column names after normalization.
CANONICAL_COLUMNS: tuple[str, str, str, str, str, str] = CANONICAL_COLUMNS

#: Explicit 2022-2025 file map (no wildcard or 2026 reference).
DEVELOPER_FILE_MAP: dict[int, str] = DEVELOPER_FILE_MAP

# ---------------------------------------------------------------------------
# Comparison model configurations
# ---------------------------------------------------------------------------

#: Ridge comparison (T1 regression): 4 directory features + admissions numeric.
#: ridge_features: ['hs_admissions_numeric', 'dir_totalstudents',
#:   'dir_coursepassrate', 'dir_has_tophs1']
#: alpha: 1.0 (default Ridge regularization; outperformed by single-feature baseline
#:   — 21.16 MAE vs 17.39 MAE — useful noise analysis)
T1_RIDGE_COMPARISON: dict = {
    "method": "ridge_regression",
    "feature_vector": [
        "hs_admissions_numeric",
        "dir_totalstudents",
        "dir_coursepassrate",
        "dir_has_tophs1",
    ],
    "hyperparameters": {"alpha": 1.0},
    "target": "T1",
    "metrics": "MAE / RMSE",
}

#: Random Forest comparison (T2 classification): 5 features + admissions numeric.
#: rf_features: ['hs_admissions_numeric', 'dir_totalstudents',
#:   'dir_coursepassrate', 'dir_district', 'dir_gradespan']
#: n_estimators: 100; outperforms T2 baseline (0.7629 vs 0.627 AP)
T2_RF_COMPARISON: dict = {
    "method": "random_forest_classifier",
    "feature_vector": [
        "hs_admissions_numeric",
        "dir_totalstudents",
        "dir_coursepassrate",
        "dir_district",
        "dir_gradespan",
    ],
    "hyperparameters": {"n_estimators": 100, "random_state": 42},
    "target": "T2",
    "metrics": "Average Precision / positive_prevalence",
}

#: GradientBoosting comparison (T2 classification): 5 features + admissions numeric.
#: GB tuned (grid-searched): n=200, depth=5, lr=0.2, subsample=0.7 -> AP 0.7573
#: GB baseline (task defaults): n=100, depth=3, lr=0.1 -> AP 0.7048
T2_GB_COMPARISON: dict = {
    "method": "gradient_boosting_classifier",
    "feature_vector": [
        "hs_admissions_numeric",
        "dir_totalstudents",
        "dir_coursepassrate",
        "dir_district",
        "dir_gradespan",
    ],
    "baseline_hyperparameters": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1, "random_state": 42},
    "tuned_hyperparameters": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.2, "subsample": 0.7, "random_state": 42},
    "target": "T2",
    "metrics": "Average Precision / positive_prevalence",
}

#: Cross-validation settings used for comparison model evaluation.
CV_SETTINGS: dict = {
    "folds": 5,
    "repetitions": 1,
}

#: Directory feature integration parameters.
DIRECTORY_INTEGRATION: dict = {
    "source_file_map": DIRECTORY_FILE_MAP,
    "max_gap_years": 3,
}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

#: Human-readable summary of the full pipeline configuration.
PIPELINE_SUMMARY: dict = {
    "name": "SHSAT Baseline Pipeline",
    "question": "Representation gaps across feeder schools for SHSAT admissions.",
    "train_years": TRAIN_YEARS,
    "eval_years": EVAL_YEARS,
    "holdout_year": HOLDOUT_YEAR,
    "random_seed": RANDOM_SEED,
    "targets": {
        "T1": {
            "name": "participation",
            "positive_threshold": T1_POSITIVE_THRESHOLD,
            "baseline": T1_BASELINE,
        },
        "T2": {
            "name": "high_offer",
            "positive_threshold": T2_HIGH_OFFER_THRESHOLD,
            "baseline": T2_BASELINE,
        },
    },
    "comparison_models": {
        "T1_ridge": T1_RIDGE_COMPARISON,
        "T2_random_forest": T2_RF_COMPARISON,
    },
    "cv_settings": CV_SETTINGS,
    "directory_integration": DIRECTORY_INTEGRATION,
}
