"""Run baseline and comparison evaluations and save reproducible results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import (
    HOLDOUT_YEAR,
    PIPELINE_SUMMARY,
    TRAIN_YEARS,
    EVAL_YEARS,
    RANDOM_SEED,
)
from src.shsat import (
    load_all_feeder_workbooks,
    construct_targets,
    build_sample_bundle,
    train_mean_baseline,
    train_prevalence_baseline,
    train_ridge_comparison,
    train_random_forest_t2,
    train_gradient_boosting_t2,
    cross_validate_model,
    analyze_feature_importance,
    evaluate_holdout_2026,
)
from src.directory import (
    load_all_directory_workbooks,
    extract_directory_features,
    impute_directory_features,
)


def _get_data_dir(base: Path, full: bool = False) -> Path | None:
    """Determine the data directory based on --full flag.

    Returns None when no suitable directory exists.
    """
    if full:
        candidates = [
            base / "data" / "raw",
        ]
    else:
        candidates = [
            base / "data" / "sample",
            base / "data" / "raw" / "shsat",
        ]
    for c in candidates:
        if c.exists():
            return c
    return None


def run_pipeline(data_dir: str | Path, full: bool = False) -> dict:
    """Run baseline and (optionally) comparison pipelines.

    Loads development feeder data, constructs T1/T2 targets,
    evaluates mean (T1) and prevalence (T2) baselines, and when
    directory data is available, runs comparison models with
    additional directory/institutional features.

    Parameters
    ----------
    data_dir : Path to the directory containing feeder workbooks.
    full : When True, reads from data/raw/ instead of data/sample/.

    Returns
    -------
    dict with keys: pipeline_summary, metrics, sample_bundle,
                    evaluation_conditions, comparison_summary
    """
    data_dir = Path(data_dir)

    feeder = load_all_feeder_workbooks(data_dir)
    targets = construct_targets(feeder)

    # --- Baselines ---
    mean_result = train_mean_baseline(
        df=targets,
        train_years=TRAIN_YEARS,
        eval_years=EVAL_YEARS,
    )

    prevalence_result = train_prevalence_baseline(
        df=targets,
        train_years=TRAIN_YEARS,
        eval_years=EVAL_YEARS,
    )

    # --- Directory integration + comparison models ---
    comparison_result = {"models": {}, "note": "no directory data"}
    directory_path = data_dir.parent / "directory"
    if directory_path.exists():
        dir_df = load_all_directory_workbooks(directory_path)
        if not dir_df.empty:
            enriched = extract_directory_features(targets, dir_df)

            # Ridge comparison (T1) — Option A (dropna)
            ridge_features = [
                "hs_admissions_numeric",
                "dir_totalstudents",
                "dir_coursepassrate",
                "dir_has_tophs1",
            ]
            ridge_result = train_ridge_comparison(
                df=enriched,
                train_years=TRAIN_YEARS,
                eval_years=EVAL_YEARS,
                feature_columns=ridge_features,
                alpha=1.0,
            )
            comparison_result["models"]["ridge_comparison"] = ridge_result

            # Random Forest comparison (T2) — Option A (dropna)
            rf_features = [
                "hs_admissions_numeric",
                "dir_totalstudents",
                "dir_coursepassrate",
                "dir_district",
                "dir_gradespan",
            ]
            rf_result = train_random_forest_t2(
                df=enriched,
                train_years=TRAIN_YEARS,
                eval_years=EVAL_YEARS,
                feature_columns=rf_features,
                n_estimators=100,
            )
            comparison_result["models"]["rf_comparison"] = rf_result

            # Feature Importance Analysis (Commit 6): aggregate tree + permutation importances by base feature
            importance_result = analyze_feature_importance(
                df=enriched,
                train_years=TRAIN_YEARS,
                eval_years=EVAL_YEARS,
                feature_columns=rf_features,
                n_estimators=100,
                n_repeats=10,
            )
            comparison_result["feature_importance"] = importance_result

            # GradientBoosting comparison (T2) — baseline (task defaults)
            gb_baseline = train_gradient_boosting_t2(
                df=enriched,
                train_years=TRAIN_YEARS,
                eval_years=EVAL_YEARS,
                feature_columns=rf_features,
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=42,
            )
            comparison_result["models"]["gb_baseline"] = gb_baseline

            # GradientBoosting comparison (T2) — tuned (grid-searched)
            gb_tuned = train_gradient_boosting_t2(
                df=enriched,
                train_years=TRAIN_YEARS,
                eval_years=EVAL_YEARS,
                feature_columns=rf_features,
                n_estimators=200,
                max_depth=5,
                learning_rate=0.2,
                subsample=0.7,
                random_state=42,
            )
            comparison_result["models"]["gb_tuned"] = gb_tuned

            # --- Suppression handling: Option B (impute then dropna) ---
            imputed = impute_directory_features(
                enriched_df=enriched,
                numeric_cols=["dir_totalstudents", "dir_coursepassrate"],
                bool_cols=["dir_is_shared", "dir_is_pk8", "dir_has_tophs1", "dir_has_tophs2"],
                string_cols=["dir_gradespan", "dir_district"],
            )

            # Ridge (T1) with directory imputation
            ridge_imputed = train_ridge_comparison(
                df=imputed,
                train_years=TRAIN_YEARS,
                eval_years=EVAL_YEARS,
                feature_columns=ridge_features,
                alpha=1.0,
            )
            comparison_result["models"]["ridge_with_directory_imputation"] = ridge_imputed

            # RF (T2) with directory imputation
            rf_imputed = train_random_forest_t2(
                df=imputed,
                train_years=TRAIN_YEARS,
                eval_years=EVAL_YEARS,
                feature_columns=rf_features,
                n_estimators=100,
            )
            comparison_result["models"]["rf_with_directory_imputation"] = rf_imputed

            # Cross-validation: Ridge (T1)
            try:
                from sklearn.linear_model import Ridge
                cv_result = cross_validate_model(
                    df=enriched,
                    train_years=TRAIN_YEARS,
                    eval_years=None,
                    feature_columns=ridge_features,
                    target_column="T1",
                    use_classification=False,
                    cv_folds=5,
                    alpha=1.0,
                    model_class=Ridge,
                )
                comparison_result["cv"] = {"ridge_cv_T1": cv_result}
            except Exception as e:
                comparison_result["note"] = f"CV error: {e}"

            comparison_result["note"] = "directory features integrated"

    sample_bundle = build_sample_bundle(
        df=targets,
        data_dir=data_dir,
        sample_size=50,
        exclude_2026=True,
    )

    return {
        "pipeline_summary": PIPELINE_SUMMARY,
        "metrics": {"T1": mean_result, "T2": prevalence_result},
        "comparison": comparison_result,
        "sample_bundle": sample_bundle.to_dict(orient="records"),
        "evaluation_conditions": {
            "train_years": TRAIN_YEARS,
            "eval_years": EVAL_YEARS,
            "holdout_year": HOLDOUT_YEAR,
            "random_seed": RANDOM_SEED,
            "full_mode": full,
        },
    }


def save_results(results: dict, output_dir: str | Path) -> None:
    """Save pipeline results to disk as reproducible JSON files.

    Writes two files:
    - pipeline.json: full pipeline summary, metrics, and evaluation conditions
    - sample_bundle.json: the sampled school data used for development

    Parameters
    ----------
    results : The dict returned by `run_pipeline`.
    output_dir : Directory path where JSON files will be saved.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "pipeline.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    sample_path = output_dir / "sample_bundle.json"
    with open(sample_path, "w") as f:
        json.dump(results["sample_bundle"], f, indent=2, default=str)

    print(f"Saved pipeline.json -> {results_path}")
    print(f"Saved sample_bundle.json -> {sample_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="SHSAT Admissions Pipeline")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Read from data/raw/ instead of data/sample/.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results. Default: results/sample or results/full.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point: run baselines (and optionally comparisons) and save results."""
    args = parse_args()

    base_dir = Path(__file__).resolve().parent
    data_dir = _get_data_dir(base_dir, full=args.full)

    if data_dir is None:
        print(f"Error: data directory not found")
        return

    print(f"Running pipeline with data from: {data_dir}")
    print(f"Full mode: {args.full}")

    if args.full:
        print("\n=== 2026 Holdout Evaluation ===")
        holdout_dir = _get_data_dir(base_dir, full=True)
        if holdout_dir is not None:
            print(f"Using data from: {holdout_dir}")

            holdout_result = evaluate_holdout_2026(holdout_dir)

            holdout_output = base_dir / "results" / "full"
            holdout_output.mkdir(parents=True, exist_ok=True)

            # Save metrics JSON
            from src.shsat import _json_serialize
            metrics_path = holdout_output / "holdout-metrics.json"
            with open(metrics_path, "w") as f:
                json.dump(_json_serialize(holdout_result), f, indent=2, default=str)

            print(f"Holdout metrics saved to: {metrics_path}")

            if holdout_result.get("chart_path"):
                print(f"Holdout chart saved to: {holdout_result['chart_path']}")

            if holdout_result.get("models"):
                for name, model_data in holdout_result.get("models", {}).items():
                    metrics = model_data.get("metrics", {})
                    row_counts = model_data.get("row_counts", {})
                    if model_data.get("baseline", "").endswith("_empty"):
                        print(f"  {name}: no valid rows (train={row_counts.get('valid_train', 0)}, eval={row_counts.get('valid_eval', 0)})")
                    else:
                        print(f"  {name}: {metrics}")

    results = run_pipeline(data_dir / "shsat" if args.full else data_dir, full=args.full)

    if args.full:
        results_output = base_dir / "results" / "full"
    else:
        results_output = base_dir / "results" / "sample"

    save_results(results, results_output)


if __name__ == "__main__":
    main()
