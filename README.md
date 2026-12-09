# NYC Specialized High School Admissions Analysis

Where do representation gaps emerge in NYC's SHSAT-based specialized-high-school admissions pipeline, how do they vary across schools, populations, and time, and to what extent are those patterns predictable?

This project uses public aggregate school-level data to investigate SHSAT participation, admissions offers, and demographic representation. Predictions are school-level, not about individual students. Findings describe associations, not causal effects.

- `docs/sources.md` — complete list of public data sources with download URLs, official links, local paths, and metadata for every dataset used in this project.
- `requirements.txt` — pinned project runtime dependencies.

## Environment

Tested with Python 3.12.13 on macOS 26.6.2 (arm64). Verified with NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, Matplotlib 3.11.2, seaborn 0.13.2, openpyxl 3.1.5, scikit-learn 1.9.1.

## Setup and Execution

```bash
python3 -m pip install -r requirements.txt
python3 main.py           # sample run → results/sample/
python3 main.py --full    # full experiment → results/full/
```

The sample run requires no manual downloads, network access, credentials, or GPU. It completes within 5 minutes on CPU-only Linux with 8 GB RAM.

## Expected Outputs

After running `python main.py`, two files appear under `results/sample/`:

- `pipeline.json` — baseline metrics, configuration, and row counts. Sample baselines: T1 MAE ≈ 0.30 (±0.05), RMSE ≈ 0.39 (±0.05). T2 baseline: AP ≈ 0.17 (±0.02), positive prevalence ≈ 0.17. Train: 2,028 school-year rows (2022–2024); eval: 676 rows (2025).
- `sample_bundle.json` — stratified sample (≈12 per year, 2022–2025) retaining source-year metadata, suppression tokens, and target labels.

After running `python main.py --full`, outputs appear under `results/full/` with the same structure but using the full dataset. Full output files:

- `pipeline.json` — baseline metrics, configuration, and row counts (2022–2024 training data, 2025 eval).
- `sample_bundle.json` — stratified sample (≈12 per year, 2022–2025) retaining source-year metadata, suppression tokens, and target labels.
- `holdout-metrics.json` — 2026 holdout evaluation results (see below).
- `holdout-prediction.png` — predicted-vs-actual scatter plot for Ridge T1 on 2026 holdout.
- `feature-importance.png` — Random Forest feature importance (tree-based + permutation).

Full experiment metrics (train: 2,028 rows, 2022–2024): T1 MAE ≈ 17.39 (±5), RMSE ≈ 28.23 (±5), T2 AP ≈ 0.627 (±0.03), positive prevalence ≈ 0.166 (±0.01), valid train: 1,675 rows, eval: 550 rows (2025).

## Resources and Data

Data is obtained from NYC DOE / InfoHub, a publicly accessible portal. The pipeline uses SHSAT feeder-school outcome workbooks for 2022–2025, which are included as a bundled sample under `data/sample/`. This sample contains the Public Sending Offers sheet from one workbook per year (4 files, ~230 KB total), covering 2,704 school-year observations (683 for 2022, 671 for 2023, 674 for 2024, 676 for 2025). The 2026 workbook is deliberately excluded from the sample to preserve it as a chronological holdout.

The sample omits discovery tables, citywide summaries, district-level offers, and non-offer sheets that exist in the full downloads. These omitted sheets are not used in the current pipeline.

Expected runtime: approximately 1–2 minutes for the sample run. Peak memory: under 200 MB.

## Full Experiment

When the full dataset is placed under `data/raw/shsat/`, run the pipeline with the `--full` flag:

```bash
python3 main.py --full
```

Full-experiment outputs (when they differ from sample) are saved under `results/full/`. The configuration and evaluation procedure are identical; only the training data extent differs.

## Comparison Models

Beyond the single-feature baselines, directory/institutional features (district, totalstudents, coursepassrate, sharedbuilding, gradespan, has_tophs1/2, is_shared, is_pk8) are extracted via `src/directory.py` and joined by DBN + nearest directory year.

| Model | Target | Features | Metric | Value | Valid Eval |
|-------|--------|----------|--------|-------|------------|
| T1 Baseline (Linear) | Participation | 1 (hs_admissions_raw) | MAE | **17.39** | 550 |
| Ridge (T1) | Participation | 4 (directory features + admissions) | MAE | 21.16 | 403 |
| T2 Baseline (Logistic) | High-offer | 1 (hs_admissions_raw) | AP | **0.627** | 653 |
| Logistic (T2) | High-offer | 5 (directory features + admissions) | AP | 0.7398 | 459 |
| GradientBoosting (T2) | High-offer | 5 (directory features + admissions) | AP | 0.7048 | 459 |
| GradientBoosting T2 (tuned) | High-offer | 5 (directory features + admissions) | AP | 0.7573 | 459 |
| Random Forest (T2) | High-offer | 5 (directory features + admissions) | AP | **0.7629** | 459 |

Notable: Ridge with 4 directory features performs *worse* than the single-feature T1 baseline (directory features add noise for T1). For T2, gradient boosting with default task parameters (n=100, depth=3, lr=0.1) scores 0.7048; with grid-searched tuning (n=200, depth=5, lr=0.2, subsample=0.7) it improves to 0.7573 — competitive with but not beating Random Forest (0.7629), suggesting directory features are useful for T2 regardless of tree ensemble type. Random Forest maintains a small edge, likely from averaging many trees vs sequential boosting.

## Feature Importance

The Random Forest (5 features) was analyzed for feature importance using two complementary methods:

- **Tree-based importance (blue bars):** measures how much each feature reduces prediction error across all tree splits. Features with more possible split points (e.g. continuous values) tend to score higher, and this metric can overstate the importance of features that capture noise rather than signal.
- **Permutation importance (red bars):** measures how much model accuracy drops when the feature values are randomly shuffled on held-out data. A score near zero or negative means the feature is *not* actually predictive — it may be correlated with other features but adds no independent signal.

Aggregating both methods back to the 5 base features (one score per feature, rather than per dummy column) reveals a clear mismatch for one variable:

![Feature Importance — T2 Random Forest](results/full/feature-importance.png)

`dir_totalstudents` (School Enrollment) ranks highest by tree-based importance (0.34) but scores effectively zero by permutation (-0.00), meaning it captures correlation with other features rather than genuine predictive signal. `hs_admissions_numeric` (SHSAT Admissions Count) is the most *truly predictive* feature by both metrics (0.27 tree-based, 0.13 permutation). `dir_district` (0.048 permutation) is the strongest directory feature that genuinely helps, while `dir_coursepassrate` and `dir_gradespan` contribute weakly but consistently.

## Suppression Handling

Raw SHSAT data contains suppressed counts (\"0-5\", \"s\") that pandas reads as strings. The pipeline converts these to NaN via `pd.to_numeric(errors=\"coerce\")` and handles missing values in two ways:

| Option | Strategy | T1 Ridge (MAE / eval) | T2 RF (AP / eval) |
|--------|----------|-----------------------|--------------------|
| A (default) | Drop rows with any NaN feature/target | 21.16 / 403 | 0.7629 / 459 |
| B (impute) | Impute missing directory features by district median/mode before dropping | 21.11 / 409 | 0.7627 / 468 |

**Key finding:** Option B recovers only 6-11 rows (out of 427 that *appear* recoverable). The 621 remaining NaN after imputation come from schools with `dir_district = None` — no district-level median/mode can be computed. Directory coverage gaps are structural (schools missing from directory), not suppressible. Suppressed values alone affect only 55 train rows (2.7%). Both options produce nearly identical conclusions for Ridge (underperforms baseline) and RF (outperforms baseline).

| Feature | NaN in train (Option A) | NaN in train (Option B) |
|---------|-------------------------|-------------------------|
| hs_admissions_numeric (suppressed) | 55 | 55 |
| dir_totalstudents (partial dir coverage) | 628 | 621 |
| dir_coursepassrate (partial dir coverage) | 634 | 621 |
| dir_gradespan (missing dir data) | 624 | 621 |

We report Option A (dropna) as the primary result because Option B's 621 district-level imputations add noise that does not meaningfully change RF (`0.7629` → `0.7627` AP) and barely improves Ridge (`21.16` → `21.11` MAE). The imputed versions are stored in `pipeline.json` under `ridge_with_directory_imputation` and `rf_with_directory_imputation` for verification. This confirms directory coverage, not suppression, is the primary constraint.

## Results (Preliminary)

Using a chronological split (train: 2022–2024, eval: 2025, holdout: 2026), two baselines were evaluated on the bundled sample:

| Target | Method | Metric | Value | Train rows | Eval rows |
|--------|--------|--------|-------|------------|-----------|
| T1 (participation) | Mean prediction | MAE | 0.30 | 2,028 | 676 |
| T1 (participation) | Mean prediction | RMSE | 0.39 | 2,028 | 676 |
| T2 (high-offer) | Prevalence baseline | AP | 0.17 | 2,028 | 676 |
| T2 (high-offer) | Prevalence baseline | Positive prevalence | 0.17 | 2,028 | 676 |

T1 (whether a school sent testers to SHSAT) is common (82.6% positive in training), so the mean baseline achieves low MAE. T2 (whether a school received ≥ 6 offers to any target school) is rarer (16.9% positive), and the prevalence baseline scores below random on average precision, reflecting the challenge of predicting high-offer schools without features.

## 2026 Holdout Evaluation

The full pipeline now includes a chronological holdout evaluation on 2026 data (`data/raw/shsat/2026-shsat-discovery-overall-summary-website.xlsx`). Models train on 2022–2024 and evaluate on 2026, producing `holdout-metrics.json` and `holdout-prediction.png` under `results/full/`.

| Model | Target | Features | Metric | Value | Valid Eval |
|-------|--------|----------|--------|-------|------------|
| Ridge T1 (dropna) | Participation | 4 (admissions + 3 directory) | MAE | 21.88 | 395 |
| Ridge T1 (imputed) | Participation | 4 (admissions + 3 directory) | MAE | 21.61 | 405 |
| GradientBoosting T2 (baseline) | High-offer | 5 (admissions + 4 directory) | AP | 0.707 | 452 |
| GradientBoosting T2 (tuned) | High-offer | 5 (admissions + 4 directory) | AP | **0.724** | 452 |
| Random Forest T2 (dropna) | High-offer | 5 (admissions + 4 directory) | AP | 0.723 | 452 |
| Random Forest T2 (imputed) | High-offer | 5 (admissions + 4 directory) | AP | 0.716 | 465 |

Holdout results diverge from 2025 in one respect: GradientBoosting (tuned) (AP 0.724) now edges out Random Forest (AP 0.723), though the difference is negligible (0.001). On both years, directory features genuinely help T2 (hs_admissions_numeric dominates by permutation importance, dir_totalstudents inflates tree-based scores but scores zero by permutation). Holdout eval rows (395–465) reflect directory coverage gaps: ~30% of 2026 schools lack matching directory records, reducing valid features. The holdout chart (`holdout-prediction.png`) plots predicted vs actual T1 counts with a reference line.
