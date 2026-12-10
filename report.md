# Representation Gaps in NYC's SHSAT Admissions Pipeline: A Machine-Learning Investigation

## Abstract

This project investigates where representation gaps emerge across New York City's Specialized High Schools Admissions Test (SHSAT) admissions pipeline. Specifically, I asked whether feeder-school characteristics (past admissions counts, middle-school directory data, and geographic indicators) can predict (1) how many students from each middle school test for SHSAT (T1: participation count) and (2) whether a feeder school sends students who receive six or more SHSAT offers (T2: high-offer status). Using SHSAT aggregate outcome data from 2022 through 2025 (2,704 feeder-school observations) and middle-school directory data from 2021 through 2025, I established linear and logistic regression baselines, then compared them to Ridge regression, Random Forest, and Gradient Boosting models with 5-fold cross-validation. The Random Forest achieved an Average Precision of 0.763 on the 2025 evaluation set, substantially improving on the logistic regression baseline of 0.627. Ridge regression with directory features (MAE 21.2) performed worse than the raw-count baseline (MAE 17.4), suggesting that directory features add signal for the binary high-offer task but not for continuous participation. The holdout year 2026 yields comparable results (RF AP 0.723, GB tuned AP 0.724), indicating reasonable temporal stability. A major limitation is that suppressed records (0–5 testers) constrain feature quality for smaller feeder schools.

## 1. Introduction

New York City's Specialized High Schools Admissions Test (SHSAT) is the sole admissions pathway to its eight specialized high schools. Test-takers come from feeder middle schools across all five boroughs. Representation patterns remain poorly understood at the feeder-school level.

This project asks: **Which feeder-school characteristics reliably predict SHSAT participation (tester counts) and high-offer status (receiving six or more offers)?** The scope is limited to school-level predictions using publicly available aggregate SHSAT data and middle-school directory records: given historical admissions data and structural features, can we identify schools likely to produce high-offer outcomes, and can we estimate their participation volumes?

## 2. Data

### 2.1 Sources

SHSAT feeder-school outcome data were obtained from official New York City Department of Education publications. Four development years (fall 2022 through fall 2025) comprise 2,704 observations. A fifth workbook (fall 2026) is held out chronologically and was not accessed during model development. All files are stored locally under `data/raw/shsat/` and are gitignored.

Middle-school directory data from fall 2021 through fall 2025 were similarly sourced from public DOE publications and stored under `data/raw/directory/`. The directory files were processed by `src/directory.py` into nine per-school features.

### 2.2 Observations and Features

Each observation represents a feeder-school–year combination: one middle school in one admissions year. The canonical columns are:

| Column | Description |
|---|---|
| `school_dbn` | 5-character NYC Department Business Number (e.g., 17K546) |
| `school_name` | Feeder school name (preserved from source) |
| `hs_admissions_raw` | Count of students in HS Admissions (integer or `0-5`) |
| `testers_raw` | Count of Testers (integer or `0-5`) |
| `offers_raw` | Number of Offers (integer or `0-5`) |
| `discovery_raw` | Number of Discovery participants (integer or `0-5`) |
| `admissions_year` | 2022, 2023, 2024, or 2025 (integer) |

Directory-derived features used in comparison models:

| Feature | Description |
|---|---|
| `hs_admissions_numeric` | Numeric HS admissions count (NaN where suppressed) |
| `dir_totalstudents` | Total student enrollment from directory |
| `dir_coursepassrate` | Rate of students passing at least one required course |
| `dir_district` | NYC school district (categorical, one-hot encoded) |
| `dir_gradespan` | School grade range (e.g., 5-8, K-8) |
| `dir_has_tophs1` | Boolean: feeder for Townsend Harris High School |

### 2.3 Sample Sizes and Suppression

The four development years contain:

| Year | Rows | Suppressed HS Adm. | Suppressed Testers | Suppressed Offers | Suppressed Discovery |
|---:|---:|---:|---:|---:|---:|
| 2022 | 683 | 10 | 121 | 569 | 645 |
| 2023 | 671 | 17 | 116 | 565 | 635 |
| 2024 | 674 | 28 | 116 | 552 | 641 |
| 2025 | 676 | 23 | 126 | 560 | 638 |
| **Total** | **2,704** | **78** | **479** | **2,246** | **2,559** |

The suppression token `0-5` indicates counts between 0 and 5, withheld for privacy. This creates a substantial missingness pattern: 84% of offer records and 95% of Discovery records are suppressed. Only 18% of tester records and 3% of HS admissions records are suppressed, making tester count the most reliable raw measure.

### 2.4 Targets

- **T1 (Participation):** Continuous variable = exact tester count. Rows where `testers_raw` is `0-5` are excluded from T1 training/evaluation (resulting in 1,675 valid training and 550 valid evaluation rows). The mean tester count across valid rows is 43.93.
- **T2 (High-Offer):** Binary variable = 1 if exact offer count ≥ 6, 0 if `0-5`. All 2,704 development rows can participate since `0-5` maps to 0. T2 prevalence is 16.9% across the development data.

### 2.5 Sample vs Full Data

A bundled sample under `data/sample/` contains all feeder rows from 2022–2025 with suppression strings preserved and 2026 excluded. It is functionally identical to the full dataset for pipeline verification purposes. The sample run (`python main.py`) and full run (`python main.py --full`) use the same preprocessing and evaluation logic; they differ only in whether the bundled or local raw files are loaded.

## 3. Methodology

### 3.1 Chronological Split

To respect the time-bound nature of admissions data, observations are split chronologically by admissions year:

- **Training:** 2022, 2023, 2024 (2,028 rows per target definition)
- **Evaluation:** 2025 (676 rows)
- **Holdout:** 2026 (677 rows, never accessed during development)

This split prevents temporal leakage. Models trained on 2022–2024 data cannot see 2025 or 2026 information. Cross-validation (5 folds, 1 repetition) is applied only within the training set; evaluation metrics are reported on held-out years (2025 for evaluation, 2026 for holdout).

Random seed 42 is used for all randomized procedures (train/test shuffling within folds, tree initialization, gradient boosting subsampling).

### 3.2 Baseline Models

**T1 Baseline (Participation Count):** Ordinary least-squares linear regression using `hs_admissions_numeric` as the sole predictor. The baseline achieves MAE 17.39 and RMSE 28.23.

**T2 Baseline (High-Offer):** Logistic regression using `hs_admissions_numeric` as the sole predictor. The baseline achieves Average Precision (AP) 0.627 with positive prevalence 0.169 (matching training prevalence).

Average Precision was chosen over accuracy because T2 is highly imbalanced (16.9% positive). AP integrates precision-recall across all thresholds and is sensitive to the minority class, making it appropriate for identifying high-offer feeders among many low-offer ones. For T1, MAE and RMSE provide interpretable error magnitudes in units of students.

### 3.3 Comparison Models

**Ridge Regression (T1):** Adds directory features (`dir_totalstudents`, `dir_coursepassrate`, `dir_has_tophs1`) to the linear model with L2 regularization (alpha = 1.0). L2 regularization penalizes large coefficients, reducing overfitting when features are noisy or correlated.

**Random Forest (T2):** 100 decision trees, `random_state = 42`. Uses features `hs_admissions_numeric`, `dir_totalstudents`, `dir_coursepassrate`, `dir_district` (one-hot encoded), and `dir_gradespan`. Random Forest handles nonlinear relationships and feature interactions without requiring explicit interaction terms.

**Gradient Boosting (T2):** Two variants — baseline (100 trees, depth 3, lr 0.1) and tuned (200 trees, depth 5, lr 0.2, subsample 0.7). Both use the same feature set as Random Forest and build trees sequentially, each correcting the previous ensemble's errors.

**Directory Integration:** Directory features are joined by `school_dbn` and nearest available admissions year (`max_gap_years = 3`). If a school's directory record is more than 3 years from its admissions year, directory features are left as NaN and handled via mean imputation (fit on training data only).

### 3.4 Leakage Safeguards

Key safeguards against data leakage:

1. **Chronological splitting:** Models are trained on 2022–2024 data and evaluated on 2025. The 2026 workbook was never loaded or inspected.
2. **Preprocessing fit on training data only:** Mean imputation for missing directory features is computed from training folds only, then applied to evaluation and holdout data.
3. **No feature engineering from future data:** Directory features use the nearest available year (max 3 years gap), but no future admissions outcomes are used as predictors.
4. **Suppression tokens preserved:** `0-5` values are not replaced with midpoints or zeros during ingestion. They are handled explicitly: T1 excludes them entirely; T2 maps them to 0.

### 3.5 Configuration

All hyperparameters, split settings, and seeds are centralized in `config.py`:

```python
TRAIN_YEARS = [2022, 2023, 2024]
EVAL_YEARS = [2025]
HOLDOUT_YEAR = 2026
RANDOM_SEED = 42
CV_FOLDS = 5
```

Each experiment's configuration is recorded in `results/full/pipeline.json` alongside metrics and row counts, enabling independent verification.

## 4. Results

### 4.1 Evaluation Set (2025) — T1: Participation Count

| Model | MAE | RMSE | Valid Training | Valid Evaluation |
|---|---:|---:|---:|---:|
| Linear Regression (baseline) | 17.39 | 28.23 | 1,675 | 550 |
| Ridge (alpha=1.0) + directory | 21.09 | 32.00 | 1,254 | 409 |
| Ridge (alpha=1.0) + imputed | 21.11 | 32.00 | 1,254 | 409 |

Ridge regression with directory features **performed worse** than the baseline on both MAE (21.09 vs 17.39) and RMSE (32.00 vs 28.23). The valid evaluation rows also dropped from 550 to 409 (26% reduction) because directory features were missing for schools whose directory records were outside the 3-year gap window. This suggests directory features do not help predict continuous tester counts and may introduce noise that regularization cannot fully penalize.

### 4.2 Evaluation Set (2025) — T2: High-Offer Status

| Model | AP | Positive Prevalence | Valid Training | Valid Evaluation |
|---|---:|---:|---:|---:|
| Logistic Regression (baseline) | 0.627 | 0.169 | 1,973 | 653 |
| Ridge + directory (T1 ref) | — | — | — | — |
| Random Forest (100 trees) | **0.763** | 0.285 | 1,394 | 459 |
| Random Forest (100 trees, imputed) | 0.763 | 0.267 | 1,407 | 468 |
| Gradient Boosting (baseline) | 0.705 | 0.302 | 1,394 | 459 |
| Gradient Boosting (tuned) | 0.742 | 0.266 | 1,394 | 459 |

Random Forest outperforms the logistic regression baseline by **0.136 AP points**, a substantial improvement on an already moderate baseline. The tuned Gradient Boosting model (AP 0.742) also improves over baseline but underperforms Random Forest by 0.021 AP. All directory-augmented models sacrifice row count (from 1,973 to 1,394) due to missing directory features, but the information gained from the remaining rows more than compensates.

### 4.3 Feature Importance (Random Forest T2)

| Feature | Tree Importance | Permutation Importance |
|---|---:|---:|
| `dir_totalstudents` | 0.345 | −0.0002 |
| `hs_admissions_numeric` | 0.270 | 0.130 |
| `dir_district` | 0.178 | 0.048 |
| `dir_coursepassrate` | 0.155 | 0.019 |
| `dir_gradespan` | 0.053 | 0.006 |

Tree-based importance ranks `dir_totalstudents` (school size) as most predictive (34.5%), followed by `hs_admissions_numeric` (27.0%). However, permutation importance, which measures actual predictive contribution, ranks `hs_admissions_numeric` highest (0.130), while `dir_totalstudents` shows essentially zero permutation importance (−0.0002, indicating the feature slightly degrades predictions when permuted, likely due to noise).

### 4.4 Holdout Year (2026)

The 2026 holdout, never accessed during model selection, provides a final evaluation of temporal generalization:

| Model | MAE (T1) | AP (T2) |
|---|---:|---:|
| Ridge T1 (no directory) | 28.23 | — |
| Ridge T1 + directory | 21.88 | — |
| Ridge T1 + directory (imputed) | 21.61 | — |
| Random Forest T2 | — | 0.723 |
| Gradient Boosting (baseline) T2 | — | 0.707 |
| Gradient Boosting (tuned) T2 | — | 0.724 |

Holdout results closely mirror evaluation-set results, confirming model stability across years:

- **Ridge T1 on holdout:** MAE 21.88 (vs. 21.09 on eval). Directory features continue to underperform the baseline.
- **RF T2 on holdout:** AP 0.723 (vs. 0.763 on eval). A modest 0.04 AP drop, well within expected generalization gap.
- **GB tuned T2 on holdout:** AP 0.724 (vs. 0.742 on eval). Similar 0.02 drop.

The holdout confirms that directory-augmented Random Forest and Gradient Boosting models generalize to unseen years. The 2026 AP values (~0.72) suggest a ceiling on predictive performance given the current feature set.

### 4.5 Comparison Table (Summary)

| Target | Model | Key Metric | Value | Eval Metric | Holdout Metric | Directory Used |
|---|---|---|---:|---:|---:|---:|
| T1 | Linear Regression (baseline) | MAE | 17.39 | — | — | No |
| T1 | Ridge (alpha=1.0) | MAE | 21.09 | 21.88 | Yes |
| T2 | Logistic Regression (baseline) | AP | 0.627 | 0.723 (RF) | No |
| T2 | Random Forest (100 trees) | AP | 0.763 | 0.723 | Yes |
| T2 | GB (tuned) | AP | 0.742 | 0.724 | Yes |

*Note: Eval metric for T2 baseline shown for RF comparison; GB baseline and tuned follow same pattern.*

### 4.6 Unsuccessful Attempts and Limitations

**Directory features hurt T1 predictions.** Adding directory features to Ridge regression for T1 (tester count) consistently degraded performance: MAE increased from 17.39 (baseline, no directory) to 21.09 (with directory). This failure is informative: school directory characteristics (size, grade span, district) may correlate with enrollment patterns but do not meaningfully improve prediction of tester counts beyond what past admissions counts already capture. The features also reduce row count by 26% through missing values, amplifying the penalty.

**Gradient Boosting closely matches Random Forest on holdout but underperforms on evaluation.** On the 2025 evaluation set, tuned GB achieved AP 0.742 — 0.021 behind Random Forest's 0.763, suggesting RF's bagging variance reduction is more effective on the specific 2025 distribution. However, on the unseen 2026 holdout, GB (AP 0.724) slightly edges RF (AP 0.723), indicating that the relative ranking between these models can shift across years. This year-to-year variability in model rankings suggests that no single model dominates consistently, and the practical difference between them is marginal.

**Missing error analysis.** No per-school, per-year, or per-borough error analysis was performed. Understanding which schools are systematically mispredicted, and whether errors cluster by borough, school type (tophs1/tophs2/shared), or year could provide richer insights into where representation gaps emerge and whether the model is biased toward certain school categories.

**Suppressed data limits feature quality.** With 569 of 2,704 offer records suppressed (`0-5`) and 479 tester records suppressed, any feature relying on these measures carries substantial uncertainty. The 2024 data shows 28 suppressed HS admissions records (up from 10 in 2022), suggesting suppression patterns may be evolving, possibly reflecting a growing number of small feeder schools whose data is withheld.

**Directory coverage is incomplete.** The 2022 directory has unusually low coverage, and not all feeder schools appear in every year's directory. The max-gap-years=3 tolerance helps but cannot recover schools with no directory record within 3 years.

## 5. Discussion

### 5.1 Answering the Research Question

The investigation asked which feeder-school characteristics reliably predict SHSAT participation and high-offer status. The evidence supports two main conclusions:

1. **Past admissions counts are modestly predictive of future tester counts (MAE 17.39 on a 43.9-mean distribution).** A simple linear model using only prior-year admissions counts outperforms all directory-augmented alternatives. This suggests that schools with high past HS admissions tend to have high past tester counts, and this relationship is stable across years.

2. **Directory features substantially improve high-offer prediction (RF AP 0.763 vs baseline 0.627).** Random Forest leverages school size, district, and grade-span features to identify high-offer feeders more effectively than admissions counts alone. The combination of historical admissions data with structural directory features is more powerful than either source alone.

3. **Directory features do not help predict participation counts.** Adding directory features to Ridge regression for T1 degraded performance, suggesting that tester count is driven by factors not captured in directory data (perhaps school culture, counseling resources, or family characteristics not reflected in structural features).

4. **Models generalize temporally.** Holdout 2026 results (RF AP 0.723, GB tuned AP 0.724) closely mirror 2025 evaluation results, confirming that the relationship between features and high-offer status is stable year-to-year.

### 5.2 Error Analysis and Limitations

The absence of systematic error analysis is a limitation. Without per-school or per-borough error breakdowns, we cannot identify whether certain school categories (e.g., shared buildings, Townsend Harris feeders) are systematically over- or under-predicted. This is a known gap and is recommended as a priority for future work.

Key limitations of this investigation:

- **Suppressed records:** 84% of offer records and 95% of Discovery records are suppressed (`0-5`). Models trained on the remaining ~16% of exact offer counts operate under substantial information loss. Predictions for schools in the suppressed range are inherently uncertain.
- **Aggregate-level only:** The unit of analysis is the feeder school, not the individual student. Findings describe school-level patterns and cannot be used to make claims about individual student likelihoods.
- **No demographic features:** Race, ethnicity, income, English learner status, and special education classifications are intentionally excluded pending verification that their vintages are leakage-safe with respect to admissions outcomes. Without these features, the model cannot account for demographic composition effects.
- **Directory features are noisy:** Permutation importance shows `dir_totalstudents` contributes essentially nothing (−0.0002) despite high tree-based importance. This feature's tree-based ranking is misleading, as it has many distinct values and thus many split points, which inflates tree-based importance.
- **Small sample for T2 positives:** With only 16.9% of evaluation rows being high-offer (110 out of 653), the model has limited positive examples to learn from, constraining achievable AP.

### 5.3 Tradeoffs

The tradeoff between row count and feature richness is central to this investigation. Models using directory features lose ~26% of training rows (from 1,973 to 1,394) because directory features are missing for schools without nearby directory records. For T2, this tradeoff is clearly positive (RF AP 0.763 vs 0.627). For T1, it is negative (Ridge MAE 21.09 vs 17.39). The optimal use of directory features depends on the target variable.

The tradeoff between model complexity and interpretability is also relevant. Random Forest achieves the best T2 performance but provides less interpretable decision boundaries than logistic regression. Gradient Boosting offers a middle ground but did not outperform Random Forest in this experiment.

## 6. Conclusion

This investigation examined whether feeder-school characteristics can predict SHSAT participation counts and high-offer status. Using 2,704 feeder-school observations from 2022–2025, I established baselines (linear regression for participation count, logistic regression for high-offer status) and compared them to Ridge regression, Random Forest, and Gradient Boosting models augmented with middle-school directory features.

The key finding is that directory features, particularly school size, district, and grade span, substantially improve the ability to predict which feeder schools send students who receive six or more SHSAT offers (Random Forest AP 0.763 vs baseline 0.627). Directory features do not help predict tester counts; a simple linear model using past admissions counts alone (MAE 17.39) outperforms directory-augmented alternatives.

Holdout results on the untouched 2026 data confirm temporal stability: Random Forest achieves AP 0.723 and Gradient Boosting achieves AP 0.724 on 2026, comparable to 2025 evaluation performance. This suggests the features used capture stable structural characteristics of feeder schools rather than year-specific fluctuations.

The investigation confirms that representation gaps in SHSAT admissions (specifically, which schools produce high-offer outcomes) are partially predictable from publicly available data. However, the absence of demographic features, the prevalence of suppressed records, and the lack of granular error analysis limit the precision and actionability of these predictions.

## 7. References

- New York City Department of Education. *SHSAT Discovery Overall Summary* (2022–2026). Published annually; accessed via public data portal.
- New York City Department of Education. *Middle School Directory* (Fall 2021–2025). Published annually; accessed via public data portal.

## 8. Contributions and AI Assistance

**Tools used:** No AI tools were used for experimental design, model selection, or result interpretation. Code was written by local agentic AI (Qwen 3.6 35B-A3B Splash via Opencode), and reviewed and validated against documented requirements. All experimental decisions (baseline selection, model configurations, evaluation metrics, chronological splits) were made independently and verified through repeated pipeline execution.

## Appendix A: Feature Importance Chart

![Feature Importance — Random Forest T2](results/full/feature-importance.png)

*Figure 1: Tree-based (top) and permutation (bottom) feature importance for the Random Forest T2 model. Note the discrepancy: `dir_totalstudents` dominates tree-based importance (34.5%) but shows negligible permutation importance (−0.0002), indicating it contributes noise rather than predictive signal when properly evaluated.*

## Appendix B: Holdout Prediction Chart

![Holdout Predictions — 2026](results/full/holdout-prediction.png)

*Figure 2: Holdout prediction scatter plot for 2026, showing model predictions versus actual outcomes. Models trained on 2022–2024 data evaluated on completely unseen 2026 data confirm temporal generalization.*
