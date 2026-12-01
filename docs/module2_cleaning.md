# Module 2: Advanced Data Cleaning & Transformation Pipeline

## Purpose
Fix, transform, and improve the dataset after profiling — handling missing values
and duplicates, normalizing formats, and scoring data quality before and after cleaning.

## Approach
To realistically demonstrate this module, synthetic data-quality issues were
deliberately injected into a copy of the original dataset (`inject_issues.py`):
- ~3% missing values added to columns `V1`, `V2`, `Amount`
- ~1% duplicate rows added

This is a standard testing practice ("synthetic error injection") that allows the
cleaning pipeline to be verified against known, controlled problems.

## What was built

### 1. Quality Scoring
`compute_quality_score()` — calculates a 0-100 score penalized by missing-value
percentage and duplicate-row percentage.

### 2. Duplicate Detection & Removal
`remove_duplicates()` — detects and drops exact duplicate rows, reports the count removed.

### 3. Missing Value Imputation
- `impute_missing_statistical()` — median-based imputation (fast, simple baseline)
- `impute_missing_knn()` — ML-based imputation using scikit-learn's `KNNImputer`
  (used as the primary method in the pipeline)

### 4. Schema Inference
`infer_schema()` — infers expected type, min/max/mean for numeric columns, and
allowed values for categorical columns. Saved as `inferred_schema.json`, to be
reused by Module 3 (Validation).

### 5. Normalization
- `normalize_column_names()` — lowercase, trimmed, underscore-separated column names
- `normalize_numeric_precision()` — consistent decimal rounding across numeric columns

### Output files
- `cleaned_data.csv` — the cleaned dataset
- `cleaning_log.json` — before/after quality scores, duplicates removed, columns imputed
- `inferred_schema.json` — schema reference for downstream validation

## Results (on the synthetically dirtied dataset)

| Metric | Before | After |
|---|---|---|
| Quality Score | 96.74 / 100 | 100.0 / 100 |
| Missing values | 0.32% | 0.0% |
| Duplicate rows | 1.31% (3,772 rows) | 0.0% |

## Testing
8 unit tests in `tests/test_module2_cleaning.py`, covering quality scoring,
duplicate removal, imputation, schema inference, and normalization — all passing.

## How to run
```bash
cd module2_cleaning
python inject_issues.py   # creates the synthetically dirty dataset (one-time)
python cleaner.py         # runs the full cleaning pipeline
```

## Next steps
`cleaned_data.csv` and `inferred_schema.json` will be used as input for Module 3
(AI Validation & Anomaly Detection).