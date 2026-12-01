# Module 3: AI Validation, Anomaly Detection & Rule Engine

## Purpose
Evaluate the cleaned dataset for logical errors and anomalies using both
rule-based checks and machine-learning models, producing a data health score.

## What was built

### 1. Rule-Based Validation
`rule_based_validation()` — checks for logically invalid values:
- Negative transaction amounts
- Negative timestamps

### 2. AI Anomaly Detection
`detect_anomalies_isolation_forest()` — uses scikit-learn's `IsolationForest`
(unsupervised) to flag statistically unusual transactions, with a contamination
rate of 2% (expected proportion of anomalies).

### 3. Evaluation Against Ground Truth
Since this dataset includes a real fraud label (`class`), the anomalies detected
by the model were compared against actual fraud cases using precision, recall,
F1-score, and a confusion matrix.

### 4. Health Scoring
`compute_health_score()` combines:
- 70% weight from the model's F1-score (detection quality)
- 30% weight from rule-based issue penalties
- Falls back to a rules-only score when no ground truth is available

### Output
`validation_report.json` — full report with rule-based issues, anomaly detection
metrics, and the overall health score.

## Results (on `cleaned_data.csv`, 283,883 rows)

| Metric | Value |
|---|---|
| Rule-based issues | 0 (no negative amounts/times) |
| Anomalies detected | 5,678 |
| Actual fraud cases | 474 |
| Precision | 0.0564 |
| Recall | 0.6751 |
| F1-Score | 0.104 |
| **Overall Health Score** | **37.28 / 100** |

## Interpretation
Isolation Forest recovers ~68% of actual fraud cases (good recall) but with very
low precision (~5.6%) — most flagged anomalies are false positives. This is a
well-known challenge with unsupervised anomaly detection on highly imbalanced
data (fraud makes up only ~0.17% of transactions). In a production setting, this
model would typically serve as a first-pass filter, combined with rule-based
checks and human review, rather than a standalone fraud decision system.

## Testing
8 unit tests in `tests/test_module3_validation.py`, covering rule-based checks,
anomaly detection, evaluation metrics, and health scoring — all passing.

## How to run
```bash
cd module3_validation
python validator.py
```

## Next steps
`validation_report.json`, together with the outputs of Modules 1-2, will be
orchestrated into a single end-to-end pipeline in Module 4 (Automation).