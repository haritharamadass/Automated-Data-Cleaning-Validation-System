# Automated Data Cleaning & Validation System

A backend "data gatekeeper" — an automated, end-to-end pipeline that profiles,
cleans, and validates any dataset before it's used. Solo project built for the
CadetX Virtual Work Experience Programme, domain: **Finance / Fintech**.

## Overview

The system takes a raw dataset and automatically:
1. **Profiles** it — understands structure, types, missing values, correlations
2. **Cleans** it — removes duplicates, imputes missing values (ML-based), normalizes formats
3. **Validates** it — checks business rules and detects anomalies using AI (Isolation Forest)
4. **Orchestrates** all of the above into a single, configurable, production-style pipeline

## Pipeline Flow
Raw Data → [Module 1: Profile] → profiling_report.json
→ [Module 2: Clean] → cleaned_data.csv + cleaning_log.json
→ [Module 3: Validate]→ validation_report.json
→ [Module 4: Automate]→ end-to-end pipeline (CLI + Docker)


## Repository Structure
data-quality-pipeline/
├── data/
│ ├── raw/ # original raw dataset (not committed — see .gitignore)
│ └── processed/ # cleaned outputs, reports, visuals (not committed)
├── module1_profiling/ # metadata + profiling engine
├── module2_cleaning/ # imputation, dedup, normalization
├── module3_validation/ # rule-based + AI anomaly detection
├── module4_pipeline/ # orchestrator, CLI, config, Docker
├── docs/ # per-module documentation
├── tests/ # pytest unit & integration tests (28 total)
├── requirements.txt
└── README.md


## Domain & Dataset

**Domain:** Finance (credit card transactions)
**Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle) — 284,807 transactions, 31 columns

> Download the dataset and place it at `data/raw/creditcard.csv` before running
> the pipeline. It is not committed to this repo due to its size.

## How to Run

```bash
pip install -r requirements.txt
python module4_pipeline/pipeline.py --input data/raw/creditcard.csv --output data/processed/ --config module4_pipeline/config.yaml
```

This runs all three stages (Profiling → Cleaning → Validation) automatically
and produces all reports, the cleaned dataset, and a full execution log.

### Docker (optional)

```bash
docker build -t data-pipeline -f module4_pipeline/Dockerfile .
docker run -v $(pwd)/data:/app/data data-pipeline --input data/raw/creditcard.csv --output data/processed/
```

## Modules

| Module | Description | Docs |
|---|---|---|
| 1. Profiling | Metadata extraction, missing-value analysis, correlations, visualizations | [docs/module1_profiling.md](docs/module1_profiling.md) |
| 2. Cleaning | Duplicate removal, KNN imputation, schema inference, normalization | [docs/module2_cleaning.md](docs/module2_cleaning.md) |
| 3. Validation | Rule-based checks + Isolation Forest anomaly detection | [docs/module3_validation.md](docs/module3_validation.md) |
| 4. Automation | Full orchestration, CLI, config, logging, Docker, integration tests | [docs/module4_pipeline.md](docs/module4_pipeline.md) |

## Continuous Integration

This repository uses GitHub Actions to automatically run the full test suite
(28 tests) on every push to `main`. See `.github/workflows/tests.yml`.

## Testing

28 pytest tests across all modules, all passing:

```bash
pytest tests/ -v
```

## Key Results

- **Data quality score improvement:** 96.74 → 100.0 / 100 (on synthetically dirtied data)
- **Fraud detection recall:** 67.5% (Isolation Forest, unsupervised)
- **Overall validation health score:** 37.28 / 100 (realistic — reflects genuine precision/recall trade-offs of unsupervised anomaly detection on highly imbalanced data)
- **Model comparison:** Isolation Forest outperformed Local Outlier Factor
  (F1: 0.107 vs 0.045) — see `data/processed/visuals/model_comparison.png`

## Author

Solo project — CadetX Virtual Work Experience Programme.

