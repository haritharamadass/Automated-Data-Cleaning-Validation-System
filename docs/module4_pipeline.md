# Module 4: Integration, Orchestration & Production Engineering

## Purpose
Integrate Modules 1-3 into a single, configurable, production-style pipeline
that runs profiling → cleaning → validation with one command.

## What was built

### 1. Pipeline Orchestrator
`pipeline.py` — imports and chains the core functions from all three modules,
executing them in sequence: Profiling → Cleaning → Validation.

### 2. Configuration System
`config.yaml` — externalizes pipeline settings (KNN neighbors, contamination
rate, target column) so behavior can be adjusted without touching code.

### 3. Logging System
Structured logging (info/error) to both console and a log file
(`data/processed/pipeline.log`), timestamped, tracking every stage of execution.

### 4. CLI Tool
```bash
python pipeline.py --input data/raw/creditcard.csv --output data/processed/ --config module4_pipeline/config.yaml
```

### 5. Docker Containerization
`Dockerfile` packages the full pipeline (all 4 modules + dependencies) into a
portable container image, so it can run identically on any machine.
> Note: the Dockerfile was written following standard best practices but not
> tested locally, as Docker was not available in the development environment.

### 6. Automated Testing
`tests/test_pipeline_integration.py` — 4 end-to-end integration tests verifying
that the full pipeline runs correctly, produces all expected output files,
removes duplicates, and produces a valid health score.

## Full Test Suite Summary
| Module | Tests | Status |
|---|---|---|
| Module 1 (Profiling) | 8 | ✅ All passing |
| Module 2 (Cleaning) | 8 | ✅ All passing |
| Module 3 (Validation) | 8 | ✅ All passing |
| Module 4 (Integration) | 4 | ✅ All passing |
| **Total** | **28** | ✅ |

## How to run the full pipeline
```bash
pip install -r requirements.txt
python module4_pipeline/pipeline.py --input data/raw/creditcard.csv --output data/processed/ --config module4_pipeline/config.yaml
```

## Architecture

Raw CSV
│
▼
[Module 1: Profiling] → profiling_report.json
│
▼
[Module 2: Cleaning] → cleaned_data.csv + cleaning_log.json
│
▼
[Module 3: Validation] → validation_report.json
│
▼
Overall Health Score


## Project Summary
This project delivers a complete, tested, end-to-end automated data-quality
pipeline for the finance domain, built solo across all four required modules
of the CadetX brief — from raw dataset to production-style orchestrated system.