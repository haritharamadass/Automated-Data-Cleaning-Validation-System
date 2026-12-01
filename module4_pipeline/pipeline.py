"""
Module 4: Integration, Orchestration & Production Engineering
Bashkon Profiling -> Cleaning -> Validation në një pipeline të vetme.

Përdorim:
    python pipeline.py --input data/raw/creditcard.csv --output data/processed/
"""

import sys
import os
import argparse
import logging
import yaml
import pandas as pd

# Shto path-et e moduleve për import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module1_profiling"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module2_cleaning"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module3_validation"))

from profiler import build_profiling_report, save_report as save_profiling_report
from cleaner import (
    compute_quality_score,
    remove_duplicates,
    impute_missing_knn,
    infer_schema,
    normalize_column_names,
    normalize_numeric_precision,
    build_cleaning_log,
    save_log as save_cleaning_log,
)
from validator import build_validation_report, save_report as save_validation_report


def setup_logging(log_file: str):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("pipeline")


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_pipeline(input_path: str, output_dir: str, config: dict, logger: logging.Logger):
    logger.info(f"=== PIPELINE STARTED === Input: {input_path}")

    # -------------------- STAGE 1: PROFILING --------------------
    logger.info("Stage 1/3: Profiling...")
    df = pd.read_csv(input_path)
    logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    profiling_report = build_profiling_report(df)
    profiling_path = os.path.join(output_dir, "profiling_report.json")
    save_profiling_report(profiling_report, profiling_path)
    logger.info(f"Profiling report saved: {profiling_path}")

    # -------------------- STAGE 2: CLEANING --------------------
    logger.info("Stage 2/3: Cleaning...")
    score_before = compute_quality_score(df)
    logger.info(f"Quality score BEFORE cleaning: {score_before['score']}/100")

    df, n_removed = remove_duplicates(df)
    logger.info(f"Duplicates removed: {n_removed}")

    columns_with_missing = [col for col in df.columns if df[col].isnull().sum() > 0]
    if columns_with_missing:
        df = impute_missing_knn(df, columns_with_missing, n_neighbors=config["pipeline"]["knn_neighbors"])
        logger.info(f"Missing values imputed (KNN) for columns: {columns_with_missing}")
    else:
        logger.info("No missing values found — skipping imputation")

    schema = infer_schema(df)
    df = normalize_column_names(df)
    numeric_cols = [c for c in df.columns if c not in ["class"]]
    df = normalize_numeric_precision(df, columns=numeric_cols)
    logger.info("Column names and numeric precision normalized")

    score_after = compute_quality_score(df)
    logger.info(f"Quality score AFTER cleaning: {score_after['score']}/100")

    cleaned_path = os.path.join(output_dir, "cleaned_data.csv")
    df.to_csv(cleaned_path, index=False)
    logger.info(f"Cleaned data saved: {cleaned_path}")

    cleaning_log = build_cleaning_log(score_before, score_after, n_removed, columns_with_missing)
    cleaning_log_path = os.path.join(output_dir, "cleaning_log.json")
    save_cleaning_log(cleaning_log, cleaning_log_path)
    logger.info(f"Cleaning log saved: {cleaning_log_path}")

    # -------------------- STAGE 3: VALIDATION --------------------
    logger.info("Stage 3/3: Validation...")
    target_col = config["validation"]["target_column"]
    feature_columns = [c for c in df.columns if c not in [target_col, "time"]]

    validation_report = build_validation_report(df, feature_columns, target_column=target_col)
    validation_path = os.path.join(output_dir, "validation_report.json")
    save_validation_report(validation_report, validation_path)
    logger.info(f"Validation report saved: {validation_path}")
    logger.info(f"Overall Health Score: {validation_report['overall_health_score']}/100")

    logger.info("=== PIPELINE COMPLETED SUCCESSFULLY ===")

    return {
        "profiling_report": profiling_report,
        "cleaning_log": cleaning_log,
        "validation_report": validation_report,
    }


def main():
    parser = argparse.ArgumentParser(description="Automated Data Cleaning & Validation Pipeline")
    parser.add_argument("--input", required=True, help="Path te dataset-i raw (CSV)")
    parser.add_argument("--output", required=True, help="Folderi ku ruhen output-et")
    parser.add_argument("--config", default="config.yaml", help="Path te config.yaml")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    config = load_config(args.config)
    log_file = os.path.join(args.output, "pipeline.log")
    logger = setup_logging(log_file)

    try:
        run_pipeline(args.input, args.output, config, logger)
    except Exception as e:
        logger.error(f"PIPELINE FAILED: {str(e)}")
        raise


if __name__ == "__main__":
    main()