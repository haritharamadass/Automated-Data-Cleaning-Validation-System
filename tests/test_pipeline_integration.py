"""
Integration test për Module 4: verifikon që krejt pipeline-i
(Profiling -> Cleaning -> Validation) funksionon si i tërë, jo vetëm modulet veç e veç.

Ekzekuto me: pytest tests/test_pipeline_integration.py -v
"""

import sys
import os
import pandas as pd
import numpy as np
import pytest
import yaml
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module4_pipeline"))

from pipeline import run_pipeline, load_config
import logging


@pytest.fixture
def small_dataset(tmp_path):
    """
    Krijon një dataset të vogël testues (me duplicate dhe missing values)
    dhe e ruan si CSV të përkohshëm.
    """
    np.random.seed(42)
    df = pd.DataFrame({
        "time": np.arange(100),
        "v1": np.random.normal(0, 1, 100),
        "v2": np.random.normal(0, 1, 100),
        "amount": np.random.uniform(1, 500, 100),
        "class": [0] * 95 + [1] * 5,
    })
    # Fut disa missing values dhe duplicate për testim real
    df.loc[0:2, "amount"] = np.nan
    df = pd.concat([df, df.iloc[0:3]], ignore_index=True)

    input_path = tmp_path / "test_input.csv"
    df.to_csv(input_path, index=False)
    return str(input_path)


@pytest.fixture
def test_config():
    return {
        "pipeline": {"contamination": 0.05, "knn_neighbors": 3, "imputation_columns": []},
        "validation": {"target_column": "class"},
    }


@pytest.fixture
def test_logger():
    logger = logging.getLogger("test_pipeline")
    logger.addHandler(logging.NullHandler())
    return logger


def test_pipeline_runs_end_to_end(small_dataset, test_config, test_logger, tmp_path):
    """Pipeline-i i plotë duhet të ekzekutohet pa gabime dhe të prodhojë krejt output-et."""
    output_dir = str(tmp_path / "output")
    os.makedirs(output_dir, exist_ok=True)

    results = run_pipeline(small_dataset, output_dir, test_config, test_logger)

    assert "profiling_report" in results
    assert "cleaning_log" in results
    assert "validation_report" in results


def test_pipeline_produces_output_files(small_dataset, test_config, test_logger, tmp_path):
    """Krejt fajlat e pritur (JSON + CSV) duhet të krijohen fizikisht."""
    output_dir = str(tmp_path / "output")
    os.makedirs(output_dir, exist_ok=True)

    run_pipeline(small_dataset, output_dir, test_config, test_logger)

    assert os.path.exists(os.path.join(output_dir, "profiling_report.json"))
    assert os.path.exists(os.path.join(output_dir, "cleaned_data.csv"))
    assert os.path.exists(os.path.join(output_dir, "cleaning_log.json"))
    assert os.path.exists(os.path.join(output_dir, "validation_report.json"))


def test_pipeline_removes_duplicates(small_dataset, test_config, test_logger, tmp_path):
    """Dataset-i final duhet të ketë më pak rreshta se input-i (duplikatet u hoqën)."""
    output_dir = str(tmp_path / "output")
    os.makedirs(output_dir, exist_ok=True)

    input_df = pd.read_csv(small_dataset)
    run_pipeline(small_dataset, output_dir, test_config, test_logger)
    output_df = pd.read_csv(os.path.join(output_dir, "cleaned_data.csv"))

    assert len(output_df) < len(input_df)
    assert output_df.duplicated().sum() == 0


def test_pipeline_produces_valid_health_score(small_dataset, test_config, test_logger, tmp_path):
    """Health score duhet të jetë brenda intervalit të vlefshëm 0-100."""
    output_dir = str(tmp_path / "output")
    os.makedirs(output_dir, exist_ok=True)

    results = run_pipeline(small_dataset, output_dir, test_config, test_logger)
    score = results["validation_report"]["overall_health_score"]

    assert 0 <= score <= 100