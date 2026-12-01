"""
Unit tests për Module 3: Validation.
Ekzekuto me: pytest tests/test_module3_validation.py -v
"""

import sys
import os
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module3_validation"))

from validator import (
    rule_based_validation,
    detect_anomalies_isolation_forest,
    evaluate_against_ground_truth,
    compute_health_score,
    build_validation_report,
)


@pytest.fixture
def sample_df():
    """Dataset i vogël testues me disa vlera 'anomale' të qarta."""
    np.random.seed(42)
    normal = pd.DataFrame({
        "amount": np.random.normal(50, 10, 95),
        "v1": np.random.normal(0, 1, 95),
        "class": [0] * 95,
    })
    anomalies = pd.DataFrame({
        "amount": [500, 600, 550, 700, 650],
        "v1": [10, -10, 12, -12, 15],
        "class": [1, 1, 1, 1, 1],
    })
    return pd.concat([normal, anomalies], ignore_index=True)


def test_rule_based_validation_no_issues():
    df = pd.DataFrame({"amount": [10, 20, 30], "time": [1, 2, 3]})
    issues = rule_based_validation(df)
    assert issues["negative_amount_count"] == 0
    assert issues["negative_time_count"] == 0


def test_rule_based_validation_detects_negative_amount():
    df = pd.DataFrame({"amount": [10, -20, 30], "time": [1, 2, 3]})
    issues = rule_based_validation(df)
    assert issues["negative_amount_count"] == 1


def test_detect_anomalies_isolation_forest(sample_df):
    predictions = detect_anomalies_isolation_forest(
        sample_df, feature_columns=["amount", "v1"], contamination=0.05
    )
    assert len(predictions) == len(sample_df)
    assert set(predictions).issubset({-1, 1})
    # Duhet me gjetë të paktën disa anomali
    assert (predictions == -1).sum() > 0


def test_evaluate_against_ground_truth():
    predictions = np.array([1, 1, -1, -1, 1])
    true_labels = pd.Series([0, 0, 1, 0, 0])
    metrics = evaluate_against_ground_truth(predictions, true_labels)
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert metrics["n_predicted_anomalies"] == 2
    assert metrics["n_actual_fraud"] == 1


def test_compute_health_score_with_perfect_detection():
    rule_issues = {"negative_amount_count": 0}
    eval_metrics = {"f1_score": 1.0}
    score = compute_health_score(rule_issues, eval_metrics)
    assert score == 100.0


def test_compute_health_score_with_no_detection():
    rule_issues = {"negative_amount_count": 0}
    eval_metrics = {"f1_score": 0.0}
    score = compute_health_score(rule_issues, eval_metrics)
    assert score == 30.0  # vetëm pjesa e rregullave (30%), F1=0


def test_compute_health_score_without_ground_truth():
    rule_issues = {"negative_amount_count": 5}
    eval_metrics = {}  # s'ka f1_score fare
    score = compute_health_score(rule_issues, eval_metrics)
    assert score == 99.95  # 100 - (5 * 0.01)


def test_build_validation_report(sample_df):
    report = build_validation_report(sample_df, feature_columns=["amount", "v1"], target_column="class")
    assert "rule_based_issues" in report
    assert "anomaly_detection" in report
    assert "overall_health_score" in report
    assert 0 <= report["overall_health_score"] <= 100
    