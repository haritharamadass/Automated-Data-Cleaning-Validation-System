"""
Module 3: AI Validation, Anomaly Detection & Rule Engine
Output: validation_report.json
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


def plot_model_comparison(if_metrics: dict, lof_metrics: dict, output_path: str):
    """Krahason precision/recall/F1 mes Isolation Forest dhe LOF me bar chart."""
    metrics = ["precision", "recall", "f1_score"]
    if_values = [if_metrics.get(m, 0) for m in metrics]
    lof_values = [lof_metrics.get(m, 0) for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width/2, if_values, width, label="Isolation Forest")
    ax.bar(x + width/2, lof_values, width, label="Local Outlier Factor")

    ax.set_ylabel("Score")
    ax.set_title("Anomaly Detection: Isolation Forest vs Local Outlier Factor")
    ax.set_xticks(x)
    ax.set_xticklabels(["Precision", "Recall", "F1-Score"])
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def rule_based_validation(df: pd.DataFrame) -> dict:
    """
    Kontrolla bazike të logjikës së të dhënave:
    - Amount duhet të jetë >= 0
    - Time duhet të jetë >= 0
    """
    issues = {}

    if "amount" in df.columns:
        invalid_amount = (df["amount"] < 0).sum()
        issues["negative_amount_count"] = int(invalid_amount)

    if "time" in df.columns:
        invalid_time = (df["time"] < 0).sum()
        issues["negative_time_count"] = int(invalid_time)

    return issues


def detect_anomalies_isolation_forest(df: pd.DataFrame, feature_columns: list,
                                        contamination: float = 0.02) -> np.ndarray:
    """
    Zbulon anomali me Isolation Forest.
    Kthen array: -1 = anomali, 1 = normal.
    """
    model = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    predictions = model.fit_predict(df[feature_columns])
    return predictions

from sklearn.neighbors import LocalOutlierFactor


def detect_anomalies_lof(df: pd.DataFrame, feature_columns: list,
                           contamination: float = 0.02, n_neighbors: int = 20) -> np.ndarray:
    """
    Zbulon anomali me Local Outlier Factor (LOF).
    Kthen array: -1 = anomali, 1 = normal.
    """
    model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination, n_jobs=-1)
    predictions = model.fit_predict(df[feature_columns])
    return predictions


def evaluate_against_ground_truth(predictions: np.ndarray, true_labels: pd.Series) -> dict:
    """
    Krahason anomalitë e zbuluara (Isolation Forest) me fraud-in real (kolona Class).
    predictions: -1 (anomali) / 1 (normal) -> konvertohet në 1/0
    true_labels: 1 (fraud) / 0 (normal)
    """
    predicted_fraud = (predictions == -1).astype(int)

    precision = precision_score(true_labels, predicted_fraud, zero_division=0)
    recall = recall_score(true_labels, predicted_fraud, zero_division=0)
    cm = confusion_matrix(true_labels, predicted_fraud)

    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "n_predicted_anomalies": int(predicted_fraud.sum()),
        "n_actual_fraud": int(true_labels.sum()),
    }


def compute_health_score(rule_issues: dict, eval_metrics: dict) -> float:
    """
    Health score i përgjithshëm i dataset-it (0-100).
    Kombinon: penalitete nga rregullat bazike + cilësia e anomaly detection (F1-score).

    - 70% e score-it vjen nga F1-score (balanca precision/recall e modelit)
    - 30% e score-it vjen nga rregullat bazike (negative amount/time, etj.)
    - Nëse s'ka ground truth për krahasim (p.sh. dataset pa target kolonë),
      F1 nuk aplikohet dhe score bazohet vetëm te rregullat.
    """
    rule_penalty = sum(rule_issues.values()) * 0.01

    f1 = eval_metrics.get("f1_score", None)

    if f1 is not None:
        score = (f1 * 70) + max(0, 30 - rule_penalty)
    else:
        # S'ka ground truth (p.sh. s'ka kolonë target) -> score bazohet vetëm te rregullat
        score = max(0, 100 - rule_penalty)

    return round(min(100, max(0, score)), 2)


def build_validation_report(df: pd.DataFrame, feature_columns: list,
                              target_column: str = "class") -> dict:
    rule_issues = rule_based_validation(df)

    # Metoda 1: Isolation Forest
    if_predictions = detect_anomalies_isolation_forest(df, feature_columns)
    if_metrics = {}
    if target_column in df.columns:
        if_metrics = evaluate_against_ground_truth(if_predictions, df[target_column])

    # Metoda 2: Local Outlier Factor
    lof_predictions = detect_anomalies_lof(df, feature_columns)
    lof_metrics = {}
    if target_column in df.columns:
        lof_metrics = evaluate_against_ground_truth(lof_predictions, df[target_column])

    health_score = compute_health_score(rule_issues, if_metrics)

    report = {
        "generated_at": datetime.now().isoformat(),
        "n_rows": len(df),
        "rule_based_issues": rule_issues,
        "anomaly_detection": {
            "isolation_forest": {
                "method": "Isolation Forest",
                "contamination": 0.02,
                **if_metrics,
            },
            "local_outlier_factor": {
                "method": "Local Outlier Factor",
                "contamination": 0.02,
                **lof_metrics,
            },
        },
        "overall_health_score": health_score,
    }
    return report


def save_report(report: dict, output_path: str):
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    df = load_dataset("../data/processed/cleaned_data.csv")
    print(f"Dataset i ngarkuar: {df.shape[0]} rreshta, {df.shape[1]} kolona")

    feature_columns = [c for c in df.columns if c not in ["class", "time"]]

    report = build_validation_report(df, feature_columns, target_column="class")
    save_report(report, "../data/processed/validation_report.json")

    print(f"\nRule-based issues: {report['rule_based_issues']}")

    if_data = report["anomaly_detection"]["isolation_forest"]
    lof_data = report["anomaly_detection"]["local_outlier_factor"]

    print(f"\n=== Isolation Forest ===")
    print(f"Anomalies detected: {if_data.get('n_predicted_anomalies', 'N/A')}")
    print(f"Precision: {if_data.get('precision', 'N/A')}")
    print(f"Recall: {if_data.get('recall', 'N/A')}")
    print(f"F1-Score: {if_data.get('f1_score', 'N/A')}")

    print(f"\n=== Local Outlier Factor ===")
    print(f"Anomalies detected: {lof_data.get('n_predicted_anomalies', 'N/A')}")
    print(f"Precision: {lof_data.get('precision', 'N/A')}")
    print(f"Recall: {lof_data.get('recall', 'N/A')}")
    print(f"F1-Score: {lof_data.get('f1_score', 'N/A')}")

    print(f"\nOverall Health Score: {report['overall_health_score']}/100")
    os.makedirs("../data/processed/visuals", exist_ok=True)
    plot_model_comparison(if_data, lof_data, "../data/processed/visuals/model_comparison.png")
    print("Model comparison chart saved to data/processed/visuals/model_comparison.png")
    print("\nvalidation_report.json u ruajt te data/processed/")