"""
Module 2: Advanced Data Cleaning & Transformation Pipeline
Output: cleaned_data.csv + cleaning_log.json
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.impute import KNNImputer


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def compute_quality_score(df: pd.DataFrame) -> dict:
    """
    Llogarit një 'quality score' bazuar në missing values dhe duplicate.
    Score = 100 - (penalitete për missing % dhe duplicate %).
    """
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isnull().sum().sum()
    missing_pct = (missing_cells / total_cells) * 100

    n_duplicates = df.duplicated().sum()
    duplicate_pct = (n_duplicates / len(df)) * 100

    score = max(0, 100 - missing_pct * 2 - duplicate_pct * 2)

    return {
        "score": round(score, 2),
        "missing_pct": round(missing_pct, 2),
        "duplicate_pct": round(duplicate_pct, 2),
        "n_missing_cells": int(missing_cells),
        "n_duplicate_rows": int(n_duplicates),
    }


def remove_duplicates(df: pd.DataFrame) -> tuple:
    """Heq rreshtat e duplikuar. Kthen (df_pastruar, numri_i_hequr)."""
    n_before = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    n_removed = n_before - len(df_clean)
    return df_clean, n_removed

def infer_schema(df: pd.DataFrame) -> dict:
    """
    Infero schema e pritur: tipe, range të vlefshme (min/max) për kolona numerike.
    Përdoret si referencë për validim më vonë (Moduli 3).
    """
    schema = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            schema[col] = {
                "expected_type": "numeric",
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": float(df[col].mean()),
            }
        else:
            schema[col] = {
                "expected_type": "categorical",
                "allowed_values": df[col].dropna().unique().tolist()[:20],  # max 20 shembuj
            }
    return schema


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizon emrat e kolonave: lowercase, hiq hapësira, zëvendëso me underscore."""
    df = df.copy()
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    return df


def normalize_numeric_precision(df: pd.DataFrame, columns: list, decimals: int = 4) -> pd.DataFrame:
    """Rrumbullakos vlerat numerike në një precizion konsistent."""
    df = df.copy()
    for col in columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].round(decimals)
    return df


def impute_missing_statistical(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Plotëson vlerat e munguara me median (statistikore, e thjeshtë)."""
    df = df.copy()
    for col in columns:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
    return df


def impute_missing_knn(df: pd.DataFrame, columns: list, n_neighbors: int = 5) -> pd.DataFrame:
    """Plotëson vlerat e munguara me KNN Imputer (ML-based)."""
    df = df.copy()
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df[columns] = imputer.fit_transform(df[columns])
    return df


def build_cleaning_log(score_before: dict, score_after: dict,
                        n_duplicates_removed: int, imputed_columns: list) -> dict:
    return {
        "generated_at": datetime.now().isoformat(),
        "quality_score_before": score_before,
        "quality_score_after": score_after,
        "duplicates_removed": n_duplicates_removed,
        "columns_imputed": imputed_columns,
        "imputation_method": "KNN (n_neighbors=5)",
    }


def save_log(log: dict, output_path: str):
    with open(output_path, "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    df = load_dataset("../data/raw/creditcard_dirty.csv")
    print(f"Dataset i ngarkuar: {df.shape[0]} rreshta, {df.shape[1]} kolona")

    score_before = compute_quality_score(df)
    print(f"Quality Score PARA pastrimit: {score_before['score']}/100")
    print(f"  Missing: {score_before['missing_pct']}% | Duplicates: {score_before['duplicate_pct']}%")

    # Hapi 1: Heq duplikatet
    df, n_removed = remove_duplicates(df)
    print(f"\nDuplicate rreshta u hoqën: {n_removed}")

    # Hapi 2: Plotëso vlerat e munguara me KNN (mbi kolonat me missing values)
    columns_with_missing = [col for col in df.columns if df[col].isnull().sum() > 0]
    print(f"Kolona me missing values: {columns_with_missing}")

    df = impute_missing_knn(df, columns_with_missing)
    print("Vlerat e munguara u plotësuan me KNN Imputer")

    score_after = compute_quality_score(df)
    print(f"\nQuality Score PAS pastrimit: {score_after['score']}/100")
    print(f"  Missing: {score_after['missing_pct']}% | Duplicates: {score_after['duplicate_pct']}%")

        # Schema inference (referencë për Modulin 3)
    schema = infer_schema(df)
    save_log(schema, "../data/processed/inferred_schema.json")
    print("inferred_schema.json u ruajt te data/processed/")

    # Normalizim
    df = normalize_column_names(df)
    df = normalize_numeric_precision(df, columns=[c for c in df.columns if c not in ["class"]])
    print("Emrat e kolonave dhe precizioni numerik u normalizuan")

    # Ruaj rezultatet
    df.to_csv("../data/processed/cleaned_data.csv", index=False)
    print("\ncleaned_data.csv u ruajt te data/processed/")

    log = build_cleaning_log(score_before, score_after, n_removed, columns_with_missing)
    save_log(log, "../data/processed/cleaning_log.json")
    print("cleaning_log.json u ruajt te data/processed/")