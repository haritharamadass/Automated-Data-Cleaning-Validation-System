"""
Unit tests për Module 2: Cleaning.
Ekzekuto me: pytest tests/test_module2_cleaning.py -v
"""

import sys
import os
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module2_cleaning"))

from cleaner import (
    compute_quality_score,
    remove_duplicates,
    impute_missing_statistical,
    infer_schema,
    normalize_column_names,
    normalize_numeric_precision,
)


@pytest.fixture
def dirty_df():
    """Dataset i vogël testues me duplikate dhe missing values."""
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 4],
        "amount": [10.5, 20.0, None, 15.75, 15.75],
        "category": ["A", "B", "A", "B", "B"],
    })
    return df


def test_compute_quality_score(dirty_df):
    score = compute_quality_score(dirty_df)
    assert score["n_missing_cells"] == 1
    assert score["n_duplicate_rows"] == 1
    assert 0 <= score["score"] <= 100


def test_compute_quality_score_perfect_data():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    score = compute_quality_score(df)
    assert score["score"] == 100.0
    assert score["n_missing_cells"] == 0
    assert score["n_duplicate_rows"] == 0


def test_remove_duplicates(dirty_df):
    df_clean, n_removed = remove_duplicates(dirty_df)
    assert n_removed == 1
    assert len(df_clean) == 4
    assert df_clean.duplicated().sum() == 0


def test_impute_missing_statistical(dirty_df):
    df_imputed = impute_missing_statistical(dirty_df, columns=["amount"])
    assert df_imputed["amount"].isnull().sum() == 0
    # Median e [10.5, 20.0, 15.75, 15.75] = 15.75
    assert df_imputed.loc[2, "amount"] == 15.75


def test_infer_schema(dirty_df):
    schema = infer_schema(dirty_df)
    assert schema["id"]["expected_type"] == "numeric"
    assert schema["category"]["expected_type"] == "categorical"
    assert "min" in schema["id"]
    assert "max" in schema["id"]


def test_normalize_column_names():
    df = pd.DataFrame({"First Name": [1], " Amount ": [2], "ID": [3]})
    df_norm = normalize_column_names(df)
    assert "first_name" in df_norm.columns
    assert "amount" in df_norm.columns
    assert "id" in df_norm.columns


def test_normalize_numeric_precision():
    df = pd.DataFrame({"value": [1.123456789, 2.987654321]})
    df_norm = normalize_numeric_precision(df, columns=["value"], decimals=2)
    assert df_norm["value"].iloc[0] == 1.12
    assert df_norm["value"].iloc[1] == 2.99


def test_no_duplicates_when_clean():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    df_clean, n_removed = remove_duplicates(df)
    assert n_removed == 0
    assert len(df_clean) == 3