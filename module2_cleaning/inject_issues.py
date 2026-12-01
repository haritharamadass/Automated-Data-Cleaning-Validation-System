"""
Krijon një kopje "të prishur" të dataset-it origjinal, duke injektuar
artificialisht probleme cilësie (missing values, duplicate rows) —
për të testuar dhe demonstruar Modulin 2 (Cleaning).
"""

import pandas as pd
import numpy as np

np.random.seed(42)  # për rezultate të riprodhueshme


def inject_missing_values(df: pd.DataFrame, columns: list, fraction: float = 0.03) -> pd.DataFrame:
    """Fut NaN në një përqindje të rasteve për kolonat e specifikuara."""
    df = df.copy()
    for col in columns:
        n_missing = int(len(df) * fraction)
        idx = np.random.choice(df.index, size=n_missing, replace=False)
        df.loc[idx, col] = np.nan
    return df


def inject_duplicates(df: pd.DataFrame, fraction: float = 0.01) -> pd.DataFrame:
    """Shton rreshta të duplikuar në dataset."""
    n_duplicates = int(len(df) * fraction)
    duplicate_rows = df.sample(n=n_duplicates, random_state=42)
    return pd.concat([df, duplicate_rows], ignore_index=True)


if __name__ == "__main__":
    df = pd.read_csv("../data/raw/creditcard.csv")
    print(f"Dataset origjinal: {df.shape[0]} rreshta")

    # Fut missing values te disa kolona (Amount dhe V1, V2 si shembull)
    df_dirty = inject_missing_values(df, columns=["Amount", "V1", "V2"], fraction=0.03)

    # Fut duplicate rreshta
    df_dirty = inject_duplicates(df_dirty, fraction=0.01)

    df_dirty.to_csv("../data/raw/creditcard_dirty.csv", index=False)
    print(f"Dataset i prishur: {df_dirty.shape[0]} rreshta")
    print(f"Missing values injektuar te: Amount, V1, V2 (~3% secila)")
    print(f"Duplicate rreshta shtuar: ~{int(df.shape[0] * 0.01)}")
    print("Ruajtur te data/raw/creditcard_dirty.csv")