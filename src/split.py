import json
import pandas as pd

def time_split(df: pd.DataFrame, date_col: str, train_ratio: float, val_ratio: float, test_ratio: float) -> dict:
    if round(train_ratio + val_ratio + test_ratio, 6) != 1.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    n = len(df)
    if n < 10:
        raise ValueError("Dataset too small; need at least 10 rows for a meaningful split.")

    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    splits = {
        "n_rows": n,
        "train": {"start": 0, "end": train_end},
        "val": {"start": train_end, "end": val_end},
        "test": {"start": val_end, "end": n},
        "train_end_date": str(df.iloc[train_end - 1][date_col]),
        "val_end_date": str(df.iloc[val_end - 1][date_col]) if val_end - 1 < n else None,
        "test_end_date": str(df.iloc[n - 1][date_col]),
    }
    return splits

def save_splits(splits: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
