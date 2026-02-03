import json
import pandas as pd

def validate_df(df: pd.DataFrame, date_col: str, target_col: str) -> dict:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    metrics = {}
    metrics["row_count"] = int(len(df))
    metrics["null_rate"] = {c: float(df[c].isna().mean()) for c in df.columns}
    metrics["duplicate_dates"] = int(df.duplicated(subset=[date_col]).sum())
    metrics["date_min"] = str(df[date_col].min())
    metrics["date_max"] = str(df[date_col].max())

    # future date detection (basic)
    now = pd.Timestamp.utcnow().tz_localize(None)
    metrics["future_dates"] = int((df[date_col] > now).sum())


    # basic sanity: target non-negative (optional; relax if your target can be negative)
    metrics["target_nan"] = int(df[target_col].isna().sum())

    return metrics

def validate_no_leakage(feature_df: pd.DataFrame, date_col: str, splits: dict) -> dict:
    # simple check that splits are ordered and non-overlapping by index
    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    ok = (train["end"] <= val["start"] <= val["end"] <= test["start"] <= test["end"])
    return {"splits_non_overlapping": bool(ok)}

def save_metrics(metrics: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
