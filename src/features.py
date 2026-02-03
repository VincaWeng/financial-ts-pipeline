import pandas as pd

def add_features(df: pd.DataFrame, date_col: str, target_col: str, lags: list[int], windows: list[int]) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values(date_col).reset_index(drop=True)

    # simple return feature
    out["return_1"] = out[target_col].pct_change()

    # lag features
    for k in lags:
        out[f"{target_col}_lag_{k}"] = out[target_col].shift(k)

    # rolling features
    for w in windows:
        out[f"{target_col}_roll_mean_{w}"] = out[target_col].rolling(window=w).mean()
        out[f"{target_col}_roll_std_{w}"] = out[target_col].rolling(window=w).std()

    return out
