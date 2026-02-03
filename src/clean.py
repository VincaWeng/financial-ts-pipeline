import pandas as pd

def load_and_clean(raw_csv: str, date_col: str, target_col: str, extra_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(raw_csv)

    # basic schema check
    required = [date_col, target_col] + list(extra_cols)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, target_col]).copy()

    # sort by time, deduplicate by date (keep last)
    df = df.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")

    # coerce numeric
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    for c in extra_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[target_col])

    return df.reset_index(drop=True)
