import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def make_supervised(df: pd.DataFrame, date_col: str, target_col: str, horizon: int = 1):
    # predict next day target
    d = df.copy().sort_values(date_col).reset_index(drop=True)
    d["y"] = d[target_col].shift(-horizon)

    # drop rows without label
    d = d.dropna(subset=["y"]).copy()

    # numeric features only, exclude raw target and date and label
    X = d.select_dtypes(include=[np.number]).copy()
    if target_col in X.columns:
        X = X.drop(columns=[target_col], errors="ignore")
    if "y" in X.columns:
        X = X.drop(columns=["y"], errors="ignore")

    y = d["y"].astype(float)
    return d, X, y

def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model
