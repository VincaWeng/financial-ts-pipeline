import json
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics import root_mean_squared_error

def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    mae = mean_absolute_error(y, pred)
    rmse = root_mean_squared_error(y, pred)
    mape = float(np.mean(np.abs((y - pred) / y))) if np.all(y != 0) else None

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": mape
    }

def save_model_metrics(metrics: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
