import argparse
import yaml
import pandas as pd

from clean import load_and_clean
from features import add_features
from split import time_split, save_splits
from validate import validate_df, validate_no_leakage, save_metrics
from train_baseline import make_supervised, train_linear_regression
from evaluate import evaluate, save_model_metrics

def write_report(path: str, cfg: dict, data_metrics: dict, split_metrics: dict, model_metrics: dict) -> None:
    lines = []
    lines.append("# Financial Time-Series Pipeline Report\n")
    lines.append("## Purpose\n")
    lines.append("This repository demonstrates a reproducible, modular pipeline for time-series data preparation and baseline forecasting. Model accuracy is not the main focus.\n")

    lines.append("## Config\n")
    lines.append("```yaml\n" + yaml.safe_dump(cfg, sort_keys=False) + "```\n")

    lines.append("## Data Quality Metrics\n")
    lines.append("```json\n" + pd.Series(data_metrics).to_json(indent=2, force_ascii=False) + "\n```\n")

    lines.append("## Split Validation\n")
    lines.append("```json\n" + pd.Series(split_metrics).to_json(indent=2, force_ascii=False) + "\n```\n")

    lines.append("## Baseline Model Metrics\n")
    lines.append("```json\n" + pd.Series(model_metrics).to_json(indent=2, force_ascii=False) + "\n```\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    schema = cfg["schema"]

    df = load_and_clean(
        raw_csv=paths["raw_csv"],
        date_col=schema["date_col"],
        target_col=schema["target_col"],
        extra_cols=schema["extra_cols"],
    )

    # save cleaned
    df.to_parquet(paths["cleaned_parquet"], index=False)

    # add features
    fdf = add_features(
        df=df,
        date_col=schema["date_col"],
        target_col=schema["target_col"],
        lags=cfg["features"]["lags"],
        windows=cfg["features"]["rolling_windows"],
    )

    # validate + metrics
    data_metrics = validate_df(fdf, schema["date_col"], schema["target_col"])

    # time split (on rows, already sorted)
    splits = time_split(fdf, schema["date_col"], **cfg["split"])
    save_splits(splits, paths["splits_json"])

    split_metrics = validate_no_leakage(fdf, schema["date_col"], splits)

    # persist features
    fdf.to_parquet(paths["features_parquet"], index=False)
    save_metrics({**data_metrics, **split_metrics}, paths["metrics_json"])

    # supervised dataset + baseline
    supervised_df, X, y = make_supervised(
        fdf, schema["date_col"], schema["target_col"], horizon=cfg["model"]["predict_horizon"]
    )

    # split supervised by index ranges
    tr = splits["train"]
    va = splits["val"]
    te = splits["test"]

    X_train, y_train = X.iloc[tr["start"]:tr["end"]], y.iloc[tr["start"]:tr["end"]]
    X_val, y_val     = X.iloc[va["start"]:va["end"]], y.iloc[va["start"]:va["end"]]
    X_test, y_test   = X.iloc[te["start"]:te["end"]], y.iloc[te["start"]:te["end"]]

    model = train_linear_regression(X_train.fillna(0), y_train)

    model_metrics = {
        "val": evaluate(model, X_val.fillna(0), y_val),
        "test": evaluate(model, X_test.fillna(0), y_test),
        "model": cfg["model"]["type"]
    }
    save_model_metrics(model_metrics, paths["model_metrics_json"])

    write_report(paths["report_md"], cfg, data_metrics, split_metrics, model_metrics)
    print("Pipeline complete. Outputs written to /outputs")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    main(args.config)
