---



# Refactoring Exploratory Time-Series Analysis into a Reproducible Data Pipeline

This repository demonstrates how an exploratory time-series analysis workflow can be refactored into a modular, reproducible data engineering pipeline.

The focus of this project is **pipeline structure, data validation, and reproducibility**, rather than model complexity or predictive accuracy.

---

## Motivation

Time-series analysis is often performed in ad-hoc notebooks, where data cleaning, feature engineering, splitting, and evaluation are tightly coupled and difficult to reproduce.

This project shows how to transform such exploratory work into:

- Modular processing stages
- Configuration-driven execution
- Explicit data validation
- Reproducible outputs
- Clear separation between data preparation and modelling

This mirrors how data preparation is handled in real-world data engineering and analytics engineering workflows.

---

## Tech Stack

- Python (pandas, numpy)
- Parquet (pyarrow)
- YAML configuration (pyyaml)
- Scikit-learn (baseline model)
- Local file-based pipeline execution

---

## Project Structure

```

financial-ts-pipeline/
├─ configs/
│ └─ config.yaml
├─ data/
│ ├─ raw_sample.csv
│ └─ README.md
├─ src/
│ ├─ clean.py
│ ├─ features.py
│ ├─ split.py
│ ├─ validate.py
│ ├─ train_baseline.py
│ ├─ evaluate.py
│ └─ pipeline.py
├─ outputs/ (ignored by git)
└─ requirements.txt

```

Each script represents an independent stage in a typical ETL / analytics workflow.

---

## Pipeline Stages

| Stage | Purpose |
|------|---------|
| clean.py | Data loading, schema checks, timestamp parsing, deduplication |
| features.py | Lag features, rolling statistics, return calculation |
| split.py | Proper time-based train/val/test split (prevents leakage) |
| validate.py | Data quality metrics and split validation |
| train_baseline.py | Converts dataset to supervised format |
| evaluate.py | Basic model evaluation and metric reporting |
| pipeline.py | Orchestrates the full workflow via config |

---

## Configuration-Driven Execution

All paths, schema definitions, feature parameters, and split ratios are defined in:

```

configs/config.yaml

```

This allows the entire pipeline to be re-run with different settings **without modifying code**.

---

## How to Run

### 1. Create environment

```

conda create -n finpipe python=3.11
conda activate finpipe
pip install -r requirements.txt

```

### 2. Run pipeline

```

python src/pipeline.py --config configs/config.yaml

```

### 3. Outputs

The pipeline generates reproducible artefacts in `outputs/`:

| File | Description |
|-----|-------------|
| cleaned.parquet | Cleaned time-series dataset |
| features.parquet | Feature-engineered dataset |
| splits.json | Time-based split metadata |
| metrics.json | Data quality checks |
| model_metrics.json | Baseline evaluation results |
| report.md | Summary report of the full run |

---

## Data Validation

The pipeline performs explicit validation, including:

- Null rate reporting
- Duplicate timestamp detection
- Future date detection
- Split boundary checks to avoid leakage

These checks are written to `metrics.json`.

---

## Key Design Principles

- Modular pipeline stages
- Reproducible execution via YAML config
- Explicit data quality monitoring
- Parquet-based intermediate storage
- Separation of data preparation and modelling

---


## What This Project Demonstrates

This project is not about building a sophisticated forecasting model.

Instead, it demonstrates the ability to transform exploratory time-series analysis into a structured, repeatable, and validated data pipeline suitable for real-world analytics and data engineering workflows.

---

