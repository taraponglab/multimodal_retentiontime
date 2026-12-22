# ============================================================
# STEP 10 — FINAL TEST EVALUATION
# QSRR HPLC Retention Time Prediction
# ============================================================

from pathlib import Path
import json
import time
import traceback
import warnings
import re
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

# -----------------------------
# 1. CONFIGURATION
# -----------------------------
PROJECT_DIR = Path("/content/drive/MyDrive/QSRR_Project")
MODEL_ROOT = PROJECT_DIR / "QSRR_Model_Results" / "STEP9_FINAL_MODELS"
LATENT_ROOT = (
    PROJECT_DIR / "QSRR_Latent_Results_EndToEnd"
    / "final_model" / "latent_vectors"
)
OUTPUT_ROOT = PROJECT_DIR / "QSRR_Model_Results" / "STEP10_FINAL_TEST"
CSV_ENCODING = "utf-8-sig"

METHODS = ["Random", "Scaffold", "MaxMin"]
SEEDS = [1, 2, 3, 4, 5]
MODELS = ["RF", "SVR", "GBR", "XGB", "M2"]
LATENT_DIM = 256
TOTAL_EVALUATIONS = len(METHODS) * len(SEEDS) * len(MODELS)


FORCE_RERUN = False
STOP_ON_FIRST_ERROR = True

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
PRED_DIR = OUTPUT_ROOT / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = OUTPUT_ROOT / "all_test_metrics.csv"
PREDICTIONS_FILE = OUTPUT_ROOT / "all_test_predictions.csv"
SUMMARY_FILE = OUTPUT_ROOT / "evaluation_summary.json"
PROGRESS_FILE = OUTPUT_ROOT / "progress_log.csv"
FAILED_FILE = OUTPUT_ROOT / "FAILED_EVALUATIONS.csv"
COMPLETED_MARKER = OUTPUT_ROOT / "COMPLETED"
MODEL_METHOD_COMPARISON_FILE = OUTPUT_ROOT / "model_method_comparison.csv"

EXPECTED_PREDICTION_COLUMNS = [
    "Original_Row_ID", "y_true", "y_pred", "residual",
    "absolute_error", "Method", "Seed", "Model"
]
NUMERIC_PREDICTION_COLUMNS = [
    "y_true", "y_pred", "residual", "absolute_error"
]


# -----------------------------
# 2. GENERAL HELPERS
# -----------------------------
def now():
    return datetime.now().isoformat(timespec="seconds")


def finite_array(x, name):
    arr = np.asarray(x)
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    numeric = arr.astype(float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def append_csv(path, row, columns):
    df = pd.DataFrame([row], columns=columns)
    header = not path.exists()
    df.to_csv(
        path, mode="a", header=header, index=False,
        encoding=CSV_ENCODING
    )


def log_progress(method, seed, model, status, completed,
                  error="", elapsed=None, eta=None):
    percent = 100.0 * completed / TOTAL_EVALUATIONS
    row = {
        "timestamp": now(), "method": method, "seed": seed,
        "model": model, "status": status, "completed": completed,
        "total": TOTAL_EVALUATIONS, "progress_percent": percent,
        "elapsed_seconds": elapsed, "eta_seconds": eta, "error": error
    }
    append_csv(PROGRESS_FILE, row, list(row.keys()))
    print(
        f"[{completed}/{TOTAL_EVALUATIONS} | {percent:6.2f}%] "
        f"{method} seed_{seed} {model}: {status}"
        + (f" | ERROR: {error}" if error else "")
    )


def load_json_if_exists(path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalise_columns(df):
    return {str(c).strip().lower(): c for c in df.columns}


def find_column(df, candidates, required=True):
    lookup = normalise_columns(df)
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    if required:
        raise KeyError(
            f"Missing required column. Expected one of {candidates}; "
            f"got {list(df.columns)}"
        )
    return None


# -----------------------------
# 3. PREDICTION VALIDATION
# -----------------------------
def validate_prediction_df(df, file_label="unknown"):
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{file_label}: expected DataFrame")

    if df.empty:
        raise ValueError(f"{file_label}: DataFrame is empty")

    if list(df.columns) != EXPECTED_PREDICTION_COLUMNS:
        raise ValueError(
            f"{file_label}: invalid columns. "
            f"Expected {EXPECTED_PREDICTION_COLUMNS}; "
            f"found {list(df.columns)}"
        )

    for column in NUMERIC_PREDICTION_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any():
            raise ValueError(
                f"{file_label}: {column} contains missing/non-numeric values"
            )
        if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
            raise ValueError(
                f"{file_label}: {column} contains NaN or Inf"
            )

    for column in ["Original_Row_ID", "Method", "Seed", "Model"]:
        if df[column].isna().any():
            raise ValueError(
                f"{file_label}: {column} contains missing values"
            )

    y_true = df["y_true"].to_numpy(dtype=np.float64)
    y_pred = df["y_pred"].to_numpy(dtype=np.float64)
    residual = df["residual"].to_numpy(dtype=np.float64)
    absolute_error = df["absolute_error"].to_numpy(dtype=np.float64)

    if not np.allclose(
        residual, y_true - y_pred, atol=1e-10, rtol=1e-10
    ):
        raise ValueError(
            f"{file_label}: residual != y_true - y_pred"
        )

    if not np.allclose(
        absolute_error, np.abs(residual), atol=1e-10, rtol=1e-10
    ):
        raise ValueError(
            f"{file_label}: absolute_error != abs(residual)"
        )

    return True


# -----------------------------
# 4. TEST DATA DISCOVERY
# -----------------------------
def discover_test_csv(method, seed):
    if not LATENT_ROOT.exists():
        raise FileNotFoundError(f"Latent root does not exist: {LATENT_ROOT}")

    candidates = []
    for path in LATENT_ROOT.rglob("*.csv"):
        text = str(path).lower()
        if method.lower() not in text:
            continue
        if not re.search(rf"seed[_-]?{seed}(?:\D|$)", text):
            continue
        if "test" not in path.stem.lower():
            continue
        candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"No Test CSV discovered for {method} seed_{seed}"
        )

    if len(candidates) > 1:
        exact = [
            p for p in candidates
            if "test_latent" in p.stem.lower()
        ]
        if len(exact) == 1:
            return exact[0]
        raise RuntimeError(
            f"Ambiguous Test CSV for {method} seed_{seed}: "
            + "; ".join(str(p) for p in candidates)
        )

    return candidates[0]


def load_test_data(method, seed):
    path = discover_test_csv(method, seed)
    df = pd.read_csv(path)

    id_col = find_column(df, ["Original_Row_ID", "ID", "row_id"])
    rt_col = find_column(
        df, ["RT", "rt", "rt (Seconds)", "retention_time"]
    )
    latent_cols = [
        c for c in df.columns
        if str(c).lower().startswith("latent_")
    ]

    if len(latent_cols) != LATENT_DIM:
        raise ValueError(
            f"{path}: expected {LATENT_DIM} latent columns, "
            f"found {len(latent_cols)}"
        )
    if df.empty:
        raise ValueError(f"{path}: Test Set is empty")
    if df[id_col].duplicated().any():
        raise ValueError(f"{path}: duplicate IDs found")

    X = df[latent_cols].to_numpy(dtype=np.float32)
    y = df[rt_col].to_numpy(dtype=np.float64)

    finite_array(X, "Test latent features")
    finite_array(y, "Test RT")

    return {
        "path": path, "df": df, "id_col": id_col, "rt_col": rt_col,
        "latent_cols": latent_cols, "X": X, "y": y
    }


# -----------------------------
# 5. MODEL DISCOVERY / LOADING
# -----------------------------
def discover_model_dir(method, seed, model):
    exact = MODEL_ROOT / method / f"seed_{seed}" / model
    if exact.exists():
        return exact

    candidates = []
    for path in MODEL_ROOT.rglob("*"):
        if not path.is_dir():
            continue
        text = str(path).lower()
        if method.lower() not in text:
            continue
        if not re.search(rf"seed[_-]?{seed}(?:\D|$)", text):
            continue
        if model.lower() not in text:
            continue
        candidates.append(path)

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"Model directory not found: {method} seed_{seed} {model}"
        )
    raise RuntimeError(
        f"Ambiguous model directory for {method} seed_{seed} {model}: "
        f"{candidates}"
    )


def find_model_file(model_dir, model):
    filename = "model.pt" if model == "M2" else "model.joblib"
    matches = list(model_dir.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {filename} in {model_dir}; "
            f"found {matches}"
        )
    return matches[0]


def load_sklearn_model(model_path):
    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise TypeError(f"Loaded object has no predict method: {model_path}")
    return model


# -----------------------------
# 6. M2
# -----------------------------
def load_m2_metadata(model_dir, checkpoint):
    config_candidates = list(model_dir.rglob("config.json"))
    config = {}
    config_path = None

    if len(config_candidates) == 1:
        config_path = config_candidates[0]
        loaded_config = load_json_if_exists(config_path)
        if isinstance(loaded_config, dict):
            config = loaded_config
    elif len(config_candidates) > 1:
        raise RuntimeError(
            f"M2 requires at most one config.json; "
            f"found {config_candidates}"
        )

    if not isinstance(checkpoint, dict):
        raise RuntimeError("M2 checkpoint must be a dictionary")

    h_dim = checkpoint.get(
        "h_dim",
        checkpoint.get(
            "selected_h_dim",
            config.get("h_dim", config.get("selected_h_dim"))
        )
    )
    input_dim = checkpoint.get(
        "input_dim",
        config.get("input_dim", config.get("latent_dim"))
    )
    architecture = checkpoint.get(
        "architecture",
        config.get("architecture")
    )

    if h_dim is None:
        raise RuntimeError("M2 metadata is missing h_dim/selected_h_dim")
    if input_dim is None:
        raise RuntimeError("M2 metadata is missing input_dim/latent_dim")
    if architecture is None:
        raise RuntimeError("M2 metadata is missing architecture")

    if int(input_dim) != LATENT_DIM:
        raise RuntimeError(
            f"M2 input_dim={input_dim}, expected {LATENT_DIM}"
        )

    architecture_name = (
        architecture.get("name")
        if isinstance(architecture, dict)
        else str(architecture)
    )

    accepted_names = {
        "M2_backbone_interaction_fusion_head",
        "M2",
        "M2Model",
        "multimodal_latent_qsrr_m2",
        "backbone_interaction_fusion",
    }

    if architecture_name not in accepted_names:
        raise RuntimeError(
            f"Unknown M2 architecture '{architecture_name}'."
        )

    return {
        "config": config,
        "config_path": str(config_path) if config_path else None,
        "h_dim": int(h_dim),
        "input_dim": int(input_dim),
        "architecture": architecture_name,
    }


def evaluate_m2(model_path, model_dir, X):
    import torch
    import torch.nn as nn

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError("M2 checkpoint must be a dictionary")

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise RuntimeError(
            "M2 checkpoint lacks a valid model_state_dict"
        )

    metadata = load_m2_metadata(model_dir, checkpoint)
    input_dim = metadata["input_dim"]
    h_dim = metadata["h_dim"]

    class M2BackboneInteractionFusionHead(nn.Module):
        def __init__(self, input_dim, h_dim, dropout):
            super().__init__()

            self.backbone = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, h_dim),
                nn.GELU(),
            )

            self.a = nn.Linear(h_dim, h_dim)
            self.b = nn.Linear(h_dim, h_dim)

            self.fusion = nn.Sequential(
                nn.Linear(h_dim * 2, h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.head = nn.Linear(h_dim, 1)

        def forward(self, x):
            h = self.backbone(x)
            a = self.a(h)
            b = self.b(h)
            interaction = a * b
            combined = torch.cat([h, interaction], dim=1)
            fused = self.fusion(combined)
            return self.head(fused)

    config = metadata["config"]
    dropout = checkpoint.get(
        "dropout",
        config.get("dropout", config.get("m2_dropout", 0.10))
    )

    if dropout is None:
        dropout = 0.10

    dropout = float(dropout)
    if not 0.0 <= dropout < 1.0:
        raise RuntimeError(f"Invalid M2 dropout value: {dropout}")

    model = M2BackboneInteractionFusionHead(
        input_dim=input_dim,
        h_dim=h_dim,
        dropout=dropout
    )

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "M2 state_dict does not match the verified architecture. "
            f"input_dim={input_dim}; h_dim={h_dim}; error={exc}"
        ) from exc

    model.eval()

    X_tensor = torch.from_numpy(
        np.asarray(X, dtype=np.float32)
    )

    if X_tensor.ndim != 2 or X_tensor.shape[1] != input_dim:
        raise ValueError(
            f"M2 input shape mismatch: got {tuple(X_tensor.shape)}, "
            f"expected (*, {input_dim})"
        )

    with torch.no_grad():
        pred = (
            model(X_tensor)
            .cpu()
            .numpy()
            .reshape(-1)
            .astype(np.float64)
        )

    finite_array(pred, "M2 predictions")
    return pred


# -----------------------------
# 7. METRICS
# -----------------------------
def calculate_metrics(y_true, y_pred):
    from sklearn.metrics import (
        mean_squared_error,
        mean_absolute_error,
        r2_score
    )

    y_true = finite_array(y_true, "y_true").astype(np.float64)
    y_pred = finite_array(y_pred, "y_pred").astype(np.float64)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Prediction count mismatch: "
            f"y_true={len(y_true)}, y_pred={len(y_pred)}"
        )

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    values = np.asarray([rmse, mae, r2], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Metrics contain NaN or Inf")

    return rmse, mae, r2


# -----------------------------
# 8. ONE EVALUATION
# -----------------------------
def evaluate_one(method, seed, model):
    test = load_test_data(method, seed)
    model_dir = discover_model_dir(method, seed, model)
    model_path = find_model_file(model_dir, model)

    X = test["X"]
    y = np.asarray(test["y"], dtype=np.float64)

    if X.shape[1] != LATENT_DIM:
        raise ValueError(
            f"Input feature count is {X.shape[1]}, "
            f"expected {LATENT_DIM}"
        )

    if model == "M2":
        y_pred = evaluate_m2(model_path, model_dir, X)
    else:
        estimator = load_sklearn_model(model_path)
        y_pred = np.asarray(
            estimator.predict(X),
            dtype=np.float64
        ).reshape(-1)
        finite_array(y_pred, "Predictions")

    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if len(y_pred) != len(y):
        raise ValueError(
            f"Prediction count {len(y_pred)} != Test count {len(y)}"
        )

    rmse, mae, r2 = calculate_metrics(y, y_pred)

    residual = y - y_pred
    absolute_error = np.abs(residual)

    pred_df = pd.DataFrame({
        "Original_Row_ID": test["df"][test["id_col"]].to_numpy(),
        "y_true": y,
        "y_pred": y_pred,
        "residual": residual,
        "absolute_error": absolute_error,
        "Method": method,
        "Seed": int(seed),
        "Model": model,
    })

    validate_prediction_df(
        pred_df,
        file_label=f"{method} seed_{seed} {model}"
    )

    pred_path = (
        PRED_DIR
        / f"{method}_seed_{seed}_{model}_predictions.csv"
    )

    pred_df.to_csv(
        pred_path,
        index=False,
        encoding=CSV_ENCODING,
        float_format="%.10f"
    )

    saved_pred_df = pd.read_csv(pred_path)

    validate_prediction_df(
        saved_pred_df,
        file_label=str(pred_path)
    )

    metric_row = {
        "Method": method,
        "Seed": seed,
        "Model": model,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "n_test": len(y),
        "test_file": str(test["path"]),
        "model_file": str(model_path),
        "prediction_file": str(pred_path)
    }

    return metric_row, saved_pred_df


# -----------------------------
# 9. COMBINE PREDICTIONS
# -----------------------------
def combine_prediction_files():
    prediction_files = sorted(
        PRED_DIR.glob("*_predictions.csv")
    )

    expected_file_count = TOTAL_EVALUATIONS

    if len(prediction_files) != expected_file_count:
        raise RuntimeError(
            f"Expected {expected_file_count} prediction files, "
            f"found {len(prediction_files)}"
        )

    frames = []
    seen_keys = set()

    for prediction_path in prediction_files:
        df = pd.read_csv(prediction_path)

        validate_prediction_df(
            df,
            file_label=str(prediction_path)
        )

        combinations = df[
            ["Method", "Seed", "Model"]
        ].drop_duplicates()

        if len(combinations) != 1:
            raise ValueError(
                f"{prediction_path}: expected exactly one "
                f"Method/Seed/Model combination"
            )

        row = combinations.iloc[0]

        key = (
            str(row["Method"]),
            int(row["Seed"]),
            str(row["Model"])
        )

        if key not in {
            (m, s, mod)
            for m in METHODS
            for s in SEEDS
            for mod in MODELS
        }:
            raise ValueError(
                f"{prediction_path}: unexpected key {key}"
            )

        if key in seen_keys:
            raise ValueError(
                f"Duplicate prediction experiment found: {key}"
            )

        seen_keys.add(key)
        frames.append(df)

    expected_keys = {
        (m, s, mod)
        for m in METHODS
        for s in SEEDS
        for mod in MODELS
    }

    if seen_keys != expected_keys:
        missing = sorted(expected_keys - seen_keys)
        extra = sorted(seen_keys - expected_keys)
        raise RuntimeError(
            f"Prediction coverage mismatch. "
            f"Missing={missing}; Extra={extra}"
        )

    combined_df = pd.concat(
        frames,
        axis=0,
        ignore_index=True
    )

    validate_prediction_df(
        combined_df,
        file_label="combined predictions before save"
    )

    combined_df.to_csv(
        PREDICTIONS_FILE,
        index=False,
        encoding=CSV_ENCODING,
        float_format="%.10f"
    )

    saved_combined_df = pd.read_csv(PREDICTIONS_FILE)

    validate_prediction_df(
        saved_combined_df,
        file_label=str(PREDICTIONS_FILE)
    )

    expected_rows = sum(len(df) for df in frames)

    if len(saved_combined_df) != expected_rows:
        raise RuntimeError(
            f"Combined row count mismatch: "
            f"expected {expected_rows}, "
            f"found {len(saved_combined_df)}"
        )

    print("\n[OK] Combined prediction file validated")
    print(f"     File: {PREDICTIONS_FILE}")
    print(f"     Rows: {len(saved_combined_df):,}")
    print(f"     Files: {len(prediction_files)}")

    return {
        "combined_prediction_rows": int(len(saved_combined_df)),
        "combined_prediction_files": int(len(prediction_files)),
        "combined_prediction_file": str(PREDICTIONS_FILE)
    }


# -----------------------------
# 10. COMPLETION TRACKING
# -----------------------------
def completed_keys():
    if not METRICS_FILE.exists():
        return set()

    df = pd.read_csv(METRICS_FILE)
    required = {"Method", "Seed", "Model"}

    if not required.issubset(df.columns):
        return set()

    return {
        (r.Method, int(r.Seed), r.Model)
        for r in df.itertuples()
    }


# -----------------------------
# 11. COMPARISON TABLE
# -----------------------------
def _validate_metrics_for_comparison(metrics_df):
    required = {
        "Method", "Seed", "Model",
        "RMSE", "MAE", "R2"
    }

    missing = sorted(required - set(metrics_df.columns))

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    if metrics_df.empty:
        raise ValueError(
            "Cannot create comparison table from empty metrics."
        )

    for column in ["RMSE", "MAE", "R2"]:
        numeric = pd.to_numeric(
            metrics_df[column],
            errors="coerce"
        )

        if numeric.isna().any():
            raise ValueError(
                f"Column '{column}' contains invalid values"
            )

        if not np.isfinite(
            numeric.to_numpy(dtype=np.float64)
        ).all():
            raise ValueError(
                f"Column '{column}' contains NaN or Inf"
            )

    duplicate_keys = metrics_df.duplicated(
        subset=["Method", "Seed", "Model"],
        keep=False
    )

    if duplicate_keys.any():
        duplicates = metrics_df.loc[
            duplicate_keys,
            ["Method", "Seed", "Model"]
        ].drop_duplicates()

        raise ValueError(
            "Duplicate Method/Seed/Model rows found:\n"
            + duplicates.to_string(index=False)
        )


def create_model_method_comparison(metrics_df):
    _validate_metrics_for_comparison(metrics_df)

    data = metrics_df.copy()

    for column in ["RMSE", "MAE", "R2"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    summary = (
        data.groupby(
            ["Method", "Model"],
            sort=True,
            dropna=False
        )
        .agg(
            Evaluation_Count=("Model", "size"),
            Mean_RMSE=("RMSE", "mean"),
            Std_RMSE=("RMSE", "std"),
            Mean_MAE=("MAE", "mean"),
            Std_MAE=("MAE", "std"),
            Mean_R2=("R2", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        MODEL_METHOD_COMPARISON_FILE,
        index=False,
        encoding=CSV_ENCODING
    )

    if (
        not MODEL_METHOD_COMPARISON_FILE.exists()
        or MODEL_METHOD_COMPARISON_FILE.stat().st_size == 0
    ):
        raise RuntimeError(
            "model_method_comparison.csv was not saved correctly"
        )

    print("\n[OK] Comparison table created")
    print(f"     File: {MODEL_METHOD_COMPARISON_FILE}")
    print(f"     Groups: {len(summary):,}")

    return {
        "model_method_comparison_rows": int(len(summary)),
        "model_method_comparison_file": str(
            MODEL_METHOD_COMPARISON_FILE
        )
    }


# -----------------------------
# 12. FINAL AUDIT
# -----------------------------
def final_audit(failures):
    expected = {
        (m, s, mod)
        for m in METHODS
        for s in SEEDS
        for mod in MODELS
    }

    actual = set()
    metrics_df = pd.DataFrame()

    if METRICS_FILE.exists():
        metrics_df = pd.read_csv(METRICS_FILE)

        if not metrics_df.empty:
            actual = {
                (r.Method, int(r.Seed), r.Model)
                for r in metrics_df.itertuples()
            }

    missing = sorted(expected - actual)
    extra = sorted(actual - expected)

    metrics_ok = (
        not metrics_df.empty
        and len(metrics_df) == len(actual)
        and len(actual) == TOTAL_EVALUATIONS
    )

    if metrics_ok:
        for column in ["RMSE", "MAE", "R2", "n_test"]:
            if column not in metrics_df.columns:
                metrics_ok = False
                break

            numeric = pd.to_numeric(
                metrics_df[column],
                errors="coerce"
            )

            if numeric.isna().any():
                metrics_ok = False
                break

            if not np.isfinite(
                numeric.to_numpy(dtype=np.float64)
            ).all():
                metrics_ok = False
                break

    status = {
        "timestamp": now(),
        "expected_evaluations": TOTAL_EVALUATIONS,
        "successful_evaluations": len(actual & expected),
        "failed_evaluations": len(failures),
        "missing_evaluations": len(missing),
        "extra_evaluations": len(extra),
        "missing_keys": [list(x) for x in missing],
        "extra_keys": [list(x) for x in extra],
        "metrics_valid": bool(metrics_ok),
        "test_set_used_for_training_or_selection": False,
        "completed": (
            len(actual & expected) == TOTAL_EVALUATIONS
            and not failures
            and not missing
            and not extra
            and metrics_ok
        )
    }

    return status, metrics_df


# -----------------------------
# 13. MAIN
# -----------------------------
def main():
    start_all = time.time()

    done = completed_keys()
    completed = len(done)

    failures = []
    durations = []

    print("=" * 70)
    print("STEP 10 — FINAL TEST EVALUATION")
    print("=" * 70)
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Expected evaluations: {TOTAL_EVALUATIONS}")
    print("Models:", ", ".join(MODELS))
    print("Methods:", ", ".join(METHODS))
    print("Seeds:", SEEDS)
    print("=" * 70)

    for method in METHODS:
        for seed in SEEDS:
            for model in MODELS:
                key = (method, seed, model)

                if key in done:
                    log_progress(
                        method,
                        seed,
                        model,
                        "SKIPPED_ALREADY_COMPLETED",
                        completed
                    )
                    continue

                t0 = time.time()

                try:
                    metric_row, _ = evaluate_one(
                        method,
                        seed,
                        model
                    )

                    append_csv(
                        METRICS_FILE,
                        metric_row,
                        list(metric_row.keys())
                    )

                    completed += 1
                    done.add(key)

                    duration = time.time() - t0
                    durations.append(duration)

                    eta = float(
                        np.mean(durations)
                        * (TOTAL_EVALUATIONS - completed)
                    )

                    log_progress(
                        method,
                        seed,
                        model,
                        "SUCCESS",
                        completed,
                        elapsed=duration,
                        eta=eta
                    )

                except Exception as exc:
                    error_text = (
                        f"{type(exc).__name__}: {exc}"
                    )

                    failure = {
                        "timestamp": now(),
                        "Method": method,
                        "Seed": seed,
                        "Model": model,
                        "error": error_text,
                        "traceback": traceback.format_exc(
                            limit=12
                        )
                    }

                    failures.append(failure)

                    append_csv(
                        FAILED_FILE,
                        failure,
                        list(failure.keys())
                    )

                    log_progress(
                        method,
                        seed,
                        model,
                        "FAILED",
                        completed,
                        error=error_text
                    )

                    if STOP_ON_FIRST_ERROR:
                        raise RuntimeError(
                            f"Step 10 stopped at "
                            f"{method} seed_{seed} {model}: "
                            f"{error_text}"
                        ) from exc

    status, metrics_df = final_audit(failures)

    if status["completed"]:
        combined_info = combine_prediction_files()
        comparison_info = create_model_method_comparison(
            metrics_df
        )

        status["prediction_combination_created"] = True
        status["comparison_tables_created"] = True
        status.update(combined_info)
        status.update(comparison_info)

    else:
        status["prediction_combination_created"] = False
        status["comparison_tables_created"] = False

        print(
            "\n[WARNING] Prediction combination and "
            "comparison tables were not created because "
            "the final audit did not pass."
        )

    status["total_runtime_seconds"] = (
        time.time() - start_all
    )

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            status,
            f,
            ensure_ascii=False,
            indent=2
        )

    if status["completed"]:
        COMPLETED_MARKER.write_text(
            f"Step 10 completed successfully at {now()}\n",
            encoding="utf-8"
        )

        print("\n" + "=" * 70)
        print("STEP 10 COMPLETED")
        print("All 75 evaluations passed the final audit.")
        print("=" * 70)

    else:
        if COMPLETED_MARKER.exists():
            COMPLETED_MARKER.unlink()

        print("\n" + "=" * 70)
        print("STEP 10 NOT COMPLETED")
        print("Final audit found missing/failed/invalid work.")
        print(json.dumps(status, ensure_ascii=False, indent=2))
        print("=" * 70)

    return status


if __name__ == "__main__":
    main()
