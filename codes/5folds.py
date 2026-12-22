# =============================================================================
# STEP 8 — 5-FOLD CROSS-VALIDATION
# =============================================================================
#
# Purpose:
#   Compare 5 QSRR models fairly using fixed baseline parameters.
#
# Models:
#   1. Random Forest
#   2. SVR
#   3. Gradient Boosting Regressor
#   4. XGBoost
#   5. M2 (selected new model)
#
# Design:
#   3 Methods × 5 Seeds × 5 Models × 5 Folds = 375 fits
#
# IMPORTANT:
#   - NO hyperparameter tuning
#   - NO test-set evaluation
#   - NO use of test_latent.csv
#   - NO modification of latent input files
#   - Same KFold splits are used for all 5 models within Method × Seed
#   - M2 uses the h_dim selected in STEP 8A
#   - M2 trains for exactly 20 epochs
#   - Results are saved incrementally
#   - Resume-safe
#   - Progress + ETA are displayed
#
# INPUT:
#   QSRR_Latent_Results_EndToEnd/final_model/latent_vectors/
#
# OUTPUT:
#   QSRR_Model_Results/STEP8_CV_FIXED_BASELINE/
#
# =============================================================================


# =============================================================================
# 0. PACKAGE INSTALLATION
# =============================================================================

import sys
import subprocess
import importlib.util


def install_if_missing(package_name, import_name=None):

    if import_name is None:
        import_name = package_name

    if importlib.util.find_spec(import_name) is None:

        print(
            f"[INSTALL] Installing {package_name} ..."
        )

        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                package_name,
            ]
        )


install_if_missing(
    "numpy",
    "numpy"
)

install_if_missing(
    "pandas",
    "pandas"
)

install_if_missing(
    "scikit-learn",
    "sklearn"
)

install_if_missing(
    "xgboost",
    "xgboost"
)

install_if_missing(
    "torch",
    "torch"
)


# =============================================================================
# 1. IMPORTS
# =============================================================================

from pathlib import Path

import os
import json
import math
import time
import random
import traceback
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.model_selection import KFold

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)

from sklearn.svm import SVR

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from xgboost import XGBRegressor


warnings.filterwarnings("ignore")


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

PROJECT_DIR = Path(
    "/content/drive/MyDrive/QSRR_Project"
)


# -----------------------------------------------------------------------------
# Input
# -----------------------------------------------------------------------------

LATENT_ROOT = (
    PROJECT_DIR
    / "QSRR_Latent_Results_EndToEnd"
    / "final_model"
    / "latent_vectors"
)


# -----------------------------------------------------------------------------
# Step 8A output
# Used ONLY to read the already-selected M2 h_dim.
# -----------------------------------------------------------------------------

HSEARCH_ROOT = (
    PROJECT_DIR
    / "QSRR_Model_Results"
    / "NEW_MODEL_HSEARCH"
)


# -----------------------------------------------------------------------------
# New Step 8 output
#
# New directory is intentional.
# It prevents old results made with different parameters from being mixed
# with this fixed-baseline CV experiment.
# -----------------------------------------------------------------------------

OUTPUT_ROOT = (
    PROJECT_DIR
    / "QSRR_Model_Results"
    / "STEP8_CV_FIXED_BASELINE"
)


# -----------------------------------------------------------------------------
# Methods / Seeds
# -----------------------------------------------------------------------------

METHODS = [
    "Random",
    "Scaffold",
    "MaxMin",
]


SEEDS = [
    1,
    2,
    3,
    4,
    5,
]


MODELS = [
    "RF",
    "SVR",
    "GBR",
    "XGB",
    "M2",
]


# -----------------------------------------------------------------------------
# Latent configuration
# -----------------------------------------------------------------------------

LATENT_DIM = 256

LATENT_COLUMNS = [
    f"Latent_{i:04d}"
    for i in range(
        1,
        LATENT_DIM + 1
    )
]


ID_COLUMN = "Original_Row_ID"

RT_COLUMN = "RT"


CSV_ENCODING = "utf-8-sig"


# -----------------------------------------------------------------------------
# Cross-validation
# -----------------------------------------------------------------------------

N_FOLDS = 5

KFOLD_RANDOM_STATE = 42

SHUFFLE = True


# -----------------------------------------------------------------------------
# RF
# -----------------------------------------------------------------------------

RF_N_ESTIMATORS = 100

RF_MAX_DEPTH = None

RF_MIN_SAMPLES_SPLIT = 2

RF_MIN_SAMPLES_LEAF = 1


# -----------------------------------------------------------------------------
# SVR
# -----------------------------------------------------------------------------

SVR_KERNEL = "rbf"

SVR_C = 1.0

SVR_EPSILON = 0.1

SVR_GAMMA = "scale"


# -----------------------------------------------------------------------------
# GBR
# -----------------------------------------------------------------------------

GBR_N_ESTIMATORS = 100

GBR_LEARNING_RATE = 0.3

GBR_MAX_DEPTH = 3

GBR_MIN_SAMPLES_SPLIT = 2


# -----------------------------------------------------------------------------
# XGBoost
# -----------------------------------------------------------------------------

XGB_N_ESTIMATORS = 100

XGB_LEARNING_RATE = 0.3

XGB_MAX_DEPTH = 6

XGB_MIN_CHILD_WEIGHT = 1


# -----------------------------------------------------------------------------
# M2
#
# These are the four fixed training parameters requested by the user.
# -----------------------------------------------------------------------------

M2_BATCH_SIZE = 1024

M2_LEARNING_RATE = 0.001

M2_WEIGHT_DECAY = 1e-5

M2_EPOCHS = 20


# -----------------------------------------------------------------------------
# M2 architecture inherited from Step 8A
# -----------------------------------------------------------------------------

M2_DROPOUT = 0.10

M2_GRADIENT_CLIP = 5.0


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------

MODEL_SEED_BASE = 2026


# -----------------------------------------------------------------------------
# Resume
# -----------------------------------------------------------------------------

FORCE_RERUN = False


# -----------------------------------------------------------------------------
# PyTorch
# -----------------------------------------------------------------------------

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# -----------------------------------------------------------------------------
# M2 DataLoader
# -----------------------------------------------------------------------------

NUM_WORKERS = 0

PIN_MEMORY = torch.cuda.is_available()


# =============================================================================
# 3. TOTAL EXPERIMENT COUNT
# =============================================================================

TOTAL_FITS = (
    len(METHODS)
    * len(SEEDS)
    * len(MODELS)
    * N_FOLDS
)


# Expected:
# 3 × 5 × 5 × 5 = 375

assert TOTAL_FITS == 375


# =============================================================================
# 4. DISPLAY
# =============================================================================

print()
print("=" * 95)
print("STEP 8 — 5-FOLD CROSS-VALIDATION")
print("=" * 95)

print(
    f"Project directory : {PROJECT_DIR}"
)

print(
    f"Latent root       : {LATENT_ROOT}"
)

print(
    f"H-search root     : {HSEARCH_ROOT}"
)

print(
    f"Output root       : {OUTPUT_ROOT}"
)

print(
    f"Latent dimension  : {LATENT_DIM}"
)

print(
    f"Methods           : {METHODS}"
)

print(
    f"Seeds             : {SEEDS}"
)

print(
    f"Models            : {MODELS}"
)

print(
    f"Folds             : {N_FOLDS}"
)

print(
    f"Total fits        : {TOTAL_FITS}"
)

print(
    f"Device            : {DEVICE}"
)

print()
print("TEST SET:")
print("  NOT USED")
print("  test_latent.csv will NOT be loaded.")
print()


# =============================================================================
# 5. PATH VALIDATION
# =============================================================================

if not PROJECT_DIR.exists():

    raise FileNotFoundError(
        f"Project directory not found:\n{PROJECT_DIR}"
    )


if not LATENT_ROOT.exists():

    raise FileNotFoundError(
        f"Latent root not found:\n{LATENT_ROOT}"
    )


# Create only the NEW Step 8 output directory.
OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# 6. RANDOM SEED
# =============================================================================

def set_global_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# =============================================================================
# 7. ATOMIC SAVE FUNCTIONS
# =============================================================================

def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    temp_path.replace(path)


def save_dataframe(df, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    df.to_csv(
        temp_path,
        index=False,
        encoding=CSV_ENCODING
    )

    temp_path.replace(path)


# =============================================================================
# 8. PATH HELPERS
# =============================================================================

def train_latent_path(
    method,
    seed
):

    return (
        LATENT_ROOT
        / method
        / f"seed_{seed}"
        / "train_latent.csv"
    )


def h_selection_path(
    method,
    seed
):

    return (
        HSEARCH_ROOT
        / "M2_H_SEARCH"
        / method
        / f"seed_{seed}"
        / "selected_h.json"
    )


def fold_output_dir(
    model,
    method,
    seed,
    fold
):

    return (
        OUTPUT_ROOT
        / model
        / method
        / f"seed_{seed}"
        / f"fold_{fold}"
    )


def fold_metrics_path(
    model,
    method,
    seed,
    fold
):

    return (
        fold_output_dir(
            model,
            method,
            seed,
            fold
        )
        / "metrics.json"
    )


def fold_complete_path(
    model,
    method,
    seed,
    fold
):

    return (
        fold_output_dir(
            model,
            method,
            seed,
            fold
        )
        / "COMPLETED.json"
    )


def fold_error_path(
    model,
    method,
    seed,
    fold
):

    return (
        fold_output_dir(
            model,
            method,
            seed,
            fold
        )
        / "ERROR.json"
    )


def m2_checkpoint_path(
    method,
    seed,
    fold
):

    return (
        fold_output_dir(
            "M2",
            method,
            seed,
            fold
        )
        / "m2_checkpoint.pt"
    )


def m2_history_path(
    method,
    seed,
    fold
):

    return (
        fold_output_dir(
            "M2",
            method,
            seed,
            fold
        )
        / "m2_history.csv"
    )


# =============================================================================
# 9. LOAD LATENT TRAIN DATA
# =============================================================================

def load_train_latent(
    method,
    seed
):

    path = train_latent_path(
        method,
        seed
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Training latent file not found:\n{path}"
        )

    df = pd.read_csv(
        path,
        encoding=CSV_ENCODING
    )

    required = [
        ID_COLUMN,
        *LATENT_COLUMNS,
        RT_COLUMN,
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{method}/seed_{seed}: "
            f"missing required columns:\n{missing}"
        )

    # ---------------------------------------------------------
    # ID validation
    # ---------------------------------------------------------

    ids = pd.to_numeric(
        df[ID_COLUMN],
        errors="coerce"
    )

    if ids.isna().any():

        raise ValueError(
            f"{method}/seed_{seed}: "
            f"{ID_COLUMN} contains invalid values."
        )

    if ids.duplicated().any():

        raise ValueError(
            f"{method}/seed_{seed}: "
            f"duplicate {ID_COLUMN} values detected."
        )

    # ---------------------------------------------------------
    # Latent validation
    # ---------------------------------------------------------

    X = df[
        LATENT_COLUMNS
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if X.isna().any().any():

        raise ValueError(
            f"{method}/seed_{seed}: "
            "Latent columns contain NaN/non-numeric values."
        )

    X_array = X.to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(
        X_array
    ).all():

        raise ValueError(
            f"{method}/seed_{seed}: "
            "Latent columns contain non-finite values."
        )

    # ---------------------------------------------------------
    # RT validation
    # ---------------------------------------------------------

    y = pd.to_numeric(
        df[RT_COLUMN],
        errors="coerce"
    )

    if y.isna().any():

        raise ValueError(
            f"{method}/seed_{seed}: "
            "RT contains NaN/non-numeric values."
        )

    y_array = y.to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(
        y_array
    ).all():

        raise ValueError(
            f"{method}/seed_{seed}: "
            "RT contains non-finite values."
        )

    return (
        df,
        X_array,
        y_array
    )


# =============================================================================
# 10. LOAD SELECTED M2 h_dim
# =============================================================================

def load_selected_m2_h(
    method,
    seed
):

    path = h_selection_path(
        method,
        seed
    )

    if not path.exists():

        raise FileNotFoundError(
            "Step 8A selected_h.json not found.\n"
            f"Expected:\n{path}\n\n"
            "Step 8 will NOT invent an h_dim."
        )

    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

        record = json.load(f)

    if "selected_h_dim" not in record:

        raise ValueError(
            f"'selected_h_dim' not found in:\n{path}"
        )

    h_dim = int(
        record["selected_h_dim"]
    )

    if h_dim not in [
        64,
        128,
        256
    ]:

        raise ValueError(
            f"Invalid M2 h_dim={h_dim} in:\n{path}"
        )

    return h_dim


# =============================================================================
# 11. METRICS
# =============================================================================

def calculate_metrics(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    rmse = math.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return {
        "r2": float(r2),
        "rmse": float(rmse),
        "mae": float(mae)
    }


# =============================================================================
# 12. M2 MODEL
# =============================================================================
#
# This is the M2 architecture actually used in Step 8A.
#
# Latent 256
#      ↓
# 256 → 128 → h_dim
#      ↓
# two interaction branches
#      ↓
# element-wise multiplication
#      ↓
# fusion
#      ↓
# Base RT
#
# dropout=0.10 is inherited architecture, not an additional Step 8
# hyperparameter search.
# =============================================================================

class M2Model(
    nn.Module
):

    def __init__(
        self,
        input_dim=256,
        h_dim=64
    ):

        super().__init__()

        self.h_dim = int(
            h_dim
        )

        self.backbone = nn.Sequential(

            nn.Linear(
                input_dim,
                256
            ),

            nn.GELU(),

            nn.Dropout(
                p=M2_DROPOUT
            ),

            nn.Linear(
                256,
                128
            ),

            nn.GELU(),

            nn.Dropout(
                p=M2_DROPOUT
            ),

            nn.Linear(
                128,
                self.h_dim
            ),

            nn.GELU(),
        )


        self.interaction_a = nn.Linear(
            self.h_dim,
            self.h_dim
        )


        self.interaction_b = nn.Linear(
            self.h_dim,
            self.h_dim
        )


        self.fusion = nn.Sequential(

            nn.Linear(
                self.h_dim * 2,
                self.h_dim
            ),

            nn.GELU(),

            nn.Dropout(
                p=M2_DROPOUT
            ),
        )


        self.base_head = nn.Linear(
            self.h_dim,
            1
        )


    def forward_features(
        self,
        x
    ):

        h = self.backbone(
            x
        )

        a = self.interaction_a(
            h
        )

        b = self.interaction_b(
            h
        )

        interaction = (
            a * b
        )

        combined = torch.cat(
            [
                h,
                interaction
            ],
            dim=1
        )

        return self.fusion(
            combined
        )


    def forward(
        self,
        x
    ):

        return self.base_head(
            self.forward_features(x)
        )


# =============================================================================
# 13. MODEL BUILDERS
# =============================================================================

def build_sklearn_model(
    model_name,
    model_seed
):

    if model_name == "RF":

        return RandomForestRegressor(

            n_estimators=RF_N_ESTIMATORS,

            max_depth=RF_MAX_DEPTH,

            min_samples_split=RF_MIN_SAMPLES_SPLIT,

            min_samples_leaf=RF_MIN_SAMPLES_LEAF,

            max_features=1.0,

            random_state=model_seed,

            n_jobs=-1
        )


    if model_name == "SVR":

        return SVR(

            kernel=SVR_KERNEL,

            C=SVR_C,

            epsilon=SVR_EPSILON,

            gamma=SVR_GAMMA
        )


    if model_name == "GBR":

        return GradientBoostingRegressor(

            n_estimators=GBR_N_ESTIMATORS,

            learning_rate=GBR_LEARNING_RATE,

            max_depth=GBR_MAX_DEPTH,

            min_samples_split=GBR_MIN_SAMPLES_SPLIT,

            min_samples_leaf=1,

            loss="squared_error",

            random_state=model_seed
        )


    if model_name == "XGB":

        return XGBRegressor(

            n_estimators=XGB_N_ESTIMATORS,

            learning_rate=XGB_LEARNING_RATE,

            max_depth=XGB_MAX_DEPTH,

            min_child_weight=XGB_MIN_CHILD_WEIGHT,

            subsample=1.0,

            colsample_bytree=1.0,

            objective="reg:squarederror",

            random_state=model_seed,

            n_jobs=-1,

            tree_method="hist"
        )


    raise ValueError(
        f"Unknown sklearn model: {model_name}"
    )


# =============================================================================
# 14. M2 DATASET
# =============================================================================

class M2Dataset(
    torch.utils.data.Dataset
):

    def __init__(
        self,
        X,
        y
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y.reshape(-1, 1),
            dtype=torch.float32
        )


    def __len__(
        self
    ):

        return len(
            self.X
        )


    def __getitem__(
        self,
        index
    ):

        return (
            self.X[index],
            self.y[index]
        )


# =============================================================================
# 15. M2 EPOCH
# =============================================================================

def run_m2_epoch(
    model,
    loader,
    optimizer=None
):

    training = (
        optimizer is not None
    )

    if training:

        model.train()

    else:

        model.eval()


    total_loss = 0.0

    sample_count = 0

    y_true_all = []

    y_pred_all = []


    for (
        X_batch,
        y_batch
    ) in loader:

        X_batch = X_batch.to(
            DEVICE,
            non_blocking=True
        )

        y_batch = y_batch.to(
            DEVICE,
            non_blocking=True
        )


        if training:

            optimizer.zero_grad(
                set_to_none=True
            )


        with torch.set_grad_enabled(
            training
        ):

            prediction = model(
                X_batch
            )

            loss = nn.functional.mse_loss(
                prediction,
                y_batch
            )


            if training:

                loss.backward()


                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=M2_GRADIENT_CLIP
                )


                optimizer.step()


        batch_size = (
            X_batch.shape[0]
        )


        total_loss += (
            loss.item()
            * batch_size
        )


        sample_count += (
            batch_size
        )


        y_true_all.append(
            y_batch.detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )


        y_pred_all.append(
            prediction.detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )


    if sample_count == 0:

        raise RuntimeError(
            "Empty DataLoader."
        )


    y_true_all = np.concatenate(
        y_true_all
    )

    y_pred_all = np.concatenate(
        y_pred_all
    )


    metrics = calculate_metrics(
        y_true_all,
        y_pred_all
    )


    metrics[
        "loss"
    ] = float(
        total_loss
        / sample_count
    )


    return metrics


# =============================================================================
# 16. PROGRESS
# =============================================================================

def format_seconds(
    seconds
):

    if (
        seconds is None
        or not np.isfinite(seconds)
    ):

        return "--:--:--"


    seconds = max(
        0,
        int(seconds)
    )


    hours = (
        seconds
        // 3600
    )

    minutes = (
        seconds
        % 3600
        // 60
    )

    secs = (
        seconds
        % 60
    )


    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}"
    )


def print_progress(
    completed,
    total,
    start_time,
    model,
    method,
    seed,
    fold
):

    elapsed = (
        time.time()
        - start_time
    )


    if completed > 0:

        avg_time = (
            elapsed
            / completed
        )

        remaining = (
            total
            - completed
        )

        eta = (
            avg_time
            * remaining
        )

    else:

        eta = None


    percent = (
        completed
        / total
        * 100.0
    )


    print(
        "\r"
        + " " * 180,
        end=""
    )


    print(
        "\r"
        f"[PROGRESS] "
        f"{completed}/{total} "
        f"({percent:6.2f}%) | "
        f"{model} | "
        f"{method} | "
        f"Seed {seed} | "
        f"Fold {fold} | "
        f"Elapsed {format_seconds(elapsed)} | "
        f"ETA {format_seconds(eta)}",
        end="",
        flush=True
    )


# =============================================================================
# 17. COMPLETED FIT COUNT
# =============================================================================

def is_fold_completed(
    model,
    method,
    seed,
    fold
):

    return (
        fold_metrics_path(
            model,
            method,
            seed,
            fold
        ).exists()
        and
        fold_complete_path(
            model,
            method,
            seed,
            fold
        ).exists()
    )


def count_completed_fits():

    count = 0

    for model in MODELS:

        for method in METHODS:

            for seed in SEEDS:

                for fold in range(
                    1,
                    N_FOLDS + 1
                ):

                    if is_fold_completed(
                        model,
                        method,
                        seed,
                        fold
                    ):

                        count += 1

    return count


# =============================================================================
# 18. RUN SKLEARN FOLD
# =============================================================================

def run_sklearn_fold(
    model_name,
    method,
    seed,
    fold,
    X_train,
    y_train,
    X_val,
    y_val,
    model_seed
):

    output_dir = fold_output_dir(
        model_name,
        method,
        seed,
        fold
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    model = build_sklearn_model(
        model_name,
        model_seed
    )


    start = time.time()


    model.fit(
        X_train,
        y_train
    )


    train_pred = model.predict(
        X_train
    )

    val_pred = model.predict(
        X_val
    )


    train_metrics = calculate_metrics(
        y_train,
        train_pred
    )

    val_metrics = calculate_metrics(
        y_val,
        val_pred
    )


    elapsed = (
        time.time()
        - start
    )


    result = {

        "model": model_name,

        "method": method,

        "seed": int(seed),

        "fold": int(fold),

        "train_n": int(
            len(y_train)
        ),

        "validation_n": int(
            len(y_val)
        ),

        "train_r2": train_metrics["r2"],

        "train_rmse": train_metrics["rmse"],

        "train_mae": train_metrics["mae"],

        "val_r2": val_metrics["r2"],

        "val_rmse": val_metrics["rmse"],

        "val_mae": val_metrics["mae"],

        "training_time_sec": float(
            elapsed
        ),

        "test_used": False,

        "status": "completed",
    }


    save_json(
        fold_metrics_path(
            model_name,
            method,
            seed,
            fold
        ),
        result
    )


    save_json(
        fold_complete_path(
            model_name,
            method,
            seed,
            fold
        ),
        {
            "status": "completed",

            "model": model_name,

            "method": method,

            "seed": int(seed),

            "fold": int(fold),

            "completed_at":
                time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

            "test_used": False,
        }
    )


# =============================================================================
# 19. RUN M2 FOLD
# =============================================================================

def run_m2_fold(
    method,
    seed,
    fold,
    X_train,
    y_train,
    X_val,
    y_val,
    h_dim,
    model_seed
):

    output_dir = fold_output_dir(
        "M2",
        method,
        seed,
        fold
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    checkpoint_path = m2_checkpoint_path(
        method,
        seed,
        fold
    )


    history_file = m2_history_path(
        method,
        seed,
        fold
    )


    model = M2Model(
        input_dim=LATENT_DIM,
        h_dim=h_dim
    ).to(
        DEVICE
    )


    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=M2_LEARNING_RATE,

        weight_decay=M2_WEIGHT_DECAY
    )


    start_epoch = 0

    history = []


    # -------------------------------------------------------------------------
    # Resume interrupted M2 fold
    # -------------------------------------------------------------------------

    if (
        not FORCE_RERUN
        and checkpoint_path.exists()
    ):

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )


        model.load_state_dict(
            checkpoint[
                "model_state"
            ]
        )


        optimizer.load_state_dict(
            checkpoint[
                "optimizer_state"
            ]
        )


        start_epoch = int(
            checkpoint[
                "epoch"
            ]
        )


        history = checkpoint.get(
            "history",
            []
        )


        print(
            f"\n[M2 RESUME] "
            f"{method} | "
            f"Seed {seed} | "
            f"Fold {fold} | "
            f"Resume from epoch "
            f"{start_epoch + 1}"
        )


    # -------------------------------------------------------------------------
    # DataLoaders
    # -------------------------------------------------------------------------

    train_dataset = M2Dataset(
        X_train,
        y_train
    )


    val_dataset = M2Dataset(
        X_val,
        y_val
    )


    train_loader = torch.utils.data.DataLoader(

        train_dataset,

        batch_size=M2_BATCH_SIZE,

        shuffle=True,

        num_workers=NUM_WORKERS,

        pin_memory=PIN_MEMORY
    )


    val_loader = torch.utils.data.DataLoader(

        val_dataset,

        batch_size=M2_BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=PIN_MEMORY
    )


    start = time.time()


    # -------------------------------------------------------------------------
    # EXACTLY 20 EPOCHS
    # -------------------------------------------------------------------------

    for epoch in range(
        start_epoch,
        M2_EPOCHS
    ):

        train_metrics = run_m2_epoch(

            model,

            train_loader,

            optimizer=optimizer
        )


        val_metrics = run_m2_epoch(

            model,

            val_loader,

            optimizer=None
        )


        epoch_record = {

            "epoch": int(
                epoch + 1
            ),

            "train_loss":
                train_metrics["loss"],

            "train_r2":
                train_metrics["r2"],

            "train_rmse":
                train_metrics["rmse"],

            "train_mae":
                train_metrics["mae"],

            "val_loss":
                val_metrics["loss"],

            "val_r2":
                val_metrics["r2"],

            "val_rmse":
                val_metrics["rmse"],

            "val_mae":
                val_metrics["mae"],
        }


        history.append(
            epoch_record
        )


        # -------------------------------------------------------------
        # Save history every epoch
        # -------------------------------------------------------------

        history_df = pd.DataFrame(
            history
        )


        save_dataframe(
            history_df,
            history_file
        )


        # -------------------------------------------------------------
        # Save checkpoint every epoch
        # -------------------------------------------------------------

        torch.save(

            {

                "epoch":
                    int(epoch + 1),

                "model_state":
                    model.state_dict(),

                "optimizer_state":
                    optimizer.state_dict(),

                "history":
                    history,

                "model":
                    "M2",

                "method":
                    method,

                "seed":
                    int(seed),

                "fold":
                    int(fold),

                "h_dim":
                    int(h_dim),

                "test_used":
                    False,

            },

            checkpoint_path
        )


        print(
            "\n"
            f"    M2 Epoch "
            f"{epoch + 1:02d}/{M2_EPOCHS} | "
            f"Train RMSE="
            f"{train_metrics['rmse']:.4f} | "
            f"Val RMSE="
            f"{val_metrics['rmse']:.4f} | "
            f"Val MAE="
            f"{val_metrics['mae']:.4f} | "
            f"Val R²="
            f"{val_metrics['r2']:.4f}"
        )


    # -------------------------------------------------------------------------
    # Final epoch result
    # -------------------------------------------------------------------------

    final_record = history[-1]


    elapsed = (
        time.time()
        - start
    )


    result = {

        "model": "M2",

        "method": method,

        "seed": int(seed),

        "fold": int(fold),

        "h_dim": int(h_dim),

        "train_n": int(
            len(y_train)
        ),

        "validation_n": int(
            len(y_val)
        ),

        "train_r2":
            float(
                final_record["train_r2"]
            ),

        "train_rmse":
            float(
                final_record["train_rmse"]
            ),

        "train_mae":
            float(
                final_record["train_mae"]
            ),

        "val_r2":
            float(
                final_record["val_r2"]
            ),

        "val_rmse":
            float(
                final_record["val_rmse"]
            ),

        "val_mae":
            float(
                final_record["val_mae"]
            ),

        "training_time_sec":
            float(elapsed),

        "epochs":
            int(M2_EPOCHS),

        "batch_size":
            int(M2_BATCH_SIZE),

        "learning_rate":
            float(M2_LEARNING_RATE),

        "weight_decay":
            float(M2_WEIGHT_DECAY),

        "test_used":
            False,

        "status":
            "completed",
    }


    save_json(
        fold_metrics_path(
            "M2",
            method,
            seed,
            fold
        ),
        result
    )


    save_json(
        fold_complete_path(
            "M2",
            method,
            seed,
            fold
        ),
        {

            "status":
                "completed",

            "model":
                "M2",

            "method":
                method,

            "seed":
                int(seed),

            "fold":
                int(fold),

            "h_dim":
                int(h_dim),

            "epochs":
                int(M2_EPOCHS),

            "test_used":
                False,

            "completed_at":
                time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
        }
    )


# =============================================================================
# 20. COLLECT RESULTS
# =============================================================================

def collect_results():

    records = []


    for model in MODELS:

        for method in METHODS:

            for seed in SEEDS:

                for fold in range(
                    1,
                    N_FOLDS + 1
                ):

                    path = fold_metrics_path(
                        model,
                        method,
                        seed,
                        fold
                    )


                    if not path.exists():

                        continue


                    try:

                        with path.open(
                            "r",
                            encoding="utf-8"
                        ) as f:

                            record = json.load(
                                f
                            )


                        if record.get(
                            "status"
                        ) == "completed":

                            records.append(
                                record
                            )

                    except Exception:

                        continue


    if not records:

        return pd.DataFrame()


    return pd.DataFrame(
        records
    )


# =============================================================================
# 21. SAVE GLOBAL RESULTS
# =============================================================================

def save_global_results():

    df = collect_results()


    if df.empty:

        return df


    save_dataframe(
        df,
        OUTPUT_ROOT
        / "cv_all_fold_results.csv"
    )


    # -------------------------------------------------------------------------
    # Model summary
    # -------------------------------------------------------------------------

    model_summary = (

        df.groupby(
            "model"
        )[

            [
                "val_r2",
                "val_rmse",
                "val_mae",
                "training_time_sec",
            ]

        ]

        .agg(
            [
                "mean",
                "std",
            ]
        )

    )


    model_summary.columns = [

        f"{metric}_{stat}"

        for metric, stat

        in model_summary.columns

    ]


    model_summary = (
        model_summary
        .reset_index()
    )


    save_dataframe(
        model_summary,
        OUTPUT_ROOT
        / "cv_summary_by_model.csv"
    )


    # -------------------------------------------------------------------------
    # Model × Method summary
    # -------------------------------------------------------------------------

    method_summary = (

        df.groupby(
            [
                "model",
                "method",
            ]
        )[

            [
                "val_r2",
                "val_rmse",
                "val_mae",
                "training_time_sec",
            ]

        ]

        .agg(
            [
                "mean",
                "std",
            ]
        )

    )


    method_summary.columns = [

        f"{metric}_{stat}"

        for metric, stat

        in method_summary.columns

    ]


    method_summary = (
        method_summary
        .reset_index()
    )


    save_dataframe(
        method_summary,
        OUTPUT_ROOT
        / "cv_summary_by_model_and_method.csv"
    )


    # -------------------------------------------------------------------------
    # Model × Method × Seed summary
    # -------------------------------------------------------------------------

    seed_summary = (

        df.groupby(
            [
                "model",
                "method",
                "seed",
            ]
        )[

            [
                "val_r2",
                "val_rmse",
                "val_mae",
            ]

        ]

        .mean()

        .reset_index()

    )


    save_dataframe(
        seed_summary,
        OUTPUT_ROOT
        / "cv_summary_by_model_method_seed.csv"
    )


    return df


# =============================================================================
# 22. MAIN CV LOOP
# =============================================================================

overall_start = time.time()


completed_before = (
    count_completed_fits()
)


print()
print("=" * 95)
print("START")
print("=" * 95)

print(
    f"Already completed: "
    f"{completed_before}/{TOTAL_FITS}"
)

print(
    "Test data: NOT USED"
)

print(
    "Hyperparameter tuning: NOT USED"
)

print()


completed_counter = completed_before


# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------

for method in METHODS:

    for seed in SEEDS:

        print()
        print(
            "-" * 95
        )

        print(
            f"METHOD = {method} | "
            f"SEED = {seed}"
        )

        print(
            "-" * 95
        )


        # ---------------------------------------------------------------------
        # Load ONLY train_latent.csv
        # ---------------------------------------------------------------------

        try:

            df, X, y = load_train_latent(
                method,
                seed
            )

        except Exception as exc:

            print(
                f"\n[DATA ERROR] "
                f"{method}/seed_{seed}"
            )

            print(
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            traceback.print_exc()

            continue


        print(
            f"Train samples: "
            f"{len(df):,}"
        )

        print(
            f"Latent shape: "
            f"{X.shape}"
        )


        # ---------------------------------------------------------------------
        # Load selected M2 h_dim
        # ---------------------------------------------------------------------

        try:

            m2_h_dim = load_selected_m2_h(
                method,
                seed
            )

        except Exception as exc:

            print(
                f"\n[M2 h_dim ERROR] "
                f"{method}/seed_{seed}"
            )

            print(
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            traceback.print_exc()

            continue


        print(
            f"M2 selected h_dim = "
            f"{m2_h_dim}"
        )


        # ---------------------------------------------------------------------
        # Create ONE KFold splitter for this Method × Seed
        #
        # Same folds are reused by all 5 models.
        # ---------------------------------------------------------------------

        kfold = KFold(

            n_splits=N_FOLDS,

            shuffle=SHUFFLE,

            random_state=KFOLD_RANDOM_STATE
        )


        splits = list(
            kfold.split(X)
        )


        # ---------------------------------------------------------------------
        # Verify exactly 5 folds
        # ---------------------------------------------------------------------

        if len(splits) != N_FOLDS:

            raise RuntimeError(
                f"Expected {N_FOLDS} folds, "
                f"got {len(splits)}."
            )


        # ---------------------------------------------------------------------
        # Run all models on the SAME folds
        # ---------------------------------------------------------------------

        for fold_number, (
            train_idx,
            val_idx
        ) in enumerate(
            splits,
            start=1
        ):


            X_train = X[
                train_idx
            ]

            y_train = y[
                train_idx
            ]


            X_val = X[
                val_idx
            ]

            y_val = y[
                val_idx
            ]


            print()
            print(
                f"[FOLD {fold_number}/{N_FOLDS}] "
                f"Train={len(train_idx):,} | "
                f"Validation={len(val_idx):,}"
            )


            # =================================================================
            # MODEL LOOP
            # =================================================================

            for model_name in MODELS:


                # -------------------------------------------------------------
                # Resume
                # -------------------------------------------------------------

                if (
                    not FORCE_RERUN
                    and is_fold_completed(
                        model_name,
                        method,
                        seed,
                        fold_number
                    )
                ):

                    completed_counter += 0

                    print_progress(

                        completed_counter,

                        TOTAL_FITS,

                        overall_start,

                        model_name,

                        method,

                        seed,

                        fold_number
                    )

                    continue


                # -------------------------------------------------------------
                # Model-specific seed
                # -------------------------------------------------------------

                model_seed = (
                    MODEL_SEED_BASE
                    + seed * 100
                    + fold_number * 10
                )


                set_global_seed(
                    model_seed
                )


                # -------------------------------------------------------------
                # Output directory
                # -------------------------------------------------------------

                output_dir = fold_output_dir(

                    model_name,

                    method,

                    seed,

                    fold_number
                )


                output_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )


                # Remove stale error marker only for this new attempt.
                error_file = fold_error_path(
                    model_name,
                    method,
                    seed,
                    fold_number
                )


                if error_file.exists():

                    try:

                        error_file.unlink()

                    except Exception:

                        pass


                # -------------------------------------------------------------
                # Run model
                # -------------------------------------------------------------

                try:

                    print_progress(

                        completed_counter,

                        TOTAL_FITS,

                        overall_start,

                        model_name,

                        method,

                        seed,

                        fold_number
                    )


                    if model_name == "M2":

                        run_m2_fold(

                            method,

                            seed,

                            fold_number,

                            X_train,

                            y_train,

                            X_val,

                            y_val,

                            m2_h_dim,

                            model_seed
                        )


                    else:

                        run_sklearn_fold(

                            model_name,

                            method,

                            seed,

                            fold_number,

                            X_train,

                            y_train,

                            X_val,

                            y_val,

                            model_seed
                        )


                    completed_counter += 1


                    print_progress(

                        completed_counter,

                        TOTAL_FITS,

                        overall_start,

                        model_name,

                        method,

                        seed,

                        fold_number
                    )


                    print()


                    # ---------------------------------------------------------
                    # Save global results immediately after every completed fit
                    # ---------------------------------------------------------

                    save_global_results()


                except Exception as exc:

                    print()
                    print(
                        "\n[MODEL ERROR]"
                    )

                    print(
                        f"Model  : {model_name}"
                    )

                    print(
                        f"Method : {method}"
                    )

                    print(
                        f"Seed   : {seed}"
                    )

                    print(
                        f"Fold   : {fold_number}"
                    )

                    print(
                        f"Error  : "
                        f"{type(exc).__name__}: {exc}"
                    )


                    save_json(

                        error_file,

                        {

                            "status":
                                "error",

                            "model":
                                model_name,

                            "method":
                                method,

                            "seed":
                                int(seed),

                            "fold":
                                int(fold_number),

                            "error_type":
                                type(exc).__name__,

                            "error":
                                str(exc),

                            "time":
                                time.strftime(
                                    "%Y-%m-%d %H:%M:%S"
                                ),
                        }
                    )


                    traceback.print_exc()


# =============================================================================
# 23. FINAL COLLECTION
# =============================================================================

print()
print()
print("=" * 95)
print("COLLECTING FINAL CV RESULTS")
print("=" * 95)


results_df = save_global_results()


if results_df.empty:

    print(
        "No completed CV results were found."
    )

else:

    print(
        f"Completed fits: "
        f"{len(results_df)}/{TOTAL_FITS}"
    )


# =============================================================================
# 24. FINAL MODEL COMPARISON
# =============================================================================

if not results_df.empty:

    model_summary = (

        results_df.groupby(
            "model"
        )

        .agg(

            n_folds=(
                "val_rmse",
                "count"
            ),

            mean_val_rmse=(
                "val_rmse",
                "mean"
            ),

            sd_val_rmse=(
                "val_rmse",
                "std"
            ),

            mean_val_mae=(
                "val_mae",
                "mean"
            ),

            sd_val_mae=(
                "val_mae",
                "std"
            ),

            mean_val_r2=(
                "val_r2",
                "mean"
            ),

            sd_val_r2=(
                "val_r2",
                "std"
            ),

            mean_time_sec=(
                "training_time_sec",
                "mean"
            ),
        )

        .reset_index()
    )


    # -------------------------------------------------------------------------
    # Required complete count
    #
    # Each model should have:
    # 3 Methods × 5 Seeds × 5 Folds = 75 folds
    # -------------------------------------------------------------------------

    expected_per_model = (
        len(METHODS)
        * len(SEEDS)
        * N_FOLDS
    )


    model_summary[
        "expected_folds"
    ] = expected_per_model


    model_summary[
        "complete"
    ] = (
        model_summary[
            "n_folds"
        ]
        == expected_per_model
    )


    save_dataframe(

        model_summary,

        OUTPUT_ROOT
        / "FINAL_CV_MODEL_COMPARISON.csv"
    )


    # -------------------------------------------------------------------------
    # Print
    # -------------------------------------------------------------------------

    print()
    print(
        "=" * 95
    )

    print(
        "FINAL 5-FOLD CV SUMMARY"
    )

    print(
        "=" * 95
    )

    print(
        model_summary.to_string(
            index=False
        )
    )


# =============================================================================
# 25. GLOBAL COMPLETENESS CHECK
# =============================================================================

expected_total = TOTAL_FITS

actual_total = (
    len(results_df)
    if not results_df.empty
    else 0
)


complete_workflow = (
    actual_total
    == expected_total
)


save_json(

    OUTPUT_ROOT
    / "STEP8_CV_STATUS.json",

    {

        "step":
            "STEP 8",

        "status":
            "completed"
            if complete_workflow
            else "incomplete",

        "expected_fits":
            int(expected_total),

        "completed_fits":
            int(actual_total),

        "methods":
            METHODS,

        "seeds":
            SEEDS,

        "models":
            MODELS,

        "n_folds":
            int(N_FOLDS),

        "kfold_shuffle":
            bool(SHUFFLE),

        "kfold_random_state":
            int(KFOLD_RANDOM_STATE),

        "test_used":
            False,

        "hyperparameter_tuning":
            False,

        "latent_dimension":
            int(LATENT_DIM),

        "m2_epochs":
            int(M2_EPOCHS),

        "m2_batch_size":
            int(M2_BATCH_SIZE),

        "m2_learning_rate":
            float(M2_LEARNING_RATE),

        "m2_weight_decay":
            float(M2_WEIGHT_DECAY),

        "completed_at":
            time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
    }
)


# =============================================================================
# 26. FINAL MESSAGE
# =============================================================================

total_elapsed = (
    time.time()
    - overall_start
)


print()
print()
print("=" * 95)

if complete_workflow:

    print(
        "STEP 8 — 5-FOLD CROSS-VALIDATION COMPLETED"
    )

else:

    print(
        "STEP 8 — RUN INCOMPLETE / RESUME AVAILABLE"
    )

print(
    "=" * 95
)


print(
    f"Completed fits : "
    f"{actual_total}/{expected_total}"
)


print(
    f"Elapsed time   : "
    f"{format_seconds(total_elapsed)}"
)


print(
    f"Output         : "
    f"{OUTPUT_ROOT}"
)


print()
print(
    "Main files:"
)

print(
    OUTPUT_ROOT
    / "cv_all_fold_results.csv"
)

print(
    OUTPUT_ROOT
    / "cv_summary_by_model.csv"
)

print(
    OUTPUT_ROOT
    / "cv_summary_by_model_and_method.csv"
)

print(
    OUTPUT_ROOT
    / "cv_summary_by_model_method_seed.csv"
)

print(
    OUTPUT_ROOT
    / "FINAL_CV_MODEL_COMPARISON.csv"
)

print(
    OUTPUT_ROOT
    / "STEP8_CV_STATUS.json"
)


print()
print(
    "IMPORTANT:"
)

print(
    "1. Test 20% was NOT loaded."
)

print(
    "2. No hyperparameter tuning was performed."
)

print(
    "3. Same 5 folds were used for all models within each Method × Seed."
)

print(
    "4. Latent input files were read only and were NOT modified."
)

print(
    "5. M2 uses the h_dim selected previously in STEP 8A."
)

print(
    "6. M2 trains for exactly 20 epochs."
)

print("=" * 95)