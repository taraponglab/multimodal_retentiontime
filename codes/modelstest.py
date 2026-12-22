# ================================================================
# STEP 7 — NEW QSRR MODEL ABLATION
# ================================================================
#
# Purpose
# -------
# Compare four progressively developed prediction architectures
# using the already exported Latent-256 representation.
#
# M0 : Latent 256 -> MLP -> RT
# M1 : Latent 256 -> Deep Nonlinear MLP -> RT
# M2 : Latent 256 -> Deep Nonlinear -> Interaction -> Base RT
# M3 : Latent 256 -> Deep Nonlinear -> Interaction
#      -> Base RT -> Residual Correction -> Final RT
#
# Total experiments:
#   60 main model slots + 45 M2 h-search candidate runs.
#   Selected M2 candidate is adopted without duplicate retraining.
#
# DATA PROTOCOL
# -------------
# - Input = Step 5.1 Latent-256 CSV only
# - Validation IDs = reuse the validation split created previously
# - Validation is a subset of the original training set
# - Test data are NEVER used for model selection
# - No new train/test split
# - No feature selection
# - No PCA
# - No additional latent reduction
# - No scaling of Latent-256
# - No RT leakage into the model input
#
# MODEL SELECTION
# ---------------
# Primary   : lowest mean Validation RMSE
# Secondary : lowest mean Validation MAE
# Tertiary  : highest mean Validation R2
#
# The selected architecture is written to:
#   model_selection.json
#
# Resume-safe:
#   Existing COMPLETED.json files are skipped when
#   FORCE_RERUN = False.
#
# ================================================================


# ================================================================
# 0. OPTIONAL PACKAGE INSTALLATION
# ================================================================

import sys
import subprocess
import importlib.util


def ensure_package(package_name, import_name=None):
    """
    Install a package only when it is not already available.
    """
    if import_name is None:
        import_name = package_name

    if importlib.util.find_spec(import_name) is None:
        print(f"[INSTALL] Installing missing package: {package_name}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", package_name]
        )


# tqdm is optional but useful for progress/ETA.
ensure_package("tqdm", "tqdm")


# ================================================================
# 1. IMPORTS
# ================================================================

import os
import json
import math
import time
import random
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from tqdm.auto import tqdm
from IPython.display import display

warnings.filterwarnings("ignore")


# ================================================================
# 2. PROJECT CONFIGURATION
# ================================================================

PROJECT_DIR = Path(
    "/content/drive/MyDrive/QSRR_Project"
)

# ------------------------------------------------
# Step 5.1 latent output
# ------------------------------------------------
LATENT_ROOT = (
    PROJECT_DIR
    / "QSRR_Latent_Results_EndToEnd"
    / "final_model"
    / "latent_vectors"
)

# ------------------------------------------------
# Existing validation split created during
# latent encoder-decoder stage
# ------------------------------------------------
LATENT_RESULTS_ROOT = (
    PROJECT_DIR
    / "QSRR_Latent_Results_EndToEnd"
)

VALIDATION_SPLIT_ROOT = (
    LATENT_RESULTS_ROOT
    / "validation_splits"
)

# ------------------------------------------------
# New model output
# ------------------------------------------------
OUTPUT_ROOT = (
    PROJECT_DIR
    / "QSRR_Model_Results"
    / "NEW_MODEL_HSEARCH"
)

# ------------------------------------------------
# Methods and seeds
# ------------------------------------------------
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

# ------------------------------------------------
# Models
# ------------------------------------------------
MODELS = [
    "M0",
    "M1",
    "M2",
    "M3",
]

# ------------------------------------------------
# M2 hidden/interaction dimension search
# ------------------------------------------------
M2_H_CANDIDATES = [64, 128, 256]

# ------------------------------------------------
# Experiment counters
# ------------------------------------------------
# Main workflow: 4 models × 3 methods × 5 seeds = 60
# M2 h-search: 3 candidates × 3 methods × 5 seeds = 45
# Total tracked workflow runs = 105
MAIN_EXPERIMENTS = len(MODELS) * len(METHODS) * len(SEEDS)
M2_H_SEARCH_EXPERIMENTS = len(M2_H_CANDIDATES) * len(METHODS) * len(SEEDS)
TOTAL_EXPERIMENTS = MAIN_EXPERIMENTS + M2_H_SEARCH_EXPERIMENTS

# ------------------------------------------------
# Latent dimension
# ------------------------------------------------
LATENT_DIM = 256

LATENT_COLUMNS = [
    f"Latent_{i:04d}"
    for i in range(1, LATENT_DIM + 1)
]

ID_COLUMN = "Original_Row_ID"
RT_COLUMN = "RT"

# ------------------------------------------------
# Training
# ------------------------------------------------
BATCH_SIZE = 1024

MAX_EPOCHS = 20

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-5

EARLY_STOPPING_PATIENCE = 15

# Save checkpoint every epoch.
CHECKPOINT_EVERY = 1

# ------------------------------------------------
# Reproducibility
# ------------------------------------------------
MODEL_SEED_BASE = 2026

# ------------------------------------------------
# Resume control
# ------------------------------------------------
FORCE_RERUN = False

# ------------------------------------------------
# DataLoader
# ------------------------------------------------
NUM_WORKERS = 0

PIN_MEMORY = torch.cuda.is_available()

CSV_ENCODING = "utf-8-sig"


# ================================================================
# 3. DEVICE
# ================================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ================================================================
# 4. DISPLAY CONFIGURATION
# ================================================================

print("=" * 90)
print("STEP 7 — NEW QSRR MODEL ABLATION")
print("=" * 90)

print(f"Project directory      : {PROJECT_DIR}")
print(f"Latent input root      : {LATENT_ROOT}")
print(f"Validation split root  : {VALIDATION_SPLIT_ROOT}")
print(f"Output directory       : {OUTPUT_ROOT}")
print(f"Latent dimension       : {LATENT_DIM}")
print(f"Methods                : {METHODS}")
print(f"Seeds                  : {SEEDS}")
print(f"Models                 : {MODELS}")
print(f"M2 h candidates        : {M2_H_CANDIDATES}")
print(f"Main model experiments : {len(MODELS) * len(METHODS) * len(SEEDS)}")
print(f"M2 h-search experiments: {len(M2_H_CANDIDATES) * len(METHODS) * len(SEEDS)}")
print(f"Total tracked runs     : {len(MODELS) * len(METHODS) * len(SEEDS) + len(M2_H_CANDIDATES) * len(METHODS) * len(SEEDS)}")
print(f"Batch size             : {BATCH_SIZE}")
print(f"Maximum epochs         : {MAX_EPOCHS}")
print(f"Learning rate          : {LEARNING_RATE}")
print(f"Weight decay           : {WEIGHT_DECAY}")
print(f"Early stopping         : {EARLY_STOPPING_PATIENCE}")
print(f"Device                 : {DEVICE}")
print(f"CUDA available         : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU                    : {torch.cuda.get_device_name(0)}")

print("=" * 90)
print()


# ================================================================
# 5. BASIC PATH VALIDATION
# ================================================================

if not PROJECT_DIR.exists():
    raise FileNotFoundError(
        f"Project directory not found:\n{PROJECT_DIR}"
    )

if not LATENT_ROOT.exists():
    raise FileNotFoundError(
        f"Step 5C latent directory not found:\n{LATENT_ROOT}"
    )

if not VALIDATION_SPLIT_ROOT.exists():
    raise FileNotFoundError(
        f"Existing validation split directory not found:\n"
        f"{VALIDATION_SPLIT_ROOT}\n\n"
        f"This script intentionally does NOT create a new validation split."
    )

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ================================================================
# 6. RANDOM SEED
# ================================================================

def set_global_seed(seed):
    """
    Set all relevant random seeds.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Reproducibility.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================================================================
# 7. PATH HELPERS
# ================================================================

def latent_train_path(method, seed):
    return (
        LATENT_ROOT
        / method
        / f"seed_{seed}"
        / "train_latent.csv"
    )


def latent_test_path(method, seed):
    return (
        LATENT_ROOT
        / method
        / f"seed_{seed}"
        / "test_latent.csv"
    )


def validation_split_path(method, seed):
    return (
        VALIDATION_SPLIT_ROOT
        / method
        / f"seed_{seed}.json"
    )


def model_output_dir(method, seed, model_name):
    # M2 h-search candidates live in their own isolated directory so
    # they cannot be mistaken for the four final ablation models.
    if str(model_name).startswith("M2_H"):
        h_value = int(str(model_name).replace("M2_H", ""))
        return (
            OUTPUT_ROOT
            / "M2_H_SEARCH"
            / method
            / f"seed_{seed}"
            / f"h_{h_value}"
        )

    return (
        OUTPUT_ROOT
        / model_name
        / method
        / f"seed_{seed}"
    )


def best_checkpoint_path(method, seed, model_name):
    return (
        model_output_dir(method, seed, model_name)
        / "best_model.pt"
    )


def latest_checkpoint_path(method, seed, model_name):
    return (
        model_output_dir(method, seed, model_name)
        / "latest_checkpoint.pt"
    )


def history_path(method, seed, model_name):
    return (
        model_output_dir(method, seed, model_name)
        / "history.csv"
    )


def metrics_path(method, seed, model_name):
    return (
        model_output_dir(method, seed, model_name)
        / "metrics.json"
    )


def completed_marker_path(method, seed, model_name):
    return (
        model_output_dir(method, seed, model_name)
        / "COMPLETED.json"
    )


def error_path(method, seed, model_name):
    return (
        model_output_dir(method, seed, model_name)
        / "ERROR.json"
    )


# ================================================================
# 8. SAVE HELPERS
# ================================================================

def save_json(path, data):
    """
    Atomic JSON save.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )

    temp_path.replace(path)


def save_dataframe(df, path):
    """
    Atomic CSV save.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    df.to_csv(
        temp_path,
        index=False,
        encoding=CSV_ENCODING,
    )

    temp_path.replace(path)


# ================================================================
# 9. LOAD CSV
# ================================================================

def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    df = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
    )

    return df


# ================================================================
# 10. VALIDATE LATENT DATA
# ================================================================

def validate_latent_dataframe(
    df,
    path,
    dataset_name,
):
    """
    Validate the Latent-256 CSV without changing it.
    """

    required_columns = [
        ID_COLUMN,
        *LATENT_COLUMNS,
        RT_COLUMN,
    ]

    missing = [
        c
        for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns:\n"
            f"{missing}\n"
            f"File: {path}"
        )

    # ------------------------------------------------------------
    # ID validation
    # ------------------------------------------------------------

    ids = pd.to_numeric(
        df[ID_COLUMN],
        errors="coerce",
    )

    if ids.isna().any():
        raise ValueError(
            f"{dataset_name}: {ID_COLUMN} contains invalid values."
        )

    if ids.duplicated().any():
        duplicate_count = int(
            ids.duplicated().sum()
        )

        raise ValueError(
            f"{dataset_name}: duplicate {ID_COLUMN} values "
            f"found: {duplicate_count}"
        )

    # ------------------------------------------------------------
    # Latent validation
    # ------------------------------------------------------------

    latent = df[
        LATENT_COLUMNS
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if latent.isna().any().any():
        bad_count = int(
            latent.isna().sum().sum()
        )

        raise ValueError(
            f"{dataset_name}: Latent-256 contains "
            f"{bad_count} missing/non-numeric values."
        )

    latent_array = latent.to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(
        latent_array
    ).all():
        raise ValueError(
            f"{dataset_name}: Latent-256 contains "
            f"NaN or Inf values."
        )

    # ------------------------------------------------------------
    # RT validation
    # ------------------------------------------------------------

    rt = pd.to_numeric(
        df[RT_COLUMN],
        errors="coerce",
    )

    if rt.isna().any():
        raise ValueError(
            f"{dataset_name}: RT contains "
            f"missing/non-numeric values."
        )

    rt_array = rt.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(
        rt_array
    ).all():
        raise ValueError(
            f"{dataset_name}: RT contains NaN/Inf."
        )

    return True


# ================================================================
# 11. LOAD AND VALIDATE EXISTING VALIDATION SPLIT
# ================================================================

def load_existing_validation_split(
    method,
    seed,
    train_ids,
):
    """
    Load the validation split already created during
    the latent encoder-decoder stage.

    IMPORTANT:
    This function does NOT create a new split.
    """

    path = validation_split_path(
        method,
        seed,
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Existing validation split not found:\n{path}\n"
            f"The script will not create a new split."
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        saved = json.load(f)

    if "train_ids" not in saved:
        raise ValueError(
            f"Missing 'train_ids' in:\n{path}"
        )

    if "validation_ids" not in saved:
        raise ValueError(
            f"Missing 'validation_ids' in:\n{path}"
        )

    saved_train_ids = [
        int(x)
        for x in saved["train_ids"]
    ]

    validation_ids = [
        int(x)
        for x in saved["validation_ids"]
    ]

    current_train_ids = {
        int(x)
        for x in train_ids
    }

    saved_train_set = set(
        saved_train_ids
    )

    validation_set = set(
        validation_ids
    )

    # ------------------------------------------------------------
    # Check that the saved split matches the current
    # original training data.
    # ------------------------------------------------------------

    if (
        saved_train_set
        | validation_set
    ) != current_train_ids:
        raise ValueError(
            f"Existing validation split does not match "
            f"current training data:\n{path}"
        )

    if (
        saved_train_set
        & validation_set
    ):
        raise ValueError(
            f"Training/validation overlap detected:\n{path}"
        )

    if len(saved_train_ids) == 0:
        raise ValueError(
            f"Saved training subset is empty:\n{path}"
        )

    if len(validation_ids) == 0:
        raise ValueError(
            f"Saved validation subset is empty:\n{path}"
        )

    return (
        saved_train_ids,
        validation_ids,
    )


# ================================================================
# 12. DATASET
# ================================================================

class LatentRegressionDataset(Dataset):

    def __init__(
        self,
        latent_array,
        rt_array,
    ):

        self.X = torch.from_numpy(
            np.asarray(
                latent_array,
                dtype=np.float32,
            )
        )

        self.y = torch.from_numpy(
            np.asarray(
                rt_array,
                dtype=np.float32,
            )
        ).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):

        return (
            self.X[index],
            self.y[index],
        )


# ================================================================
# 13. MODEL M0
# ================================================================

class M0Model(nn.Module):
    """
    M0:
        Latent 256
          -> 128
          -> 64
          -> 1

    Simple MLP baseline.
    """

    def __init__(
        self,
        input_dim=256,
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                128,
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                64,
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                1,
            ),
        )

    def forward(self, x):

        return self.network(x)


# ================================================================
# 14. MODEL M1
# ================================================================

class M1Model(nn.Module):
    """
    M1:
        Latent 256
          -> 256
          -> 128
          -> 64
          -> 1

    Deeper nonlinear predictor.
    """

    def __init__(
        self,
        input_dim=256,
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                256,
            ),

            nn.GELU(),

            nn.Dropout(
                p=0.10
            ),

            nn.Linear(
                256,
                128,
            ),

            nn.GELU(),

            nn.Dropout(
                p=0.10
            ),

            nn.Linear(
                128,
                64,
            ),

            nn.GELU(),

            nn.Linear(
                64,
                1,
            ),
        )

    def forward(self, x):

        return self.network(x)


# ================================================================
# 15. MODEL M2
# ================================================================

class M2Model(nn.Module):
    """M2 with validation-selected hidden/interaction dimension."""

    def __init__(self, input_dim=256, h_dim=64):
        super().__init__()
        self.h_dim = int(h_dim)

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(128, self.h_dim),
            nn.GELU(),
        )

        self.interaction_a = nn.Linear(self.h_dim, self.h_dim)
        self.interaction_b = nn.Linear(self.h_dim, self.h_dim)

        self.fusion = nn.Sequential(
            nn.Linear(self.h_dim * 2, self.h_dim),
            nn.GELU(),
            nn.Dropout(p=0.10),
        )

        self.base_head = nn.Linear(self.h_dim, 1)

    def forward_features(self, x):
        h = self.backbone(x)
        a = self.interaction_a(h)
        b = self.interaction_b(h)
        interaction = a * b
        combined = torch.cat([h, interaction], dim=1)
        return self.fusion(combined)

    def forward(self, x):
        return self.base_head(self.forward_features(x))


# ================================================================
# 16. MODEL M3
# ================================================================

class M3Model(nn.Module):
    """M3 uses the h selected automatically by M2 for the same split."""

    def __init__(self, input_dim=256, h_dim=64):
        super().__init__()
        self.h_dim = int(h_dim)

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(128, self.h_dim),
            nn.GELU(),
        )

        self.interaction_a = nn.Linear(self.h_dim, self.h_dim)
        self.interaction_b = nn.Linear(self.h_dim, self.h_dim)

        self.fusion = nn.Sequential(
            nn.Linear(self.h_dim * 2, self.h_dim),
            nn.GELU(),
            nn.Dropout(p=0.10),
        )

        self.base_head = nn.Linear(self.h_dim, 1)

        self.residual_head = nn.Sequential(
            nn.Linear(self.h_dim + 1, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        h = self.backbone(x)
        a = self.interaction_a(h)
        b = self.interaction_b(h)
        interaction = a * b
        combined = torch.cat([h, interaction], dim=1)
        fused = self.fusion(combined)
        base_rt = self.base_head(fused)
        residual_input = torch.cat([fused, base_rt], dim=1)
        residual = self.residual_head(residual_input)
        return base_rt + residual


# ================================================================
# 17. MODEL FACTORY
# ================================================================

def build_model(
    model_name,
    h_dim=None,
):

    if model_name == "M0":
        return M0Model(input_dim=LATENT_DIM)

    if model_name == "M1":
        return M1Model(input_dim=LATENT_DIM)

    if model_name.startswith("M2_H"):
        candidate = int(model_name.replace("M2_H", ""))
        return M2Model(input_dim=LATENT_DIM, h_dim=candidate)

    if model_name == "M2":
        if h_dim is None:
            raise ValueError("M2 requires a validation-selected h_dim.")
        return M2Model(input_dim=LATENT_DIM, h_dim=int(h_dim))

    if model_name == "M3":
        if h_dim is None:
            raise ValueError("M3 requires the h_dim selected by M2.")
        return M3Model(input_dim=LATENT_DIM, h_dim=int(h_dim))

    raise ValueError(f"Unknown model: {model_name}")


# ================================================================
# 18. METRIC FUNCTION
# ================================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64,
    )

    rmse = math.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    return {
        "r2": float(r2),
        "rmse": float(rmse),
        "mae": float(mae),
    }


# ================================================================
# 19. TRAIN / VALIDATION EPOCH
# ================================================================

def run_epoch(
    model,
    loader,
    optimizer=None,
):

    training = (
        optimizer is not None
    )

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    y_true_all = []

    y_pred_all = []

    sample_count = 0

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(
            DEVICE,
            non_blocking=True,
        )

        y_batch = y_batch.to(
            DEVICE,
            non_blocking=True,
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
                y_batch,
            )

            if training:

                loss.backward()

                # Prevent occasional exploding gradients.
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

        batch_size = X_batch.shape[0]

        total_loss += (
            loss.item()
            * batch_size
        )

        sample_count += batch_size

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

    y_true = np.concatenate(
        y_true_all
    )

    y_pred = np.concatenate(
        y_pred_all
    )

    metrics = calculate_metrics(
        y_true,
        y_pred,
    )

    metrics["loss"] = float(
        total_loss / sample_count
    )

    return metrics


# ================================================================
# 20. CHECKPOINT SAVE
# ================================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_val_rmse,
    patience_counter,
    history,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "epoch": int(epoch),

        "model_state": (
            model.state_dict()
        ),

        "optimizer_state": (
            optimizer.state_dict()
        ),

        "best_val_rmse": (
            float(best_val_rmse)
            if np.isfinite(best_val_rmse)
            else None
        ),

        "patience_counter": int(
            patience_counter
        ),

        "history": history,

        "model_name": (
            model.__class__.__name__
        ),

        "latent_dim": LATENT_DIM,
        "h_dim": (
            int(getattr(model, "h_dim"))
            if hasattr(model, "h_dim")
            else None
        ),

        "saved_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    }

    temp_path = path.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temp_path,
    )

    temp_path.replace(
        path
    )


# ================================================================
# 21. CHECKPOINT LOAD
# ================================================================

def load_checkpoint(
    path,
    model,
    optimizer,
):

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    return checkpoint


# ================================================================
# 22. COMPLETED CHECK
# ================================================================

def is_completed(
    method,
    seed,
    model_name,
):

    marker = completed_marker_path(
        method,
        seed,
        model_name,
    )

    metrics = metrics_path(
        method,
        seed,
        model_name,
    )

    best = best_checkpoint_path(
        method,
        seed,
        model_name,
    )

    return (
        marker.exists()
        and metrics.exists()
        and best.exists()
    )


# ================================================================
# 23. LOAD ONE METHOD / SEED
# ================================================================

def prepare_experiment_data(
    method,
    seed,
):

    train_path = latent_train_path(
        method,
        seed,
    )

    test_path = latent_test_path(
        method,
        seed,
    )

    print()
    print(
        f"[DATA] Loading {method}/seed_{seed}"
    )

    train_df = load_csv(
        train_path
    )

    test_df = load_csv(
        test_path
    )

    validate_latent_dataframe(
        train_df,
        train_path,
        "train_latent.csv",
    )

    validate_latent_dataframe(
        test_df,
        test_path,
        "test_latent.csv",
    )

    # ------------------------------------------------------------
    # Check train/test IDs
    # ------------------------------------------------------------

    train_ids = set(
        pd.to_numeric(
            train_df[ID_COLUMN]
        ).astype(int)
    )

    test_ids = set(
        pd.to_numeric(
            test_df[ID_COLUMN]
        ).astype(int)
    )

    overlap = (
        train_ids
        & test_ids
    )

    if overlap:
        raise ValueError(
            f"Train/Test ID overlap detected "
            f"for {method}/seed_{seed}: "
            f"{len(overlap)} IDs."
        )

    # ------------------------------------------------------------
    # Load existing validation split
    # ------------------------------------------------------------

    saved_train_ids, validation_ids = (
        load_existing_validation_split(
            method,
            seed,
            train_ids,
        )
    )

    # ------------------------------------------------------------
    # Make dictionaries for exact Original_Row_ID lookup.
    # ------------------------------------------------------------

    train_indexed = (
        train_df
        .copy()
        .set_index(ID_COLUMN)
    )

    # ------------------------------------------------------------
    # Confirm all validation IDs exist.
    # ------------------------------------------------------------

    missing_validation = [
        rid
        for rid in validation_ids
        if rid not in train_indexed.index
    ]

    if missing_validation:
        raise ValueError(
            f"Validation IDs missing from train_latent.csv "
            f"for {method}/seed_{seed}: "
            f"{len(missing_validation)}"
        )

    missing_training = [
        rid
        for rid in saved_train_ids
        if rid not in train_indexed.index
    ]

    if missing_training:
        raise ValueError(
            f"Saved training IDs missing from "
            f"train_latent.csv for "
            f"{method}/seed_{seed}: "
            f"{len(missing_training)}"
        )

    # ------------------------------------------------------------
    # Build arrays.
    # ------------------------------------------------------------

    train_part = train_indexed.loc[
        saved_train_ids
    ]

    validation_part = train_indexed.loc[
        validation_ids
    ]

    X_train = (
        train_part[
            LATENT_COLUMNS
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            dtype=np.float32
        )
    )

    y_train = (
        pd.to_numeric(
            train_part[RT_COLUMN],
            errors="raise",
        )
        .to_numpy(
            dtype=np.float32
        )
    )

    X_val = (
        validation_part[
            LATENT_COLUMNS
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            dtype=np.float32
        )
    )

    y_val = (
        pd.to_numeric(
            validation_part[RT_COLUMN],
            errors="raise",
        )
        .to_numpy(
            dtype=np.float32
        )
    )

    # ------------------------------------------------------------
    # Final finite checks.
    # ------------------------------------------------------------

    for name, array in [
        ("X_train", X_train),
        ("y_train", y_train),
        ("X_val", X_val),
        ("y_val", y_val),
    ]:

        if not np.isfinite(
            array
        ).all():

            raise ValueError(
                f"{name} contains NaN/Inf "
                f"for {method}/seed_{seed}"
            )

    # ------------------------------------------------------------
    # Explicitly confirm that validation is NOT test.
    # ------------------------------------------------------------

    if (
        set(validation_ids)
        & test_ids
    ):
        raise ValueError(
            f"Validation/Test overlap detected "
            f"for {method}/seed_{seed}."
        )

    print(
        f"[DATA] Original train : {len(train_df):,}"
    )

    print(
        f"[DATA] Model train     : {len(X_train):,}"
    )

    print(
        f"[DATA] Validation      : {len(X_val):,}"
    )

    print(
        f"[DATA] Locked test     : {len(test_df):,}"
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "train_ids": saved_train_ids,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
    }


# ================================================================
# 24. CREATE DATALOADERS
# ================================================================

def create_loaders(
    data,
    model_seed,
):

    train_dataset = LatentRegressionDataset(
        data["X_train"],
        data["y_train"],
    )

    val_dataset = LatentRegressionDataset(
        data["X_val"],
        data["y_val"],
    )

    generator = torch.Generator()

    generator.manual_seed(
        model_seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=False,
    )

    return (
        train_loader,
        val_loader,
    )


# ================================================================
# 25. MODEL SEED
# ================================================================

def get_model_seed(
    method,
    seed,
):

    method_index = (
        METHODS.index(method)
        + 1
    )

    return (
        MODEL_SEED_BASE
        + method_index * 100
        + seed
    )



# ================================================================
# LIVE PROGRESS / STATUS HELPERS
# ================================================================

def write_live_progress(
    model,
    method,
    seed,
    phase,
    experiment_index,
    total_experiments,
    overall_start,
    epoch=None,
    max_epochs=None,
    train_metrics=None,
    val_metrics=None,
    best_val_rmse=None,
    completed_count=None,
):
    """
    Continuously write a human-readable live status file and print
    the current phase/progress. This does not affect model training.
    """
    elapsed_sec = time.time() - overall_start
    elapsed_min = elapsed_sec / 60.0

    if completed_count is None:
        completed_count = len(collect_completed_results())

    completed_pct = (
        100.0 * completed_count / total_experiments
        if total_experiments > 0 else 0.0
    )

    if epoch is not None and max_epochs:
        epoch_pct = 100.0 * epoch / max_epochs
    else:
        epoch_pct = np.nan

    remaining = max(total_experiments - completed_count, 0)

    if completed_count > 0:
        avg_min = elapsed_min / completed_count
        estimated_remaining = avg_min * remaining
    else:
        estimated_remaining = np.nan

    payload = {
        "status": "running",
        "model": model,
        "method": method,
        "seed": int(seed),
        "experiment_index": int(experiment_index),
        "total_experiments": int(total_experiments),
        "completed_experiments": int(completed_count),
        "remaining_experiments": int(remaining),
        "overall_progress_percent": float(completed_pct),
        "current_phase": phase,
        "epoch": int(epoch) if epoch is not None else None,
        "max_epochs": int(max_epochs) if max_epochs else None,
        "epoch_progress_percent": (
            float(epoch_pct) if np.isfinite(epoch_pct) else None
        ),
        "train_rmse": (
            float(train_metrics["rmse"])
            if train_metrics is not None else None
        ),
        "val_rmse": (
            float(val_metrics["rmse"])
            if val_metrics is not None else None
        ),
        "val_mae": (
            float(val_metrics["mae"])
            if val_metrics is not None else None
        ),
        "val_r2": (
            float(val_metrics["r2"])
            if val_metrics is not None else None
        ),
        "best_val_rmse": (
            float(best_val_rmse)
            if best_val_rmse is not None and np.isfinite(best_val_rmse)
            else None
        ),
        "elapsed_min": float(elapsed_min),
        "estimated_remaining_min": (
            float(estimated_remaining)
            if np.isfinite(estimated_remaining) else None
        ),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    save_json(
        OUTPUT_ROOT / "LIVE_PROGRESS.json",
        payload,
    )

    # Compact console message so Colab visibly shows what is happening.
    epoch_text = (
        f" | Epoch {epoch}/{max_epochs} ({epoch_pct:.1f}%)"
        if epoch is not None and max_epochs else ""
    )

    print(
        f"[LIVE] Overall {completed_pct:.1f}% "
        f"({completed_count}/{total_experiments}) | "
        f"{model} | {method} | seed {seed} | "
        f"Phase: {phase}{epoch_text}",
        flush=True,
    )


# ================================================================
# 26. TRAIN ONE EXPERIMENT
# ================================================================

def train_one_experiment(
    method,
    seed,
    model_name,
    data,
    h_dim=None,
):

    output_dir = model_output_dir(
        method,
        seed,
        model_name,
    )

    # Overall experiment progress is maintained by the main loop.
    # These globals are read-only here and only used for live reporting.
    global experiment_counter, overall_start

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_path = best_checkpoint_path(
        method,
        seed,
        model_name,
    )

    latest_path = latest_checkpoint_path(
        method,
        seed,
        model_name,
    )

    hist_path = history_path(
        method,
        seed,
        model_name,
    )

    metric_path = metrics_path(
        method,
        seed,
        model_name,
    )

    complete_path = completed_marker_path(
        method,
        seed,
        model_name,
    )

    # ------------------------------------------------------------
    # Skip completed experiment
    # ------------------------------------------------------------

    if (
        not FORCE_RERUN
        and is_completed(
            method,
            seed,
            model_name,
        )
    ):

        print(
            f"[SKIP] {model_name} | "
            f"{method} | seed {seed} "
            f"already completed."
        )

        with metric_path.open(
            "r",
            encoding="utf-8",
        ) as f:

            return json.load(f)

    # ------------------------------------------------------------
    # Seed
    # ------------------------------------------------------------

    model_seed = get_model_seed(
        method,
        seed,
    )

    set_global_seed(
        model_seed
    )

    # ------------------------------------------------------------
    # Data loaders
    # ------------------------------------------------------------

    train_loader, val_loader = (
        create_loaders(
            data,
            model_seed,
        )
    )

    write_live_progress(
        model_name,
        method,
        seed,
        "Building model",
        experiment_counter,
        TOTAL_EXPERIMENTS,
        overall_start,
    )

    # ------------------------------------------------------------
    # Model
    # ------------------------------------------------------------

    model = build_model(
        model_name,
        h_dim=h_dim,
    ).to(
        DEVICE
    )

    # ------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ------------------------------------------------------------
    # Learning-rate scheduler
    #
    # Reduce LR when validation RMSE stops improving.
    # ------------------------------------------------------------

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
        )
    )

    # ------------------------------------------------------------
    # Resume state
    # ------------------------------------------------------------

    history = []

    start_epoch = 1

    best_val_rmse = float(
        "inf"
    )

    patience_counter = 0

    if (
        not FORCE_RERUN
        and latest_path.exists()
        and not complete_path.exists()
    ):

        print(
            f"[RESUME] {model_name} | "
            f"{method} | seed {seed}"
        )

        checkpoint = load_checkpoint(
            latest_path,
            model,
            optimizer,
        )

        start_epoch = (
            int(
                checkpoint["epoch"]
            )
            + 1
        )

        saved_best = (
            checkpoint.get(
                "best_val_rmse"
            )
        )

        if saved_best is not None:
            best_val_rmse = float(
                saved_best
            )

        patience_counter = int(
            checkpoint.get(
                "patience_counter",
                0,
            )
        )

        history = list(
            checkpoint.get(
                "history",
                [],
            )
        )

        print(
            f"[RESUME] Continue from "
            f"epoch {start_epoch}"
        )

    # ------------------------------------------------------------
    # Training timer
    # ------------------------------------------------------------

    experiment_start = time.time()

    # ------------------------------------------------------------
    # Epoch loop
    # ------------------------------------------------------------

    epoch_bar = tqdm(
        range(
            start_epoch,
            MAX_EPOCHS + 1,
        ),
        desc=(
            f"{model_name} | "
            f"{method} | seed {seed}"
        ),
        leave=True,
    )

    for epoch in epoch_bar:

        epoch_start = time.time()

        # --------------------------------------------------------
        # Train
        # --------------------------------------------------------

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
        )

        # --------------------------------------------------------
        # Validation
        # --------------------------------------------------------

        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer=None,
        )

        # --------------------------------------------------------
        # Scheduler
        # --------------------------------------------------------

        scheduler.step(
            val_metrics["rmse"]
        )

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        epoch_time = (
            time.time()
            - epoch_start
        )

        # --------------------------------------------------------
        # Check improvement
        # --------------------------------------------------------

        improved = (
            val_metrics["rmse"]
            < best_val_rmse
        )

        if improved:

            best_val_rmse = float(
                val_metrics["rmse"]
            )

            patience_counter = 0

        else:

            patience_counter += 1

        # --------------------------------------------------------
        # History row
        # --------------------------------------------------------

        row = {
            "epoch": int(epoch),

            "train_loss": train_metrics[
                "loss"
            ],

            "train_r2": train_metrics[
                "r2"
            ],

            "train_rmse": train_metrics[
                "rmse"
            ],

            "train_mae": train_metrics[
                "mae"
            ],

            "val_loss": val_metrics[
                "loss"
            ],

            "val_r2": val_metrics[
                "r2"
            ],

            "val_rmse": val_metrics[
                "rmse"
            ],

            "val_mae": val_metrics[
                "mae"
            ],

            "learning_rate": current_lr,

            "epoch_time_sec": float(
                epoch_time
            ),

            "patience_counter": int(
                patience_counter
            ),
        }

        history.append(
            row
        )

        # --------------------------------------------------------
        # Save best checkpoint
        # --------------------------------------------------------

        if improved:

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                best_val_rmse,
                patience_counter,
                history,
            )

        # --------------------------------------------------------
        # Save latest checkpoint
        # --------------------------------------------------------

        if (
            epoch % CHECKPOINT_EVERY
            == 0
            or epoch == MAX_EPOCHS
        ):

            save_checkpoint(
                latest_path,
                model,
                optimizer,
                epoch,
                best_val_rmse,
                patience_counter,
                history,
            )

        # --------------------------------------------------------
        # Save history continuously
        # --------------------------------------------------------

        save_dataframe(
            pd.DataFrame(
                history
            ),
            hist_path,
        )

        # --------------------------------------------------------
        # Live status
        # --------------------------------------------------------

        write_live_progress(
            model_name,
            method,
            seed,
            "Training + Validation",
            experiment_counter,
            TOTAL_EXPERIMENTS,
            overall_start,
            epoch=epoch,
            max_epochs=MAX_EPOCHS,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            best_val_rmse=best_val_rmse,
            completed_count=len(collect_completed_results()),
        )

        # --------------------------------------------------------
        # Progress information
        # --------------------------------------------------------

        epoch_bar.set_postfix(
            train_rmse=f"{train_metrics['rmse']:.4f}",
            val_rmse=f"{val_metrics['rmse']:.4f}",
            val_r2=f"{val_metrics['r2']:.4f}",
            best=f"{best_val_rmse:.4f}",
            patience=f"{patience_counter}/{EARLY_STOPPING_PATIENCE}",
            lr=f"{current_lr:.2e}",
        )

        # --------------------------------------------------------
        # Early stopping
        # --------------------------------------------------------

        if (
            patience_counter
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                f"\n[EARLY STOP] "
                f"{model_name} | "
                f"{method} | seed {seed} | "
                f"epoch {epoch}"
            )

            break

    epoch_bar.close()

    # ============================================================
    # Final evaluation phase
    # ============================================================

    write_live_progress(
        model_name,
        method,
        seed,
        "Loading best model + final validation evaluation",
        experiment_counter,
        TOTAL_EXPERIMENTS,
        overall_start,
        epoch=epoch if "epoch" in locals() else None,
        max_epochs=MAX_EPOCHS,
    )

    # ============================================================
    # Load BEST model for final validation metrics
    # ============================================================

    if not best_path.exists():

        raise RuntimeError(
            f"Best checkpoint was not created:\n"
            f"{best_path}"
        )

    best_checkpoint = load_checkpoint(
        best_path,
        model,
        optimizer,
    )

    best_epoch = int(
        best_checkpoint["epoch"]
    )

    # ------------------------------------------------------------
    # Final train/validation evaluation
    # ------------------------------------------------------------

    final_train_metrics = run_epoch(
        model,
        train_loader,
        optimizer=None,
    )

    final_val_metrics = run_epoch(
        model,
        val_loader,
        optimizer=None,
    )

    total_time = (
        time.time()
        - experiment_start
    )

    # ============================================================
    # Final result
    # ============================================================

    result = {
        "status": "completed",

        "model": model_name,

        "method": method,

        "seed": int(seed),

        "latent_dim": LATENT_DIM,

        "h_dim": (
            int(h_dim)
            if h_dim is not None
            else None
        ),

        "model_seed": int(
            model_seed
        ),

        "best_epoch": int(
            best_epoch
        ),

        "total_epochs_run": int(
            len(history)
        ),

        "training_samples": int(
            len(data["X_train"])
        ),

        "validation_samples": int(
            len(data["X_val"])
        ),

        # --------------------------------------------------------
        # Final metrics from BEST checkpoint
        # --------------------------------------------------------

        "train_r2": float(
            final_train_metrics["r2"]
        ),

        "train_rmse": float(
            final_train_metrics["rmse"]
        ),

        "train_mae": float(
            final_train_metrics["mae"]
        ),

        "val_r2": float(
            final_val_metrics["r2"]
        ),

        "val_rmse": float(
            final_val_metrics["rmse"]
        ),

        "val_mae": float(
            final_val_metrics["mae"]
        ),

        "best_val_rmse": float(
            best_val_rmse
        ),

        "training_time_sec": float(
            total_time
        ),

        "training_time_min": float(
            total_time / 60.0
        ),

        "completed_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    }

    # ============================================================
    # Save metrics
    # ============================================================

    save_json(
        metric_path,
        result,
    )

    # ============================================================
    # Save completion marker
    # ============================================================

    save_json(
        complete_path,
        {
            "status": "completed",
            "model": model_name,
            "method": method,
            "seed": int(seed),
            "best_epoch": int(
                best_epoch
            ),
            "val_rmse": float(
                final_val_metrics["rmse"]
            ),
            "completed_at": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        },
    )

    print(
        f"[DONE] {model_name} | "
        f"{method} | seed {seed} | "
        f"Val RMSE={final_val_metrics['rmse']:.6f} | "
        f"Val MAE={final_val_metrics['mae']:.6f} | "
        f"Val R2={final_val_metrics['r2']:.6f}"
    )

    return result


# ================================================================
# 27. GLOBAL STATUS FILE
# ================================================================

STATUS_COLUMNS = [
    "experiment_index",
    "total_experiments",
    "model",
    "method",
    "seed",
    "h_dim",
    "status",
    "val_r2",
    "val_rmse",
    "val_mae",
    "training_time_min",
    "completed_experiments",
    "remaining_experiments",
    "elapsed_min",
    "estimated_remaining_min",
    "progress_percent",
    "current_phase",
    "updated_at",
]


def save_status(
    status_rows,
):

    status_df = pd.DataFrame(
        status_rows
    )

    if not status_df.empty:

        for col in STATUS_COLUMNS:

            if col not in status_df.columns:
                status_df[col] = np.nan

        status_df = status_df[
            STATUS_COLUMNS
        ]

    save_dataframe(
        status_df,
        OUTPUT_ROOT
        / "training_status.csv",
    )


# ================================================================
# 28. COLLECT COMPLETED RESULTS
# ================================================================

def collect_completed_results():

    rows = []

    for model_name in MODELS:

        for method in METHODS:

            for seed in SEEDS:

                path = metrics_path(
                    method,
                    seed,
                    model_name,
                )

                if not path.exists():
                    continue

                try:

                    with path.open(
                        "r",
                        encoding="utf-8",
                    ) as f:

                        result = json.load(
                            f
                        )

                    if (
                        result.get(
                            "status"
                        )
                        == "completed"
                    ):
                        rows.append(
                            result
                        )

                except Exception as exc:

                    print(
                        f"[WARNING] Could not read "
                        f"{path}: {exc}"
                    )

    if not rows:

        return pd.DataFrame()

    return pd.DataFrame(
        rows
    )


# ================================================================
# 29. CREATE SUMMARY TABLES
# ================================================================

def create_summary_tables(
    results_df,
):

    if results_df.empty:
        return

    # ------------------------------------------------------------
    # All 60 experiments
    # ------------------------------------------------------------

    all_columns = [
        "model",
        "method",
        "seed",
        "h_dim",
        "latent_dim",
        "best_epoch",
        "training_samples",
        "validation_samples",
        "train_r2",
        "train_rmse",
        "train_mae",
        "val_r2",
        "val_rmse",
        "val_mae",
        "training_time_min",
    ]

    all_columns = [
        c
        for c in all_columns
        if c in results_df.columns
    ]

    all_df = (
        results_df[
            all_columns
        ]
        .sort_values(
            [
                "model",
                "method",
                "seed",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    save_dataframe(
        all_df,
        OUTPUT_ROOT
        / "ablation_summary_all_runs.csv",
    )

    # ------------------------------------------------------------
    # Summary by model
    # ------------------------------------------------------------

    grouped = (
        results_df
        .groupby("model")
    )

    summary_by_model = (
        grouped[
            [
                "val_r2",
                "val_rmse",
                "val_mae",
                "train_r2",
                "train_rmse",
                "train_mae",
                "training_time_min",
            ]
        ]
        .agg(
            [
                "mean",
                "std",
            ]
        )
    )

    summary_by_model.columns = [
        f"{metric}_{stat}"
        for metric, stat
        in summary_by_model.columns
    ]

    counts = (
        grouped.size()
        .rename(
            "n_experiments"
        )
    )

    summary_by_model = pd.concat(
        [
            counts,
            summary_by_model,
        ],
        axis=1,
    ).reset_index()

    save_dataframe(
        summary_by_model,
        OUTPUT_ROOT
        / "ablation_summary_by_model.csv",
    )

    # ------------------------------------------------------------
    # Summary by model and split method
    # ------------------------------------------------------------

    by_method = (
        results_df
        .groupby(
            [
                "model",
                "method",
            ]
        )
        [
            [
                "val_r2",
                "val_rmse",
                "val_mae",
                "training_time_min",
            ]
        ]
        .agg(
            [
                "mean",
                "std",
            ]
        )
    )

    by_method.columns = [
        f"{metric}_{stat}"
        for metric, stat
        in by_method.columns
    ]

    by_method = (
        by_method
        .reset_index()
    )

    save_dataframe(
        by_method,
        OUTPUT_ROOT
        / "ablation_summary_by_model_and_method.csv",
    )

    # ------------------------------------------------------------
    # Best model per Method/Seed based on Validation RMSE
    # ------------------------------------------------------------

    best_per_split = (
        results_df
        .sort_values(
            [
                "method",
                "seed",
                "val_rmse",
                "val_mae",
                "val_r2",
            ],
            ascending=[
                True,
                True,
                True,
                True,
                False,
            ],
        )
        .groupby(
            [
                "method",
                "seed",
            ],
            as_index=False,
        )
        .first()
    )

    save_dataframe(
        best_per_split,
        OUTPUT_ROOT
        / "best_model_by_split.csv",
    )

    # ------------------------------------------------------------
    # Count how many split datasets selected each model.
    # ------------------------------------------------------------

    best_counts = (
        best_per_split[
            "model"
        ]
        .value_counts()
        .rename_axis(
            "model"
        )
        .reset_index(
            name="number_of_best_split_results"
        )
    )

    save_dataframe(
        best_counts,
        OUTPUT_ROOT
        / "best_model_count_by_split.csv",
    )

    return (
        summary_by_model,
        by_method,
        best_per_split,
        best_counts,
    )


# ================================================================
# 30. SELECT MODEL USING VALIDATION ONLY
# ================================================================

def select_global_model(
    results_df,
):

    if results_df.empty:
        raise RuntimeError(
            "No completed results available."
        )

    # ------------------------------------------------------------
    # Require complete 15-run coverage for fair global selection.
    # ------------------------------------------------------------

    expected_runs = (
        len(METHODS)
        * len(SEEDS)
    )

    counts = (
        results_df
        .groupby("model")
        .size()
    )

    eligible_models = [
        model
        for model in MODELS
        if int(
            counts.get(
                model,
                0,
            )
        ) == expected_runs
    ]

    if not eligible_models:

        raise RuntimeError(
            "No model has completed all "
            f"{expected_runs} Method/Seed experiments.\n"
            "Global model selection is therefore not performed."
        )

    selection_rows = []

    for model_name in eligible_models:

        subset = results_df[
            results_df["model"]
            == model_name
        ]

        selection_rows.append(
            {
                "model": model_name,

                "n_experiments": int(
                    len(subset)
                ),

                "mean_val_rmse": float(
                    subset[
                        "val_rmse"
                    ].mean()
                ),

                "sd_val_rmse": float(
                    subset[
                        "val_rmse"
                    ].std(
                        ddof=1
                    )
                ),

                "mean_val_mae": float(
                    subset[
                        "val_mae"
                    ].mean()
                ),

                "sd_val_mae": float(
                    subset[
                        "val_mae"
                    ].std(
                        ddof=1
                    )
                ),

                "mean_val_r2": float(
                    subset[
                        "val_r2"
                    ].mean()
                ),

                "sd_val_r2": float(
                    subset[
                        "val_r2"
                    ].std(
                        ddof=1
                    )
                ),

                "mean_training_time_min": float(
                    subset[
                        "training_time_min"
                    ].mean()
                ),
            }
        )

    selection_df = pd.DataFrame(
        selection_rows
    )

    # ------------------------------------------------------------
    # Pre-defined selection rule:
    #
    # 1. lowest mean validation RMSE
    # 2. lowest mean validation MAE
    # 3. highest mean validation R2
    #
    # IMPORTANT:
    # No Test metrics are used.
    # ------------------------------------------------------------

    selection_df = (
        selection_df
        .sort_values(
            [
                "mean_val_rmse",
                "mean_val_mae",
                "mean_val_r2",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    selection_df[
        "selection_order"
    ] = np.arange(
        1,
        len(selection_df) + 1,
    )

    save_dataframe(
        selection_df,
        OUTPUT_ROOT
        / "model_selection_comparison.csv",
    )

    selected_model = (
        selection_df
        .iloc[0]
        ["model"]
    )

    selected_row = (
        selection_df
        .iloc[0]
        .to_dict()
    )

    selection_record = {
        "selection_status": "completed",

        "selected_model": selected_model,

        "latent_dimension": LATENT_DIM,

        "selection_population": (
            f"{len(METHODS)} methods x "
            f"{len(SEEDS)} seeds = "
            f"{expected_runs} validation experiments per model"
        ),

        "selection_metric_primary": (
            "mean Validation RMSE"
        ),

        "selection_metric_secondary": (
            "mean Validation MAE"
        ),

        "selection_metric_tertiary": (
            "mean Validation R2"
        ),

        "test_set_used_for_selection": False,

        "selection_rule": [
            "Lowest mean Validation RMSE",
            "Lowest mean Validation MAE if tied",
            "Highest mean Validation R2 if still tied",
        ],

        "selected_model_statistics": (
            selected_row
        ),

        "selected_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    }

    save_json(
        OUTPUT_ROOT
        / "model_selection.json",
        selection_record,
    )

    # ------------------------------------------------------------
    # Human-readable text file
    # ------------------------------------------------------------

    text_path = (
        OUTPUT_ROOT
        / "SELECTED_MODEL.txt"
    )

    with text_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "QSRR NEW MODEL — VALIDATION-ONLY SELECTION\n"
        )

        f.write(
            "=" * 70
            + "\n\n"
        )

        f.write(
            f"Selected model: {selected_model}\n"
        )

        f.write(
            f"Latent dimension: {LATENT_DIM}\n"
        )

        f.write(
            f"Mean Validation RMSE: "
            f"{selected_row['mean_val_rmse']:.8f}\n"
        )

        f.write(
            f"Mean Validation MAE: "
            f"{selected_row['mean_val_mae']:.8f}\n"
        )

        f.write(
            f"Mean Validation R2: "
            f"{selected_row['mean_val_r2']:.8f}\n"
        )

        f.write(
            "\nSelection rule:\n"
        )

        f.write(
            "1. Lowest mean Validation RMSE\n"
        )

        f.write(
            "2. Lowest mean Validation MAE if tied\n"
        )

        f.write(
            "3. Highest mean Validation R2 if still tied\n"
        )

        f.write(
            "\nTest set used for selection: NO\n"
        )

    return (
        selected_model,
        selection_df,
    )


# ================================================================
# 31. AUTOMATIC M2 h-DIMENSION SEARCH
# ================================================================

def m2_search_dir(method, seed, h_dim):
    return OUTPUT_ROOT / "M2_H_SEARCH" / method / f"seed_{seed}" / f"h_{int(h_dim)}"


def m2_search_metric_path(method, seed, h_dim):
    return m2_search_dir(method, seed, h_dim) / "metrics.json"


def m2_search_completed_path(method, seed, h_dim):
    return m2_search_dir(method, seed, h_dim) / "COMPLETED.json"


def choose_best_m2_h(results):
    if not results:
        raise RuntimeError("No M2 h candidates completed.")
    df = pd.DataFrame(results).sort_values(
        ["val_rmse", "val_mae", "val_r2"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
    return int(df.iloc[0]["h_dim"]), df


def adopt_selected_m2_candidate(method, seed, selected_h, candidate_result):
    import shutil
    src = m2_search_dir(method, seed, selected_h)
    dst = model_output_dir(method, seed, "M2")
    dst.mkdir(parents=True, exist_ok=True)

    for filename in ["best_model.pt", "latest_checkpoint.pt", "history.csv"]:
        src_file = src / filename
        if src_file.exists():
            shutil.copy2(src_file, dst / filename)

    result = dict(candidate_result)
    result["model"] = "M2"
    result["h_dim"] = int(selected_h)
    result["selected_from_h_search"] = True
    save_json(metrics_path(method, seed, "M2"), result)

    save_json(
        completed_marker_path(method, seed, "M2"),
        {
            "status": "completed",
            "model": "M2",
            "method": method,
            "seed": int(seed),
            "h_dim": int(selected_h),
            "selected_from_h_search": True,
            "val_rmse": float(result["val_rmse"]),
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )


def run_m2_h_search(method, seed, data, progress_state):
    search_results = []

    for h_dim in M2_H_CANDIDATES:
        progress_state["counter"] += 1
        candidate_name = f"M2_H{int(h_dim)}"
        write_live_progress(
            candidate_name, method, seed, "M2 h-search",
            progress_state["counter"], TOTAL_EXPERIMENTS, overall_start,
            completed_count=progress_state["completed"],
        )

        metric_path = m2_search_metric_path(method, seed, h_dim)
        complete_path = m2_search_completed_path(method, seed, h_dim)

        if not FORCE_RERUN and metric_path.exists() and complete_path.exists():
            result = json.loads(metric_path.read_text(encoding="utf-8"))
            search_results.append(result)
            print(f"[M2 H-SEARCH SKIP] {method} | seed {seed} | h={h_dim} | Val RMSE={result['val_rmse']:.6f}")
            continue

        result = train_one_experiment(
            method, seed, candidate_name, data, h_dim=int(h_dim)
        )
        search_results.append(result)
        progress_state["completed"] += 1

    selected_h, comparison = choose_best_m2_h(search_results)

    split_dir = OUTPUT_ROOT / "M2_H_SEARCH" / method / f"seed_{seed}"
    save_dataframe(comparison, split_dir / "h_selection_comparison.csv")

    save_json(
        split_dir / "selected_h.json",
        {
            "selection_status": "completed",
            "model": "M2",
            "method": method,
            "seed": int(seed),
            "candidate_h_values": [int(x) for x in M2_H_CANDIDATES],
            "selected_h_dim": int(selected_h),
            "selection_metric_primary": "Validation RMSE",
            "selection_metric_secondary": "Validation MAE",
            "selection_metric_tertiary": "Validation R2",
            "test_set_used_for_selection": False,
            "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )

    selected_result = next(r for r in search_results if int(r["h_dim"]) == int(selected_h))
    if not is_completed(method, seed, "M2"):
        adopt_selected_m2_candidate(method, seed, selected_h, selected_result)

    print(f"[M2 H-SELECTED] {method} | seed {seed} | selected h={selected_h} | Val RMSE={selected_result['val_rmse']:.6f}")
    return selected_h, selected_result


def load_selected_m2_h(method, seed):
    path = OUTPUT_ROOT / "M2_H_SEARCH" / method / f"seed_{seed}" / "selected_h.json"
    if not path.exists():
        raise FileNotFoundError(f"Selected M2 h file not found:\n{path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    h_dim = int(record["selected_h_dim"])
    if h_dim not in M2_H_CANDIDATES:
        raise ValueError(f"Invalid selected h={h_dim} in {path}")
    return h_dim


# ================================================================
# 31. MAIN EXPERIMENT LOOP
# ================================================================

def count_completed_workflow_runs():
    count = len(collect_completed_results())
    for method in METHODS:
        for seed in SEEDS:
            for h_dim in M2_H_CANDIDATES:
                if (
                    m2_search_metric_path(method, seed, h_dim).exists()
                    and m2_search_completed_path(method, seed, h_dim).exists()
                ):
                    count += 1
    return count


status_rows = []
overall_start = time.time()
experiment_counter = 0
completed_before = count_completed_workflow_runs()

print()
print("=" * 90)
print(f"STARTING {TOTAL_EXPERIMENTS}-RUN WORKFLOW — M2 H SEARCH + LIVE PROGRESS")
print("=" * 90)
print(f"M2 h candidates: {M2_H_CANDIDATES}")
print(f"Already completed workflow runs: {completed_before}/{TOTAL_EXPERIMENTS}")
print()

for method in METHODS:
    for seed in SEEDS:
        try:
            experiment_data = prepare_experiment_data(method, seed)
        except Exception as exc:
            print("\n[DATA ERROR]")
            print(f"{method}/seed_{seed}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            continue

        # ------------------------------------------------------------
        # 1) Search M2 hidden dimension on Validation only.
        # ------------------------------------------------------------
        progress_state = {
            "counter": experiment_counter,
            "completed": completed_before,
        }

        try:
            selected_h, selected_m2_result = run_m2_h_search(
                method, seed, experiment_data, progress_state
            )
            experiment_counter = progress_state["counter"]
            completed_before = progress_state["completed"]
        except Exception as exc:
            print("\n[M2 H-SEARCH FAILED]")
            print(f"{method}/seed_{seed}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            continue

        # ------------------------------------------------------------
        # 2) Run the four main model results.
        # M2 is already trained as the selected candidate, so it is
        # adopted without duplicate retraining. M3 uses the same
        # selected h automatically.
        # ------------------------------------------------------------
        for model_name in MODELS:
            experiment_counter += 1

            print()
            print("=" * 90)
            print(f"EXPERIMENT {experiment_counter}/{TOTAL_EXPERIMENTS}")
            print(f"Model  : {model_name}")
            print(f"Method : {method}")
            print(f"Seed   : {seed}")
            if model_name in ["M2", "M3"]:
                print(f"M2-selected h : {selected_h}")
            print("=" * 90)

            experiment_start = time.time()
            current_h_dim = selected_h if model_name in ["M2", "M3"] else None
            was_completed_before = is_completed(method, seed, model_name)

            try:
                if model_name == "M2":
                    result = json.loads(
                        metrics_path(method, seed, "M2").read_text(encoding="utf-8")
                    )
                    print(
                        f"[M2 READY] selected h={selected_h} | "
                        "no duplicate retraining"
                    )
                else:
                    result = train_one_experiment(
                        method,
                        seed,
                        model_name,
                        experiment_data,
                        h_dim=current_h_dim,
                    )

                status = "completed"
                val_r2 = result.get("val_r2", np.nan)
                val_rmse = result.get("val_rmse", np.nan)
                val_mae = result.get("val_mae", np.nan)
                training_time_min = result.get(
                    "training_time_min",
                    (time.time() - experiment_start) / 60.0,
                )
            except Exception as exc:
                status = "failed"
                val_r2 = np.nan
                val_rmse = np.nan
                val_mae = np.nan
                training_time_min = (time.time() - experiment_start) / 60.0

                out_dir = model_output_dir(method, seed, model_name)
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(
                    error_path(method, seed, model_name),
                    {
                        "status": "failed",
                        "model": model_name,
                        "method": method,
                        "seed": int(seed),
                        "h_dim": int(current_h_dim) if current_h_dim is not None else None,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                        "failed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )
                print("\n[EXPERIMENT FAILED]")
                print(f"{model_name} | {method} | seed {seed}")
                print(f"{type(exc).__name__}: {exc}")
                traceback.print_exc()

            if not was_completed_before:
                completed_before += 1

            elapsed_min = (time.time() - overall_start) / 60.0
            remaining = max(TOTAL_EXPERIMENTS - completed_before, 0)
            avg_min = elapsed_min / completed_before if completed_before > 0 else np.nan
            estimated_remaining = avg_min * remaining if np.isfinite(avg_min) else np.nan

            status_rows.append(
                {
                    "experiment_index": experiment_counter,
                    "total_experiments": TOTAL_EXPERIMENTS,
                    "model": model_name,
                    "method": method,
                    "seed": int(seed),
                    "h_dim": int(current_h_dim) if current_h_dim is not None else np.nan,
                    "status": status,
                    "val_r2": val_r2,
                    "val_rmse": val_rmse,
                    "val_mae": val_mae,
                    "training_time_min": training_time_min,
                    "completed_experiments": completed_before,
                    "remaining_experiments": remaining,
                    "elapsed_min": elapsed_min,
                    "estimated_remaining_min": estimated_remaining,
                    "progress_percent": 100.0 * completed_before / TOTAL_EXPERIMENTS,
                    "current_phase": "Experiment completed" if status == "completed" else "Experiment failed",
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            save_status(status_rows)

            write_live_progress(
                model_name, method, seed,
                "Experiment completed" if status == "completed" else "Experiment failed",
                experiment_counter, TOTAL_EXPERIMENTS, overall_start,
                completed_count=completed_before,
            )

            print()
            print("-" * 90)
            print(
                f"OVERALL WORKFLOW PROGRESS: "
                f"{100.0 * completed_before / TOTAL_EXPERIMENTS:.1f}% "
                f"({completed_before}/{TOTAL_EXPERIMENTS})"
            )
            if np.isfinite(estimated_remaining):
                print(f"Estimated remaining time: {estimated_remaining:.1f} min")
            print("-" * 90)


# ================================================================
# 32. FINAL RESULT COLLECTION
# ================================================================

print()
print("=" * 90)
print("RESULT COLLECTION")
print("=" * 90)

results_df = (
    collect_completed_results()
)

print(
    f"Completed experiments: "
    f"{len(results_df)}/{MAIN_EXPERIMENTS}"
)


# ================================================================
# 33. CREATE SUMMARY TABLES
# ================================================================

if not results_df.empty:

    (
        summary_by_model,
        summary_by_method,
        best_per_split,
        best_counts,
    ) = create_summary_tables(
        results_df
    )

    print()
    print(
        "=" * 90
    )

    print(
        "VALIDATION SUMMARY BY MODEL"
    )

    print(
        "=" * 90
    )

    display(
        summary_by_model
    )


# ================================================================
# 34. GLOBAL MODEL SELECTION
# ================================================================

if not results_df.empty:

    try:

        selected_model, selection_df = (
            select_global_model(
                results_df
            )
        )

        print()
        print(
            "=" * 90
        )

        print(
            "MODEL SELECTION — VALIDATION ONLY"
        )

        print(
            "=" * 90
        )

        display(
            selection_df
        )

        print()
        print(
            f"SELECTED MODEL: {selected_model}"
        )

        print(
            "Selection basis:"
        )

        print(
            "  1. Lowest mean Validation RMSE"
        )

        print(
            "  2. Lowest mean Validation MAE if tied"
        )

        print(
            "  3. Highest mean Validation R2 if still tied"
        )

        print(
            "  4. Test set was NOT used"
        )

    except Exception as exc:

        print()
        print(
            "[MODEL SELECTION NOT YET AVAILABLE]"
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        print(
            "Run the script again to resume incomplete experiments."
        )


# ================================================================
# 35. FINAL STATUS
# ================================================================

final_results = (
    collect_completed_results()
)

print()
print("=" * 90)
print("STEP 7 FINISHED")
print("=" * 90)

print(
    f"Completed main model results : "
    f"{len(final_results)}/{len(MODELS) * len(METHODS) * len(SEEDS)}"
)

print(
    f"Output directory      : "
    f"{OUTPUT_ROOT}"
)

print()
print(
    "Main output files:"
)

print(
    f"  - {OUTPUT_ROOT / 'ablation_summary_all_runs.csv'}"
)

print(
    f"  - {OUTPUT_ROOT / 'ablation_summary_by_model.csv'}"
)

print(
    f"  - {OUTPUT_ROOT / 'ablation_summary_by_model_and_method.csv'}"
)

print(
    f"  - {OUTPUT_ROOT / 'best_model_by_split.csv'}"
)

print(
    f"  - {OUTPUT_ROOT / 'model_selection_comparison.csv'}"
)

print(
    f"  - {OUTPUT_ROOT / 'model_selection.json'}"
)

print(
    f"  - {OUTPUT_ROOT / 'SELECTED_MODEL.txt'}"
)

print(
    f"  - {OUTPUT_ROOT / 'training_status.csv'}"
)

print(
    f"  - {OUTPUT_ROOT / 'M2_H_SEARCH'}"
)

print()
print(
    "IMPORTANT:"
)

print(
    "Test data were not used for architecture selection."
)

print(
    "No Step 4 feature files were modified."
)

print(
    "No new train/test split was created."
)

print(
    "=" * 90
)