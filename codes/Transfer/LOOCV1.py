
# ============================================================
# STEP 2
# PARTIAL FINE-TUNING (HEAD-ONLY) + LOOCV + FINAL M3
#
# Project: QSRR / RP-HPLC
#
# INPUT:
#   Step1D_Latent_Vectors_150.csv
#   Step1D_Baseline_Predictions_150.csv
#   Step1D_Model_Readiness_Audit.csv
#   HPLCRT.csv
#   Original M2 checkpoints (15 models)
#
# METHOD:
#   3 Split Methods x 5 Seeds = 15 original M2 models
#   10-fold LOOCV per model
#   Train = 9 compounds
#   Held-out = 1 compound
#
# PARTIAL FINE-TUNING:
#   Freeze: Encoder (already represented in latent vectors)
#   Freeze: M2 Backbone
#   Freeze: M2 Interaction layers (a, b)
#   Freeze: M2 Fusion
#   Update: M2 Prediction Head only
#
# FINAL M3:
#   Reload ORIGINAL M2
#   Fine-tune prediction head using all 10 compounds
#   Save 15 independent M3 checkpoints
#
# SAFETY:
#   - Original M2 checkpoints are read-only
#   - Original Encoder checkpoints are read-only
#   - Original Train/Test splits are untouched
#   - Original preprocessing is untouched
#   - Held-out RT is never used for training
#   - Every LOOCV fold starts from original M2
# ============================================================


# ============================================================
# 0. IMPORTS
# ============================================================

import os
import json
import copy
import random
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    "/content/drive/MyDrive/QSRR_Project"
)

TRANSFER_DIR = PROJECT_DIR / "Transfer"

INPUT_FILE = TRANSFER_DIR / "HPLCRT.csv"

STEP1D_DIR = (
    TRANSFER_DIR /
    "Step1D_Integrated_Readiness_Audit"
)

LATENT_FILE = (
    STEP1D_DIR /
    "Step1D_Latent_Vectors_150.csv"
)

BASELINE_FILE = (
    STEP1D_DIR /
    "Step1D_Baseline_Predictions_150.csv"
)

AUDIT_FILE = (
    STEP1D_DIR /
    "Step1D_Model_Readiness_Audit.csv"
)

M2_ROOT = (
    PROJECT_DIR /
    "QSRR_Model_Results" /
    "STEP9_FINAL_MODELS"
)

METHODS = [
    "Random",
    "Scaffold",
    "MaxMin"
]

SEEDS = [1, 2, 3, 4, 5]

LATENT_DIM = 256

N_COMPOUNDS = 10

REG_LAMBDA = 1.0

RANDOM_SEED = 42

CSV_ENCODING = "utf-8-sig"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = (
    TRANSFER_DIR /
    "Step2_Partial_Finetuning_LOOCV"
)

LOOCV_DIR = OUTPUT_DIR / "LOOCV"

FINAL_M3_DIR = OUTPUT_DIR / "Final_M3"

FORCE_RERUN = False

# Baseline predictions should reproduce the Step1D predictions.
# A small numerical tolerance is allowed.
BASELINE_TOLERANCE = 1e-3


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_SEED)


# ============================================================
# 3. GOOGLE DRIVE
# ============================================================

try:

    from google.colab import drive

    if not os.path.isdir("/content/drive/MyDrive"):

        drive.mount(
            "/content/drive",
            force_remount=False
        )

    else:

        print("[DRIVE] Already mounted.")

except ImportError:

    raise RuntimeError(
        "This script must be run in Google Colab."
    )


if not PROJECT_DIR.exists():

    raise FileNotFoundError(
        f"Project not found: {PROJECT_DIR}"
    )


# ============================================================
# 4. REQUIRED FILE CHECK
# ============================================================

required_files = [

    INPUT_FILE,

    LATENT_FILE,

    BASELINE_FILE,

    AUDIT_FILE

]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file missing: {path}"
        )


if not M2_ROOT.exists():

    raise FileNotFoundError(
        f"M2 directory missing: {M2_ROOT}"
    )


print("=" * 72)

print("STEP 2 - PARTIAL FINE-TUNING WITH LOOCV")

print("=" * 72)

print("Project:", PROJECT_DIR)

print("Device:", DEVICE)

print("Regularization lambda:", REG_LAMBDA)


# ============================================================
# 5. OUTPUT SAFETY
# ============================================================

LOOCV_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FINAL_M3_DIR.mkdir(
    parents=True,
    exist_ok=True
)


EXPECTED_OUTPUTS = [

    LOOCV_DIR /
    "Step2_LOOCV_Predictions_150.csv",

    LOOCV_DIR /
    "Step2_LOOCV_Model_Metrics_15.csv",

    LOOCV_DIR /
    "Step2_LOOCV_Summary.json",

    FINAL_M3_DIR /
    "Step2_Final_M3_Training_Summary.csv"

]


if not FORCE_RERUN:

    existing = [

        str(p)

        for p in EXPECTED_OUTPUTS

        if p.exists()

    ]

    if existing:

        raise FileExistsError(

            "Existing Step 2 outputs detected.\n"

            "To protect previous results, execution stopped.\n\n"

            + "\n".join(existing)

        )


# ============================================================
# 6. LOAD NEW COMPOUNDS
# ============================================================

df_new = pd.read_csv(

    INPUT_FILE,

    encoding=CSV_ENCODING

)


required_columns = [

    "number",

    "name",

    "pubchem.smiles.isomeric",

    "rt (Seconds)"

]


missing = [

    c

    for c in required_columns

    if c not in df_new.columns

]


if missing:

    raise ValueError(
        f"Missing columns: {missing}"
    )


df_new = df_new[required_columns].copy()


df_new["number"] = pd.to_numeric(

    df_new["number"],

    errors="raise"

).astype(int)


df_new["rt (Seconds)"] = pd.to_numeric(

    df_new["rt (Seconds)"],

    errors="raise"

)


if len(df_new) != N_COMPOUNDS:

    raise ValueError(
        "Expected exactly 10 compounds."
    )


if df_new["number"].duplicated().any():

    raise ValueError(
        "Duplicate compound numbers detected."
    )


if df_new["rt (Seconds)"].isna().any():

    raise ValueError(
        "Missing experimental RT."
    )


if (df_new["rt (Seconds)"] <= 0).any():

    raise ValueError(
        "RT must be positive."
    )


print("\n[PASS] Input compounds:", len(df_new))


# ============================================================
# 7. LOAD STEP 1D OUTPUTS
# ============================================================

latent_df = pd.read_csv(

    LATENT_FILE,

    encoding=CSV_ENCODING

)


baseline_df = pd.read_csv(

    BASELINE_FILE,

    encoding=CSV_ENCODING

)


audit_df = pd.read_csv(

    AUDIT_FILE,

    encoding=CSV_ENCODING

)


LATENT_COLUMNS = [

    f"Latent_{i:03d}"

    for i in range(1, LATENT_DIM + 1)

]


KEY_COLUMNS = [

    "Method",

    "Seed",

    "Compound_Number"

]


for col in KEY_COLUMNS + LATENT_COLUMNS:

    if col not in latent_df.columns:

        raise ValueError(
            f"Missing latent column: {col}"
        )


BASELINE_REQUIRED = [

    "Method",

    "Seed",

    "Compound_Number",

    "Compound_Name",

    "Experimental_RT_Seconds",

    "M2_Predicted_RT_Seconds"

]


for col in BASELINE_REQUIRED:

    if col not in baseline_df.columns:

        raise ValueError(
            f"Missing baseline column: {col}"
        )


if len(latent_df) != 150:

    raise ValueError(
        "Expected 150 latent vectors."
    )


if len(baseline_df) != 150:

    raise ValueError(
        "Expected 150 baseline predictions."
    )


if len(audit_df) != 15:

    raise ValueError(
        "Expected 15 model audit records."
    )


if not audit_df["Status"].eq("PASS").all():

    raise ValueError(
        "Some Step1D models did not pass the audit."
    )


if latent_df.duplicated(KEY_COLUMNS).any():

    raise ValueError(
        "Duplicate latent records detected."
    )


if baseline_df.duplicated(KEY_COLUMNS).any():

    raise ValueError(
        "Duplicate baseline records detected."
    )


if not np.isfinite(

    latent_df[LATENT_COLUMNS].to_numpy(dtype=float)

).all():

    raise ValueError(
        "Non-finite latent values detected."
    )


if not np.isfinite(

    baseline_df[
        "M2_Predicted_RT_Seconds"
    ].to_numpy(dtype=float)

).all():

    raise ValueError(
        "Non-finite baseline predictions."
    )


# Check compound coverage and experimental RT agreement.

expected_numbers = set(

    df_new["number"].tolist()

)

RT_LOOKUP = dict(

    zip(

        df_new["number"],

        df_new["rt (Seconds)"]

    )

)


for method in METHODS:

    for seed in SEEDS:

        lsub = latent_df[

            (latent_df["Method"] == method) &

            (latent_df["Seed"] == seed)

        ]


        bsub = baseline_df[

            (baseline_df["Method"] == method) &

            (baseline_df["Seed"] == seed)

        ]


        if set(

            lsub["Compound_Number"].astype(int)

        ) != expected_numbers:

            raise ValueError(

                f"Missing latent compounds: {method} Seed {seed}"

            )


        if set(

            bsub["Compound_Number"].astype(int)

        ) != expected_numbers:

            raise ValueError(

                f"Missing baseline compounds: {method} Seed {seed}"

            )


        for _, row in bsub.iterrows():

            number = int(row["Compound_Number"])

            actual_rt = float(
                row["Experimental_RT_Seconds"]
            )

            expected_rt = float(
                RT_LOOKUP[number]
            )

            if not np.isclose(

                actual_rt,

                expected_rt,

                atol=1e-8

            ):

                raise ValueError(

                    f"RT mismatch: {method}, Seed {seed}, "
                    f"Compound {number}"

                )


print("[PASS] Step1D data verified.")

print("[PASS] 150 latent vectors.")

print("[PASS] 150 baseline predictions.")

print("[PASS] 15 original models.")


# ============================================================
# 8. ORIGINAL M2 ARCHITECTURE
# ============================================================

class M2Model(nn.Module):

    def __init__(

        self,

        input_dim,

        h_dim,

        dropout

    ):

        super().__init__()


        self.backbone = nn.Sequential(

            nn.Linear(input_dim, 256),

            nn.GELU(),

            nn.Dropout(dropout),


            nn.Linear(256, 128),

            nn.GELU(),

            nn.Dropout(dropout),


            nn.Linear(128, h_dim),

            nn.GELU()

        )


        self.a = nn.Linear(

            h_dim,

            h_dim

        )


        self.b = nn.Linear(

            h_dim,

            h_dim

        )


        self.fusion = nn.Sequential(

            nn.Linear(

                2 * h_dim,

                h_dim

            ),

            nn.GELU(),

            nn.Dropout(dropout)

        )


        self.head = nn.Linear(

            h_dim,

            1

        )


    def forward_features(self, x):

        z = self.backbone(x)

        interaction = self.a(z) * self.b(z)

        fused = self.fusion(

            torch.cat(

                [z, interaction],

                dim=1

            )

        )

        return fused


    def forward(self, x):

        return self.head(

            self.forward_features(x)

        )


# ============================================================
# 9. CHECKPOINT LOADER
# ============================================================

def safe_torch_load(path):

    try:

        return torch.load(

            path,

            map_location="cpu",

            weights_only=True

        )

    except TypeError:

        return torch.load(

            path,

            map_location="cpu"

        )


def get_m2_path(method, seed):

    return (

        M2_ROOT /

        method /

        f"seed_{seed}" /

        "M2" /

        "model.pt"

    )


def load_original_m2(method, seed):

    path = get_m2_path(

        method,

        seed

    )


    if not path.exists():

        raise FileNotFoundError(path)


    checkpoint = safe_torch_load(path)


    required_keys = [

        "input_dim",

        "h_dim",

        "architecture",

        "dropout",

        "model_state_dict"

    ]


    for key in required_keys:

        if key not in checkpoint:

            raise ValueError(

                f"Missing checkpoint key: {key}"

            )


    if checkpoint["architecture"] != (

        "M2_backbone_interaction_fusion_head"

    ):

        raise ValueError(

            f"Unexpected architecture: {path}"

        )


    if int(checkpoint["input_dim"]) != LATENT_DIM:

        raise ValueError(

            f"Invalid input dimension: {path}"

        )


    model = M2Model(

        input_dim=int(checkpoint["input_dim"]),

        h_dim=int(checkpoint["h_dim"]),

        dropout=float(checkpoint["dropout"])

    )


    model.load_state_dict(

        checkpoint["model_state_dict"],

        strict=True

    )


    model.to(DEVICE)

    model.eval()


    return model, checkpoint, path


# ============================================================
# 10. REGULARIZED HEAD-ONLY UPDATE
# ============================================================

def fit_head_from_original_prior(

    features,

    targets,

    original_head,

    reg_lambda

):

    """

    Closed-form regularized update of the original M2 head.

    Objective:

       Minimize:

       ||X theta - y||^2
       + lambda ||theta - theta_original||^2

    Only the prediction head is updated.

    All upstream layers remain frozen.

    """


    H = np.asarray(

        features,

        dtype=np.float64

    )


    y = np.asarray(

        targets,

        dtype=np.float64

    ).reshape(-1, 1)


    if H.ndim != 2:

        raise ValueError(
            "Features must be a 2D matrix."
        )


    if len(H) != len(y):

        raise ValueError(
            "Feature and target counts differ."
        )


    # Add bias column.

    X = np.concatenate(

        [

            H,

            np.ones(

                (len(H), 1),

                dtype=np.float64

            )

        ],

        axis=1

    )


    original_w = (

        original_head.weight

        .detach()

        .cpu()

        .numpy()

        .astype(np.float64)

        .reshape(-1, 1)

    )


    original_b = (

        original_head.bias

        .detach()

        .cpu()

        .numpy()

        .astype(np.float64)

        .reshape(1, 1)

    )


    theta_original = np.vstack(

        [

            original_w,

            original_b

        ]

    )


    residual = (

        y - X @ theta_original

    )


    A = (

        X.T @ X +

        float(reg_lambda) *

        np.eye(

            X.shape[1],

            dtype=np.float64

        )

    )


    rhs = X.T @ residual


    try:

        delta = np.linalg.solve(

            A,

            rhs

        )

    except np.linalg.LinAlgError:

        delta = np.linalg.lstsq(

            A,

            rhs,

            rcond=None

        )[0]


    theta_new = (

        theta_original + delta

    )


    new_weight = torch.tensor(

        theta_new[:-1].T,

        dtype=original_head.weight.dtype

    )


    new_bias = torch.tensor(

        theta_new[-1, 0],

        dtype=original_head.bias.dtype

    )


    return new_weight, new_bias


def apply_head_weights(

    model,

    weight,

    bias

):

    with torch.no_grad():

        model.head.weight.copy_(

            weight.to(DEVICE)

        )

        model.head.bias.copy_(

            bias.to(DEVICE)

        )


# ============================================================
# 11. METRICS
# ============================================================

def calculate_metrics(

    y_true,

    y_pred

):

    y_true = np.asarray(

        y_true,

        dtype=float

    )


    y_pred = np.asarray(

        y_pred,

        dtype=float

    )


    residual = (

        y_pred - y_true

    )


    mae = np.mean(

        np.abs(residual)

    )


    rmse = np.sqrt(

        np.mean(residual ** 2)

    )


    bias = np.mean(

        residual

    )


    return {

        "MAE_Seconds": float(mae),

        "RMSE_Seconds": float(rmse),

        "Bias_Seconds": float(bias)

    }


# ============================================================
# 12. OUTPUT COLLECTION
# ============================================================

loocv_rows = []

metric_rows = []

final_m3_rows = []


EXPECTED_MODELS = (

    len(METHODS) * len(SEEDS)

)


EXPECTED_FOLDS = (

    EXPECTED_MODELS * N_COMPOUNDS

)


print("\n")

print("=" * 72)

print("STARTING LOOCV")

print("=" * 72)


# ============================================================
# 13. MAIN LOOP
# ============================================================

for method in METHODS:

    for seed in SEEDS:


        print("\n")

        print("-" * 72)

        print(

            f"METHOD: {method} | SEED: {seed}"

        )

        print("-" * 72)


        # ----------------------------------------------------
        # A. LOAD ORIGINAL M2
        # ----------------------------------------------------

        original_model, checkpoint, original_path = (

            load_original_m2(

                method,

                seed

            )

        )


        # ----------------------------------------------------
        # B. GET LATENT AND BASELINE DATA
        # ----------------------------------------------------

        lsub = latent_df[

            (latent_df["Method"] == method) &

            (latent_df["Seed"] == seed)

        ].copy()


        bsub = baseline_df[

            (baseline_df["Method"] == method) &

            (baseline_df["Seed"] == seed)

        ].copy()


        lsub = lsub.sort_values(

            "Compound_Number"

        ).reset_index(drop=True)


        bsub = bsub.sort_values(

            "Compound_Number"

        ).reset_index(drop=True)


        numbers = lsub[

            "Compound_Number"

        ].astype(int).to_numpy()


        if not np.array_equal(

            numbers,

            bsub["Compound_Number"].astype(int).to_numpy()

        ):

            raise ValueError(

                f"Latent/baseline mismatch: {method} Seed {seed}"

            )


        Z = lsub[

            LATENT_COLUMNS

        ].to_numpy(

            dtype=np.float32

        )


        y = bsub[

            "Experimental_RT_Seconds"

        ].to_numpy(

            dtype=np.float64

        )


        baseline_predictions = bsub[

            "M2_Predicted_RT_Seconds"

        ].to_numpy(

            dtype=np.float64

        )


        # ----------------------------------------------------
        # C. COMPUTE FROZEN M2 REPRESENTATION
        # ----------------------------------------------------

        z_tensor = torch.tensor(

            Z,

            dtype=torch.float32,

            device=DEVICE

        )


        with torch.no_grad():

            H_tensor = original_model.forward_features(

                z_tensor

            )


            H = (

                H_tensor

                .detach()

                .cpu()

                .numpy()

                .astype(np.float64)

            )


        expected_h_dim = int(

            checkpoint["h_dim"]

        )


        if H.shape != (

            N_COMPOUNDS,

            expected_h_dim

        ):

            raise ValueError(

                f"Unexpected hidden feature shape: {H.shape}"

            )


        # ----------------------------------------------------
        # D. VERIFY BASELINE REPRODUCTION
        # ----------------------------------------------------

        with torch.no_grad():

            reproduced_baseline = (

                original_model(

                    z_tensor

                )

                .reshape(-1)

                .detach()

                .cpu()

                .numpy()

            )


        max_difference = float(

            np.max(

                np.abs(

                    reproduced_baseline -

                    baseline_predictions

                )

            )

        )


        print(

            "Baseline reproduction difference:",

            max_difference

        )


        if max_difference > BASELINE_TOLERANCE:

            raise RuntimeError(

                "Baseline predictions do not match Step1D. "

                "Stop before fine-tuning."

            )


        # ----------------------------------------------------
        # E. SAVE ORIGINAL HEAD PRIOR
        # ----------------------------------------------------

        original_head_weight = (

            original_model.head.weight

            .detach()

            .cpu()

            .clone()

        )


        original_head_bias = (

            original_model.head.bias

            .detach()

            .cpu()

            .clone()

        )


        # ----------------------------------------------------
        # F. LOOCV
        # ----------------------------------------------------

        fold_predictions = np.full(

            N_COMPOUNDS,

            np.nan,

            dtype=np.float64

        )


        for heldout_idx in range(

            N_COMPOUNDS

        ):


            train_idx = np.array(

                [

                    i

                    for i in range(N_COMPOUNDS)

                    if i != heldout_idx

                ]

            )


            # Every fold reloads ORIGINAL M2.

            fold_model, _, _ = load_original_m2(

                method,

                seed

            )


            # Freeze every component.

            for parameter in fold_model.parameters():

                parameter.requires_grad = False


            # Only prediction head is trainable.

            for parameter in fold_model.head.parameters():

                parameter.requires_grad = True


            # Verify original head initialization.

            if not torch.equal(

                fold_model.head.weight.detach().cpu(),

                original_head_weight

            ):

                raise RuntimeError(

                    "Fold did not start from original M2 head."

                )


            if not torch.equal(

                fold_model.head.bias.detach().cpu(),

                original_head_bias

            ):

                raise RuntimeError(

                    "Fold bias did not start from original M2."

                )


            # Fit head using 9 training compounds.

            new_weight, new_bias = (

                fit_head_from_original_prior(

                    features=H[train_idx],

                    targets=y[train_idx],

                    original_head=fold_model.head,

                    reg_lambda=REG_LAMBDA

                )

            )


            apply_head_weights(

                fold_model,

                new_weight,

                new_bias

            )


            fold_model.eval()


            # Predict held-out compound.

            heldout_feature = torch.tensor(

                H[heldout_idx:heldout_idx + 1],

                dtype=torch.float32,

                device=DEVICE

            )


            with torch.no_grad():

                prediction = float(

                    fold_model.head(

                        heldout_feature

                    ).reshape(-1)[0].item()

                )


            fold_predictions[heldout_idx] = prediction


            # Record held-out result.

            loocv_rows.append({

                "Method": method,

                "Seed": seed,

                "Fold": heldout_idx + 1,

                "Train_Compounds": 9,

                "Heldout_Compound_Number": int(

                    numbers[heldout_idx]

                ),

                "Heldout_Compound_Name": str(

                    bsub.iloc[heldout_idx][

                        "Compound_Name"

                    ]

                ),

                "Experimental_RT_Seconds": float(

                    y[heldout_idx]

                ),

                "M2_Baseline_Prediction_Seconds": float(

                    baseline_predictions[heldout_idx]

                ),

                "M3_LOOCV_Prediction_Seconds": prediction,

                "M2_Absolute_Error_Seconds": float(

                    abs(

                        baseline_predictions[heldout_idx] -

                        y[heldout_idx]

                    )

                ),

                "M3_Absolute_Error_Seconds": float(

                    abs(

                        prediction -

                        y[heldout_idx]

                    )

                ),

                "Regularization_Lambda": REG_LAMBDA,

                "Training_Compound_Numbers": ";".join(

                    str(numbers[i])

                    for i in train_idx

                ),

                "Original_M2_Checkpoint": str(

                    original_path

                )

            })


            print(

                f"Fold {heldout_idx + 1:02d}/10 | "

                f"Held-out compound {numbers[heldout_idx]} | "

                f"Prediction = {prediction:.4f} s"

            )


        # ----------------------------------------------------
        # G. LOOCV METRICS
        # ----------------------------------------------------

        if not np.isfinite(fold_predictions).all():

            raise RuntimeError(

                "Missing LOOCV predictions."

            )


        m2_metrics = calculate_metrics(

            y,

            baseline_predictions

        )


        m3_metrics = calculate_metrics(

            y,

            fold_predictions

        )


        metric_rows.append({

            "Method": method,

            "Seed": seed,

            "Independent_Compounds": 10,

            "LOOCV_Folds": 10,

            "M2_Baseline_MAE_Seconds": (

                m2_metrics["MAE_Seconds"]

            ),

            "M2_Baseline_RMSE_Seconds": (

                m2_metrics["RMSE_Seconds"]

            ),

            "M2_Baseline_Bias_Seconds": (

                m2_metrics["Bias_Seconds"]

            ),

            "M3_LOOCV_MAE_Seconds": (

                m3_metrics["MAE_Seconds"]

            ),

            "M3_LOOCV_RMSE_Seconds": (

                m3_metrics["RMSE_Seconds"]

            ),

            "M3_LOOCV_Bias_Seconds": (

                m3_metrics["Bias_Seconds"]

            ),

            "MAE_Change_M3_minus_M2": (

                m3_metrics["MAE_Seconds"] -

                m2_metrics["MAE_Seconds"]

            ),

            "RMSE_Change_M3_minus_M2": (

                m3_metrics["RMSE_Seconds"] -

                m2_metrics["RMSE_Seconds"]

            ),

            "Fine_Tuned_Component": "Prediction Head only",

            "Regularization_Lambda": REG_LAMBDA

        })


        print("\nLOOCV SUMMARY")

        print(

            f"M2 MAE: {m2_metrics['MAE_Seconds']:.4f} s"

        )

        print(

            f"M3 LOOCV MAE: {m3_metrics['MAE_Seconds']:.4f} s"

        )


        # ====================================================
        # 14. FINAL M3 TRAINING USING ALL 10 COMPOUNDS
        # ====================================================

        print("\n[FINAL M3] Training with all 10 compounds...")


        # Reload original M2 again.

        final_model, final_checkpoint, final_original_path = (

            load_original_m2(

                method,

                seed

            )

        )


        # Freeze all parameters.

        for parameter in final_model.parameters():

            parameter.requires_grad = False


        for parameter in final_model.head.parameters():

            parameter.requires_grad = True


        # Generate frozen hidden representation.

        with torch.no_grad():

            final_H_tensor = (

                final_model.forward_features(

                    z_tensor

                )

            )


            final_H = (

                final_H_tensor

                .detach()

                .cpu()

                .numpy()

                .astype(np.float64)

            )


        # Fit prediction head using all 10 compounds.

        final_weight, final_bias = (

            fit_head_from_original_prior(

                features=final_H,

                targets=y,

                original_head=final_model.head,

                reg_lambda=REG_LAMBDA

            )

        )


        apply_head_weights(

            final_model,

            final_weight,

            final_bias

        )


        final_model.eval()


        # ----------------------------------------------------
        # VERIFY FROZEN PARAMETERS
        # ----------------------------------------------------

        original_state = (

            final_checkpoint["model_state_dict"]

        )


        final_state = (

            final_model.state_dict()

        )


        upstream_keys = [

            key

            for key in final_state.keys()

            if not key.startswith("head.")

        ]


        for key in upstream_keys:

            if not torch.equal(

                final_state[key].detach().cpu(),

                original_state[key].detach().cpu()

            ):

                raise RuntimeError(

                    f"Frozen parameter changed: {key}"

                )


        # ----------------------------------------------------
        # IN-SAMPLE TRAINING METRICS
        # ----------------------------------------------------

        with torch.no_grad():

            final_train_predictions = (

                final_model(

                    z_tensor

                )

                .reshape(-1)

                .detach()

                .cpu()

                .numpy()

            )


        final_train_metrics = calculate_metrics(

            y,

            final_train_predictions

        )


        # ----------------------------------------------------
        # SAVE NEW M3 CHECKPOINT
        # ----------------------------------------------------

        final_checkpoint = copy.deepcopy(

            final_checkpoint

        )


        final_checkpoint["model_state_dict"] = {

            key: value.detach().cpu().clone()

            for key, value in final_model.state_dict().items()

        }


        final_checkpoint["transfer_learning"] = {

            "created_by": (

                "Step2 Partial Fine-tuning with LOOCV"

            ),

            "method": method,

            "seed": int(seed),

            "fine_tuned_component": (

                "Prediction Head only"

            ),

            "frozen_components": [

                "M2 Backbone",

                "M2 Interaction layer a",

                "M2 Interaction layer b",

                "M2 Fusion"

            ],

            "training_compounds": 10,

            "rt_unit": "Seconds",

            "regularization": (

                "Quadratic penalty toward original pretrained head"

            ),

            "regularization_lambda": float(

                REG_LAMBDA

            ),

            "initialized_from_original_m2": str(

                final_original_path

            ),

            "original_m2_modified": False,

            "original_encoder_modified": False,

            "original_train_test_modified": False

        }


        model_output_dir = (

            FINAL_M3_DIR /

            method /

            f"seed_{seed}"

        )


        model_output_dir.mkdir(

            parents=True,

            exist_ok=True

        )


        m3_path = (

            model_output_dir /

            "M3_model.pt"

        )


        if m3_path.exists() and not FORCE_RERUN:

            raise FileExistsError(

                f"Refusing to overwrite: {m3_path}"

            )


        torch.save(

            final_checkpoint,

            m3_path

        )


        final_m3_rows.append({

            "Method": method,

            "Seed": seed,

            "Final_M3_Checkpoint": str(

                m3_path

            ),

            "Original_M2_Checkpoint": str(

                final_original_path

            ),

            "Training_Compounds": 10,

            "Fine_Tuned_Component": (

                "Prediction Head only"

            ),

            "Regularization_Lambda": REG_LAMBDA,

            "Training_MAE_Seconds_IN_SAMPLE": (

                final_train_metrics["MAE_Seconds"]

            ),

            "Training_RMSE_Seconds_IN_SAMPLE": (

                final_train_metrics["RMSE_Seconds"]

            ),

            "Training_Bias_Seconds_IN_SAMPLE": (

                final_train_metrics["Bias_Seconds"]

            ),

            "Metric_Type": "In-sample training metric",

            "Note": (

                "Not independent test performance."

            )

        })


        print("[SAVED] Final M3:", m3_path)


# ============================================================
# 15. CREATE OUTPUT DATAFRAMES
# ============================================================

loocv_df = pd.DataFrame(

    loocv_rows

)


metrics_df = pd.DataFrame(

    metric_rows

)


final_m3_df = pd.DataFrame(

    final_m3_rows

)


# ============================================================
# 16. FINAL INTEGRITY CHECKS
# ============================================================

if len(loocv_df) != EXPECTED_FOLDS:

    raise RuntimeError(

        f"Expected 150 LOOCV predictions, got {len(loocv_df)}"

    )


if len(metrics_df) != EXPECTED_MODELS:

    raise RuntimeError(

        "Expected 15 model metric records."

    )


if len(final_m3_df) != EXPECTED_MODELS:

    raise RuntimeError(

        "Expected 15 final M3 models."

    )


if loocv_df.duplicated(

    [

        "Method",

        "Seed",

        "Heldout_Compound_Number"

    ]

).any():

    raise RuntimeError(

        "Duplicate held-out predictions detected."

    )


if not np.isfinite(

    loocv_df[

        "M3_LOOCV_Prediction_Seconds"

    ].to_numpy(dtype=float)

).all():

    raise RuntimeError(

        "Non-finite LOOCV predictions."

    )


if not all(

    Path(path).exists()

    for path in final_m3_df[

        "Final_M3_Checkpoint"

    ]

):

    raise RuntimeError(

        "Some M3 checkpoint files are missing."

    )


# ============================================================
# 17. SAVE OUTPUTS SAFELY
# ============================================================

def save_csv_safely(

    dataframe,

    path

):

    temporary_path = path.with_name(

        path.stem + ".tmp" + path.suffix

    )


    dataframe.to_csv(

        temporary_path,

        index=False,

        encoding=CSV_ENCODING

    )


    os.replace(

        temporary_path,

        path

    )


loocv_prediction_path = (

    LOOCV_DIR /

    "Step2_LOOCV_Predictions_150.csv"

)


loocv_metrics_path = (

    LOOCV_DIR /

    "Step2_LOOCV_Model_Metrics_15.csv"

)


final_m3_summary_path = (

    FINAL_M3_DIR /

    "Step2_Final_M3_Training_Summary.csv"

)


summary_path = (

    LOOCV_DIR /

    "Step2_LOOCV_Summary.json"

)


save_csv_safely(

    loocv_df,

    loocv_prediction_path

)


save_csv_safely(

    metrics_df,

    loocv_metrics_path

)


save_csv_safely(

    final_m3_df,

    final_m3_summary_path

)


# ============================================================
# 18. SUMMARY JSON
# ============================================================

summary = {

    "Step": (

        "Step 2 - Partial Fine-tuning with LOOCV"

    ),

    "Status": "PASS",

    "Methods": METHODS,

    "Seeds": SEEDS,

    "Original_M2_Models": 15,

    "New_Compounds": 10,

    "LOOCV_Folds_Per_Model": 10,

    "Total_LOOCV_Predictions": 150,

    "Fine_Tuned_Component": (

        "Prediction Head only"

    ),

    "Frozen_Components": [

        "M2 Backbone",

        "M2 Interaction layers",

        "M2 Fusion"

    ],

    "Regularization": (

        "Quadratic penalty toward original pretrained head"

    ),

    "Regularization_Lambda": float(

        REG_LAMBDA

    ),

    "Final_M3_Models_Created": 15,

    "RT_Unit": "Seconds",

    "Heldout_RT_Used_For_Training": False,

    "Every_LOOCV_Fold_Started_From_Original_M2": True,

    "Final_M3_Started_From_Original_M2": True,

    "Original_M2_Modified": False,

    "Original_Encoder_Modified": False,

    "Original_Train_Test_Modified": False,

    "Original_Test_Set_Used": False,

    "Output_Directory": str(

        OUTPUT_DIR

    ),

    "Output_Files": [

        str(loocv_prediction_path),

        str(loocv_metrics_path),

        str(summary_path),

        str(final_m3_summary_path)

    ]

}


with open(

    summary_path,

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        summary,

        f,

        indent=4,

        ensure_ascii=False

    )


# ============================================================
# 19. FINAL REPORT
# ============================================================

print("\n")

print("=" * 72)

print("STEP 2 COMPLETED")

print("=" * 72)


print(

    "LOOCV predictions:",

    len(loocv_df),

    "/ 150"

)


print(

    "Original M2 models evaluated:",

    len(metrics_df),

    "/ 15"

)


print(

    "Final M3 models created:",

    len(final_m3_df),

    "/ 15"

)


print("\nLOOCV MODEL METRICS")


print(

    metrics_df.to_string(

        index=False

    )

)


print("\nOUTPUT FILES")


print(loocv_prediction_path)

print(loocv_metrics_path)

print(summary_path)

print(final_m3_summary_path)


print("\nIMPORTANT")


print(

    "1. LOOCV predictions are based on 10 held-out folds per model."

)


print(

    "2. The 150 predictions are repeated model/fold results on 10 compounds, "

    "not 150 independent compounds."

)


print(

    "3. Final M3 in-sample metrics are not independent test performance."

)


print(

    "4. Original M2 checkpoints were not modified."

)


print(

    "5. Original Encoder checkpoints were not modified."

)


print(

    "6. Original Train/Test splits were not modified."

)


print(

    "7. Original Test set was not used."

)


print("=" * 72)
