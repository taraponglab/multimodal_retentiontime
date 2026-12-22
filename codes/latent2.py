#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
QSRR Multimodal Latent Encoder-Decoder
======================================

Final stage:
    latent dimension = 256
    3 split methods x 5 seeds = 15 final models
    3 methods x 16 figures = 48 figures

Methods:
    Random, Scaffold, MaxMin

Latent dimensions:
    64, 128, 256

Inputs:
    1) 30 RDKit descriptors
    2) 2048-bit Morgan fingerprint
    3) molecular graph (37 node features, 16 edge features)

Architecture:
    Descriptor: 30 -> 128 -> 128
    Morgan:     2048 -> 256 -> 128
    Graph:      GINEConv -> GINEConv -> global mean pool -> 128
    Fusion:     384 -> latent_dim
    Decoder:    latent_dim -> 384 -> 128 + 128 + 128

Loss:
    descriptor MSE
    + Morgan BCEWithLogits
    + graph-embedding MSE

Important:
    - Step 4 files are READ ONLY.
    - Existing train/test splits are not recreated.
    - Validation comes only from original training data.
    - Test data are never used for training/validation/selection.
    - The same validation split is reused for latent 64/128/256.
    - Descriptor imputation/scaling is fit on the training subset only.
    - Morgan remains binary.
    - Original_Row_ID is the alignment key.
    - Checkpoint is saved every epoch.
    - Completed runs are skipped when rerunning.
    - Results are aggregated at 5-seed/method level.
    - Figures A/B are generated separately for each Seed plus combined 5-seed figures; C-F are method-level 5-seed aggregates.
    - A/B include separate Seed files and combined 5-seed files; C-F remain aggregate figures.
    - Figures use actual results only.

Important scientific note:
    The graph target is the graph encoder's 128-dimensional embedding.
    Therefore graph reconstruction is embedding reconstruction, not
    atom/bond graph generation.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path("/content/drive/MyDrive/QSRR_Project")
FEATURE_ROOT = PROJECT_ROOT / "QSRR_Features"
OUTPUT_ROOT = PROJECT_ROOT / "QSRR_Latent_Results_EndToEnd"

SUMMARY_ROOT = OUTPUT_ROOT / "summary"
FIGURE_ROOT = SUMMARY_ROOT / "figures"
CHECKPOINT_ROOT = OUTPUT_ROOT / "checkpoints"

METHODS = ["Random", "Scaffold", "MaxMin"]
SEEDS = [1, 2, 3, 4, 5]
LATENT_DIMS = [64, 128, 256]

DESCRIPTOR_DIM = 30
MORGAN_DIM = 2048
MODALITY_DIM = 128
GRAPH_NODE_DIM = 37
GRAPH_EDGE_DIM = 16

VALIDATION_FRACTION = 0.10
MAX_TRAINING_SAMPLES = 100_000
MAX_VALIDATION_SAMPLES = 20_000

BATCH_SIZE = 64
EPOCHS = 20
FINAL_EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 15

# Save after every epoch for robust resume.
CHECKPOINT_EVERY = 1

RANDOM_STATE = 1
NUM_WORKERS = 0

# Speed optimizations used only for the FINAL latent-256 training.
# They do not change splits, inputs, latent dimension, loss definition,
# test usage, or figure definitions.
USE_AMP_FINAL = True
USE_TF32_FINAL = True

CSV_ENCODING = "utf-8-sig"

# Set True only if you really want latent CSV files for all molecules.
SAVE_LATENT_VECTORS = False

# Early stopping monitors total validation reconstruction loss.
MONITOR_METRIC = "val_total_loss"

DESCRIPTOR_COLUMNS = [
    "MolWt",
    "MolLogP",
    "MolMR",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "FractionCSP3",
    "HeavyAtomCount",
    "NHOHCount",
    "NOCount",
    "LabuteASA",
    "BalabanJ",
    "BertzCT",
    "Chi0v",
    "Chi1v",
    "Chi2v",
    "Chi3v",
    "Chi4v",
    "Kappa1",
    "Kappa2",
    "Kappa3",
    "MolNumAromaticHeterocycles",
    "MolNumAliphaticHeterocycles",
    "NumHeteroatoms",
    "ExactMolWt",
]

MORGAN_COLUMNS = [
    f"MorganFP_{i:04d}" for i in range(1, MORGAN_DIM + 1)
]


# ============================================================================
# BASIC UTILITIES
# ============================================================================

def print_section(title: str) -> None:
    line = "=" * 80
    print(f"\n{line}\n{title}\n{line}")


def print_stage_progress(label: str, percent: float) -> None:
    """Print clear pipeline-level progress for long Colab runs."""
    percent = max(0.0, min(100.0, float(percent)))
    print(f"\n[PIPELINE {percent:6.2f}%] {label}")


def configure_gpu_speed() -> None:
    """Enable safe GPU math optimizations; no-op on CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            if USE_TF32_FINAL:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    import numpy as np
    np.random.seed(seed)

    import torch
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def json_default(obj: Any) -> Any:
    import numpy as np
    import torch

    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)

    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )

    tmp_path.replace(path)


def save_dataframe(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding=CSV_ENCODING)
    tmp_path.replace(path)


def install_package(
    package: str,
    import_name: Optional[str] = None,
) -> None:
    """Install one package only when its import is unavailable."""
    name = import_name or package

    try:
        __import__(name)
        print(f"[OK] {package} is already installed.")
        return
    except ImportError:
        pass

    print(f"[INSTALL] Installing {package} ...")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            package,
        ]
    )

    # Verify immediately after installation. This prevents the script from
    # reaching print_versions() with a missing dependency.
    try:
        __import__(name)
    except ImportError as exc:
        raise RuntimeError(
            f"Package '{package}' was installed but import '{name}' "
            "still fails. Restart the Colab runtime and run the script again."
        ) from exc

    print(f"[OK] {package} installed and import verified.")


def setup_environment() -> None:
    """Install/check every library required by this script.

    The order is intentional:
    1. Core scientific Python packages
    2. RDKit
    3. PyTorch
    4. PyTorch Geometric
    5. Plotting/progress packages

    PyTorch is never reinstalled when Colab already provides it. This avoids
    unnecessarily replacing the CUDA-enabled Colab PyTorch build.
    """
    print_section("1. ENVIRONMENT SETUP")

    print("Checking/installing required Python libraries...")

    # Core numerical/data packages.
    install_package("numpy", "numpy")
    install_package("pandas", "pandas")
    install_package("scikit-learn", "sklearn")

    # RDKit MUST be available before print_versions() imports rdBase.
    install_package("rdkit", "rdkit")

    # Colab normally provides PyTorch. Only install it if it is genuinely
    # missing; do not replace an existing Colab CUDA build.
    install_package("torch", "torch")

    # PyTorch Geometric is required for Data/Batch/GINEConv. Install only
    # after torch has been verified.
    install_package("torch-geometric", "torch_geometric")

    # Utility/plotting packages.
    install_package("tqdm", "tqdm")
    install_package("matplotlib", "matplotlib")
    install_package("umap-learn", "umap")

    print("[OK] All required libraries are available.")


def setup_google_drive() -> None:
    """
    Avoid drive.mount() when the script is executed by plain Python.

    Recommended Colab execution:
        %run /content/drive/MyDrive/QSRR_Project/latent.py
    """
    print_section("2. GOOGLE DRIVE")

    if PROJECT_ROOT.exists():
        print(f"Drive/project available: {PROJECT_ROOT}")
        return

    active_kernel = False

    try:
        from IPython import get_ipython
        active_kernel = get_ipython() is not None
    except Exception:
        active_kernel = False

    if active_kernel:
        try:
            from google.colab import drive
            print("Mounting Google Drive...")
            drive.mount("/content/drive")
        except Exception as exc:
            raise RuntimeError(
                "Google Drive mounting failed. Run this first in a Colab cell:\n"
                "from google.colab import drive\n"
                "drive.mount('/content/drive')"
            ) from exc
    else:
        raise RuntimeError(
            "Google Drive is not mounted.\n\n"
            "In Colab, run:\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n\n"
            "Then run the script with:\n"
            "%run /content/drive/MyDrive/QSRR_Project/latent.py"
        )

    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(
            f"Project directory not found:\n{PROJECT_ROOT}"
        )


def print_versions() -> None:
    print_section("3. LIBRARY VERSIONS")

    import numpy as np
    import pandas as pd
    import sklearn
    import matplotlib
    import torch
    import torch_geometric
    from rdkit import rdBase

    print(f"Python        : {sys.version.split()[0]}")
    print(f"NumPy         : {np.__version__}")
    print(f"pandas        : {pd.__version__}")
    print(f"scikit-learn  : {sklearn.__version__}")
    print(f"matplotlib    : {matplotlib.__version__}")
    print(f"PyTorch       : {torch.__version__}")
    print(f"PyG           : {torch_geometric.__version__}")
    print(f"RDKit         : {rdBase.rdkitVersion}")


def get_device():
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device        : {device}")
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
        print(f"CUDA          : {torch.version.cuda}")
    else:
        device = torch.device("cpu")
        print("Device        : cpu")
        print("GPU           : not available")

    return device


# ============================================================================
# FILE DISCOVERY
# ============================================================================

def read_csv_columns(path: Path) -> List[str]:
    import pandas as pd

    try:
        return list(
            pd.read_csv(
                path,
                nrows=0,
                encoding=CSV_ENCODING,
            ).columns
        )
    except Exception:
        return []


def find_descriptor_file(
    feature_folder: Path,
    dataset: str,
) -> Path:
    required = set(DESCRIPTOR_COLUMNS)
    candidates = []

    for path in feature_folder.rglob("*.csv"):
        columns = set(read_csv_columns(path))

        if not required.issubset(columns):
            continue

        name = path.name.lower()
        score = 0

        if dataset.lower() in name:
            score += 30
        if "descriptor" in name:
            score += 20
        if "train" in name:
            score += 10
        if "test" in name:
            score += 10
        if "combined" in name:
            score -= 30

        candidates.append((score, str(path), path))

    if not candidates:
        raise FileNotFoundError(
            "Could not find a descriptor CSV with the exact 30 descriptor "
            f"columns under:\n{feature_folder}"
        )

    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][2]


def find_morgan_file(
    feature_folder: Path,
    dataset: str,
) -> Path:
    required = {"MorganFP_0001", "MorganFP_2048"}
    candidates = []

    for path in feature_folder.rglob("*.csv"):
        columns = set(read_csv_columns(path))

        if not required.issubset(columns):
            continue

        name = path.name.lower()
        score = 0

        if dataset.lower() in name:
            score += 30
        if "morgan" in name:
            score += 20
        if "train" in name:
            score += 10
        if "test" in name:
            score += 10
        if "combined" in name:
            score -= 30

        candidates.append((score, str(path), path))

    if not candidates:
        raise FileNotFoundError(
            "Could not find a Morgan CSV containing MorganFP_0001 and "
            f"MorganFP_2048 under:\n{feature_folder}"
        )

    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][2]


def find_graph_file(
    feature_folder: Path,
    dataset: str,
) -> Path:
    exact_name = f"{dataset.lower()}_graphs.pt"

    exact = [
        p for p in feature_folder.rglob("*.pt")
        if p.name.lower() == exact_name
    ]

    if exact:
        return exact[0]

    candidates = [
        p for p in feature_folder.rglob("*.pt")
        if dataset.lower() in p.name.lower()
        and "graph" in p.name.lower()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"Could not find graph file for dataset={dataset} under:\n"
            f"{feature_folder}"
        )

    candidates.sort(key=lambda p: str(p))
    return candidates[0]


def discover_experiment_files(
    method: str,
    seed: int,
) -> Dict[str, Path]:
    folder = FEATURE_ROOT / method / f"seed_{seed}"

    if not folder.exists():
        raise FileNotFoundError(
            f"Feature folder does not exist:\n{folder}"
        )

    return {
        "train_descriptor": find_descriptor_file(folder, "train"),
        "test_descriptor": find_descriptor_file(folder, "test"),
        "train_morgan": find_morgan_file(folder, "train"),
        "test_morgan": find_morgan_file(folder, "test"),
        "train_graph": find_graph_file(folder, "train"),
        "test_graph": find_graph_file(folder, "test"),
    }


# ============================================================================
# INPUT VALIDATION
# ============================================================================

def load_csv(path: Path):
    import pandas as pd

    df = pd.read_csv(path, encoding=CSV_ENCODING)

    if "Original_Row_ID" not in df.columns:
        raise ValueError(
            f"Original_Row_ID missing from {path}"
        )

    ids = pd.to_numeric(
        df["Original_Row_ID"],
        errors="coerce",
    )

    if ids.isna().any():
        raise ValueError(
            f"Original_Row_ID contains missing/non-numeric values in {path}"
        )

    df["Original_Row_ID"] = ids.astype("int64")

    return df


def validate_table(
    df,
    descriptor: bool = False,
    morgan: bool = False,
) -> None:
    import numpy as np
    import pandas as pd

    if df["Original_Row_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Original_Row_ID values detected."
        )

    if descriptor:
        missing = [
            col for col in DESCRIPTOR_COLUMNS
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing descriptor columns: {missing}"
            )

        values = (
            df[DESCRIPTOR_COLUMNS]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )

        if np.isinf(values).any():
            raise ValueError(
                "Descriptor data contain infinite values."
            )

    if morgan:
        missing = [
            col for col in MORGAN_COLUMNS
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing Morgan columns. First missing: {missing[:10]}"
            )

        values = (
            df[MORGAN_COLUMNS]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )

        if np.isinf(values).any():
            raise ValueError(
                "Morgan data contain infinite values."
            )

        finite = values[np.isfinite(values)]

        if not set(finite.tolist()).issubset({0.0, 1.0}):
            raise ValueError(
                "Morgan fingerprint is not strictly binary 0/1."
            )


def load_graphs(path: Path) -> List[Any]:
    import torch

    try:
        data = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        data = torch.load(
            path,
            map_location="cpu",
        )

    if isinstance(data, dict):
        for key in [
            "graphs",
            "data_list",
            "train_graphs",
            "test_graphs",
        ]:
            if key in data and isinstance(data[key], (list, tuple)):
                data = data[key]
                break

    if not isinstance(data, (list, tuple)):
        raise ValueError(
            f"Expected list/tuple of PyG graphs in {path}, "
            f"received {type(data)}"
        )

    return list(data)


def graph_row_id(graph) -> int:
    import torch

    for attr in [
        "original_row_id",
        "Original_Row_ID",
        "original_row_ID",
    ]:
        if hasattr(graph, attr):
            value = getattr(graph, attr)

            if torch.is_tensor(value):
                if value.numel() == 1:
                    return int(value.item())

            try:
                return int(value)
            except Exception:
                pass

    if hasattr(graph, "graph_id"):
        graph_id = str(getattr(graph, "graph_id"))

        patterns = [
            r"row[_-]?id[_-]?(\d+)$",
            r"_(\d+)$",
        ]

        for pattern in patterns:
            match = re.search(pattern, graph_id, re.IGNORECASE)

            if match:
                return int(match.group(1))

    raise ValueError(
        "Could not determine Original_Row_ID from graph."
    )


def validate_graphs(
    graphs: List[Any],
    path: Path,
) -> Dict[int, Any]:
    import torch

    mapping = {}

    for index, graph in enumerate(graphs):
        row_id = graph_row_id(graph)

        if row_id in mapping:
            raise ValueError(
                f"Duplicate graph Original_Row_ID={row_id} in {path}"
            )

        if graph.x is None:
            raise ValueError(
                f"Graph {index} has no x."
            )

        if graph.edge_index is None:
            raise ValueError(
                f"Graph {index} has no edge_index."
            )

        if graph.edge_attr is None:
            raise ValueError(
                f"Graph {index} has no edge_attr."
            )

        if graph.x.ndim != 2 or graph.x.shape[1] != GRAPH_NODE_DIM:
            raise ValueError(
                f"Graph {index} x shape={tuple(graph.x.shape)}; "
                f"expected [num_nodes, {GRAPH_NODE_DIM}]."
            )

        if (
            graph.edge_attr.ndim != 2
            or graph.edge_attr.shape[1] != GRAPH_EDGE_DIM
        ):
            raise ValueError(
                f"Graph {index} edge_attr shape="
                f"{tuple(graph.edge_attr.shape)}; "
                f"expected [num_edges, {GRAPH_EDGE_DIM}]."
            )

        if not torch.isfinite(graph.x.float()).all():
            raise ValueError(
                f"Graph {index} contains non-finite x values."
            )

        if not torch.isfinite(graph.edge_attr.float()).all():
            raise ValueError(
                f"Graph {index} contains non-finite edge_attr values."
            )

        mapping[row_id] = graph

    return mapping


def load_experiment_data(
    method: str,
    seed: int,
) -> Dict[str, Any]:
    import numpy as np
    import pandas as pd

    print(f"\n[INPUT] {method} / seed_{seed}")

    files = discover_experiment_files(method, seed)

    for key, path in files.items():
        print(f"  {key:18s}: {path}")

    train_desc = load_csv(files["train_descriptor"])
    test_desc = load_csv(files["test_descriptor"])

    train_morgan = load_csv(files["train_morgan"])
    test_morgan = load_csv(files["test_morgan"])

    validate_table(train_desc, descriptor=True)
    validate_table(test_desc, descriptor=True)

    validate_table(train_morgan, morgan=True)
    validate_table(test_morgan, morgan=True)

    train_graphs = load_graphs(files["train_graph"])
    test_graphs = load_graphs(files["test_graph"])

    train_graph_map = validate_graphs(
        train_graphs,
        files["train_graph"],
    )

    test_graph_map = validate_graphs(
        test_graphs,
        files["test_graph"],
    )

    train_desc_ids = set(train_desc["Original_Row_ID"])
    train_morgan_ids = set(train_morgan["Original_Row_ID"])
    train_graph_ids = set(train_graph_map.keys())

    test_desc_ids = set(test_desc["Original_Row_ID"])
    test_morgan_ids = set(test_morgan["Original_Row_ID"])
    test_graph_ids = set(test_graph_map.keys())

    if not (
        train_desc_ids
        == train_morgan_ids
        == train_graph_ids
    ):
        raise ValueError(
            "Training Descriptor/Morgan/Graph IDs are not aligned."
        )

    if not (
        test_desc_ids
        == test_morgan_ids
        == test_graph_ids
    ):
        raise ValueError(
            "Test Descriptor/Morgan/Graph IDs are not aligned."
        )

    if train_desc_ids.intersection(test_desc_ids):
        raise ValueError(
            "Train/test Original_Row_ID overlap detected."
        )

    rt_col = "rt" if "rt" in train_desc.columns else "RT"

    if rt_col not in train_desc.columns:
        raise ValueError(
            "RT column not found in descriptor table."
        )

    if rt_col not in train_morgan.columns:
        raise ValueError(
            "RT column not found in Morgan table."
        )

    desc_rt = (
        train_desc
        .set_index("Original_Row_ID")
        .loc[
            sorted(train_desc_ids),
            rt_col,
        ]
    )

    morgan_rt = (
        train_morgan
        .set_index("Original_Row_ID")
        .loc[
            sorted(train_desc_ids),
            rt_col,
        ]
    )

    desc_rt = pd.to_numeric(desc_rt, errors="coerce")
    morgan_rt = pd.to_numeric(morgan_rt, errors="coerce")

    if desc_rt.isna().any() or morgan_rt.isna().any():
        raise ValueError(
            "Training RT contains missing/non-numeric values."
        )

    if not np.isfinite(desc_rt.to_numpy()).all():
        raise ValueError(
            "Training RT contains non-finite values."
        )

    if not np.isfinite(morgan_rt.to_numpy()).all():
        raise ValueError(
            "Training RT contains non-finite values."
        )

    if not np.array_equal(
        desc_rt.to_numpy(dtype=float),
        morgan_rt.to_numpy(dtype=float),
    ):
        raise ValueError(
            "RT values differ between descriptor and Morgan tables."
        )

    print(f"  Training molecules : {len(train_desc_ids):,}")
    print(f"  Test molecules     : {len(test_desc_ids):,}")
    print("  Alignment          : PASS")
    print("  Train/test overlap : 0")

    return {
        "files": files,
        "train_desc": train_desc,
        "test_desc": test_desc,
        "train_morgan": train_morgan,
        "test_morgan": test_morgan,
        "train_graph_map": train_graph_map,
        "test_graph_map": test_graph_map,
    }


# ============================================================================
# VALIDATION SPLIT
# ============================================================================

def validation_split_path(
    method: str,
    seed: int,
) -> Path:
    path = (
        OUTPUT_ROOT
        / "validation_splits"
        / method
        / f"seed_{seed}.json"
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    return path


def create_or_load_validation_split(
    method: str,
    seed: int,
    row_ids: List[int],
) -> Tuple[List[int], List[int]]:
    """
    The split is created once and reused by latent 64/128/256.
    """
    import numpy as np
    from sklearn.model_selection import train_test_split

    path = validation_split_path(method, seed)

    row_ids = [int(x) for x in row_ids]
    current_ids = set(row_ids)

    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            saved = json.load(handle)

        train_ids = [int(x) for x in saved["train_ids"]]
        val_ids = [int(x) for x in saved["validation_ids"]]

        if set(train_ids) | set(val_ids) != current_ids:
            raise ValueError(
                f"Saved validation split does not match current data:\n{path}"
            )

        if set(train_ids) & set(val_ids):
            raise ValueError(
                "Saved training/validation split overlaps."
            )

        print(
            f"[VALIDATION] Reusing split: "
            f"train={len(train_ids):,}, val={len(val_ids):,}"
        )

        return train_ids, val_ids

    train_ids, val_ids = train_test_split(
        row_ids,
        test_size=VALIDATION_FRACTION,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    rng = np.random.default_rng(RANDOM_STATE)

    if len(train_ids) > MAX_TRAINING_SAMPLES:
        train_ids = rng.choice(
            np.asarray(train_ids),
            size=MAX_TRAINING_SAMPLES,
            replace=False,
        ).tolist()

    if len(val_ids) > MAX_VALIDATION_SAMPLES:
        val_ids = rng.choice(
            np.asarray(val_ids),
            size=MAX_VALIDATION_SAMPLES,
            replace=False,
        ).tolist()

    train_ids = sorted(int(x) for x in train_ids)
    val_ids = sorted(int(x) for x in val_ids)

    save_json(
        path,
        {
            "method": method,
            "seed": seed,
            "validation_fraction": VALIDATION_FRACTION,
            "random_state": RANDOM_STATE,
            "max_training_samples": MAX_TRAINING_SAMPLES,
            "max_validation_samples": MAX_VALIDATION_SAMPLES,
            "train_ids": train_ids,
            "validation_ids": val_ids,
        },
    )

    print(
        f"[VALIDATION] Created split: "
        f"train={len(train_ids):,}, val={len(val_ids):,}"
    )

    return train_ids, val_ids


# ============================================================================
# PREPROCESSING
# ============================================================================

def prepare_descriptors(
    train_desc,
    train_ids: List[int],
    val_ids: List[int],
):
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    desc_map = train_desc.set_index("Original_Row_ID")

    train_raw = (
        desc_map
        .loc[train_ids, DESCRIPTOR_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
    )

    val_raw = (
        desc_map
        .loc[val_ids, DESCRIPTOR_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
    )

    # Training medians only.
    medians = train_raw.median(axis=0)

    if medians.isna().any():
        bad = medians[medians.isna()].index.tolist()
        raise ValueError(
            f"No valid training median for descriptor(s): {bad}"
        )

    train_filled = train_raw.fillna(medians)
    val_filled = val_raw.fillna(medians)

    # Training data only.
    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(
        train_filled.to_numpy(dtype=float)
    )

    val_scaled = scaler.transform(
        val_filled.to_numpy(dtype=float)
    )

    if not np.isfinite(train_scaled).all():
        raise ValueError(
            "Non-finite descriptor values after scaling."
        )

    if not np.isfinite(val_scaled).all():
        raise ValueError(
            "Non-finite descriptor values after scaling."
        )

    return (
        train_scaled.astype("float32"),
        val_scaled.astype("float32"),
        scaler,
        medians,
    )


# ============================================================================
# DATASET AND DATALOADER
# ============================================================================

class MultimodalDataset:
    def __init__(
        self,
        row_ids: List[int],
        descriptor_values,
        morgan_map,
        graph_map,
        rt_map,
    ):
        self.row_ids = [int(x) for x in row_ids]
        self.descriptor_values = descriptor_values
        self.morgan_map = morgan_map
        self.graph_map = graph_map
        self.rt_map = rt_map

    def __len__(self) -> int:
        return len(self.row_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        import torch

        row_id = self.row_ids[index]

        descriptor = torch.tensor(
            self.descriptor_values[index],
            dtype=torch.float32,
        )

        morgan = torch.tensor(
            self.morgan_map.loc[
                row_id,
                MORGAN_COLUMNS,
            ].to_numpy(dtype="float32"),
            dtype=torch.float32,
        )

        graph = self.graph_map[row_id]

        rt = torch.tensor(
            [float(self.rt_map.loc[row_id])],
            dtype=torch.float32,
        )

        return {
            "row_id": row_id,
            "descriptor": descriptor,
            "morgan": morgan,
            "graph": graph,
            "rt": rt,
        }


def multimodal_collate(batch):
    import torch
    from torch_geometric.data import Batch

    descriptors = torch.stack(
        [item["descriptor"] for item in batch]
    )

    morgans = torch.stack(
        [item["morgan"] for item in batch]
    )

    graphs = Batch.from_data_list(
        [item["graph"] for item in batch]
    )

    rts = torch.cat(
        [item["rt"] for item in batch],
        dim=0,
    )

    row_ids = [
        int(item["row_id"])
        for item in batch
    ]

    return {
        "descriptor": descriptors,
        "morgan": morgans,
        "graphs": graphs,
        "rt": rts,
        "row_ids": row_ids,
    }


# ============================================================================
# MODEL
# ============================================================================

def build_models(latent_dim: int):
    import torch
    import torch.nn as nn
    from torch_geometric.nn import (
        GINEConv,
        global_mean_pool,
    )

    class DescriptorEncoder(nn.Module):
        def __init__(self):
            super().__init__()

            self.net = nn.Sequential(
                nn.Linear(DESCRIPTOR_DIM, 128),
                nn.ReLU(),
                nn.Linear(128, MODALITY_DIM),
            )

        def forward(self, x):
            return self.net(x)

    class MorganEncoder(nn.Module):
        def __init__(self):
            super().__init__()

            self.net = nn.Sequential(
                nn.Linear(MORGAN_DIM, 256),
                nn.ReLU(),
                nn.Linear(256, MODALITY_DIM),
            )

        def forward(self, x):
            return self.net(x)

    class GraphEncoder(nn.Module):
        def __init__(self):
            super().__init__()

            node_mlp_1 = nn.Sequential(
                nn.Linear(GRAPH_NODE_DIM, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
            )

            node_mlp_2 = nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
            )

            self.conv1 = GINEConv(
                nn=node_mlp_1,
                edge_dim=GRAPH_EDGE_DIM,
            )

            self.conv2 = GINEConv(
                nn=node_mlp_2,
                edge_dim=GRAPH_EDGE_DIM,
            )

            self.norm1 = nn.BatchNorm1d(128)
            self.norm2 = nn.BatchNorm1d(128)

        def forward(self, data):
            x = data.x.float()
            edge_index = data.edge_index
            edge_attr = data.edge_attr.float()
            batch = data.batch

            x = self.conv1(
                x,
                edge_index,
                edge_attr,
            )
            x = self.norm1(x)
            x = torch.relu(x)

            x = self.conv2(
                x,
                edge_index,
                edge_attr,
            )
            x = self.norm2(x)
            x = torch.relu(x)

            x = global_mean_pool(x, batch)

            return x

    class MultimodalAutoencoder(nn.Module):
        def __init__(self, latent_size: int):
            super().__init__()

            self.descriptor_encoder = DescriptorEncoder()
            self.morgan_encoder = MorganEncoder()
            self.graph_encoder = GraphEncoder()

            # Controlled variable: latent dimension.
            # No extra 384 -> 256 fusion layer.
            self.fusion = nn.Linear(
                MODALITY_DIM * 3,
                latent_size,
            )

            self.decoder_shared = nn.Sequential(
                nn.Linear(latent_size, 384),
                nn.ReLU(),
            )

            self.descriptor_decoder = nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, DESCRIPTOR_DIM),
            )

            self.morgan_decoder = nn.Sequential(
                nn.Linear(128, 256),
                nn.ReLU(),
                nn.Linear(256, MORGAN_DIM),
            )

            self.graph_decoder = nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, MODALITY_DIM),
            )

        def encode(
            self,
            descriptor,
            morgan,
            graphs,
        ):
            z_descriptor = self.descriptor_encoder(
                descriptor
            )

            z_morgan = self.morgan_encoder(
                morgan
            )

            z_graph = self.graph_encoder(
                graphs
            )

            combined = torch.cat(
                [
                    z_descriptor,
                    z_morgan,
                    z_graph,
                ],
                dim=1,
            )

            latent = self.fusion(combined)

            return latent, (
                z_descriptor,
                z_morgan,
                z_graph,
            )

        def decode(self, latent):
            decoded = self.decoder_shared(latent)

            descriptor_part = decoded[:, 0:128]
            morgan_part = decoded[:, 128:256]
            graph_part = decoded[:, 256:384]

            descriptor_recon = self.descriptor_decoder(
                descriptor_part
            )

            morgan_logits = self.morgan_decoder(
                morgan_part
            )

            graph_recon = self.graph_decoder(
                graph_part
            )

            return (
                descriptor_recon,
                morgan_logits,
                graph_recon,
            )

        def forward(
            self,
            descriptor,
            morgan,
            graphs,
        ):
            latent, targets = self.encode(
                descriptor,
                morgan,
                graphs,
            )

            reconstructions = self.decode(latent)

            return latent, targets, reconstructions

    return MultimodalAutoencoder(latent_dim)


# ============================================================================
# LOSS
# ============================================================================

def calculate_loss(
    descriptor_target,
    morgan_target,
    graph_target,
    descriptor_recon,
    morgan_logits,
    graph_recon,
):
    import torch.nn.functional as F

    descriptor_loss = F.mse_loss(
        descriptor_recon,
        descriptor_target,
    )

    morgan_loss = F.binary_cross_entropy_with_logits(
        morgan_logits,
        morgan_target,
    )

    graph_loss = F.mse_loss(
        graph_recon,
        graph_target,
    )

    total_loss = (
        descriptor_loss
        + morgan_loss
        + graph_loss
    )

    return (
        total_loss,
        descriptor_loss,
        morgan_loss,
        graph_loss,
    )


# ============================================================================
# TRAIN / VALIDATION
# ============================================================================

def move_batch_to_device(batch, device):
    batch["descriptor"] = batch["descriptor"].to(
        device,
        non_blocking=True,
    )

    batch["morgan"] = batch["morgan"].to(
        device,
        non_blocking=True,
    )

    batch["graphs"] = batch["graphs"].to(
        device
    )

    batch["rt"] = batch["rt"].to(
        device,
        non_blocking=True,
    )

    return batch


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    training: bool,
    amp_scaler=None,
) -> Dict[str, float]:
    import torch

    if training:
        model.train()
    else:
        model.eval()

    use_amp = (
        amp_scaler is not None
        and device.type == "cuda"
        and USE_AMP_FINAL
    )

    totals = {
        "total_loss": 0.0,
        "descriptor_loss": 0.0,
        "morgan_loss": 0.0,
        "graph_loss": 0.0,
        "samples": 0,
    }

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            if use_amp:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=True,
                ):
                    latent, targets, reconstructions = model(
                        batch["descriptor"],
                        batch["morgan"],
                        batch["graphs"],
                    )
                    del latent
                    (
                        total_loss,
                        descriptor_loss,
                        morgan_loss,
                        graph_loss,
                    ) = calculate_loss(
                        batch["descriptor"],
                        batch["morgan"],
                        targets[2].detach(),
                        reconstructions[0],
                        reconstructions[1],
                        reconstructions[2],
                    )
            else:
                latent, targets, reconstructions = model(
                    batch["descriptor"],
                    batch["morgan"],
                    batch["graphs"],
                )
                del latent
                (
                    total_loss,
                    descriptor_loss,
                    morgan_loss,
                    graph_loss,
                ) = calculate_loss(
                    batch["descriptor"],
                    batch["morgan"],
                    targets[2].detach(),
                    reconstructions[0],
                    reconstructions[1],
                    reconstructions[2],
                )

            if training:
                if use_amp:
                    amp_scaler.scale(total_loss).backward()
                    amp_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=5.0,
                    )
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=5.0,
                    )
                    optimizer.step()

        batch_size = batch["descriptor"].shape[0]

        totals["total_loss"] += float(total_loss.detach().cpu()) * batch_size
        totals["descriptor_loss"] += float(descriptor_loss.detach().cpu()) * batch_size
        totals["morgan_loss"] += float(morgan_loss.detach().cpu()) * batch_size
        totals["graph_loss"] += float(graph_loss.detach().cpu()) * batch_size
        totals["samples"] += batch_size

    n = max(1, totals["samples"])
    return {
        "total_loss": totals["total_loss"] / n,
        "descriptor_loss": totals["descriptor_loss"] / n,
        "morgan_loss": totals["morgan_loss"] / n,
        "graph_loss": totals["graph_loss"] / n,
    }


# ============================================================================
# CHECKPOINTS / RESUME
# ============================================================================

def experiment_name(
    method: str,
    seed: int,
    latent_dim: int,
) -> str:
    return (
        f"{method}_seed_{seed}_latent_{latent_dim}"
    )


def experiment_dir(
    method: str,
    seed: int,
    latent_dim: int,
) -> Path:
    return (
        OUTPUT_ROOT
        / "experiments"
        / method
        / f"seed_{seed}"
        / f"latent_{latent_dim}"
    )


def checkpoint_path(
    method: str,
    seed: int,
    latent_dim: int,
) -> Path:
    return (
        CHECKPOINT_ROOT
        / method
        / f"seed_{seed}"
        / f"latent_{latent_dim}"
        / "latest_checkpoint.pt"
    )


def best_checkpoint_path(
    method: str,
    seed: int,
    latent_dim: int,
) -> Path:
    return (
        CHECKPOINT_ROOT
        / method
        / f"seed_{seed}"
        / f"latent_{latent_dim}"
        / "best_model.pt"
    )


def completed_marker(
    method: str,
    seed: int,
    latent_dim: int,
) -> Path:
    return (
        experiment_dir(
            method,
            seed,
            latent_dim,
        )
        / "COMPLETED.json"
    )


def load_checkpoint(
    path: Path,
    model,
    optimizer,
    device,
) -> Dict[str, Any]:
    import torch

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=device,
        )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    return checkpoint


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    epoch: int,
    best_val_loss: float,
    patience_counter: int,
    history: List[Dict[str, Any]],
) -> None:
    import torch

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_suffix(".tmp")

    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "history": history,
        },
        temp,
    )

    temp.replace(path)


# ============================================================================
# LATENT EXPORT
# ============================================================================

def export_latents(
    model,
    dataset,
    loader,
    device,
    output_path: Path,
) -> None:
    import pandas as pd
    import torch

    model.eval()

    records = []

    with torch.inference_mode():
        for batch in loader:
            row_ids = batch["row_ids"]

            batch = move_batch_to_device(
                batch,
                device,
            )

            latent, _, _ = model(
                batch["descriptor"],
                batch["morgan"],
                batch["graphs"],
            )

            latent = latent.detach().cpu().numpy()

            for row_id, vector in zip(
                row_ids,
                latent,
            ):
                record = {
                    "Original_Row_ID": int(row_id),
                }

                for index, value in enumerate(vector):
                    record[
                        f"Latent_{index + 1:04d}"
                    ] = float(value)

                records.append(record)

    df = pd.DataFrame(records)
    save_dataframe(df, output_path)


# ============================================================================
# SINGLE EXPERIMENT
# ============================================================================

def run_single_experiment(
    method: str,
    seed: int,
    latent_dim: int,
    data: Dict[str, Any],
    device,
    overall_index: int,
    total_experiments: int,
) -> Dict[str, Any]:
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    name = experiment_name(
        method,
        seed,
        latent_dim,
    )

    out_dir = experiment_dir(
        method,
        seed,
        latent_dim,
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    marker = completed_marker(
        method,
        seed,
        latent_dim,
    )

    result_path = out_dir / "metrics.json"
    history_path = out_dir / "training_history.csv"

    if marker.exists() and result_path.exists():
        print(
            f"\n[SKIP] {name} already completed."
        )

        with result_path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            return json.load(handle)

    print_section(
        f"EXPERIMENT {overall_index}/{total_experiments} "
        f"| {name}"
    )
    experiment_percent = 20.0 + (overall_index / total_experiments) * 60.0
    print_stage_progress(
        f"Training progress: experiment {overall_index}/{total_experiments} ({name})",
        experiment_percent,
    )

    set_global_seed(
        RANDOM_STATE + seed + latent_dim
    )

    train_desc = data["train_desc"]
    train_morgan = data["train_morgan"]
    train_graph_map = data["train_graph_map"]

    all_train_ids = sorted(
        train_desc["Original_Row_ID"].tolist()
    )

    train_ids, val_ids = create_or_load_validation_split(
        method,
        seed,
        all_train_ids,
    )

    train_scaled, val_scaled, scaler, medians = (
        prepare_descriptors(
            train_desc,
            train_ids,
            val_ids,
        )
    )

    desc_map = train_desc.set_index(
        "Original_Row_ID"
    )

    morgan_map = train_morgan.set_index(
        "Original_Row_ID"
    )

    rt_col = (
        "rt"
        if "rt" in train_desc.columns
        else "RT"
    )

    rt_map = desc_map[rt_col]

    train_dataset = MultimodalDataset(
        row_ids=train_ids,
        descriptor_values=train_scaled,
        morgan_map=morgan_map,
        graph_map=train_graph_map,
        rt_map=rt_map,
    )

    val_dataset = MultimodalDataset(
        row_ids=val_ids,
        descriptor_values=val_scaled,
        morgan_map=morgan_map,
        graph_map=train_graph_map,
        rt_map=rt_map,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=multimodal_collate,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=multimodal_collate,
    )

    model = build_models(
        latent_dim
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    latest_path = checkpoint_path(
        method,
        seed,
        latent_dim,
    )

    best_path = best_checkpoint_path(
        method,
        seed,
        latent_dim,
    )

    history = []
    start_epoch = 1
    best_val_loss = math.inf
    patience_counter = 0

    if latest_path.exists():
        print(
            f"[RESUME] Loading checkpoint:\n"
            f"         {latest_path}"
        )

        checkpoint = load_checkpoint(
            latest_path,
            model,
            optimizer,
            device,
        )

        start_epoch = int(
            checkpoint["epoch"]
        ) + 1

        best_val_loss = float(
            checkpoint["best_val_loss"]
        )

        patience_counter = int(
            checkpoint["patience_counter"]
        )

        history = list(
            checkpoint.get("history", [])
        )

        print(
            f"[RESUME] Continue from epoch "
            f"{start_epoch}/{EPOCHS}"
        )

    start_time = time.time()

    if start_epoch > EPOCHS:
        print(
            "[RESUME] Epoch limit already reached. "
            "Loading best model for final reporting."
        )
    else:
        for epoch in range(
            start_epoch,
            EPOCHS + 1,
        ):
            epoch_start = time.time()

            train_metrics = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                training=True,
            )

            val_metrics = run_epoch(
                model,
                val_loader,
                optimizer=None,
                device=device,
                training=False,
            )

            elapsed = (
                time.time()
                - epoch_start
            )

            row = {
                "epoch": epoch,
                "train_total_loss": train_metrics[
                    "total_loss"
                ],
                "train_descriptor_loss": train_metrics[
                    "descriptor_loss"
                ],
                "train_morgan_loss": train_metrics[
                    "morgan_loss"
                ],
                "train_graph_loss": train_metrics[
                    "graph_loss"
                ],
                "val_total_loss": val_metrics[
                    "total_loss"
                ],
                "val_descriptor_loss": val_metrics[
                    "descriptor_loss"
                ],
                "val_morgan_loss": val_metrics[
                    "morgan_loss"
                ],
                "val_graph_loss": val_metrics[
                    "graph_loss"
                ],
                "epoch_time_sec": elapsed,
            }

            history.append(row)

            improved = (
                val_metrics["total_loss"]
                < best_val_loss
            )

            if improved:
                best_val_loss = (
                    val_metrics["total_loss"]
                )
                patience_counter = 0

                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    epoch,
                    best_val_loss,
                    patience_counter,
                    history,
                )
            else:
                patience_counter += 1

            if (
                epoch % CHECKPOINT_EVERY == 0
                or epoch == EPOCHS
            ):
                save_checkpoint(
                    latest_path,
                    model,
                    optimizer,
                    epoch,
                    best_val_loss,
                    patience_counter,
                    history,
                )

            progress = (
                epoch / EPOCHS
            ) * 100.0

            print(
                f"[{name}] "
                f"Epoch {epoch:03d}/{EPOCHS} "
                f"({progress:6.2f}%) | "
                f"Train={train_metrics['total_loss']:.6f} | "
                f"Val={val_metrics['total_loss']:.6f} | "
                f"D={val_metrics['descriptor_loss']:.6f} | "
                f"M={val_metrics['morgan_loss']:.6f} | "
                f"G={val_metrics['graph_loss']:.6f} | "
                f"Patience={patience_counter:02d} | "
                f"{elapsed:.1f}s"
            )

            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(
                    f"[EARLY STOP] No validation improvement "
                    f"for {EARLY_STOPPING_PATIENCE} epochs."
                )
                break

    total_time = (
        time.time()
        - start_time
    )

    # Always use best model for final metrics.
    if best_path.exists():
        print(
            "[FINAL] Loading best checkpoint."
        )

        best_checkpoint = load_checkpoint(
            best_path,
            model,
            optimizer,
            device,
        )

        best_epoch = int(
            best_checkpoint["epoch"]
        )

        best_val_loss = float(
            best_checkpoint["best_val_loss"]
        )
    else:
        # This is only possible if no epoch ran.
        best_epoch = (
            history[-1]["epoch"]
            if history
            else 0
        )

    final_train = run_epoch(
        model,
        train_loader,
        optimizer=None,
        device=device,
        training=False,
    )

    final_val = run_epoch(
        model,
        val_loader,
        optimizer=None,
        device=device,
        training=False,
    )

    history_df = pd.DataFrame(history)

    save_dataframe(
        history_df,
        history_path,
    )

    scaler_info = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "training_medians": {
            key: float(value)
            for key, value in medians.to_dict().items()
        },
    }

    save_json(
        out_dir / "descriptor_preprocessing.json",
        scaler_info,
    )

    if SAVE_LATENT_VECTORS:
        latent_dir = out_dir / "latent_vectors"

        export_latents(
            model,
            train_dataset,
            train_loader,
            device,
            latent_dir / "train_latent.csv",
        )

        export_latents(
            model,
            val_dataset,
            val_loader,
            device,
            latent_dir / "validation_latent.csv",
        )

    result = {
        "experiment": name,
        "method": method,
        "seed": seed,
        "latent_dim": latent_dim,
        "train_samples": len(train_dataset),
        "validation_samples": len(val_dataset),
        "best_epoch": best_epoch,
        "best_val_total_loss": best_val_loss,
        "final_train_total_loss": final_train[
            "total_loss"
        ],
        "final_train_descriptor_loss": final_train[
            "descriptor_loss"
        ],
        "final_train_morgan_loss": final_train[
            "morgan_loss"
        ],
        "final_train_graph_loss": final_train[
            "graph_loss"
        ],
        "final_val_total_loss": final_val[
            "total_loss"
        ],
        "final_val_descriptor_loss": final_val[
            "descriptor_loss"
        ],
        "final_val_morgan_loss": final_val[
            "morgan_loss"
        ],
        "final_val_graph_loss": final_val[
            "graph_loss"
        ],
        "training_time_sec": total_time,
        "training_time_min": total_time / 60.0,
        "status": "completed",
    }

    save_json(
        result_path,
        result,
    )

    save_json(
        marker,
        {
            "status": "completed",
            "completed_at_epoch": best_epoch,
            "experiment": name,
        },
    )

    print(
        f"[DONE] {name} | "
        f"Best Val={best_val_loss:.6f} | "
        f"Best epoch={best_epoch} | "
        f"Time={total_time / 60.0:.2f} min"
    )

    return result


# ============================================================================
# RESULT COLLECTION
# ============================================================================

def collect_results():
    import pandas as pd

    records = []

    for method in METHODS:
        for seed in SEEDS:
            for latent_dim in LATENT_DIMS:
                path = (
                    experiment_dir(
                        method,
                        seed,
                        latent_dim,
                    )
                    / "metrics.json"
                )

                if not path.exists():
                    continue

                with path.open(
                    "r",
                    encoding="utf-8",
                ) as handle:
                    records.append(
                        json.load(handle)
                    )

    if not records:
        raise RuntimeError(
            "No completed experiment results were found."
        )

    df = pd.DataFrame(records)

    df = df.sort_values(
        [
            "method",
            "seed",
            "latent_dim",
        ]
    ).reset_index(drop=True)

    save_dataframe(
        df,
        SUMMARY_ROOT / "experiment_results.csv",
    )

    return df


# ============================================================================
# 5-SEED AND 3-METHOD ANALYSIS
# ============================================================================

def make_summary_tables(df):
    import pandas as pd

    # ------------------------------------------------------------
    # Level 2: 5 seeds within each method
    # 3 methods x 3 latent dimensions = 9 groups
    # ------------------------------------------------------------
    five_seed = (
        df.groupby(
            ["method", "latent_dim"],
            as_index=False,
        )
        .agg(
            n_experiments=("seed", "count"),
            mean_val_total_loss=(
                "final_val_total_loss",
                "mean",
            ),
            sd_val_total_loss=(
                "final_val_total_loss",
                "std",
            ),
            min_val_total_loss=(
                "final_val_total_loss",
                "min",
            ),
            max_val_total_loss=(
                "final_val_total_loss",
                "max",
            ),
            mean_val_descriptor_loss=(
                "final_val_descriptor_loss",
                "mean",
            ),
            mean_val_morgan_loss=(
                "final_val_morgan_loss",
                "mean",
            ),
            mean_val_graph_loss=(
                "final_val_graph_loss",
                "mean",
            ),
            mean_best_epoch=(
                "best_epoch",
                "mean",
            ),
            mean_training_time_min=(
                "training_time_min",
                "mean",
            ),
            sd_training_time_min=(
                "training_time_min",
                "std",
            ),
        )
    )

    five_seed["sd_val_total_loss"] = (
        five_seed["sd_val_total_loss"]
        .fillna(0.0)
    )

    five_seed["sd_training_time_min"] = (
        five_seed["sd_training_time_min"]
        .fillna(0.0)
    )

    save_dataframe(
        five_seed,
        SUMMARY_ROOT / "five_seed_by_method_summary.csv",
    )

    # Keep all seed-level results in one grouped table.
    five_seed_results = (
        df[
            [
                "method",
                "seed",
                "latent_dim",
                "best_epoch",
                "best_val_total_loss",
                "final_val_total_loss",
                "final_val_descriptor_loss",
                "final_val_morgan_loss",
                "final_val_graph_loss",
                "training_time_min",
            ]
        ]
        .sort_values(
            [
                "method",
                "latent_dim",
                "seed",
            ]
        )
    )

    save_dataframe(
        five_seed_results,
        SUMMARY_ROOT / "five_seed_results.csv",
    )

    # ------------------------------------------------------------
    # Level 3: all 3 methods together
    # Each latent dimension = 3 methods x 5 seeds = 15 runs.
    # ------------------------------------------------------------
    three_method = (
        df.groupby(
            ["latent_dim"],
            as_index=False,
        )
        .agg(
            n_experiments=("experiment", "count"),
            mean_val_total_loss=(
                "final_val_total_loss",
                "mean",
            ),
            sd_val_total_loss=(
                "final_val_total_loss",
                "std",
            ),
            min_val_total_loss=(
                "final_val_total_loss",
                "min",
            ),
            max_val_total_loss=(
                "final_val_total_loss",
                "max",
            ),
            mean_val_descriptor_loss=(
                "final_val_descriptor_loss",
                "mean",
            ),
            mean_val_morgan_loss=(
                "final_val_morgan_loss",
                "mean",
            ),
            mean_val_graph_loss=(
                "final_val_graph_loss",
                "mean",
            ),
            mean_best_epoch=(
                "best_epoch",
                "mean",
            ),
            mean_training_time_min=(
                "training_time_min",
                "mean",
            ),
            sd_training_time_min=(
                "training_time_min",
                "std",
            ),
        )
        .sort_values("latent_dim")
    )

    three_method["sd_val_total_loss"] = (
        three_method["sd_val_total_loss"]
        .fillna(0.0)
    )

    three_method["sd_training_time_min"] = (
        three_method["sd_training_time_min"]
        .fillna(0.0)
    )

    save_dataframe(
        three_method,
        SUMMARY_ROOT / "three_method_latent_summary.csv",
    )

    # Explicit final comparison table.
    final_comparison = three_method.copy()

    save_dataframe(
        final_comparison,
        SUMMARY_ROOT
        / "FINAL_LATENT_DIMENSION_COMPARISON.csv",
    )

    # ------------------------------------------------------------
    # Stability across seeds
    # ------------------------------------------------------------
    seed_stability = (
        df.groupby(
            ["method", "latent_dim"],
            as_index=False,
        )
        .agg(
            mean_loss=(
                "final_val_total_loss",
                "mean",
            ),
            sd_loss=(
                "final_val_total_loss",
                "std",
            ),
            median_loss=(
                "final_val_total_loss",
                "median",
            ),
            best_seed_loss=(
                "final_val_total_loss",
                "min",
            ),
            worst_seed_loss=(
                "final_val_total_loss",
                "max",
            ),
        )
    )

    seed_stability["sd_loss"] = (
        seed_stability["sd_loss"].fillna(0.0)
    )

    seed_stability["range_loss"] = (
        seed_stability["worst_seed_loss"]
        - seed_stability["best_seed_loss"]
    )

    save_dataframe(
        seed_stability,
        SUMMARY_ROOT / "latent_seed_stability.csv",
    )

    return (
        five_seed,
        five_seed_results,
        three_method,
        seed_stability,
    )


def make_recommendation(
    df,
    three_method,
    five_seed,
):
    import pandas as pd

    # Primary criterion:
    # lowest mean validation total reconstruction loss across
    # all 3 methods and all 5 seeds.
    ranked = three_method.copy()

    ranked["rank_mean_loss"] = (
        ranked["mean_val_total_loss"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    # Secondary criteria are shown, but the primary decision is
    # validation reconstruction loss.
    ranked["rank_stability"] = (
        ranked["sd_val_total_loss"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    ranked["rank_time"] = (
        ranked["mean_training_time_min"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    ranked["combined_secondary_score"] = (
        ranked["rank_stability"]
        + ranked["rank_time"]
    )

    ranked = ranked.sort_values(
        [
            "rank_mean_loss",
            "rank_stability",
            "rank_time",
            "latent_dim",
        ]
    ).reset_index(drop=True)

    recommendation = ranked.iloc[0]

    recommendation_table = pd.DataFrame(
        [
            {
                "recommended_latent_dim": int(
                    recommendation["latent_dim"]
                ),
                "primary_criterion": (
                    "Lowest mean validation total "
                    "reconstruction loss across all "
                    "3 methods x 5 seeds"
                ),
                "mean_validation_total_loss": (
                    float(
                        recommendation[
                            "mean_val_total_loss"
                        ]
                    )
                ),
                "sd_validation_total_loss": (
                    float(
                        recommendation[
                            "sd_val_total_loss"
                        ]
                    )
                ),
                "mean_training_time_min": (
                    float(
                        recommendation[
                            "mean_training_time_min"
                        ]
                    )
                ),
                "note": (
                    "Use stability and training time as "
                    "secondary criteria; do not use test data "
                    "for latent-dimension selection."
                ),
            }
        ]
    )

    save_dataframe(
        ranked,
        SUMMARY_ROOT
        / "latent_dimension_ranked_comparison.csv",
    )

    save_dataframe(
        recommendation_table,
        SUMMARY_ROOT
        / "FINAL_LATENT_DIMENSION_RECOMMENDATION.csv",
    )

    return recommendation_table, ranked


# ============================================================================
# PLOTS
# ============================================================================

def _build_selected_validation_objects(method, seed, latent_dim, data):
    """Build the exact validation objects used during training."""
    import pandas as pd
    from torch.utils.data import DataLoader

    train_desc = data["train_desc"]
    train_morgan = data["train_morgan"]
    train_graph_map = data["train_graph_map"]

    all_train_ids = sorted(train_desc["Original_Row_ID"].tolist())
    train_ids, val_ids = create_or_load_validation_split(
        method,
        seed,
        all_train_ids,
    )

    train_scaled, val_scaled, scaler, _ = prepare_descriptors(
        train_desc,
        train_ids,
        val_ids,
    )

    desc_map = train_desc.set_index("Original_Row_ID")
    morgan_map = train_morgan.set_index("Original_Row_ID")
    rt_col = "rt" if "rt" in train_desc.columns else "RT"
    rt_map = desc_map[rt_col]

    train_dataset = MultimodalDataset(
        row_ids=train_ids,
        descriptor_values=train_scaled,
        morgan_map=morgan_map,
        graph_map=train_graph_map,
        rt_map=rt_map,
    )
    val_dataset = MultimodalDataset(
        row_ids=val_ids,
        descriptor_values=val_scaled,
        morgan_map=morgan_map,
        graph_map=train_graph_map,
        rt_map=rt_map,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch_cuda_available(),
        collate_fn=multimodal_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch_cuda_available(),
        collate_fn=multimodal_collate,
    )

    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        scaler,
    )


def torch_cuda_available():
    import torch
    return torch.cuda.is_available()


def _load_best_model(method, seed, latent_dim, device):
    import torch

    best_path = best_checkpoint_path(method, seed, latent_dim)
    if not best_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {best_path}")

    model = build_models(latent_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    load_checkpoint(best_path, model, optimizer, device)
    model.eval()
    return model


def _collect_reconstruction_samples(
    model,
    dataset,
    loader,
    scaler,
    device,
    max_samples=3000,
):
    """Collect a bounded, deterministic diagnostic sample from one split."""
    import numpy as np
    import torch

    row_ids = []
    latents = []
    desc_true_scaled = []
    desc_pred_scaled = []
    morgan_true = []
    morgan_prob = []

    seen = 0
    with torch.inference_mode():
        for batch in loader:
            if seen >= max_samples:
                break

            take = min(
                len(batch["row_ids"]),
                max_samples - seen,
            )

            # Slice tensors before moving to GPU so diagnostics stay bounded.
            desc = batch["descriptor"][:take].to(device)
            morgan = batch["morgan"][:take].to(device)
            graphs = batch["graphs"]

            # PyG Batch cannot be sliced with normal tensor syntax reliably;
            # for bounded diagnostics, use the first `take` graph objects.
            if take < len(batch["row_ids"]):
                from torch_geometric.data import Batch
                graph_list = graphs.to_data_list()[:take]
                graphs = Batch.from_data_list(graph_list).to(device)
            else:
                graphs = graphs.to(device)

            latent, targets, recon = model(desc, morgan, graphs)

            row_ids.extend(batch["row_ids"][:take])
            latents.append(latent.detach().cpu().numpy())
            desc_true_scaled.append(desc.detach().cpu().numpy())
            desc_pred_scaled.append(recon[0].detach().cpu().numpy())
            morgan_true.append(morgan.detach().cpu().numpy())
            morgan_prob.append(
                torch.sigmoid(recon[1]).detach().cpu().numpy()
            )
            seen += take

    latent = np.vstack(latents) if latents else np.empty((0, 0))
    desc_true_scaled = (
        np.vstack(desc_true_scaled) if desc_true_scaled else np.empty((0, DESCRIPTOR_DIM))
    )
    desc_pred_scaled = (
        np.vstack(desc_pred_scaled) if desc_pred_scaled else np.empty((0, DESCRIPTOR_DIM))
    )
    morgan_true = (
        np.vstack(morgan_true) if morgan_true else np.empty((0, MORGAN_DIM))
    )
    morgan_prob = (
        np.vstack(morgan_prob) if morgan_prob else np.empty((0, MORGAN_DIM))
    )

    # Convert descriptor values back to original units for interpretable plots.
    desc_true = scaler.inverse_transform(desc_true_scaled)
    desc_pred = scaler.inverse_transform(desc_pred_scaled)

    return {
        "row_ids": np.asarray(row_ids, dtype=int),
        "latent": latent,
        "desc_true": desc_true,
        "desc_pred": desc_pred,
        "morgan_true": morgan_true,
        "morgan_prob": morgan_prob,
    }


def collect_paper_style_diagnostics(
    recommended_dim,
    all_data,
    device,
    max_samples=3000,
):
    """Run inference only for the selected latent dimension.

    This does NOT retrain anything and never reads test data. It creates the
    data needed for adapted paper-style Figures A-F.
    """
    import numpy as np
    import pandas as pd

    records = []
    latent_parts = []
    split_parts = []
    morgan_examples = None

    total = len(METHODS) * len(SEEDS)
    done = 0

    for method in METHODS:
        for seed in SEEDS:
            done += 1
            pct = 85.0 + (done / total) * 7.0
            print_stage_progress(
                f"Inference diagnostics {done}/{total}: {method}/seed_{seed}/latent_{recommended_dim}",
                pct,
            )

            try:
                objects = _build_selected_validation_objects(
                    method,
                    seed,
                    recommended_dim,
                    all_data[(method, seed)],
                )
                train_dataset, val_dataset, train_loader, val_loader, scaler = objects
                model = _load_best_model(method, seed, recommended_dim, device)

                # Bounded train and validation samples for latent-space Figure A.
                train_diag = _collect_reconstruction_samples(
                    model, train_dataset, train_loader, scaler, device,
                    max_samples=max_samples,
                )
                val_diag = _collect_reconstruction_samples(
                    model, val_dataset, val_loader, scaler, device,
                    max_samples=max_samples,
                )

                for split_name, diag in [("Train", train_diag), ("Validation", val_diag)]:
                    if len(diag["row_ids"]) == 0:
                        continue
                    latent_parts.append(diag["latent"])
                    split_parts.extend([split_name] * len(diag["row_ids"]))

                    # Descriptor: RMSE in original units across all 30 descriptors.
                    diff = diag["desc_pred"] - diag["desc_true"]
                    rmse = float(np.sqrt(np.mean(diff ** 2)))
                    mol_logp_idx = DESCRIPTOR_COLUMNS.index("MolLogP")
                    mol_logp_error = diag["desc_pred"][:, mol_logp_idx] - diag["desc_true"][:, mol_logp_idx]

                    # Morgan reconstruction metrics after thresholding at 0.5.
                    morgan_binary = (diag["morgan_prob"] >= 0.5).astype(np.float32)
                    bit_accuracy = float(np.mean(morgan_binary == diag["morgan_true"]))
                    exact_match = float(np.mean(np.all(morgan_binary == diag["morgan_true"], axis=1)))
                    true_density = np.mean(diag["morgan_true"], axis=1)
                    recon_density = np.mean(morgan_binary, axis=1)

                    # Graph embedding loss is already part of training; it is not
                    # reconstructed to atoms/bonds, so it is intentionally not
                    # mislabeled as graph-generation accuracy.
                    records.append({
                        "method": method,
                        "seed": seed,
                        "latent_dim": recommended_dim,
                        "split": split_name,
                        "n_samples": int(len(diag["row_ids"])),
                        "descriptor_rmse_original_units": rmse,
                        "morgan_bit_accuracy": bit_accuracy,
                        "morgan_exact_match_rate": exact_match,
                        "mean_original_morgan_density": float(np.mean(true_density)),
                        "mean_reconstructed_morgan_density": float(np.mean(recon_density)),
                        "mol_logp_mae": float(np.mean(np.abs(mol_logp_error))),
                        "mol_logp_bias": float(np.mean(mol_logp_error)),
                    })

                # Keep one deterministic validation example set for Figure B.
                if morgan_examples is None and len(val_diag["row_ids"]) >= 5:
                    morgan_examples = val_diag
                    morgan_examples["method"] = method
                    morgan_examples["seed"] = seed

            except Exception as exc:
                print(
                    f"[DIAGNOSTIC WARNING] {method}/seed_{seed}: "
                    f"{type(exc).__name__}: {exc}"
                )

    diagnostics_df = pd.DataFrame(records)
    save_dataframe(
        diagnostics_df,
        SUMMARY_ROOT / "paper_style_reconstruction_diagnostics.csv",
    )

    return diagnostics_df, latent_parts, split_parts, morgan_examples


def make_paper_style_figures(
    diagnostics_df,
    latent_parts,
    split_parts,
    morgan_examples,
    recommended_dim,
):
    """Create six adapted figures inspired by the supplied Figure 3 A-F.

    A: UMAP of learned latent space, Train vs Validation.
    B: Representative Morgan fingerprint reconstructions (not SMILES).
    C: Reconstruction performance for descriptor/Morgan.
    D: Original vs reconstructed MolLogP relationship.
    E: Delta MolLogP distribution by seed.
    F: Original vs reconstructed Morgan bit-density distribution.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    # ------------------------------ A: UMAP ------------------------------
    if latent_parts:
        import umap
        latent_matrix = np.vstack(latent_parts)
        labels = np.asarray(split_parts)
        # Keep UMAP bounded for Colab runtime.
        if len(latent_matrix) > 12000:
            rng = np.random.default_rng(RANDOM_STATE)
            idx = rng.choice(len(latent_matrix), 12000, replace=False)
            latent_matrix = latent_matrix[idx]
            labels = labels[idx]
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            metric="euclidean",
            random_state=RANDOM_STATE,
        )
        coords = reducer.fit_transform(latent_matrix)
        plt.figure(figsize=(9, 7))
        for split in ["Train", "Validation"]:
            mask = labels == split
            plt.scatter(coords[mask, 0], coords[mask, 1], s=5, alpha=0.35, label=split)
        plt.xlabel("UMAP 1")
        plt.ylabel("UMAP 2")
        plt.title(f"A. Learned Multimodal Latent Space (latent={recommended_dim})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURE_ROOT / "Figure_A_Latent_UMAP.png", dpi=300)
        plt.close()

    # ------------------------------ B: Morgan examples ------------------------------
    if morgan_examples is not None:
        n = min(5, len(morgan_examples["row_ids"]))
        true = morgan_examples["morgan_true"][:n]
        pred = (morgan_examples["morgan_prob"][:n] >= 0.5).astype(float)
        # Show first 256 bits for readability; metrics use all 2048 bits.
        width = min(256, MORGAN_DIM)
        matrix = np.vstack([true[:, :width], pred[:, :width]])
        plt.figure(figsize=(12, 4.5))
        plt.imshow(matrix, aspect="auto", interpolation="nearest")
        plt.xlabel("Morgan fingerprint bit (first 256 shown)")
        plt.ylabel("Examples: original then reconstructed")
        plt.title("B. Representative Morgan Fingerprint Reconstruction")
        plt.tight_layout()
        plt.savefig(FIGURE_ROOT / "Figure_B_Morgan_Reconstruction_Examples.png", dpi=300)
        plt.close()

    # ------------------------------ C: performance ------------------------------
    if not diagnostics_df.empty:
        val = diagnostics_df[diagnostics_df["split"] == "Validation"]
        summary = {
            "Descriptor RMSE": float(val["descriptor_rmse_original_units"].mean()),
            "Morgan bit accuracy": float(val["morgan_bit_accuracy"].mean()),
            "Morgan exact match": float(val["morgan_exact_match_rate"].mean()),
        }
        plt.figure(figsize=(9, 6))
        keys = list(summary.keys())
        vals = list(summary.values())
        plt.bar(range(len(keys)), vals)
        plt.xticks(range(len(keys)), keys, rotation=15)
        plt.ylabel("Metric value")
        plt.title(f"C. Reconstruction Performance (latent={recommended_dim})")
        plt.tight_layout()
        plt.savefig(FIGURE_ROOT / "Figure_C_Reconstruction_Performance.png", dpi=300)
        plt.close()

    # ------------------------------ D: MolLogP relationship ------------------------------
    # Recreate the relationship from bounded diagnostics is not possible from
    # summary-only rows, so use a saved compact diagnostic scatter generated below.
    # This figure is generated from one deterministic validation example set.
    if morgan_examples is not None:
        # The diagnostic object contains descriptor arrays.
        true_logp = morgan_examples["desc_true"][:, DESCRIPTOR_COLUMNS.index("MolLogP")]
        pred_logp = morgan_examples["desc_pred"][:, DESCRIPTOR_COLUMNS.index("MolLogP")]
        if len(true_logp) > 5000:
            idx = np.linspace(0, len(true_logp) - 1, 5000).astype(int)
            true_logp = true_logp[idx]
            pred_logp = pred_logp[idx]
        plt.figure(figsize=(7, 7))
        plt.scatter(true_logp, pred_logp, s=8, alpha=0.35)
        lo = float(min(true_logp.min(), pred_logp.min()))
        hi = float(max(true_logp.max(), pred_logp.max()))
        plt.plot([lo, hi], [lo, hi], linestyle="--")
        corr = float(np.corrcoef(true_logp, pred_logp)[0, 1]) if len(true_logp) > 1 else float("nan")
        mae = float(np.mean(np.abs(pred_logp - true_logp)))
        plt.xlabel("Original MolLogP")
        plt.ylabel("Reconstructed MolLogP")
        plt.title(f"D. Original vs Reconstructed MolLogP | r={corr:.3f}, MAE={mae:.3f}")
        plt.tight_layout()
        plt.savefig(FIGURE_ROOT / "Figure_D_MolLogP_Reconstruction.png", dpi=300)
        plt.close()

        # ------------------------------ E: delta distribution ------------------------------
        delta = pred_logp - true_logp
        plt.figure(figsize=(9, 6))
        plt.hist(delta, bins=40)
        plt.axvline(0.0, linestyle="--")
        plt.xlabel("Δ MolLogP = reconstructed − original")
        plt.ylabel("Count")
        plt.title("E. Distribution of MolLogP Reconstruction Error")
        plt.tight_layout()
        plt.savefig(FIGURE_ROOT / "Figure_E_Delta_MolLogP.png", dpi=300)
        plt.close()

    # ------------------------------ F: Morgan density ------------------------------
    if not diagnostics_df.empty:
        val = diagnostics_df[diagnostics_df["split"] == "Validation"]
        plt.figure(figsize=(9, 6))
        x = np.arange(len(val))
        plt.hist(
            val["mean_original_morgan_density"],
            bins=25,
            alpha=0.55,
            label="Original",
        )
        plt.hist(
            val["mean_reconstructed_morgan_density"],
            bins=25,
            alpha=0.55,
            label="Reconstructed",
        )
        plt.xlabel("Morgan fingerprint bit density")
        plt.ylabel("Count")
        plt.title("F. Original vs Reconstructed Morgan Bit Density")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURE_ROOT / "Figure_F_Morgan_Density_Distribution.png", dpi=300)
        plt.close()

    # Save a machine-readable figure map so the meaning of A-F is explicit.
    figure_map = {
        "Figure_A": "UMAP of learned multimodal latent space using Train vs Validation; Test is excluded.",
        "Figure_B": "Representative Morgan fingerprint reconstruction examples; first 256 bits displayed, metrics use all 2048 bits.",
        "Figure_C": "Validation reconstruction performance: descriptor RMSE, Morgan bit accuracy, Morgan exact-match rate.",
        "Figure_D": "Original vs reconstructed MolLogP as a representative physicochemical descriptor; not a replacement for all 30 descriptors.",
        "Figure_E": "Distribution of Delta MolLogP (reconstructed minus original) for a deterministic validation diagnostic sample.",
        "Figure_F": "Distribution of Morgan fingerprint bit density for original vs reconstructed fingerprints.",
    }
    save_json(SUMMARY_ROOT / "FIGURE_A_F_DEFINITIONS.json", figure_map)

    print(f"[FIGURES] A-F figures saved to: {FIGURE_ROOT}")


# ============================================================================
# FINAL REPORT
# ============================================================================

def write_text_report(
    df,
    five_seed,
    three_method,
    recommendation,
) -> None:
    recommended_dim = int(
        recommendation.iloc[0][
            "recommended_latent_dim"
        ]
    )

    completed = len(df)
    expected = (
        len(METHODS)
        * len(SEEDS)
        * len(LATENT_DIMS)
    )

    report_lines = [
        "QSRR MULTIMODAL LATENT ENCODER-DECODER",
        "=" * 60,
        "",
        f"Expected experiments : {expected}",
        f"Completed experiments: {completed}",
        "",
        "Latent dimensions tested:",
        ", ".join(str(x) for x in LATENT_DIMS),
        "",
        "Methods:",
        ", ".join(METHODS),
        "",
        "Primary selection criterion:",
        "Lowest mean validation total reconstruction loss",
        "across all 3 methods x 5 seeds.",
        "",
        f"Recommended latent dimension: {recommended_dim}",
        "",
        "Important:",
        "- Test data were not used for latent selection.",
        "- Validation was derived from original training data only.",
        "- Descriptor preprocessing was fit on training data only.",
        "- Morgan fingerprints remained binary.",
        "- Graph reconstruction target is graph embedding reconstruction.",
        "",
        "Main result files:",
        "- experiment_results.csv",
        "- five_seed_results.csv",
        "- five_seed_by_method_summary.csv",
        "- three_method_latent_summary.csv",
        "- FINAL_LATENT_DIMENSION_COMPARISON.csv",
        "- FINAL_LATENT_DIMENSION_RECOMMENDATION.csv",
        "- latent_seed_stability.csv",
        "",
        "Figures A-F (adapted from the supplied paper figure):",
        "- Figure_A_Latent_UMAP.png",
        "- Figure_B_Morgan_Reconstruction_Examples.png",
        "- Figure_C_Reconstruction_Performance.png",
        "- Figure_D_MolLogP_Reconstruction.png",
        "- Figure_E_Delta_MolLogP.png",
        "- Figure_F_Morgan_Density_Distribution.png",
    ]

    path = SUMMARY_ROOT / "FINAL_REPORT.txt"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Run the complete pipeline with memory-safe sequential processing.

    Key robustness rules:
      - Never keep all 15 graph datasets in RAM at once.
      - Validate one Method/Seed, run its three latent dimensions, then free RAM.
      - Checkpoint every epoch.
      - Resume interrupted experiments.
      - Catch ordinary experiment errors and continue to the next experiment.
      - Reload data only for the selected-latent diagnostic stage.
    """
    import gc
    import traceback

    print_section("QSRR MULTIMODAL LATENT ENCODER-DECODER")
    total_experiments = len(METHODS) * len(SEEDS) * len(LATENT_DIMS)
    total_datasets = len(METHODS) * len(SEEDS)

    print(f"Experiments: {len(METHODS)} methods x {len(SEEDS)} seeds x "
          f"{len(LATENT_DIMS)} latent dimensions = {total_experiments}")
    print(f"Latent dimensions: {LATENT_DIMS}")
    print(f"Validation: {VALIDATION_FRACTION * 100:.0f}% of original training data only")
    print("Checkpoint: every epoch")
    print("Memory mode: sequential Method/Seed; never keep all 15 graph sets in RAM")
    print(f"Batch size: {BATCH_SIZE}")

    print_stage_progress("Starting environment setup", 0.0)
    setup_environment()
    print_stage_progress("Environment ready", 5.0)
    setup_google_drive()
    print_stage_progress("Google Drive ready", 8.0)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)

    print_versions()
    device = get_device()
    print_stage_progress("Libraries, versions and GPU/CUDA checked", 10.0)

    # ------------------------------------------------------------
    # Preflight + training are deliberately sequential.
    # This prevents the previous problem where all 15 graph datasets
    # were stored simultaneously in RAM during preflight.
    # ------------------------------------------------------------
    print_section("4-5. PREFLIGHT + TRAINING: SEQUENTIAL MEMORY-SAFE MODE")

    completed_count = 0
    dataset_index = 0

    for method in METHODS:
        for seed in SEEDS:
            dataset_index += 1
            print_section(
                f"DATASET {dataset_index}/{total_datasets} | {method} / seed_{seed}"
            )

            data = None
            try:
                print_stage_progress(
                    f"Preflight {dataset_index}/{total_datasets}: loading and validating one dataset",
                    10.0 + (dataset_index / total_datasets) * 10.0,
                )

                # Load exactly one Method/Seed. It is released before the next one.
                data = load_experiment_data(method, seed)

                print(
                    f"[PREFLIGHT PASS] {method}/seed_{seed} "
                    f"| train={len(data['train_desc']):,}"
                )

                # ------------------------------------------------
                # Run the 3 latent dimensions for this same dataset.
                # The validation split is created once and reused.
                # ------------------------------------------------
                for latent_pos, latent_dim in enumerate(LATENT_DIMS, start=1):
                    overall_index = (
                        (dataset_index - 1) * len(LATENT_DIMS) + latent_pos
                    )

                    marker = completed_marker(method, seed, latent_dim)
                    if marker.exists():
                        completed_count += 1
                        print(
                            f"[SKIP] {method}/seed_{seed}/latent_{latent_dim} "
                            f"already completed | overall {completed_count}/{total_experiments}"
                        )
                        continue

                    try:
                        run_single_experiment(
                            method=method,
                            seed=seed,
                            latent_dim=latent_dim,
                            data=data,
                            device=device,
                            overall_index=overall_index,
                            total_experiments=total_experiments,
                        )
                        completed_count += 1

                    except RuntimeError as exc:
                        # CUDA OOM should not kill the whole 45-experiment run.
                        text = str(exc).lower()
                        is_oom = "out of memory" in text or "cuda error" in text
                        error_dir = experiment_dir(method, seed, latent_dim)
                        error_dir.mkdir(parents=True, exist_ok=True)
                        save_json(
                            error_dir / "ERROR.json",
                            {
                                "status": "failed",
                                "method": method,
                                "seed": seed,
                                "latent_dim": latent_dim,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "out_of_memory": is_oom,
                            },
                        )
                        print(
                            f"[ERROR] {method}/seed_{seed}/latent_{latent_dim}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        if is_oom:
                            print("[RECOVERY] Memory error detected; releasing memory and continuing.")

                    except Exception as exc:
                        error_dir = experiment_dir(method, seed, latent_dim)
                        error_dir.mkdir(parents=True, exist_ok=True)
                        save_json(
                            error_dir / "ERROR.json",
                            {
                                "status": "failed",
                                "method": method,
                                "seed": seed,
                                "latent_dim": latent_dim,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "traceback": traceback.format_exc(),
                            },
                        )
                        print(
                            f"[ERROR] {method}/seed_{seed}/latent_{latent_dim}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        print("[CONTINUE] Moving to the next experiment.")

                    finally:
                        gc.collect()
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass

                    # Progress is based on actual completed markers, not elapsed time.
                    completed_count = sum(
                        completed_marker(m, s, ld).exists()
                        for m in METHODS
                        for s in SEEDS
                        for ld in LATENT_DIMS
                    )
                    pct = 20.0 + (completed_count / total_experiments) * 60.0
                    print_stage_progress(
                        f"Overall experiments: {completed_count}/{total_experiments} completed",
                        pct,
                    )

            except Exception as exc:
                print(
                    f"[DATASET ERROR] {method}/seed_{seed}: "
                    f"{type(exc).__name__}: {exc}"
                )
                print("[CONTINUE] Releasing this dataset and moving to the next Method/Seed.")

            finally:
                # Critical: release every large object before the next dataset.
                data = None
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    print_stage_progress("Training phase finished; collecting completed results", 80.0)

    # ------------------------------------------------------------
    # Result collection and latent selection.
    # ------------------------------------------------------------
    print_section("6. RESULT COLLECTION AND ANALYSIS")
    df = collect_results()
    print(f"Completed result records: {len(df)}/{total_experiments}")

    five_seed, five_seed_results, three_method, seed_stability = make_summary_tables(df)
    recommendation, ranked = make_recommendation(df, three_method, five_seed)
    print_stage_progress("Latent dimension selected using validation only", 85.0)

    recommended_dim = int(recommendation.iloc[0]["recommended_latent_dim"])

    # ------------------------------------------------------------
    # Reload one Method/Seed at a time for diagnostics.
    # Never keep all 15 graph sets in RAM.
    # ------------------------------------------------------------
    diagnostics_data = {}
    diagnostic_index = 0
    for method in METHODS:
        for seed in SEEDS:
            diagnostic_index += 1
            try:
                diagnostics_data[(method, seed)] = load_experiment_data(method, seed)
                print_stage_progress(
                    f"Diagnostic input {diagnostic_index}/{total_datasets} loaded",
                    85.0 + (diagnostic_index / total_datasets) * 5.0,
                )
            except Exception as exc:
                print(f"[DIAGNOSTIC INPUT ERROR] {method}/seed_{seed}: {exc}")

    diagnostics_df, latent_parts, split_parts, morgan_examples = (
        collect_paper_style_diagnostics(
            recommended_dim,
            diagnostics_data,
            device,
            max_samples=3000,
        )
    )

    # Free the 15 diagnostic datasets before plotting/report generation.
    diagnostics_data = None
    gc.collect()

    print_stage_progress(
        "Paper-style A-F diagnostic data prepared (test excluded)",
        93.0,
    )
    make_paper_style_figures(
        diagnostics_df,
        latent_parts,
        split_parts,
        morgan_examples,
        recommended_dim,
    )
    print_stage_progress("Figures A-F generated", 97.0)

    write_text_report(df, five_seed, three_method, recommendation)
    print_stage_progress("Final report written", 99.0)

    print_section("FINAL SUMMARY")
    print(f"Completed experiments : {len(df)}/{total_experiments}")
    print(f"Recommended latent    : {recommended_dim}")
    print(f"Results directory     : {OUTPUT_ROOT}")
    print(f"Figures directory     : {FIGURE_ROOT}")
    print("Figure count policy    : 16 per method x 3 methods = 48 figures")
    print_stage_progress("SCRIPT FINISHED", 100.0)




# ============================================================================
# END-TO-END FINAL TRAINING + TEST EVALUATION + FIGURES A-F
# ============================================================================

FINAL_ROOT = OUTPUT_ROOT / "final_model"
FINAL_CHECKPOINT_ROOT = FINAL_ROOT / "checkpoints"
FINAL_SUMMARY_ROOT = FINAL_ROOT / "summary"
FINAL_FIGURE_ROOT = FINAL_ROOT / "figures"
FINAL_LATENT_ROOT = FINAL_ROOT / "latent_vectors"

FINAL_MAX_EPOCHS = 100
FINAL_MAX_DIAGNOSTIC_SAMPLES_PER_SPLIT = 3000
FIGURE_UMAP_MAX_POINTS = 12000


def final_dir(method, seed):
    return FINAL_ROOT / method / f"seed_{seed}"


def final_checkpoint_path(method, seed):
    return FINAL_CHECKPOINT_ROOT / method / f"seed_{seed}" / "latest_checkpoint.pt"


def final_best_path(method, seed):
    return FINAL_CHECKPOINT_ROOT / method / f"seed_{seed}" / "final_model.pt"


def final_completed_marker(method, seed):
    return final_dir(method, seed) / "COMPLETED.json"


def prepare_final_descriptors(train_desc, test_desc):
    """Fit imputation/scaling on ALL original training data only."""
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    train_raw = train_desc.set_index("Original_Row_ID")[DESCRIPTOR_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    test_raw = test_desc.set_index("Original_Row_ID")[DESCRIPTOR_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )

    medians = train_raw.median(axis=0)
    if medians.isna().any():
        raise ValueError(f"No valid training median for: {medians[medians.isna()].index.tolist()}")

    train_filled = train_raw.fillna(medians)
    test_filled = test_raw.fillna(medians)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_filled.to_numpy(float)).astype("float32")
    test_scaled = scaler.transform(test_filled.to_numpy(float)).astype("float32")

    if not np.isfinite(train_scaled).all() or not np.isfinite(test_scaled).all():
        raise ValueError("Non-finite descriptor values after final preprocessing.")

    return train_scaled, test_scaled, scaler, medians


def build_dataset_loader(row_ids, descriptor_array, morgan_df, graph_map, shuffle):
    import torch
    from torch.utils.data import DataLoader

    morgan_map = morgan_df.set_index("Original_Row_ID")
    rt_col = "rt" if "rt" in morgan_df.columns else "RT"
    rt_map = morgan_map[rt_col]
    ds = MultimodalDataset(row_ids, descriptor_array, morgan_map, graph_map, rt_map)
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=multimodal_collate,
    )
    return ds, loader


def save_final_checkpoint(path, model, optimizer, epoch, history):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "history": history,
    }, tmp)
    tmp.replace(path)


def load_final_checkpoint(path, model, optimizer, device):
    import torch
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


def train_final_one(method, seed, latent_dim, final_epochs, data, device, index, total):
    import gc
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    name = f"{method}_seed_{seed}_latent_{latent_dim}_FINAL"
    out = final_dir(method, seed)
    out.mkdir(parents=True, exist_ok=True)
    marker = final_completed_marker(method, seed)
    metrics_path = out / "metrics.json"

    if marker.exists() and metrics_path.exists():
        saved = json.loads(metrics_path.read_text(encoding="utf-8"))
        saved_epochs = int(saved.get("final_epochs", -1))
        if saved_epochs == int(final_epochs):
            print(f"[FINAL SKIP] {name} already completed with {saved_epochs} epochs.")
            return saved
        print(
            f"[FINAL RESET] {name}: existing result has {saved_epochs} epochs; "
            f"required={final_epochs}. Existing checkpoint may resume from its last epoch."
        )
        try:
            marker.unlink()
        except FileNotFoundError:
            pass

    set_global_seed(int(seed))
    train_desc = data["train_desc"]
    test_desc = data["test_desc"]
    train_morgan = data["train_morgan"]
    test_morgan = data["test_morgan"]
    train_graph_map = data["train_graph_map"]
    test_graph_map = data["test_graph_map"]

    train_ids = sorted(train_desc["Original_Row_ID"].astype(int).tolist())
    test_ids = sorted(test_desc["Original_Row_ID"].astype(int).tolist())
    train_scaled, test_scaled, scaler, medians = prepare_final_descriptors(train_desc, test_desc)

    # During FINAL TRAINING the Test loader is deliberately not built.
    # Test remains untouched until the separate final-evaluation pass.
    train_ds, train_loader = build_dataset_loader(
        train_ids, train_scaled, train_morgan, train_graph_map, True
    )

    model = build_models(latent_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    amp_scaler = (
        torch.cuda.amp.GradScaler(enabled=True)
        if (device.type == "cuda" and USE_AMP_FINAL)
        else None
    )
    latest = final_checkpoint_path(method, seed)
    start_epoch = 1
    history = []

    if latest.exists():
        ckpt = load_final_checkpoint(latest, model, optimizer, device)
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt.get("history", []))
        print(f"[FINAL RESUME] {name}: continue from epoch {start_epoch}/{final_epochs}")

    start = time.time()
    for epoch in range(start_epoch, final_epochs + 1):
        epoch_start = time.time()
        tr = run_epoch(model, train_loader, optimizer, device, True)
        row = {
            "epoch": epoch,
            "train_total_loss": tr["total_loss"],
            "train_descriptor_loss": tr["descriptor_loss"],
            "train_morgan_loss": tr["morgan_loss"],
            "train_graph_loss": tr["graph_loss"],
            "epoch_time_sec": time.time() - epoch_start,
        }
        history.append(row)
        save_final_checkpoint(latest, model, optimizer, epoch, history)
        print(
            f"[{name}] Epoch {epoch:03d}/{final_epochs} ({epoch/final_epochs*100:6.2f}%) | "
            f"Train={tr['total_loss']:.6f} | D={tr['descriptor_loss']:.6f} | "
            f"M={tr['morgan_loss']:.6f} | G={tr['graph_loss']:.6f} | {row['epoch_time_sec']:.1f}s"
        )

    # Final model is the model after the predetermined final epoch count.
    torch.save(model.state_dict(), final_best_path(method, seed))
    hist_df = pd.DataFrame(history)
    save_dataframe(hist_df, out / "training_history.csv")
    save_json(out / "descriptor_preprocessing.json", {
        "fit_on": "100% original training data",
        "training_medians": {k: float(v) for k, v in medians.to_dict().items()},
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    })

    elapsed = time.time() - start
    result = {
        "method": method,
        "seed": seed,
        "latent_dim": int(latent_dim),
        "final_epochs": int(final_epochs),
        "train_samples": len(train_ds),
        "test_samples": len(test_ids),
        "training_time_sec": elapsed,
        "training_time_min": elapsed / 60.0,
        "status": "completed",
    }
    save_json(metrics_path, result)
    save_json(marker, {"status": "completed", "final_epochs": int(final_epochs)})
    print(f"[FINAL DONE] {name} | {len(train_ds):,} train | {len(test_ids):,} test | {elapsed/60:.2f} min")
    del model, optimizer, train_ds, train_loader, amp_scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def choose_final_epoch_counts(screening_df, recommended_dim):
    import numpy as np
    import pandas as pd
    rows = screening_df[screening_df["latent_dim"] == recommended_dim].copy()
    if rows.empty:
        raise RuntimeError("No screening rows found for recommended latent dimension.")
    mapping = {}
    mean_best = int(np.clip(np.rint(rows["best_epoch"].mean()), 1, FINAL_MAX_EPOCHS))
    for method in METHODS:
        for seed in SEEDS:
            x = rows[(rows["method"] == method) & (rows["seed"] == seed)]
            if len(x) == 1:
                mapping[(method, seed)] = int(np.clip(x.iloc[0]["best_epoch"], 1, FINAL_MAX_EPOCHS))
            else:
                mapping[(method, seed)] = mean_best
    save_json(FINAL_SUMMARY_ROOT / "FINAL_EPOCH_POLICY.json", {
        "policy": "Use each Method/Seed screening best epoch when available; fallback to mean best epoch across all 15 selected-latent runs.",
        "mean_best_epoch_selected_latent": mean_best,
        "per_method_seed": {f"{m}_seed_{s}": v for (m, s), v in mapping.items()},
        "max_allowed": FINAL_MAX_EPOCHS,
    })
    return mapping


def collect_final_state(model, dataset, loader, scaler, device, max_samples):
    import numpy as np
    import torch
    rows, zs, dt, dp, mt, mp = [], [], [], [], [], []
    seen = 0
    with torch.inference_mode():
        for batch in loader:
            if seen >= max_samples:
                break
            take = min(len(batch["row_ids"]), max_samples - seen)
            desc = batch["descriptor"][:take].to(device)
            morgan = batch["morgan"][:take].to(device)
            graphs = batch["graphs"]
            if take < len(batch["row_ids"]):
                from torch_geometric.data import Batch
                graphs = Batch.from_data_list(graphs.to_data_list()[:take]).to(device)
            else:
                graphs = graphs.to(device)
            z, _, recon = model(desc, morgan, graphs)
            rows.extend(batch["row_ids"][:take])
            zs.append(z.cpu().numpy())
            dt.append(desc.cpu().numpy())
            dp.append(recon[0].cpu().numpy())
            mt.append(morgan.cpu().numpy())
            mp.append(torch.sigmoid(recon[1]).cpu().numpy())
            seen += take
    if not zs:
        return None
    return {
        "row_ids": np.asarray(rows, dtype=int),
        "latent": np.vstack(zs),
        "desc_true": scaler.inverse_transform(np.vstack(dt)),
        "desc_pred": scaler.inverse_transform(np.vstack(dp)),
        "morgan_true": np.vstack(mt),
        "morgan_prob": np.vstack(mp),
    }


def evaluate_final_models(recommended_dim, final_epoch_map, device):
    import gc
    import numpy as np
    import pandas as pd
    import torch

    records = []
    pooled_latents, pooled_labels = [], []
    example = None
    total = len(METHODS) * len(SEEDS)
    done = 0

    for method in METHODS:
        for seed in SEEDS:
            done += 1
            print_stage_progress(f"Final evaluation {done}/{total}: {method}/seed_{seed}", 80 + done/total*15)
            data = load_experiment_data(method, seed)
            train_desc, test_desc = data["train_desc"], data["test_desc"]
            train_morgan, test_morgan = data["train_morgan"], data["test_morgan"]
            train_scaled, test_scaled, scaler, _ = prepare_final_descriptors(train_desc, test_desc)
            train_ids = sorted(train_desc["Original_Row_ID"].astype(int).tolist())
            test_ids = sorted(test_desc["Original_Row_ID"].astype(int).tolist())
            train_ds, train_loader = build_dataset_loader(train_ids, train_scaled, train_morgan, data["train_graph_map"], False)
            test_ds, test_loader = build_dataset_loader(test_ids, test_scaled, test_morgan, data["test_graph_map"], False)

            model = build_models(recommended_dim).to(device)
            state = torch.load(final_best_path(method, seed), map_location=device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            tr_diag = collect_final_state(model, train_ds, train_loader, scaler, device, FINAL_MAX_DIAGNOSTIC_SAMPLES_PER_SPLIT)
            te_diag = collect_final_state(model, test_ds, test_loader, scaler, device, FINAL_MAX_DIAGNOSTIC_SAMPLES_PER_SPLIT)

            for split, diag in [("Train", tr_diag), ("Test", te_diag)]:
                if diag is None:
                    continue
                d = diag["desc_pred"] - diag["desc_true"]
                mb = (diag["morgan_prob"] >= 0.5).astype(np.float32)
                records.append({
                    "method": method, "seed": seed, "latent_dim": recommended_dim,
                    "split": split, "n_samples": len(diag["row_ids"]),
                    "descriptor_rmse_original_units": float(np.sqrt(np.mean(d*d))),
                    "morgan_bit_accuracy": float(np.mean(mb == diag["morgan_true"])),
                    "morgan_exact_match_rate": float(np.mean(np.all(mb == diag["morgan_true"], axis=1))),
                    "mean_original_morgan_density": float(np.mean(diag["morgan_true"])),
                    "mean_reconstructed_morgan_density": float(np.mean(mb)),
                    "mol_logp_mae": float(np.mean(np.abs(d[:, DESCRIPTOR_COLUMNS.index("MolLogP")]))),
                    "mol_logp_bias": float(np.mean(d[:, DESCRIPTOR_COLUMNS.index("MolLogP")])),
                })
                pooled_latents.append(diag["latent"])
                pooled_labels.extend([f"{method}_Train" if split == "Train" else f"{method}_Test"] * len(diag["row_ids"]))

            if example is None and te_diag is not None and len(te_diag["row_ids"]) >= 5:
                example = te_diag
                example["method"] = method
                example["seed"] = seed

            del model, data, train_ds, test_ds, train_loader, test_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    save_dataframe(df, FINAL_SUMMARY_ROOT / "final_test_reconstruction_metrics.csv")

    # Seed aggregation: 5 seeds within each splitting method.
    test_df = df[df["split"] == "Test"].copy()
    if not test_df.empty:
        by_method = (
            test_df.groupby("method", as_index=False)
            .agg(
                n_seed_runs=("seed", "count"),
                mean_descriptor_rmse=("descriptor_rmse_original_units", "mean"),
                sd_descriptor_rmse=("descriptor_rmse_original_units", "std"),
                mean_morgan_bit_accuracy=("morgan_bit_accuracy", "mean"),
                sd_morgan_bit_accuracy=("morgan_bit_accuracy", "std"),
                mean_morgan_exact_match=("morgan_exact_match_rate", "mean"),
                sd_morgan_exact_match=("morgan_exact_match_rate", "std"),
                mean_mol_logp_mae=("mol_logp_mae", "mean"),
                sd_mol_logp_mae=("mol_logp_mae", "std"),
            )
            .fillna(0.0)
        )
        save_dataframe(by_method, FINAL_SUMMARY_ROOT / "final_test_5_seed_by_method_summary.csv")

        all_15 = pd.DataFrame([{
            "latent_dim": recommended_dim,
            "n_method_seed_runs": len(test_df),
            "mean_descriptor_rmse": test_df["descriptor_rmse_original_units"].mean(),
            "sd_descriptor_rmse": test_df["descriptor_rmse_original_units"].std(),
            "mean_morgan_bit_accuracy": test_df["morgan_bit_accuracy"].mean(),
            "sd_morgan_bit_accuracy": test_df["morgan_bit_accuracy"].std(),
            "mean_morgan_exact_match": test_df["morgan_exact_match_rate"].mean(),
            "sd_morgan_exact_match": test_df["morgan_exact_match_rate"].std(),
            "mean_mol_logp_mae": test_df["mol_logp_mae"].mean(),
            "sd_mol_logp_mae": test_df["mol_logp_mae"].std(),
        }])
        save_dataframe(all_15, FINAL_SUMMARY_ROOT / "final_test_all_15_runs_summary.csv")

    return df, pooled_latents, pooled_labels, example



def make_model_figures(method, seed, recommended_dim, train_diag, test_diag, metrics_row, out_root):
    import numpy as np
    import matplotlib.pyplot as plt

    model_root = out_root / "by_model" / method / f"seed_{seed}"
    model_root.mkdir(parents=True, exist_ok=True)

    # A: model-specific UMAP. Train and Test are from the same final model.
    try:
        import umap
        max_each = min(5000, len(train_diag["latent"]), len(test_diag["latent"]))
        rng = np.random.default_rng(seed)
        ti = rng.choice(len(train_diag["latent"]), max_each, replace=False)
        vi = rng.choice(len(test_diag["latent"]), max_each, replace=False)
        X = np.vstack([train_diag["latent"][ti], test_diag["latent"][vi]])
        lab = np.array(["Train"] * len(ti) + ["Test"] * len(vi))
        coords = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                           metric="euclidean", random_state=42).fit_transform(X)
        plt.figure(figsize=(8, 6))
        for split in ["Train", "Test"]:
            m = lab == split
            plt.scatter(coords[m, 0], coords[m, 1], s=5, alpha=.30, label=split)
        plt.xlabel("UMAP 1"); plt.ylabel("UMAP 2")
        plt.title(f"A. {method} Seed {seed} — Final Latent Space (256D)")
        plt.legend(); plt.tight_layout()
        plt.savefig(model_root / "Figure_A_Latent_UMAP.png", dpi=300, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        save_json(model_root / "Figure_A_ERROR.json", {"error": str(exc)})

    # B: representative held-out Test Morgan reconstruction.
    n = min(5, len(test_diag["row_ids"]))
    width = min(256, MORGAN_DIM)
    true = test_diag["morgan_true"][:n, :width]
    pred = (test_diag["morgan_prob"][:n, :width] >= 0.5).astype(float)
    plt.figure(figsize=(12, 4.5))
    plt.imshow(np.vstack([true, pred]), aspect="auto", interpolation="nearest")
    plt.xlabel("Morgan fingerprint bit (first 256 shown)")
    plt.ylabel("Examples: original then reconstructed")
    plt.title(f"B. {method} Seed {seed} — Held-out Test Morgan Reconstruction")
    plt.tight_layout(); plt.savefig(model_root / "Figure_B_Morgan_Reconstruction.png", dpi=300, bbox_inches="tight"); plt.close()

    # C: model-specific held-out Test reconstruction metrics.
    vals = [metrics_row["descriptor_rmse_original_units"], metrics_row["morgan_bit_accuracy"], metrics_row["morgan_exact_match_rate"]]
    names = ["Descriptor RMSE", "Morgan bit accuracy", "Morgan exact match"]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(range(3), vals); ax.set_xticks(range(3), names, rotation=15); ax.set_ylabel("Metric value")
    ax.set_title(f"C. {method} Seed {seed} — Held-out Test Reconstruction")
    fig.tight_layout(); fig.savefig(model_root / "Figure_C_Reconstruction_Performance.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # D: MolLogP original vs reconstructed.
    j = DESCRIPTOR_COLUMNS.index("MolLogP")
    yt = test_diag["desc_true"][:, j]; yp = test_diag["desc_pred"][:, j]
    plt.figure(figsize=(7, 7)); plt.scatter(yt, yp, s=8, alpha=.35)
    lo = float(min(yt.min(), yp.min())); hi = float(max(yt.max(), yp.max()))
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    corr = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 else float("nan")
    mae = float(np.mean(np.abs(yp - yt)))
    plt.xlabel("Original MolLogP"); plt.ylabel("Reconstructed MolLogP")
    plt.title(f"D. {method} Seed {seed} — MolLogP | r={corr:.3f}, MAE={mae:.3f}")
    plt.tight_layout(); plt.savefig(model_root / "Figure_D_MolLogP_Reconstruction.png", dpi=300, bbox_inches="tight"); plt.close()

    # E: Delta MolLogP.
    delta = yp - yt
    plt.figure(figsize=(9, 6)); plt.hist(delta, bins=40); plt.axvline(0, linestyle="--")
    plt.xlabel("Δ MolLogP = reconstructed − original"); plt.ylabel("Count")
    plt.title(f"E. {method} Seed {seed} — MolLogP Reconstruction Error")
    plt.tight_layout(); plt.savefig(model_root / "Figure_E_Delta_MolLogP.png", dpi=300, bbox_inches="tight"); plt.close()

    # F: Morgan bit-density distribution.
    ot = test_diag["morgan_true"].mean(axis=1)
    rp = (test_diag["morgan_prob"] >= 0.5).mean(axis=1)
    plt.figure(figsize=(9, 6)); plt.hist(ot, bins=25, alpha=.55, label="Original"); plt.hist(rp, bins=25, alpha=.55, label="Reconstructed")
    plt.xlabel("Morgan fingerprint bit density"); plt.ylabel("Count")
    plt.title(f"F. {method} Seed {seed} — Morgan Bit Density")
    plt.legend(); plt.tight_layout(); plt.savefig(model_root / "Figure_F_Morgan_Density.png", dpi=300, bbox_inches="tight"); plt.close()


def make_method_aggregate_figures(method, method_records, method_latents, method_diag, recommended_dim, out_root):
    """Generate the final 16 figures for one method.

    Organization requested:
      A: five separate seed-specific figures + one combined 5-seed figure
      B: five separate seed-specific figures + one combined 5-seed figure
      C-F: one aggregate figure each across Seeds 1-5

    No raw latent coordinates are pooled across independently trained models.
    C-F use held-out Test diagnostics only.
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import umap

    root = out_root / "by_method" / method
    root.mkdir(parents=True, exist_ok=True)
    test_records = pd.DataFrame(method_records)

    # ------------------------------------------------------------------
    # A: one standalone UMAP per Seed
    # ------------------------------------------------------------------
    for seed in SEEDS:
        item = method_latents[seed]
        tr = item["train"]
        te = item["test"]
        if len(tr) == 0 or len(te) == 0:
            raise RuntimeError(f"Missing latent points for {method}/seed_{seed}.")

        rng = np.random.default_rng(seed)
        nt = min(FIGURE_UMAP_MAX_POINTS // 2, len(tr))
        nv = min(FIGURE_UMAP_MAX_POINTS // 2, len(te))
        a = rng.choice(len(tr), nt, replace=False)
        b = rng.choice(len(te), nv, replace=False)
        X = np.vstack([tr[a], te[b]])
        labels = np.array(["Train"] * nt + ["Test"] * nv)

        coords = umap.UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            metric="euclidean",
            random_state=42,
            low_memory=True,
        ).fit_transform(X)

        fig, ax = plt.subplots(figsize=(8, 6))
        for split in ["Train", "Test"]:
            mask = labels == split
            ax.scatter(coords[mask, 0], coords[mask, 1], s=4, alpha=0.30, label=split)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title(f"A. {method} Seed {seed} — Final Latent Space ({recommended_dim}D)")
        ax.legend(markerscale=3)
        fig.tight_layout()
        fig.savefig(root / f"Figure_A_Seed_{seed}_Latent_UMAP.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # B: one standalone held-out Test reconstruction figure per Seed
    # ------------------------------------------------------------------
    for seed in SEEDS:
        d = method_diag[seed]
        n = min(5, len(d["row_ids"]))
        if n == 0:
            raise RuntimeError(f"No Test diagnostics for {method}/seed_{seed}.")
        width = min(256, MORGAN_DIM)
        true = d["morgan_true"][:n, :width]
        pred = (d["morgan_prob"][:n, :width] >= 0.5).astype(float)
        arr = np.vstack([true, pred])

        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.imshow(arr, aspect="auto", interpolation="nearest")
        ax.set_xlabel("Morgan fingerprint bit (first 256 shown; metrics use all 2048)")
        ax.set_ylabel("Examples: original then reconstructed")
        ax.set_title(f"B. {method} Seed {seed} — Held-out Test Morgan Reconstruction")
        fig.tight_layout()
        fig.savefig(root / f"Figure_B_Seed_{seed}_Morgan_Reconstruction.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # A (combined): one figure containing all 5 seed-specific UMAPs
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(20, 4.5), squeeze=False)
    for k, seed in enumerate(SEEDS):
        item = method_latents[seed]
        tr = item["train"]
        te = item["test"]
        rng = np.random.default_rng(seed)
        nt = min(FIGURE_UMAP_MAX_POINTS // 2, len(tr))
        nv = min(FIGURE_UMAP_MAX_POINTS // 2, len(te))
        a = rng.choice(len(tr), nt, replace=False)
        b = rng.choice(len(te), nv, replace=False)
        X = np.vstack([tr[a], te[b]])
        labels = np.array(["Train"] * nt + ["Test"] * nv)
        coords = umap.UMAP(
            n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean",
            random_state=42, low_memory=True,
        ).fit_transform(X)
        ax = axes[0, k]
        for split in ["Train", "Test"]:
            mask = labels == split
            ax.scatter(coords[mask, 0], coords[mask, 1], s=3, alpha=0.25, label=split)
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    axes[0, 0].legend(markerscale=3, fontsize=8)
    fig.suptitle(f"A. {method} — Final Latent Space Across 5 Seeds ({recommended_dim}D)")
    fig.tight_layout()
    fig.savefig(root / "Figure_A_All_5_Seeds_Latent_UMAP.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # B (combined): one figure containing all 5 seed reconstruction panels
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(SEEDS), 1, figsize=(12, 11), squeeze=False)
    width = min(256, MORGAN_DIM)
    for k, seed in enumerate(SEEDS):
        d = method_diag[seed]
        n = min(2, len(d["row_ids"]))
        arr = np.vstack([
            d["morgan_true"][:n, :width],
            (d["morgan_prob"][:n, :width] >= 0.5).astype(float),
        ])
        axes[k, 0].imshow(arr, aspect="auto", interpolation="nearest")
        axes[k, 0].set_ylabel(f"Seed {seed}")
        if k == len(SEEDS) - 1:
            axes[k, 0].set_xlabel("Morgan fingerprint bit (first 256 shown; metrics use all 2048)")
        else:
            axes[k, 0].set_xticks([])
    fig.suptitle(f"B. {method} — Held-out Test Morgan Reconstruction Across 5 Seeds")
    fig.tight_layout()
    fig.savefig(root / "Figure_B_All_5_Seeds_Morgan_Reconstruction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # C: one aggregate figure across 5 Seeds
    # ------------------------------------------------------------------
    metric_cols = [
        "descriptor_rmse_original_units",
        "morgan_bit_accuracy",
        "morgan_exact_match_rate",
    ]
    labels = ["Descriptor RMSE", "Morgan bit accuracy", "Morgan exact match"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col, label in zip(axes, metric_cols, labels):
        values = [
            test_records.loc[test_records["seed"] == seed, col].dropna().values
            for seed in SEEDS
        ]
        ax.boxplot(values, tick_labels=[f"S{s}" for s in SEEDS])
        ax.set_title(label)
        ax.set_xlabel("Seed")
        ax.set_ylabel("Value")
    fig.suptitle(f"C. {method} — Held-out Test Reconstruction Across 5 Seeds")
    fig.tight_layout()
    fig.savefig(root / "Figure_C_Reconstruction_Performance_5_seeds.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # D: one pooled Test MolLogP figure across 5 Seeds
    # ------------------------------------------------------------------
    j = DESCRIPTOR_COLUMNS.index("MolLogP")
    ys, ps = [], []
    for seed in SEEDS:
        d = method_diag[seed]
        ys.append(d["desc_true"][:, j])
        ps.append(d["desc_pred"][:, j])
    yt = np.concatenate(ys)
    yp = np.concatenate(ps)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(yt, yp, s=6, alpha=0.20)
    lo = float(min(yt.min(), yp.min()))
    hi = float(max(yt.max(), yp.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    r = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 else float("nan")
    mae = float(np.mean(np.abs(yp - yt)))
    ax.set_xlabel("Original MolLogP")
    ax.set_ylabel("Reconstructed MolLogP")
    ax.set_title(f"D. {method} — 5-Seed Pooled MolLogP | r={r:.3f}, MAE={mae:.3f}")
    fig.tight_layout()
    fig.savefig(root / "Figure_D_MolLogP_5_seed_pooled.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # E: one aggregate Delta MolLogP figure across 5 Seeds
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    for seed in SEEDS:
        d = method_diag[seed]
        delta = d["desc_pred"][:, j] - d["desc_true"][:, j]
        ax.hist(delta, bins=35, alpha=0.35, label=f"Seed {seed}")
    ax.axvline(0.0, linestyle="--")
    ax.set_xlabel("Δ MolLogP = reconstructed − original")
    ax.set_ylabel("Count")
    ax.set_title(f"E. {method} — Δ MolLogP Across 5 Seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "Figure_E_Delta_MolLogP_5_seeds.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # F: one aggregate Morgan density figure across 5 Seeds
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    for seed in SEEDS:
        d = method_diag[seed]
        ax.hist(d["morgan_true"].mean(axis=1), bins=25, alpha=0.20, label=f"Original S{seed}")
        ax.hist((d["morgan_prob"] >= 0.5).mean(axis=1), bins=25, alpha=0.20, label=f"Recon S{seed}")
    ax.set_xlabel("Morgan fingerprint bit density")
    ax.set_ylabel("Count")
    ax.set_title(f"F. {method} — Morgan Bit Density Across 5 Seeds")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(root / "Figure_F_Morgan_Density_5_seeds.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def final_only_main():
    import gc
    import traceback
    import pandas as pd
    import numpy as np
    import torch

    print_section("QSRR STEP 5B — FINAL LATENT 256 MODEL + 42 FIGURES")
    setup_environment(); setup_google_drive()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    FINAL_SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    print_versions()
    device = get_device()
    configure_gpu_speed()

    screening_root = PROJECT_ROOT / "QSRR_Latent_Results" / "LatentDimensionScreening_v2"
    screening_csv = screening_root / "latent_screening_results.csv"
    recommendation_json = screening_root / "RECOMMENDED_LATENT_DIMENSION.json"
    if not screening_csv.exists():
        raise FileNotFoundError(f"Missing screening results: {screening_csv}")

    screening_df = pd.read_csv(screening_csv, encoding=CSV_ENCODING)
    if recommendation_json.exists():
        rec = json.loads(recommendation_json.read_text(encoding="utf-8"))
        recommended_dim = int(rec.get("Recommended_Latent_Dimension", 256))
    else:
        recommended_dim = 256
    if recommended_dim != 256:
        raise RuntimeError(f"Screening recommendation is {recommended_dim}, not 256. This script is intentionally locked to latent=256.")

    rows = screening_df[(screening_df["Latent_Dimension"] == 256) & (screening_df["Status"] == "COMPLETED")].copy()
    if len(rows) != 15:
        raise RuntimeError(f"Expected 15 completed latent-256 screening results, found {len(rows)}.")

    epoch_map = {(r["Method"], int(r["Seed"])): int(r["Best_Epoch"]) for _, r in rows.iterrows()}
    save_json(FINAL_SUMMARY_ROOT / "FINAL_EPOCH_POLICY.json", {
        "policy": "Use the already-selected latent-256 screening Best_Epoch for each Method/Seed; no new latent selection is performed.",
        "per_method_seed": {f"{m}_seed_{s}": FINAL_EPOCHS for m in METHODS for s in SEEDS},
        "latent_dimension": 256,
    })

    print("\n[PLAN] Screening: SKIPPED — existing results are reused.")
    print("[PLAN] Selected latent dimension: 256")
    print("[PLAN] Final models: 15 = 3 methods × 5 seeds")
    print("[PLAN] Final training: 100% of each original training split")
    print("[PLAN] Test: held out until final evaluation")
    print("[PLAN] Figures: 42 total = 3 methods × (5 A + 5 B + 1 C + 1 D + 1 E + 1 F)")

    final_records=[]
    aggregate={m:{"records":[],"latents":{},"diag":{}} for m in METHODS}
    for idx, method in enumerate(METHODS):
        for seed in SEEDS:
            i=idx*len(SEEDS)+SEEDS.index(seed)+1
            print_stage_progress(f"Final training {i}/15: {method}/seed_{seed}", 30*i/15)
            data=load_experiment_data(method,seed)
            try:
                final_records.append(train_final_one(method,seed,256,FINAL_EPOCHS,data,device,i,15))
            except Exception as exc:
                print(f"[FINAL ERROR] {method}/seed_{seed}: {type(exc).__name__}: {exc}")
                raise
            data=None; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    save_dataframe(pd.DataFrame(final_records), FINAL_SUMMARY_ROOT / "final_training_summary.csv")

    # Evaluate each final model, immediately create its 6 figures, and retain compact diagnostics for method-level figures.
    metric_records=[]
    total=15; done=0
    for method in METHODS:
        for seed in SEEDS:
            done+=1
            print_stage_progress(f"Evaluation + Figures {done}/{total}: {method}/seed_{seed}", 30 + 55*done/total)
            data=load_experiment_data(method,seed)
            train_desc,test_desc=data["train_desc"],data["test_desc"]
            train_scaled,test_scaled,scaler,_=prepare_final_descriptors(train_desc,test_desc)
            train_ids=sorted(train_desc["Original_Row_ID"].astype(int).tolist())
            test_ids=sorted(test_desc["Original_Row_ID"].astype(int).tolist())
            train_ds,train_loader=build_dataset_loader(train_ids,train_scaled,data["train_morgan"],data["train_graph_map"],False)
            test_ds,test_loader=build_dataset_loader(test_ids,test_scaled,data["test_morgan"],data["test_graph_map"],False)
            model=build_models(256).to(device)
            state=torch.load(final_best_path(method,seed),map_location=device,weights_only=True)
            model.load_state_dict(state); model.eval()
            tr=collect_final_state(model,train_ds,train_loader,scaler,device,FINAL_MAX_DIAGNOSTIC_SAMPLES_PER_SPLIT)
            te=collect_final_state(model,test_ds,test_loader,scaler,device,FINAL_MAX_DIAGNOSTIC_SAMPLES_PER_SPLIT)
            d=te["desc_pred"]-te["desc_true"]; mb=(te["morgan_prob"]>=.5).astype("float32")
            rec={"method":method,"seed":seed,"latent_dim":256,"split":"Test","n_samples":len(te["row_ids"]),
                 "descriptor_rmse_original_units":float(np.sqrt(np.mean(d*d))),"morgan_bit_accuracy":float(np.mean(mb==te["morgan_true"])),
                 "morgan_exact_match_rate":float(np.mean(np.all(mb==te["morgan_true"],axis=1))),"mean_original_morgan_density":float(np.mean(te["morgan_true"])),
                 "mean_reconstructed_morgan_density":float(np.mean(mb)),"mol_logp_mae":float(np.mean(np.abs(d[:,DESCRIPTOR_COLUMNS.index("MolLogP")]))) ,
                 "mol_logp_bias":float(np.mean(d[:,DESCRIPTOR_COLUMNS.index("MolLogP")]))}
            metric_records.append(rec)
            aggregate[method]["records"].append(rec)
            rng=np.random.default_rng(seed); nt=min(FIGURE_UMAP_MAX_POINTS//2,len(tr["latent"])); nv=min(FIGURE_UMAP_MAX_POINTS//2,len(te["latent"]))
            aggregate[method]["latents"][seed]={"train":tr["latent"][rng.choice(len(tr["latent"]),nt,replace=False)],"test":te["latent"][rng.choice(len(te["latent"]),nv,replace=False)]}
            aggregate[method]["diag"][seed]={k:te[k] for k in ["row_ids","desc_true","desc_pred","morgan_true","morgan_prob"]}
            del model,train_ds,test_ds,train_loader,test_loader,data,tr,te
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    metrics_df=pd.DataFrame(metric_records)
    save_dataframe(metrics_df,FINAL_SUMMARY_ROOT/"final_test_reconstruction_metrics.csv")
    for method in METHODS:
        make_method_aggregate_figures(method,aggregate[method]["records"],aggregate[method]["latents"],aggregate[method]["diag"],256,FINAL_FIGURE_ROOT)

    figure_count = 0
    for method in METHODS:
        method_dir = FINAL_FIGURE_ROOT / "by_method" / method
        expected = {
            *(f"Figure_A_Seed_{seed}_Latent_UMAP.png" for seed in SEEDS),
            "Figure_A_All_5_Seeds_Latent_UMAP.png",
            *(f"Figure_B_Seed_{seed}_Morgan_Reconstruction.png" for seed in SEEDS),
            "Figure_B_All_5_Seeds_Morgan_Reconstruction.png",
            "Figure_C_Reconstruction_Performance_5_seeds.png",
            "Figure_D_MolLogP_5_seed_pooled.png",
            "Figure_E_Delta_MolLogP_5_seeds.png",
            "Figure_F_Morgan_Density_5_seeds.png",
        }
        found = {p.name for p in method_dir.glob("*.png")}
        if found != expected:
            raise RuntimeError(
                f"{method}: expected exactly 16 figures; found {len(found)} files: {sorted(found)}"
            )
        figure_count += len(found)

    if figure_count != 48:
        raise RuntimeError(f"Expected exactly 48 figures, found {figure_count}.")

    # Method summary across 5 seeds.
    method_summary=(metrics_df.groupby("method",as_index=False).agg(
        n_seed_runs=("seed","count"),mean_descriptor_rmse=("descriptor_rmse_original_units","mean"),sd_descriptor_rmse=("descriptor_rmse_original_units","std"),
        mean_morgan_bit_accuracy=("morgan_bit_accuracy","mean"),sd_morgan_bit_accuracy=("morgan_bit_accuracy","std"),mean_morgan_exact_match=("morgan_exact_match_rate","mean"),sd_morgan_exact_match=("morgan_exact_match_rate","std"),
        mean_mol_logp_mae=("mol_logp_mae","mean"),sd_mol_logp_mae=("mol_logp_mae","std")).fillna(0.0))
    save_dataframe(method_summary,FINAL_SUMMARY_ROOT/"final_test_5_seed_by_method_summary.csv")

    definitions={
        "method_aggregate_figures":{
            "count":48,
            "organization":"3 methods × 16 figures each: A/B separate by Seed plus combined 5-seed A/B; C-F aggregate Seeds 1-5",
            "figures":"A-F"
        },
        "individual_seed_figures":{
            "count":30,
            "generated":True,
            "organization":"5 A figures + 5 B figures per method"
        },
        "combined_seed_figures":{
            "count":6,
            "generated":True,
            "organization":"1 combined A + 1 combined B per method"
        },
        "total_figure_files":48,
        "latent_dimension":256,
        "final_training":"100% original training data per Method/Seed",
        "test_usage":"held-out Test only after final training",
        "figure_A":"Final learned multimodal latent space; one standalone figure per Method/Seed. Train and Test are shown for the same final model; raw latent coordinates are never pooled across different models.",
        "figure_B":"Held-out Test Morgan reconstruction examples; one standalone figure per Method/Seed. First 256 bits are shown while reconstruction metrics use all 2048 bits.",
        "figure_C":"Held-out Test reconstruction performance across Seeds 1-5.",
        "figure_D":"Original vs reconstructed MolLogP pooled/described across Seeds 1-5.",
        "figure_E":"Delta MolLogP = reconstructed minus original across Seeds 1-5.",
        "figure_F":"Original vs reconstructed Morgan fingerprint bit-density distributions across Seeds 1-5."
    }
    save_json(FINAL_SUMMARY_ROOT/"FIGURE_A_F_DEFINITIONS.json",definitions)
    report=[
        "QSRR STEP 5B — FINAL LATENT 256 — METHOD-LEVEL FIGURES ONLY",
        "Speed mode: GPU AMP/TF32 enabled when available; scientific split/latent/test policies unchanged.",
 "="*70, "",
        "Screening was NOT rerun. Existing latent-selection results were reused.",
        "Selected latent dimension: 256.",
        "Final models: 15 = Random/Scaffold/MaxMin × Seeds 1-5.",
        "Final training: 100% of each original training split; screening validation is recombined into training.",
        "Test data: held out until after final training and latent selection.",
        "Figures: 48 total = 3 methods × 16 figures.",
        "Figure A and Figure B are separate files for Seeds 1-5, with an additional combined 5-seed A and B figure.",
        "Figures C-F are single aggregate figures across Seeds 1-5 within each method.",
        "Figure A never pools raw latent coordinates across independently trained models because latent coordinate systems are model-specific."
    ]
    (FINAL_SUMMARY_ROOT/"FINAL_REPORT.txt").write_text("\n".join(report),encoding="utf-8")
    print_section("STEP 5B COMPLETE")
    print(f"Final models trained : {len(final_records)}/15")
    print("A/B seed figures    : 30",
    print("A/B combined figures: 6"))
    print("C-F aggregate figs  : 12")
    print("Total figures       : 48")
    print(f"Output              : {FINAL_FIGURE_ROOT}")


def write_final_report(screening_df, recommended_dim, final_epoch_map, metrics_df):
    import pandas as pd
    report=[]
    report += ["QSRR MULTIMODAL LATENT ENCODER-DECODER — END-TO-END", "="*70, ""]
    report += ["SCREENING", f"Experiments: {len(METHODS)} methods x {len(SEEDS)} seeds x {len(LATENT_DIMS)} latent dimensions = {len(METHODS)*len(SEEDS)*len(LATENT_DIMS)}", f"Recommended latent dimension: {recommended_dim}", "Validation: 10% of original training data only; Test excluded from selection.", ""]
    report += ["FINAL TRAINING", "Training data: 100% of original training set (screening train + screening validation recombined).", "Test data: held out until after latent selection and final training.", f"Final epoch policy: fixed 20 epochs for every Method/Seed.", ""]
    report += ["FINAL EVALUATION", "Metrics and Figures B-F use held-out Test after latent selection.", "Figure A compares final latent Train vs Test.", "Graph reconstruction means reconstruction of the 128-D graph embedding, not graph generation.", "", "Output folders:", str(FINAL_ROOT)]
    (FINAL_SUMMARY_ROOT/"FINAL_END_TO_END_REPORT.txt").write_text("\n".join(report),encoding="utf-8")



if __name__ == "__main__":
    final_only_main()
