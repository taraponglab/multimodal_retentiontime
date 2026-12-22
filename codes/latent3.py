#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
QSRR STEP 5C
============

Export FINAL Latent-256 vectors from the already-trained
multimodal Encoder-Decoder models.

IMPORTANT
---------
1. Does NOT retrain any model.
2. Does NOT recreate train/test splits.
3. Does NOT modify QSRR_Features.
4. Uses the existing final_model.pt for each Method/Seed.
5. Uses the SAME descriptor preprocessing saved by the final model.
6. Uses Original_Row_ID as the alignment key.
7. Exports train_latent.csv and test_latent.csv.
8. RT is attached from the ORIGINAL Step-3 train/test split.
9. Test RT is NEVER used as model input.
10. Resume-safe: completed Method/Seed exports are skipped after validation.

FINAL REPRESENTATION
--------------------
Descriptor 30
Morgan 2048
Graph
      ↓
Final trained Encoder
      ↓
Latent 256

QSRR models later will use:
Latent_0001 ... Latent_0256
as X
and RT as y.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore")


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(
    "/content/drive/MyDrive/QSRR_Project"
)

# Existing Step-4 feature directory
FEATURE_ROOT = PROJECT_ROOT / "QSRR_Features"

# Existing Step-3 split directory
SPLIT_ROOT = PROJECT_ROOT / "QSRR_DataSplits"

# Existing Step-5B final-model directory
FINAL_ROOT = (
    PROJECT_ROOT
    / "QSRR_Latent_Results_EndToEnd"
    / "final_model"
)

# New output directory for QSRR-ready latent datasets
LATENT_ROOT = FINAL_ROOT / "latent_vectors"

METHODS = [
    "Random",
    "Scaffold",
    "MaxMin",
]

SEEDS = [1, 2, 3, 4, 5]

LATENT_DIM = 256

DESCRIPTOR_DIM = 30
MORGAN_DIM = 2048
MODALITY_DIM = 128

GRAPH_NODE_DIM = 37
GRAPH_EDGE_DIM = 16

BATCH_SIZE = 64
NUM_WORKERS = 0

CSV_ENCODING = "utf-8-sig"

# True = overwrite existing latent CSVs after validation
# False = safely skip completed outputs
FORCE_REEXPORT = False


# =============================================================================
# 2. EXACT DESCRIPTOR DEFINITION FROM ORIGINAL MODEL
# =============================================================================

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
    f"MorganFP_{i:04d}"
    for i in range(1, MORGAN_DIM + 1)
]


# =============================================================================
# 3. BASIC UTILITIES
# =============================================================================

def print_section(title: str) -> None:
    line = "=" * 80
    print(f"\n{line}")
    print(title)
    print(line)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    tmp.replace(path)


def save_dataframe(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(path.suffix + ".tmp")

    df.to_csv(
        tmp,
        index=False,
        encoding=CSV_ENCODING,
    )

    tmp.replace(path)


def setup_drive() -> None:
    """
    Mount Google Drive only if the project directory is unavailable.
    """

    print_section("GOOGLE DRIVE")

    if PROJECT_ROOT.exists():
        print(f"[OK] Project found:")
        print(f"     {PROJECT_ROOT}")
        return

    try:
        from google.colab import drive

        print("[INFO] Mounting Google Drive...")
        drive.mount("/content/drive")

    except Exception as exc:
        raise RuntimeError(
            "Google Drive is not mounted.\n"
            "Please run:\n\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')"
        ) from exc

    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(
            f"Project directory not found:\n{PROJECT_ROOT}"
        )


def install_if_missing(
    package_name: str,
    import_name: str | None = None,
) -> None:

    import_name = import_name or package_name

    try:
        __import__(import_name)
        print(f"[OK] {package_name}")
        return

    except ImportError:
        pass

    print(f"[INSTALL] {package_name}")

    import subprocess

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            package_name,
            "-q",
        ]
    )

    print(f"[OK] Installed {package_name}")


def setup_environment() -> None:

    print_section("ENVIRONMENT")

    install_if_missing(
        "numpy",
        "numpy",
    )

    install_if_missing(
        "pandas",
        "pandas",
    )

    install_if_missing(
        "torch",
        "torch",
    )

    install_if_missing(
        "torch-geometric",
        "torch_geometric",
    )

    import numpy as np
    import pandas as pd
    import torch

    print(f"Python : {sys.version.split()[0]}")
    print(f"NumPy  : {np.__version__}")
    print(f"pandas : {pd.__version__}")
    print(f"PyTorch: {torch.__version__}")

    try:
        import torch_geometric

        print(
            f"PyG    : "
            f"{torch_geometric.__version__}"
        )

    except Exception:
        pass

    if torch.cuda.is_available():

        print("[DEVICE] CUDA")
        print(
            f"[GPU] "
            f"{torch.cuda.get_device_name(0)}"
        )
        print(
            f"[CUDA] "
            f"{torch.version.cuda}"
        )

    else:

        print("[DEVICE] CPU")
        print("[GPU] Not available")


def get_device():

    import torch

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print(
            f"[DEVICE] Using GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    else:

        device = torch.device("cpu")

        print("[DEVICE] Using CPU")

    return device


# =============================================================================
# 4. FILE DISCOVERY
# =============================================================================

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

        # Never intentionally use combined Descriptor+Morgan files
        if "combined" in path.name.lower():
            continue

        columns = set(
            read_csv_columns(path)
        )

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

        candidates.append(
            (
                score,
                str(path),
                path,
            )
        )

    if not candidates:

        raise FileNotFoundError(
            "Descriptor CSV not found.\n"
            f"Feature folder: {feature_folder}\n"
            f"Dataset: {dataset}"
        )

    candidates.sort(
        key=lambda x: (
            -x[0],
            x[1],
        )
    )

    return candidates[0][2]


def find_morgan_file(
    feature_folder: Path,
    dataset: str,
) -> Path:

    candidates = []

    required = {
        "MorganFP_0001",
        "MorganFP_2048",
    }

    for path in feature_folder.rglob("*.csv"):

        if "combined" in path.name.lower():
            continue

        columns = set(
            read_csv_columns(path)
        )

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

        candidates.append(
            (
                score,
                str(path),
                path,
            )
        )

    if not candidates:

        raise FileNotFoundError(
            "Morgan CSV not found.\n"
            f"Feature folder: {feature_folder}\n"
            f"Dataset: {dataset}"
        )

    candidates.sort(
        key=lambda x: (
            -x[0],
            x[1],
        )
    )

    return candidates[0][2]


def find_graph_file(
    feature_folder: Path,
    dataset: str,
) -> Path:

    exact_name = (
        f"{dataset.lower()}_graphs.pt"
    )

    exact = [
        p
        for p in feature_folder.rglob("*.pt")
        if p.name.lower() == exact_name
    ]

    if exact:
        return exact[0]

    candidates = [
        p
        for p in feature_folder.rglob("*.pt")
        if dataset.lower() in p.name.lower()
        and "graph" in p.name.lower()
    ]

    if not candidates:

        raise FileNotFoundError(
            "Graph file not found.\n"
            f"Feature folder: {feature_folder}\n"
            f"Dataset: {dataset}"
        )

    candidates.sort(
        key=lambda p: str(p)
    )

    return candidates[0]


def discover_feature_files(
    method: str,
    seed: int,
) -> Dict[str, Path]:

    folder = (
        FEATURE_ROOT
        / method
        / f"seed_{seed}"
    )

    if not folder.exists():

        raise FileNotFoundError(
            f"Feature folder not found:\n{folder}"
        )

    return {

        "train_descriptor":
            find_descriptor_file(
                folder,
                "train",
            ),

        "test_descriptor":
            find_descriptor_file(
                folder,
                "test",
            ),

        "train_morgan":
            find_morgan_file(
                folder,
                "train",
            ),

        "test_morgan":
            find_morgan_file(
                folder,
                "test",
            ),

        "train_graph":
            find_graph_file(
                folder,
                "train",
            ),

        "test_graph":
            find_graph_file(
                folder,
                "test",
            ),
    }


# =============================================================================
# 5. CSV / GRAPH LOADING
# =============================================================================

def load_csv(path: Path):

    import pandas as pd

    df = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
    )

    if "Original_Row_ID" not in df.columns:

        raise ValueError(
            f"Original_Row_ID missing:\n{path}"
        )

    ids = pd.to_numeric(
        df["Original_Row_ID"],
        errors="coerce",
    )

    if ids.isna().any():

        raise ValueError(
            f"Invalid Original_Row_ID:\n{path}"
        )

    df["Original_Row_ID"] = (
        ids.astype("int64")
    )

    if df["Original_Row_ID"].duplicated().any():

        raise ValueError(
            f"Duplicate Original_Row_ID:\n{path}"
        )

    return df


def load_graphs(path: Path):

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

            if (
                key in data
                and isinstance(
                    data[key],
                    (list, tuple),
                )
            ):

                data = data[key]
                break

    if not isinstance(
        data,
        (list, tuple),
    ):

        raise ValueError(
            f"Expected list/tuple of graphs:\n"
            f"{path}\n"
            f"Got: {type(data)}"
        )

    return list(data)


def graph_row_id(graph) -> int:

    # First try direct metadata
    for attr in [
        "original_row_id",
        "Original_Row_ID",
        "original_row_ID",
    ]:

        if hasattr(graph, attr):

            value = getattr(
                graph,
                attr,
            )

            try:
                return int(value)
            except Exception:
                pass

    # Then try graph_id
    graph_id = getattr(
        graph,
        "graph_id",
        None,
    )

    if graph_id is not None:

        import re

        text = str(graph_id)

        patterns = [
            r"row[_-]?(\d+)$",
            r"_(\d+)$",
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                text,
                re.IGNORECASE,
            )

            if match:

                return int(
                    match.group(1)
                )

    raise ValueError(
        "Could not determine "
        "Original_Row_ID from graph."
    )


def make_graph_map(graphs, path: Path):

    mapping = {}

    for i, graph in enumerate(graphs):

        rid = graph_row_id(graph)

        if rid in mapping:

            raise ValueError(
                f"Duplicate graph "
                f"Original_Row_ID={rid}\n"
                f"{path}"
            )

        if graph.x is None:
            raise ValueError(
                f"Graph {i} has no x:\n{path}"
            )

        if graph.edge_index is None:
            raise ValueError(
                f"Graph {i} has no edge_index:\n{path}"
            )

        if graph.edge_attr is None:
            raise ValueError(
                f"Graph {i} has no edge_attr:\n{path}"
            )

        if (
            graph.x.ndim != 2
            or graph.x.shape[1]
            != GRAPH_NODE_DIM
        ):

            raise ValueError(
                f"Graph {i} x shape="
                f"{tuple(graph.x.shape)}; "
                f"expected second dimension "
                f"{GRAPH_NODE_DIM}"
            )

        if (
            graph.edge_attr.ndim != 2
            or graph.edge_attr.shape[1]
            != GRAPH_EDGE_DIM
        ):

            raise ValueError(
                f"Graph {i} edge_attr shape="
                f"{tuple(graph.edge_attr.shape)}; "
                f"expected second dimension "
                f"{GRAPH_EDGE_DIM}"
            )

        mapping[rid] = graph

    return mapping


# =============================================================================
# 6. ORIGINAL STEP-3 TRAIN / TEST DATA
# =============================================================================

def find_split_csv(
    method: str,
    seed: int,
    dataset: str,
) -> Path:

    folder = (
        SPLIT_ROOT
        / method
        / f"seed_{seed}"
    )

    candidates = [
        folder / f"{dataset}.csv",
    ]

    if dataset == "train":
        candidates += [
            folder / "train.csv",
        ]

    if dataset == "test":
        candidates += [
            folder / "test.csv",
        ]

    for path in candidates:

        if path.exists():
            return path

    # fallback
    matches = list(
        folder.glob(
            f"{dataset}*.csv"
        )
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find {dataset}.csv\n"
        f"Expected folder:\n{folder}"
    )


def load_original_split(
    method: str,
    seed: int,
    dataset: str,
):

    import pandas as pd
    import numpy as np

    path = find_split_csv(
        method,
        seed,
        dataset,
    )

    df = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
    )

    if "Original_Row_ID" not in df.columns:

        raise ValueError(
            f"Original_Row_ID missing from:\n{path}"
        )

    df["Original_Row_ID"] = pd.to_numeric(
        df["Original_Row_ID"],
        errors="coerce",
    )

    if df["Original_Row_ID"].isna().any():

        raise ValueError(
            f"Invalid Original_Row_ID in:\n{path}"
        )

    df["Original_Row_ID"] = (
        df["Original_Row_ID"]
        .astype("int64")
    )

    if df["Original_Row_ID"].duplicated().any():

        raise ValueError(
            f"Duplicate Original_Row_ID in:\n{path}"
        )

    # RT column detection
    rt_candidates = [
        "rt",
        "RT",
        "rt (Seconds)",
        "RT (Seconds)",
    ]

    rt_col = None

    for col in rt_candidates:

        if col in df.columns:

            rt_col = col
            break

    if rt_col is None:

        raise ValueError(
            f"RT column not found in:\n{path}\n"
            f"Available columns:\n"
            f"{list(df.columns)}"
        )

    df["RT_for_QSRR"] = pd.to_numeric(
        df[rt_col],
        errors="coerce",
    )

    if df["RT_for_QSRR"].isna().any():

        raise ValueError(
            f"Missing/non-numeric RT in:\n{path}"
        )

    if not np.isfinite(
        df["RT_for_QSRR"].to_numpy()
    ).all():

        raise ValueError(
            f"Non-finite RT in:\n{path}"
        )

    return df[
        [
            "Original_Row_ID",
            "RT_for_QSRR",
        ]
    ].copy()


# =============================================================================
# 7. LOAD SAVED FINAL DESCRIPTOR PREPROCESSING
# =============================================================================

def load_final_descriptor_preprocessing(
    method: str,
    seed: int,
):

    path = (
        FINAL_ROOT
        / "checkpoints"
        / method
        / f"seed_{seed}"
        / "descriptor_preprocessing.json"
    )

    # The final script saves preprocessing inside
    # final_model/Method/seed_n/
    alternative_path = (
        FINAL_ROOT
        / method
        / f"seed_{seed}"
        / "descriptor_preprocessing.json"
    )

    if path.exists():

        chosen = path

    elif alternative_path.exists():

        chosen = alternative_path

    else:

        raise FileNotFoundError(
            "Final descriptor preprocessing file "
            "not found.\n"
            "Checked:\n"
            f"{path}\n"
            f"{alternative_path}"
        )

    with chosen.open(
        "r",
        encoding="utf-8",
    ) as f:

        info = json.load(f)

    required = [
        "mean",
        "scale",
        "training_medians",
    ]

    missing = [
        key
        for key in required
        if key not in info
    ]

    if missing:

        raise ValueError(
            f"Missing preprocessing keys "
            f"{missing} in:\n{chosen}"
        )

    print(
        f"[PREPROCESSING] {chosen}"
    )

    return info


def prepare_descriptors(
    descriptor_df,
    row_ids,
    preprocessing_info,
):

    import numpy as np
    import pandas as pd

    raw = (
        descriptor_df
        .set_index("Original_Row_ID")
        .loc[
            row_ids,
            DESCRIPTOR_COLUMNS,
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
    )

    medians = pd.Series(
        preprocessing_info[
            "training_medians"
        ]
    )

    means = np.asarray(
        preprocessing_info["mean"],
        dtype=np.float64,
    )

    scales = np.asarray(
        preprocessing_info["scale"],
        dtype=np.float64,
    )

    if len(medians) != DESCRIPTOR_DIM:
        raise ValueError(
            "Training median count does not equal 30."
        )

    if len(means) != DESCRIPTOR_DIM:
        raise ValueError(
            "Scaler mean count does not equal 30."
        )

    if len(scales) != DESCRIPTOR_DIM:
        raise ValueError(
            "Scaler scale count does not equal 30."
        )

    filled = raw.fillna(
        medians
    )

    values = (
        filled
        .to_numpy(dtype=np.float64)
    )

    scaled = (
        (values - means)
        / scales
    )

    if not np.isfinite(scaled).all():

        raise ValueError(
            "Non-finite descriptor values "
            "after final preprocessing."
        )

    return scaled.astype(
        "float32"
    )


# =============================================================================
# 8. EXACT MODEL ARCHITECTURE FROM latent2.py
# =============================================================================

def build_model(
    latent_dim: int = 256,
):

    import torch
    import torch.nn as nn

    from torch_geometric.nn import (
        GINEConv,
        global_mean_pool,
    )

    class DescriptorEncoder(
        nn.Module
    ):

        def __init__(self):

            super().__init__()

            self.net = nn.Sequential(

                nn.Linear(
                    DESCRIPTOR_DIM,
                    128,
                ),

                nn.ReLU(),

                nn.Linear(
                    128,
                    MODALITY_DIM,
                ),
            )

        def forward(self, x):

            return self.net(x)


    class MorganEncoder(
        nn.Module
    ):

        def __init__(self):

            super().__init__()

            self.net = nn.Sequential(

                nn.Linear(
                    MORGAN_DIM,
                    256,
                ),

                nn.ReLU(),

                nn.Linear(
                    256,
                    MODALITY_DIM,
                ),
            )

        def forward(self, x):

            return self.net(x)


    class GraphEncoder(
        nn.Module
    ):

        def __init__(self):

            super().__init__()

            node_mlp_1 = nn.Sequential(

                nn.Linear(
                    GRAPH_NODE_DIM,
                    128,
                ),

                nn.ReLU(),

                nn.Linear(
                    128,
                    128,
                ),
            )

            node_mlp_2 = nn.Sequential(

                nn.Linear(
                    128,
                    128,
                ),

                nn.ReLU(),

                nn.Linear(
                    128,
                    128,
                ),
            )

            self.conv1 = GINEConv(
                nn=node_mlp_1,
                edge_dim=GRAPH_EDGE_DIM,
            )

            self.conv2 = GINEConv(
                nn=node_mlp_2,
                edge_dim=GRAPH_EDGE_DIM,
            )

            self.norm1 = nn.BatchNorm1d(
                128
            )

            self.norm2 = nn.BatchNorm1d(
                128
            )

        def forward(self, data):

            x = data.x.float()

            edge_index = data.edge_index

            edge_attr = (
                data.edge_attr.float()
            )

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

            x = global_mean_pool(
                x,
                batch,
            )

            return x


    class MultimodalAutoencoder(
        nn.Module
    ):

        def __init__(
            self,
            latent_size,
        ):

            super().__init__()

            self.descriptor_encoder = (
                DescriptorEncoder()
            )

            self.morgan_encoder = (
                MorganEncoder()
            )

            self.graph_encoder = (
                GraphEncoder()
            )

            self.fusion = nn.Linear(
                MODALITY_DIM * 3,
                latent_size,
            )

            self.decoder_shared = (
                nn.Sequential(
                    nn.Linear(
                        latent_size,
                        384,
                    ),
                    nn.ReLU(),
                )
            )

            self.descriptor_decoder = (
                nn.Sequential(
                    nn.Linear(
                        128,
                        128,
                    ),
                    nn.ReLU(),
                    nn.Linear(
                        128,
                        DESCRIPTOR_DIM,
                    ),
                )
            )

            self.morgan_decoder = (
                nn.Sequential(
                    nn.Linear(
                        128,
                        256,
                    ),
                    nn.ReLU(),
                    nn.Linear(
                        256,
                        MORGAN_DIM,
                    ),
                )
            )

            self.graph_decoder = (
                nn.Sequential(
                    nn.Linear(
                        128,
                        128,
                    ),
                    nn.ReLU(),
                    nn.Linear(
                        128,
                        MODALITY_DIM,
                    ),
                )
            )

        def encode(
            self,
            descriptor,
            morgan,
            graphs,
        ):

            z_descriptor = (
                self.descriptor_encoder(
                    descriptor
                )
            )

            z_morgan = (
                self.morgan_encoder(
                    morgan
                )
            )

            z_graph = (
                self.graph_encoder(
                    graphs
                )
            )

            combined = torch.cat(
                [
                    z_descriptor,
                    z_morgan,
                    z_graph,
                ],
                dim=1,
            )

            latent = self.fusion(
                combined
            )

            return latent


        def forward(
            self,
            descriptor,
            morgan,
            graphs,
        ):

            latent = self.encode(
                descriptor,
                morgan,
                graphs,
            )

            return latent


    return MultimodalAutoencoder(
        latent_dim
    )


# =============================================================================
# 9. BUILD DATALOADER
# =============================================================================

class LatentDataset:

    def __init__(
        self,
        row_ids,
        descriptor_values,
        morgan_map,
        graph_map,
    ):

        self.row_ids = [
            int(x)
            for x in row_ids
        ]

        self.descriptor_values = (
            descriptor_values
        )

        self.morgan_map = (
            morgan_map
        )

        self.graph_map = (
            graph_map
        )

    def __len__(self):

        return len(
            self.row_ids
        )

    def __getitem__(
        self,
        index,
    ):

        import torch

        row_id = (
            self.row_ids[index]
        )

        descriptor = torch.tensor(
            self.descriptor_values[
                index
            ],
            dtype=torch.float32,
        )

        morgan = torch.tensor(
            self.morgan_map.loc[
                row_id,
                MORGAN_COLUMNS,
            ].to_numpy(
                dtype="float32"
            ),
            dtype=torch.float32,
        )

        graph = (
            self.graph_map[row_id]
        )

        return {
            "row_id": row_id,
            "descriptor": descriptor,
            "morgan": morgan,
            "graph": graph,
        }


def latent_collate(batch):

    import torch

    from torch_geometric.data import (
        Batch,
    )

    descriptors = torch.stack(
        [
            item["descriptor"]
            for item in batch
        ]
    )

    morgans = torch.stack(
        [
            item["morgan"]
            for item in batch
        ]
    )

    graphs = Batch.from_data_list(
        [
            item["graph"]
            for item in batch
        ]
    )

    row_ids = [
        int(item["row_id"])
        for item in batch
    ]

    return {
        "descriptor": descriptors,
        "morgan": morgans,
        "graphs": graphs,
        "row_ids": row_ids,
    }


# =============================================================================
# 10. CHECK EXISTING OUTPUT
# =============================================================================

def output_paths(
    method: str,
    seed: int,
):

    out_dir = (
        LATENT_ROOT
        / method
        / f"seed_{seed}"
    )

    return (
        out_dir,
        out_dir / "train_latent.csv",
        out_dir / "test_latent.csv",
    )


def validate_existing_latent(
    path: Path,
    expected_ids,
):

    import pandas as pd
    import numpy as np

    if not path.exists():
        return False

    try:

        df = pd.read_csv(
            path,
            encoding=CSV_ENCODING,
        )

        expected_columns = (
            ["Original_Row_ID"]
            + [
                f"Latent_{i:04d}"
                for i in range(
                    1,
                    LATENT_DIM + 1,
                )
            ]
            + ["RT"]
        )

        if list(df.columns) != expected_columns:
            return False

        ids = pd.to_numeric(
            df["Original_Row_ID"],
            errors="coerce",
        )

        if ids.isna().any():
            return False

        ids = ids.astype("int64")

        if ids.duplicated().any():
            return False

        if set(ids.tolist()) != set(
            expected_ids
        ):
            return False

        latent_values = (
            df[
                [
                    f"Latent_{i:04d}"
                    for i in range(
                        1,
                        LATENT_DIM + 1,
                    )
                ]
            ]
            .to_numpy(
                dtype=float
            )
        )

        if latent_values.shape[1] != 256:
            return False

        if not np.isfinite(
            latent_values
        ).all():
            return False

        rt_values = pd.to_numeric(
            df["RT"],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        if not np.isfinite(
            rt_values
        ).all():
            return False

        return True

    except Exception:

        return False


# =============================================================================
# 11. EXPORT LATENT FOR ONE METHOD / SEED
# =============================================================================

def export_one_split(
    method: str,
    seed: int,
    device,
):

    import numpy as np
    import pandas as pd
    import torch

    from torch.utils.data import DataLoader

    print_section(
        f"EXPORT {method} / seed_{seed}"
    )

    (
        out_dir,
        train_out,
        test_out,
    ) = output_paths(
        method,
        seed,
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Existing final checkpoint
    # -------------------------------------------------------------------------

    checkpoint_path = (
        FINAL_ROOT
        / "checkpoints"
        / method
        / f"seed_{seed}"
        / "final_model.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Final model not found:\n"
            f"{checkpoint_path}"
        )

    print(
        f"[MODEL] {checkpoint_path}"
    )

    # -------------------------------------------------------------------------
    # Existing preprocessing
    # -------------------------------------------------------------------------

    preprocessing = (
        load_final_descriptor_preprocessing(
            method,
            seed,
        )
    )

    # -------------------------------------------------------------------------
    # Existing Step-4 feature files
    # -------------------------------------------------------------------------

    feature_files = (
        discover_feature_files(
            method,
            seed,
        )
    )

    for key, path in feature_files.items():

        print(
            f"[FEATURE] "
            f"{key:18s}: {path.name}"
        )

    train_desc = load_csv(
        feature_files[
            "train_descriptor"
        ]
    )

    test_desc = load_csv(
        feature_files[
            "test_descriptor"
        ]
    )

    train_morgan = load_csv(
        feature_files[
            "train_morgan"
        ]
    )

    test_morgan = load_csv(
        feature_files[
            "test_morgan"
        ]
    )

    # -------------------------------------------------------------------------
    # Graphs
    # -------------------------------------------------------------------------

    train_graphs = load_graphs(
        feature_files[
            "train_graph"
        ]
    )

    test_graphs = load_graphs(
        feature_files[
            "test_graph"
        ]
    )

    train_graph_map = make_graph_map(
        train_graphs,
        feature_files[
            "train_graph"
        ],
    )

    test_graph_map = make_graph_map(
        test_graphs,
        feature_files[
            "test_graph"
        ],
    )

    # -------------------------------------------------------------------------
    # Alignment validation
    # -------------------------------------------------------------------------

    train_desc_ids = set(
        train_desc[
            "Original_Row_ID"
        ]
    )

    train_morgan_ids = set(
        train_morgan[
            "Original_Row_ID"
        ]
    )

    train_graph_ids = set(
        train_graph_map.keys()
    )

    test_desc_ids = set(
        test_desc[
            "Original_Row_ID"
        ]
    )

    test_morgan_ids = set(
        test_morgan[
            "Original_Row_ID"
        ]
    )

    test_graph_ids = set(
        test_graph_map.keys()
    )

    if not (
        train_desc_ids
        == train_morgan_ids
        == train_graph_ids
    ):

        raise ValueError(
            "TRAIN Descriptor/Morgan/Graph "
            "Original_Row_ID are not aligned."
        )

    if not (
        test_desc_ids
        == test_morgan_ids
        == test_graph_ids
    ):

        raise ValueError(
            "TEST Descriptor/Morgan/Graph "
            "Original_Row_ID are not aligned."
        )

    if (
        train_desc_ids
        & test_desc_ids
    ):

        raise ValueError(
            "Train/Test Original_Row_ID overlap."
        )

    # -------------------------------------------------------------------------
    # Original Step-3 split files for RT
    # -------------------------------------------------------------------------

    train_split = load_original_split(
        method,
        seed,
        "train",
    )

    test_split = load_original_split(
        method,
        seed,
        "test",
    )

    if set(
        train_split[
            "Original_Row_ID"
        ]
    ) != train_desc_ids:

        raise ValueError(
            "Step-3 TRAIN IDs do not match "
            "Step-4 TRAIN feature IDs."
        )

    if set(
        test_split[
            "Original_Row_ID"
        ]
    ) != test_desc_ids:

        raise ValueError(
            "Step-3 TEST IDs do not match "
            "Step-4 TEST feature IDs."
        )

    print(
        f"[ALIGNMENT] "
        f"Train={len(train_desc_ids):,} | "
        f"Test={len(test_desc_ids):,} | "
        f"Train/Test overlap=0"
    )

    # -------------------------------------------------------------------------
    # Prepare descriptors using EXACT saved final preprocessing
    # -------------------------------------------------------------------------

    train_ids = sorted(
        train_desc_ids
    )

    test_ids = sorted(
        test_desc_ids
    )

    train_desc_scaled = (
        prepare_descriptors(
            train_desc,
            train_ids,
            preprocessing,
        )
    )

    test_desc_scaled = (
        prepare_descriptors(
            test_desc,
            test_ids,
            preprocessing,
        )
    )

    # -------------------------------------------------------------------------
    # Morgan maps
    # -------------------------------------------------------------------------

    train_morgan_map = (
        train_morgan
        .set_index(
            "Original_Row_ID"
        )
    )

    test_morgan_map = (
        test_morgan
        .set_index(
            "Original_Row_ID"
        )
    )

    # Verify Morgan values
    train_morgan_values = (
        train_morgan_map.loc[
            train_ids,
            MORGAN_COLUMNS,
        ]
        .to_numpy(
            dtype=float
        )
    )

    test_morgan_values = (
        test_morgan_map.loc[
            test_ids,
            MORGAN_COLUMNS,
        ]
        .to_numpy(
            dtype=float
        )
    )

    if not np.isfinite(
        train_morgan_values
    ).all():

        raise ValueError(
            "Non-finite TRAIN Morgan values."
        )

    if not np.isfinite(
        test_morgan_values
    ).all():

        raise ValueError(
            "Non-finite TEST Morgan values."
        )

    unique_train = set(
        np.unique(
            train_morgan_values
        ).tolist()
    )

    unique_test = set(
        np.unique(
            test_morgan_values
        ).tolist()
    )

    if not unique_train.issubset(
        {0.0, 1.0}
    ):

        raise ValueError(
            "TRAIN Morgan fingerprint "
            "is not binary 0/1."
        )

    if not unique_test.issubset(
        {0.0, 1.0}
    ):

        raise ValueError(
            "TEST Morgan fingerprint "
            "is not binary 0/1."
        )

    # -------------------------------------------------------------------------
    # Existing output resume check
    # -------------------------------------------------------------------------

    if not FORCE_REEXPORT:

        train_ok = validate_existing_latent(
            train_out,
            train_ids,
        )

        test_ok = validate_existing_latent(
            test_out,
            test_ids,
        )

        if train_ok and test_ok:

            print(
                "[SKIP] Existing latent CSVs "
                "are valid."
            )

            return {
                "method": method,
                "seed": seed,
                "status": "SKIPPED_EXISTING",
                "train_rows": len(train_ids),
                "test_rows": len(test_ids),
                "train_path": str(
                    train_out
                ),
                "test_path": str(
                    test_out
                ),
            }

    # -------------------------------------------------------------------------
    # Dataset / DataLoader
    # -------------------------------------------------------------------------

    train_dataset = LatentDataset(
        train_ids,
        train_desc_scaled,
        train_morgan_map,
        train_graph_map,
    )

    test_dataset = LatentDataset(
        test_ids,
        test_desc_scaled,
        test_morgan_map,
        test_graph_map,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=latent_collate,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=latent_collate,
    )

    # -------------------------------------------------------------------------
    # Build exact final model architecture
    # -------------------------------------------------------------------------

    model = build_model(
        LATENT_DIM
    ).to(device)

    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        state
    )

    model.eval()

    print(
        "[MODEL] Final model loaded successfully."
    )

    # -------------------------------------------------------------------------
    # Latent export function
    # -------------------------------------------------------------------------

    def generate_latent(
        loader,
        total_rows,
        split_name,
    ):

        records = []

        processed = 0

        start_time = time.time()

        with torch.no_grad():

            for batch in loader:

                descriptors = (
                    batch[
                        "descriptor"
                    ].to(
                        device,
                        non_blocking=True,
                    )
                )

                morgans = (
                    batch[
                        "morgan"
                    ].to(
                        device,
                        non_blocking=True,
                    )
                )

                graphs = (
                    batch[
                        "graphs"
                    ].to(device)
                )

                latent = model(
                    descriptors,
                    morgans,
                    graphs,
                )

                latent = (
                    latent
                    .detach()
                    .cpu()
                    .numpy()
                )

                if latent.ndim != 2:

                    raise ValueError(
                        f"{method}/seed_{seed}/"
                        f"{split_name}: latent "
                        f"has shape {latent.shape}"
                    )

                if latent.shape[1] != LATENT_DIM:

                    raise ValueError(
                        f"{method}/seed_{seed}/"
                        f"{split_name}: expected "
                        f"{LATENT_DIM} latent dimensions, "
                        f"got {latent.shape[1]}"
                    )

                if not np.isfinite(
                    latent
                ).all():

                    raise ValueError(
                        f"{method}/seed_{seed}/"
                        f"{split_name}: "
                        "non-finite latent values."
                    )

                for row_id, vector in zip(
                    batch["row_ids"],
                    latent,
                ):

                    record = {
                        "Original_Row_ID":
                            int(row_id)
                    }

                    for j, value in enumerate(
                        vector,
                        start=1,
                    ):

                        record[
                            f"Latent_{j:04d}"
                        ] = float(value)

                    records.append(
                        record
                    )

                processed += len(
                    batch["row_ids"]
                )

                if (
                    processed == total_rows
                    or processed % 5000 == 0
                ):

                    percent = (
                        processed
                        / total_rows
                        * 100.0
                    )

                    elapsed = (
                        time.time()
                        - start_time
                    )

                    print(
                        f"[{split_name}] "
                        f"{processed:,}/"
                        f"{total_rows:,} "
                        f"({percent:6.2f}%) "
                        f"| {elapsed/60:.2f} min"
                    )

        df = pd.DataFrame(
            records
        )

        # ---------------------------------------------------------------------
        # Add RT AFTER latent generation
        # ---------------------------------------------------------------------

        if split_name == "Train":

            rt_table = train_split

        else:

            rt_table = test_split

        df = df.merge(
            rt_table,
            on="Original_Row_ID",
            how="left",
            validate="one_to_one",
        )

        df.rename(
            columns={
                "RT_for_QSRR": "RT"
            },
            inplace=True,
        )

        expected_columns = (
            ["Original_Row_ID"]
            + [
                f"Latent_{i:04d}"
                for i in range(
                    1,
                    LATENT_DIM + 1,
                )
            ]
            + ["RT"]
        )

        df = df[
            expected_columns
        ]

        # ---------------------------------------------------------------------
        # Final validation
        # ---------------------------------------------------------------------

        if len(df) != total_rows:

            raise ValueError(
                f"{split_name}: expected "
                f"{total_rows:,} rows but got "
                f"{len(df):,}"
            )

        if df[
            "Original_Row_ID"
        ].duplicated().any():

            raise ValueError(
                f"{split_name}: duplicate "
                "Original_Row_ID."
            )

        latent_values = (
            df[
                [
                    f"Latent_{i:04d}"
                    for i in range(
                        1,
                        LATENT_DIM + 1,
                    )
                ]
            ]
            .to_numpy(
                dtype=float
            )
        )

        if latent_values.shape != (
            total_rows,
            LATENT_DIM,
        ):

            raise ValueError(
                f"{split_name}: wrong latent "
                f"matrix shape "
                f"{latent_values.shape}"
            )

        if not np.isfinite(
            latent_values
        ).all():

            raise ValueError(
                f"{split_name}: latent contains "
                "NaN or Inf."
            )

        rt_values = df[
            "RT"
        ].to_numpy(
            dtype=float
        )

        if not np.isfinite(
            rt_values
        ).all():

            raise ValueError(
                f"{split_name}: RT contains "
                "NaN or Inf."
            )

        return df

    # -------------------------------------------------------------------------
    # Generate TRAIN latent
    # -------------------------------------------------------------------------

    print(
        "\n[EXPORT] TRAIN latent 256..."
    )

    train_latent = generate_latent(
        train_loader,
        len(train_dataset),
        "Train",
    )

    # Save immediately
    save_dataframe(
        train_latent,
        train_out,
    )

    print(
        f"[SAVED] {train_out}"
    )

    # -------------------------------------------------------------------------
    # Generate TEST latent
    # -------------------------------------------------------------------------

    print(
        "\n[EXPORT] TEST latent 256..."
    )

    test_latent = generate_latent(
        test_loader,
        len(test_dataset),
        "Test",
    )

    # Save immediately
    save_dataframe(
        test_latent,
        test_out,
    )

    print(
        f"[SAVED] {test_out}"
    )

    # -------------------------------------------------------------------------
    # Final output validation
    # -------------------------------------------------------------------------

    if not validate_existing_latent(
        train_out,
        train_ids,
    ):

        raise RuntimeError(
            "Saved TRAIN latent file failed "
            "final validation."
        )

    if not validate_existing_latent(
        test_out,
        test_ids,
    ):

        raise RuntimeError(
            "Saved TEST latent file failed "
            "final validation."
        )

    # -------------------------------------------------------------------------
    # Manifest
    # -------------------------------------------------------------------------

    metadata = {

        "method": method,

        "seed": int(seed),

        "latent_dimension":
            LATENT_DIM,

        "train_rows":
            len(train_latent),

        "test_rows":
            len(test_latent),

        "train_file":
            str(train_out),

        "test_file":
            str(test_out),

        "source_model":
            str(checkpoint_path),

        "representation":
            "Multimodal Descriptor + Morgan + Graph Encoder",

        "descriptor_dimension":
            DESCRIPTOR_DIM,

        "morgan_dimension":
            MORGAN_DIM,

        "graph_node_dimension":
            GRAPH_NODE_DIM,

        "graph_edge_dimension":
            GRAPH_EDGE_DIM,

        "rt_source":
            "Original Step-3 train/test split",

        "alignment_key":
            "Original_Row_ID",

        "model_training":
            "NOT PERFORMED",

        "split_creation":
            "NOT PERFORMED",

        "step4_modification":
            "NONE",

        "status":
            "COMPLETED",
    }

    save_json(
        out_dir / "latent_export_manifest.json",
        metadata,
    )

    print(
        "\n[COMPLETE] "
        f"{method}/seed_{seed}"
    )

    print(
        f"  Train : {len(train_latent):,}"
    )

    print(
        f"  Test  : {len(test_latent):,}"
    )

    print(
        f"  Latent: {LATENT_DIM}"
    )

    del model
    del train_dataset
    del test_dataset
    del train_loader
    del test_loader

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return {
        "method": method,
        "seed": seed,
        "status": "COMPLETED",
        "train_rows": len(train_latent),
        "test_rows": len(test_latent),
        "train_path": str(train_out),
        "test_path": str(test_out),
    }


# =============================================================================
# 12. MAIN
# =============================================================================

def main():

    import pandas as pd
    import torch

    print_section(
        "QSRR STEP 5C — EXPORT FINAL LATENT 256"
    )

    print(
        "This script exports latent vectors "
        "from EXISTING final_model.pt files."
    )

    print(
        "NO model retraining."
    )

    print(
        "NO split recreation."
    )

    print(
        "NO Step-4 modification."
    )

    setup_environment()

    setup_drive()

    LATENT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    # -------------------------------------------------------------------------
    # Check required roots
    # -------------------------------------------------------------------------

    required_roots = [
        FEATURE_ROOT,
        SPLIT_ROOT,
        FINAL_ROOT,
    ]

    for root in required_roots:

        if not root.exists():

            raise FileNotFoundError(
                f"Required directory missing:\n{root}"
            )

    # -------------------------------------------------------------------------
    # Export 15 Method × Seed models
    # -------------------------------------------------------------------------

    results = []

    total = (
        len(METHODS)
        * len(SEEDS)
    )

    completed = 0

    start_all = time.time()

    for method in METHODS:

        for seed in SEEDS:

            completed += 1

            print(
                "\n"
                + "#" * 80
            )

            print(
                f"PROGRESS "
                f"{completed}/{total}"
            )

            print(
                f"{method} / seed_{seed}"
            )

            print(
                "#" * 80
            )

            try:

                result = export_one_split(
                    method,
                    seed,
                    device,
                )

                results.append(
                    result
                )

            except Exception as exc:

                print(
                    "\n[ERROR]"
                )

                print(
                    f"{method}/seed_{seed}"
                )

                print(
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )

                # Stop immediately.
                # We do NOT continue silently because
                # a latent alignment error must not be hidden.
                raise

    # -------------------------------------------------------------------------
    # Overall summary
    # -------------------------------------------------------------------------

    summary_df = pd.DataFrame(
        results
    )

    summary_path = (
        LATENT_ROOT
        / "latent_export_summary.csv"
    )

    save_dataframe(
        summary_df,
        summary_path,
    )

    total_minutes = (
        time.time()
        - start_all
    ) / 60.0

    save_json(
        LATENT_ROOT
        / "STEP_5C_COMPLETE.json",
        {
            "status": "COMPLETED",
            "latent_dimension":
                LATENT_DIM,
            "methods":
                METHODS,
            "seeds":
                SEEDS,
            "total_method_seed_runs":
                total,
            "summary":
                str(summary_path),
            "output_root":
                str(LATENT_ROOT),
            "elapsed_minutes":
                total_minutes,
        },
    )

    print_section(
        "STEP 5C COMPLETE"
    )

    print(
        f"Completed Method/Seed : "
        f"{len(results)}/{total}"
    )

    print(
        f"Latent dimension      : "
        f"{LATENT_DIM}"
    )

    print(
        f"Output directory      : "
        f"{LATENT_ROOT}"
    )

    print(
        f"Summary                : "
        f"{summary_path}"
    )

    print(
        f"Total time             : "
        f"{total_minutes:.2f} minutes"
    )

    print(
        "\nNEXT STEP:"
    )

    print(
        "Use train_latent.csv / test_latent.csv "
        "for QSRR Feature Processing."
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    main()