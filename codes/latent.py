# ============================================================
# STEP 5A - MULTIMODAL ENCODER / DECODER
# LATENT DIMENSION SCREENING
# QSRR PROJECT | RP-HPLC / C18
# ============================================================
#
# 45 screening experiments:
#   3 split methods x 5 seeds x 3 latent dimensions
#   Methods: Random, Scaffold, MaxMin
#   Seeds: 1-5
#   Latent dimensions: 64, 128, 256
#
# Selection hierarchy:
#   Seed 1 = Random + Scaffold + MaxMin
#   Seed 2 = Random + Scaffold + MaxMin
#   ...
#   Seed 5 = Random + Scaffold + MaxMin
#   Overall = Seed 1-5 combined
#
# IMPORTANT:
# - Step-4 feature files are READ ONLY.
# - Test files are NEVER loaded.
# - Validation comes only from original TRAIN.
# - RT is metadata only and never an encoder input.
# - No feature selection, PCA, correlation filtering, or cleaning.
# - Descriptor imputation/scaling use TRAINING-subset statistics only.
# - Morgan remains binary and unscaled.
# - Graph reconstruction means reconstruction of the 128-D graph
#   encoder embedding, not generation of a molecular graph.
# - Each completed experiment is saved immediately.
# - Old screening results are not overwritten: V2 output is used.
# ============================================================

import sys
import subprocess
import importlib
import os
import json
import time
import random
import traceback
import warnings
import gc
from pathlib import Path
from datetime import datetime

# ------------------------------------------------------------
# 0. Install missing packages
# ------------------------------------------------------------
def install_if_missing(import_name, pip_name=None):
    if pip_name is None:
        pip_name = import_name
    try:
        importlib.import_module(import_name)
    except ImportError:
        print(f"[INSTALL] {pip_name}")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", pip_name
        ])

install_if_missing("numpy", "numpy")
install_if_missing("pandas", "pandas")
install_if_missing("sklearn", "scikit-learn")
install_if_missing("matplotlib", "matplotlib")
install_if_missing("torch", "torch")
install_if_missing("torch_geometric", "torch-geometric")
install_if_missing("rdkit", "rdkit")

# ------------------------------------------------------------
# 1. Imports
# ------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split

from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 2. Environment
# ------------------------------------------------------------
print("\n" + "=" * 80)
print("ENVIRONMENT")
print("=" * 80)
print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("PyTorch:", torch.__version__)
try:
    import sklearn
    print("Scikit-learn:", sklearn.__version__)
except Exception:
    pass
try:
    import rdkit
    print("RDKit:", rdkit.__version__)
except Exception:
    pass
try:
    import torch_geometric
    print("PyG:", torch_geometric.__version__)
except Exception:
    pass
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("=" * 80)

# ------------------------------------------------------------
# 3. Google Drive
# ------------------------------------------------------------
try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    else:
        print("[OK] Google Drive already mounted.")
except Exception:
    print("[INFO] Not running in Google Colab; Drive mount skipped.")

# ------------------------------------------------------------
# 4. Paths
# ------------------------------------------------------------
PROJECT_DIR = Path("/content/drive/MyDrive/QSRR_Project")
FEATURE_DIR = PROJECT_DIR / "QSRR_Features"
OUTPUT_DIR = PROJECT_DIR / "QSRR_Latent_Results" / "LatentDimensionScreening_v2"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
EXPERIMENT_RESULTS_DIR = OUTPUT_DIR / "experiment_results"
HISTORY_DIR = OUTPUT_DIR / "training_history"
PLOT_DIR = OUTPUT_DIR / "plots"

for p in [OUTPUT_DIR, CHECKPOINT_DIR, EXPERIMENT_RESULTS_DIR, HISTORY_DIR, PLOT_DIR]:
    p.mkdir(parents=True, exist_ok=True)

if not PROJECT_DIR.exists():
    raise FileNotFoundError(f"Project directory not found: {PROJECT_DIR}")
if not FEATURE_DIR.exists():
    raise FileNotFoundError(f"QSRR_Features not found: {FEATURE_DIR}")

# ------------------------------------------------------------
# 5. Configuration
# ------------------------------------------------------------
METHODS = ["Random", "Scaffold", "MaxMin"]
SEEDS = [1, 2, 3, 4, 5]
LATENT_DIMS = [64, 128, 256]

VALIDATION_FRACTION = 0.10
GLOBAL_SEED = 42

# Maximum numbers refer to actual training/validation subsets.
MAX_TRAIN_SAMPLES = 100_000
MAX_VALIDATION_SAMPLES = 20_000

BATCH_SIZE = 64
NUM_WORKERS = 0
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5
GRAD_CLIP_NORM = 5.0

DESC_HIDDEN = 128
MORGAN_HIDDEN = 256
GRAPH_HIDDEN = 128
GRAPH_OUTPUT = 128

DESC_LOSS_WEIGHT = 1.0
MORGAN_LOSS_WEIGHT = 1.0
GRAPH_LOSS_WEIGHT = 1.0

PRACTICAL_EQUIVALENCE = 0.01
RESUME = True
DEVICE = torch.device("cuda")

MORGAN_DIM = 2048
NODE_DIM = 37
EDGE_DIM = 16

DESCRIPTOR_COLUMNS = [
    "MolWt", "MolLogP", "MolMR", "TPSA", "NumHDonors",
    "NumHAcceptors", "NumRotatableBonds", "RingCount",
    "NumAromaticRings", "NumAliphaticRings", "NumSaturatedRings",
    "FractionCSP3", "HeavyAtomCount", "NHOHCount", "NOCount",
    "LabuteASA", "BalabanJ", "BertzCT", "Chi0v", "Chi1v",
    "Chi2v", "Chi3v", "Chi4v", "Kappa1", "Kappa2", "Kappa3",
    "MolNumAromaticHeterocycles", "MolNumAliphaticHeterocycles",
    "NumHeteroatoms", "ExactMolWt"
]

if len(DESCRIPTOR_COLUMNS) != 30:
    raise RuntimeError("Descriptor list must contain exactly 30 columns.")

CONFIG = {
    "output_dir": str(OUTPUT_DIR),
    "methods": METHODS,
    "seeds": SEEDS,
    "latent_dimensions": LATENT_DIMS,
    "validation_fraction": VALIDATION_FRACTION,
    "max_train_samples": MAX_TRAIN_SAMPLES,
    "max_validation_samples": MAX_VALIDATION_SAMPLES,
    "batch_size": BATCH_SIZE,
    "num_workers": NUM_WORKERS,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "max_epochs": MAX_EPOCHS,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "descriptor_loss_weight": DESC_LOSS_WEIGHT,
    "morgan_loss_weight": MORGAN_LOSS_WEIGHT,
    "graph_loss_weight": GRAPH_LOSS_WEIGHT,
    "descriptor_hidden": DESC_HIDDEN,
    "morgan_hidden": MORGAN_HIDDEN,
    "graph_hidden": GRAPH_HIDDEN,
    "graph_output": GRAPH_OUTPUT,
    "device": str(DEVICE),
    "test_used_for_selection": False,
    "rt_used_for_selection": False,
    "aggregation": {
        "seed": "Random + Scaffold + MaxMin",
        "overall": "Seed 1 + Seed 2 + Seed 3 + Seed 4 + Seed 5"
    },
    "timestamp": datetime.now().isoformat()
}

with open(OUTPUT_DIR / "selection_config.json", "w", encoding="utf-8") as f:
    json.dump(CONFIG, f, indent=2, ensure_ascii=False)

print("\nConfiguration:")
print("  Methods:", METHODS)
print("  Seeds:", SEEDS)
print("  Latent dimensions:", LATENT_DIMS)
print("  Total experiments:", len(METHODS) * len(SEEDS) * len(LATENT_DIMS))
print("  Validation:", f"{VALIDATION_FRACTION * 100:.0f}% of original TRAIN")
print("  Device:", DEVICE)
print("  Output:", OUTPUT_DIR)

# ------------------------------------------------------------
# 6. Reproducibility
# ------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(GLOBAL_SEED)

# ------------------------------------------------------------
# 7. File validation / loading
# ------------------------------------------------------------
def split_dir(method, seed):
    return FEATURE_DIR / method / f"seed_{seed}"

def validate_split(method, seed):
    d = split_dir(method, seed)
    required = [
        "descriptors_train.csv",
        "morgan_train.csv",
        "train_graphs.pt",
        "graph_metadata_train.csv"
    ]
    if not d.exists():
        raise FileNotFoundError(f"Missing feature directory: {d}")
    missing = [x for x in required if not (d / x).exists()]
    if missing:
        raise FileNotFoundError(f"Missing in {d}: {missing}")
    return d

def detect_morgan_columns(df):
    cols = [c for c in df.columns if str(c).startswith("MorganFP_")]
    cols = sorted(cols)
    if len(cols) != MORGAN_DIM:
        raise ValueError(f"Expected 2048 Morgan columns, found {len(cols)}")
    return cols

def load_tabular_train(d):
    desc = pd.read_csv(d / "descriptors_train.csv")
    morg = pd.read_csv(d / "morgan_train.csv")

    if "Original_Row_ID" not in desc.columns:
        raise ValueError("Original_Row_ID missing from descriptors_train.csv")
    if "Original_Row_ID" not in morg.columns:
        raise ValueError("Original_Row_ID missing from morgan_train.csv")
    if "RT" not in desc.columns:
        raise ValueError("RT missing from descriptors_train.csv")

    missing = [c for c in DESCRIPTOR_COLUMNS if c not in desc.columns]
    if missing:
        raise ValueError(f"Missing descriptors: {missing}")

    mcols = detect_morgan_columns(morg)

    desc = desc[["Original_Row_ID", "RT"] + DESCRIPTOR_COLUMNS].copy()
    morg = morg[["Original_Row_ID"] + mcols].copy()

    if desc["Original_Row_ID"].duplicated().any():
        raise ValueError("Duplicate Original_Row_ID in descriptors")
    if morg["Original_Row_ID"].duplicated().any():
        raise ValueError("Duplicate Original_Row_ID in Morgan")

    df = desc.merge(morg, on="Original_Row_ID", how="inner", validate="one_to_one")
    if len(df) == 0:
        raise ValueError("Descriptor/Morgan alignment produced zero rows")

    rt = pd.to_numeric(df["RT"], errors="coerce")
    if rt.isna().any() or not np.isfinite(rt.to_numpy()).all():
        raise ValueError("Invalid RT detected")

    return df, mcols

def load_graph_train(d):
    graphs = torch.load(d / "train_graphs.pt", map_location="cpu", weights_only=False)
    meta = pd.read_csv(d / "graph_metadata_train.csv")
    if "Original_Row_ID" not in meta.columns:
        raise ValueError("Original_Row_ID missing from graph metadata")
    if len(graphs) != len(meta):
        raise ValueError(f"Graph count {len(graphs)} != metadata count {len(meta)}")
    return graphs, meta

def align_tabular_graphs(df, graphs, meta):
    if meta["Original_Row_ID"].duplicated().any():
        raise ValueError("Duplicate Original_Row_ID in graph metadata")
    graph_map = {int(x): i for i, x in enumerate(meta["Original_Row_ID"].tolist())}
    keep_rows, keep_graphs = [], []
    for i, rid in enumerate(df["Original_Row_ID"].astype(int).tolist()):
        if rid in graph_map:
            keep_rows.append(i)
            keep_graphs.append(graphs[graph_map[rid]])
    if not keep_rows:
        raise ValueError("No tabular/graph Original_Row_ID overlap")
    return df.iloc[keep_rows].reset_index(drop=True), keep_graphs

# ------------------------------------------------------------
# 8. Fixed validation split per Method/Seed
# ------------------------------------------------------------
def make_selection_split(n_rows, seed):
    # Sample enough rows so actual training can reach the configured cap
    # while validation remains <= 20,000.
    target_total = min(n_rows, MAX_TRAIN_SAMPLES + MAX_VALIDATION_SAMPLES)
    rng = np.random.default_rng(GLOBAL_SEED + seed + 10000)
    selected = rng.choice(np.arange(n_rows), size=target_total, replace=False)
    selected = np.asarray(selected)

    tr, va = train_test_split(
        selected,
        test_size=VALIDATION_FRACTION,
        random_state=GLOBAL_SEED + seed + 20000,
        shuffle=True
    )
    tr = np.asarray(tr)
    va = np.asarray(va)

    if len(tr) > MAX_TRAIN_SAMPLES:
        rng = np.random.default_rng(GLOBAL_SEED + seed + 30000)
        tr = rng.choice(tr, size=MAX_TRAIN_SAMPLES, replace=False)
    if len(va) > MAX_VALIDATION_SAMPLES:
        rng = np.random.default_rng(GLOBAL_SEED + seed + 40000)
        va = rng.choice(va, size=MAX_VALIDATION_SAMPLES, replace=False)

    return np.asarray(tr), np.asarray(va)

# ------------------------------------------------------------
# 9. Dataset / collate
# ------------------------------------------------------------
class MultimodalDataset(torch.utils.data.Dataset):
    def __init__(self, descriptors, morgan, rt, graphs, indices):
        self.descriptors = descriptors
        self.morgan = morgan
        self.rt = rt
        self.graphs = graphs
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        return self.descriptors[j], self.morgan[j], self.rt[j], self.graphs[j]

def multimodal_collate(batch):
    return (
        torch.stack([x[0] for x in batch]),
        torch.stack([x[1] for x in batch]),
        torch.stack([x[2] for x in batch]),
        Batch.from_data_list([x[3] for x in batch])
    )

# ------------------------------------------------------------
# 10. Training-only descriptor preprocessing
# ------------------------------------------------------------
class TorchStandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x):
        x = x.float()
        self.mean = torch.nanmean(x, dim=0)
        med = torch.nanmedian(x, dim=0).values
        self.mean[~torch.isfinite(self.mean)] = med[~torch.isfinite(self.mean)]
        return self

    def fit_with_imputation(self, x):
        x = x.float()
        med = torch.nanmedian(x, dim=0).values
        # nanmedian can still return nan for an all-missing column.
        med[~torch.isfinite(med)] = 0.0
        x_imp = torch.where(torch.isfinite(x), x, med.unsqueeze(0))
        self.mean = x_imp.mean(dim=0)
        self.std = x_imp.std(dim=0, unbiased=True)
        self.std[~torch.isfinite(self.std) | (self.std < 1e-8)] = 1.0
        self.impute_median = med
        return self

    def transform(self, x):
        x = x.float()
        x = torch.where(torch.isfinite(x), x, self.impute_median.unsqueeze(0))
        return (x - self.mean) / self.std

# ------------------------------------------------------------
# 11. Graph encoder
# ------------------------------------------------------------
class GraphEncoder(nn.Module):
    def __init__(self, node_dim=37, edge_dim=16, hidden_dim=128, output_dim=128):
        super().__init__()
        self.node_projection = nn.Linear(node_dim, hidden_dim)
        self.edge_projection = nn.Linear(edge_dim, hidden_dim)

        mlp1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        mlp2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.conv1 = GINEConv(mlp1, edge_dim=hidden_dim)
        self.conv2 = GINEConv(mlp2, edge_dim=hidden_dim)
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, batch):
        x = batch.x.float()
        edge_index = batch.edge_index
        edge_attr = batch.edge_attr.float()

        x = self.node_projection(x)
        edge_attr = self.edge_projection(edge_attr)

        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch.batch)
        return self.output_projection(x)

# ------------------------------------------------------------
# 12. Multimodal autoencoder
# ------------------------------------------------------------
class MultimodalAutoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        # Descriptor: 30 -> 128 -> 128
        self.descriptor_encoder = nn.Sequential(
            nn.Linear(30, DESC_HIDDEN),
            nn.ReLU(),
            nn.Linear(DESC_HIDDEN, 128),
            nn.ReLU()
        )

        # Morgan: 2048 -> 256 -> 128
        self.morgan_encoder = nn.Sequential(
            nn.Linear(2048, MORGAN_HIDDEN),
            nn.ReLU(),
            nn.Linear(MORGAN_HIDDEN, 128),
            nn.ReLU()
        )

        # Graph: 37/16 -> 128
        self.graph_encoder = GraphEncoder(
            NODE_DIM, EDGE_DIM, GRAPH_HIDDEN, GRAPH_OUTPUT
        )

        # Fusion: 128 + 128 + 128 = 384 -> latent_dim
        self.fusion = nn.Linear(384, latent_dim)

        # Decode descriptors
        self.descriptor_decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 30)
        )

        # Decode Morgan logits; BCEWithLogitsLoss is used.
        self.morgan_decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2048)
        )

        # Decode graph embedding
        self.graph_decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )

    def encode(self, descriptors, morgan, graph_batch):
        d = self.descriptor_encoder(descriptors)
        m = self.morgan_encoder(morgan)
        g = self.graph_encoder(graph_batch)
        latent = self.fusion(torch.cat([d, m, g], dim=1))
        return latent, g

    def decode(self, latent):
        return (
            self.descriptor_decoder(latent),
            self.morgan_decoder(latent),
            self.graph_decoder(latent)
        )

    def forward(self, descriptors, morgan, graph_batch):
        latent, graph_embedding = self.encode(descriptors, morgan, graph_batch)
        d_hat, m_logits, g_hat = self.decode(latent)
        return latent, graph_embedding, d_hat, m_logits, g_hat

# ------------------------------------------------------------
# 13. Loss computation
# ------------------------------------------------------------
def compute_losses(model, descriptors, morgan, graph_batch, scaler):
    d = scaler.transform(descriptors).to(DEVICE)
    m = morgan.float().to(DEVICE)
    graph_batch = graph_batch.to(DEVICE)

    _, graph_embedding, d_hat, m_logits, g_hat = model(d, m, graph_batch)

    d_loss = F.mse_loss(d_hat, d)
    m_loss = F.binary_cross_entropy_with_logits(m_logits, m)
    g_loss = F.mse_loss(g_hat, graph_embedding.detach())
    total = (
        DESC_LOSS_WEIGHT * d_loss
        + MORGAN_LOSS_WEIGHT * m_loss
        + GRAPH_LOSS_WEIGHT * g_loss
    )
    return total, d_loss, m_loss, g_loss

# ------------------------------------------------------------
# 14. Checkpoint helpers
# ------------------------------------------------------------
def checkpoint_path(method, seed, latent_dim):
    return CHECKPOINT_DIR / method / f"seed_{seed}" / f"latent_{latent_dim}.pt"

def experiment_csv_path(method, seed, latent_dim):
    return EXPERIMENT_RESULTS_DIR / f"{method}_seed_{seed}_latent_{latent_dim}.csv"

def history_csv_path(method, seed, latent_dim):
    return HISTORY_DIR / f"{method}_seed_{seed}_latent_{latent_dim}.csv"

def is_completed(method, seed, latent_dim):
    p = checkpoint_path(method, seed, latent_dim)
    if not p.exists():
        return False
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        return ckpt.get("status") == "COMPLETED"
    except Exception:
        return False

def save_incremental_result(result):
    # One file per experiment: immediately readable on the computer.
    path = experiment_csv_path(
        result["Method"], result["Seed"], result["Latent_Dimension"]
    )
    pd.DataFrame([result]).to_csv(path, index=False, encoding="utf-8-sig")

    # Rebuild cumulative results from all experiment-level files.
    files = sorted(EXPERIMENT_RESULTS_DIR.glob("*.csv"))
    rows = []
    for f in files:
        try:
            rows.append(pd.read_csv(f))
        except Exception:
            pass
    if rows:
        cumulative = pd.concat(rows, ignore_index=True)
        cumulative = cumulative.drop_duplicates(
            subset=["Method", "Seed", "Latent_Dimension"], keep="last"
        )
        cumulative.to_csv(
            OUTPUT_DIR / "latent_screening_results.csv",
            index=False,
            encoding="utf-8-sig"
        )

# ------------------------------------------------------------
# 15. Training
# ------------------------------------------------------------
def train_autoencoder(model, train_loader, val_loader, scaler, total_experiment_no):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    patience = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        tr_total, tr_n = 0.0, 0

        for batch_no, (d, m, rt, gb) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            total, _, _, _ = compute_losses(model, d, m, gb, scaler)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            bs = d.size(0)
            tr_total += float(total.detach().cpu()) * bs
            tr_n += bs

        model.eval()
        val_total = val_d = val_m = val_g = 0.0
        val_n = 0
        with torch.no_grad():
            for d, m, rt, gb in val_loader:
                total, dl, ml, gl = compute_losses(model, d, m, gb, scaler)
                bs = d.size(0)
                val_total += float(total.cpu()) * bs
                val_d += float(dl.cpu()) * bs
                val_m += float(ml.cpu()) * bs
                val_g += float(gl.cpu()) * bs
                val_n += bs

        train_loss = tr_total / max(tr_n, 1)
        val_loss = val_total / max(val_n, 1)
        d_loss = val_d / max(val_n, 1)
        m_loss = val_m / max(val_n, 1)
        g_loss = val_g / max(val_n, 1)
        elapsed = time.time() - epoch_start

        rec = {
            "epoch": epoch,
            "train_reconstruction_loss": train_loss,
            "validation_reconstruction_loss": val_loss,
            "validation_descriptor_loss": d_loss,
            "validation_morgan_loss": m_loss,
            "validation_graph_loss": g_loss,
            "epoch_time_sec": elapsed,
            "experiment_number": total_experiment_no
        }
        history.append(rec)

        pct = 100.0 * epoch / MAX_EPOCHS
        print(
            f"    Epoch {epoch:02d}/{MAX_EPOCHS} ({pct:6.2f}%) | "
            f"Train={train_loss:.6f} | Val={val_loss:.6f} | "
            f"D={d_loss:.6f} | M={m_loss:.6f} | G={g_loss:.6f} | "
            f"{elapsed/60:.2f} min"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            patience = 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            patience += 1
            if patience >= EARLY_STOPPING_PATIENCE:
                print(f"    Early stopping at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val, best_epoch, history

# ------------------------------------------------------------
# 16. Run one experiment
# ------------------------------------------------------------
def run_one_experiment(method, seed, latent_dim, df, graphs, train_idx, val_idx, exp_no):
    start = time.time()
    name = f"{method}_seed_{seed}_latent_{latent_dim}"
    print(f"\n[{name}] START")
    print(f"  Train={len(train_idx):,} | Validation={len(val_idx):,}")

    desc_np = df[DESCRIPTOR_COLUMNS].to_numpy(dtype=np.float32)
    mcols = detect_morgan_columns(df)
    morgan_np = df[mcols].to_numpy(dtype=np.float32)

    descriptors = torch.from_numpy(desc_np)
    morgan = torch.from_numpy(morgan_np)
    rt = torch.from_numpy(df["RT"].to_numpy(dtype=np.float32))

    # Fit imputation + scaling ONLY on training subset.
    scaler = TorchStandardScaler().fit_with_imputation(descriptors[train_idx])

    train_ds = MultimodalDataset(descriptors, morgan, rt, graphs, train_idx)
    val_ds = MultimodalDataset(descriptors, morgan, rt, graphs, val_idx)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=multimodal_collate, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=multimodal_collate, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    model = MultimodalAutoencoder(latent_dim).to(DEVICE)
    model, best_loss, best_epoch, history = train_autoencoder(
        model, train_loader, val_loader, scaler, exp_no
    )

    best_rec = min(history, key=lambda x: x["validation_reconstruction_loss"])
    elapsed = time.time() - start

    result = {
        "Method": method,
        "Seed": int(seed),
        "Latent_Dimension": int(latent_dim),
        "Train_N": int(len(train_idx)),
        "Validation_N": int(len(val_idx)),
        "Best_Epoch": int(best_epoch),
        "Reconstruction_Loss": float(best_loss),
        "Descriptor_Loss": float(best_rec["validation_descriptor_loss"]),
        "Morgan_Loss": float(best_rec["validation_morgan_loss"]),
        "Graph_Loss": float(best_rec["validation_graph_loss"]),
        "Training_Time_sec": float(elapsed),
        "Status": "COMPLETED"
    }

    cpath = checkpoint_path(method, seed, latent_dim)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "status": "COMPLETED",
        "result": result,
        "model_state_dict": model.state_dict(),
        "descriptor_imputation_median": scaler.impute_median,
        "descriptor_scaler_mean": scaler.mean,
        "descriptor_scaler_std": scaler.std,
        "history": history,
        "screening_only": True,
        "test_used": False,
        "rt_used_as_input": False
    }, cpath)

    pd.DataFrame(history).to_csv(
        history_csv_path(method, seed, latent_dim),
        index=False, encoding="utf-8-sig"
    )
    save_incremental_result(result)

    print(
        f"[{name}] DONE | Best Val={best_loss:.6f} | "
        f"Epoch={best_epoch} | Time={elapsed/60:.2f} min"
    )

    del model, train_loader, val_loader, train_ds, val_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result

# ------------------------------------------------------------
# 17. Main screening loop
# ------------------------------------------------------------
TOTAL_EXPERIMENTS = len(METHODS) * len(SEEDS) * len(LATENT_DIMS)
experiment_counter = 0
all_results = []

print("\n" + "=" * 80)
print("START LATENT DIMENSION SCREENING")
print(f"Total experiments: {TOTAL_EXPERIMENTS}")
print("=" * 80)

for method in METHODS:
    for seed in SEEDS:
        d = validate_split(method, seed)
        print("\n" + "#" * 80)
        print(f"DATA BLOCK: {method} / seed_{seed}")
        print("#" * 80)

        df, _ = load_tabular_train(d)
        graphs, graph_meta = load_graph_train(d)
        df, graphs = align_tabular_graphs(df, graphs, graph_meta)

        train_idx, val_idx = make_selection_split(len(df), seed)
        print(f"Aligned molecules: {len(df):,}")
        print(f"Selection train:   {len(train_idx):,}")
        print(f"Selection val:     {len(val_idx):,}")

        for latent_dim in LATENT_DIMS:
            experiment_counter += 1
            pct = 100.0 * experiment_counter / TOTAL_EXPERIMENTS
            print("\n" + "=" * 80)
            print(
                f"[PIPELINE {pct:6.2f}%] "
                f"Experiment {experiment_counter}/{TOTAL_EXPERIMENTS} | "
                f"{method}_seed_{seed}_latent_{latent_dim}"
            )
            print("=" * 80)

            if RESUME and is_completed(method, seed, latent_dim):
                ckpt = torch.load(
                    checkpoint_path(method, seed, latent_dim),
                    map_location="cpu", weights_only=False
                )
                result = ckpt["result"]
                all_results.append(result)
                print("[RESUME] Completed checkpoint found; experiment skipped.")
                continue

            try:
                set_seed(GLOBAL_SEED + seed * 100 + latent_dim)
                result = run_one_experiment(
                    method, seed, latent_dim, df, graphs,
                    train_idx, val_idx, experiment_counter
                )
                all_results.append(result)
            except Exception:
                print(f"[{method}_seed_{seed}_latent_{latent_dim}] FAILED")
                traceback.print_exc()
                result = {
                    "Method": method,
                    "Seed": int(seed),
                    "Latent_Dimension": int(latent_dim),
                    "Train_N": int(len(train_idx)),
                    "Validation_N": int(len(val_idx)),
                    "Best_Epoch": np.nan,
                    "Reconstruction_Loss": np.nan,
                    "Descriptor_Loss": np.nan,
                    "Morgan_Loss": np.nan,
                    "Graph_Loss": np.nan,
                    "Training_Time_sec": np.nan,
                    "Status": "FAILED"
                }
                all_results.append(result)
                save_incremental_result(result)

        del df, graphs, graph_meta
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ------------------------------------------------------------
# 18. Reload all incremental results
# ------------------------------------------------------------
result_files = sorted(EXPERIMENT_RESULTS_DIR.glob("*.csv"))
frames = []
for f in result_files:
    try:
        frames.append(pd.read_csv(f))
    except Exception:
        pass

if not frames:
    raise RuntimeError("No experiment results found.")

results_df = pd.concat(frames, ignore_index=True)
results_df = results_df.drop_duplicates(
    subset=["Method", "Seed", "Latent_Dimension"], keep="last"
)
results_df.to_csv(
    OUTPUT_DIR / "latent_screening_results.csv",
    index=False, encoding="utf-8-sig"
)

completed = results_df[results_df["Status"] == "COMPLETED"].copy()
if completed.empty:
    raise RuntimeError("No completed screening experiments.")

# ------------------------------------------------------------
# 19. Seed-level aggregation
# ------------------------------------------------------------
# REQUIRED hierarchy:
#   Seed X = Random + Scaffold + MaxMin
# ------------------------------------------------------------
seed_summary = (
    completed.groupby(["Latent_Dimension", "Seed"])
    .agg(
        Mean_Validation_Reconstruction_Loss=("Reconstruction_Loss", "mean"),
        SD_Validation_Reconstruction_Loss=("Reconstruction_Loss", "std"),
        Mean_Descriptor_Loss=("Descriptor_Loss", "mean"),
        Mean_Morgan_Loss=("Morgan_Loss", "mean"),
        Mean_Graph_Loss=("Graph_Loss", "mean"),
        Mean_Best_Epoch=("Best_Epoch", "mean"),
        Mean_Training_Time_sec=("Training_Time_sec", "mean"),
        N_Methods=("Method", "nunique")
    )
    .reset_index()
    .sort_values(["Latent_Dimension", "Seed"])
)

seed_summary["Complete_3_Methods"] = seed_summary["N_Methods"] == len(METHODS)
seed_summary.to_csv(
    OUTPUT_DIR / "seed_combined_summary.csv",
    index=False, encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 20. Overall 5-seed aggregation
# ------------------------------------------------------------
# Overall latent score is calculated AFTER seed-level combination.
# ------------------------------------------------------------
complete_seed = seed_summary[seed_summary["Complete_3_Methods"]].copy()

overall = (
    complete_seed.groupby("Latent_Dimension")
    .agg(
        Mean_Validation_Reconstruction_Loss=("Mean_Validation_Reconstruction_Loss", "mean"),
        SD_Validation_Reconstruction_Loss=("Mean_Validation_Reconstruction_Loss", "std"),
        Mean_Descriptor_Loss=("Mean_Descriptor_Loss", "mean"),
        Mean_Morgan_Loss=("Mean_Morgan_Loss", "mean"),
        Mean_Graph_Loss=("Mean_Graph_Loss", "mean"),
        Mean_Best_Epoch=("Mean_Best_Epoch", "mean"),
        Mean_Training_Time_sec=("Mean_Training_Time_sec", "mean"),
        N_Seeds=("Seed", "nunique")
    )
    .reset_index()
    .sort_values("Latent_Dimension")
)

overall["Complete_5_Seeds"] = overall["N_Seeds"] == len(SEEDS)
overall.to_csv(
    OUTPUT_DIR / "overall_5_seed_summary.csv",
    index=False, encoding="utf-8-sig"
)

# Method x seed x latent audit table; NOT the selection criterion.
method_seed = (
    completed.groupby(["Method", "Seed", "Latent_Dimension"])
    .agg(
        Validation_Reconstruction_Loss=("Reconstruction_Loss", "mean"),
        Descriptor_Loss=("Descriptor_Loss", "mean"),
        Morgan_Loss=("Morgan_Loss", "mean"),
        Graph_Loss=("Graph_Loss", "mean"),
        Best_Epoch=("Best_Epoch", "mean"),
        Training_Time_sec=("Training_Time_sec", "mean")
    )
    .reset_index()
    .sort_values(["Method", "Seed", "Latent_Dimension"])
)
method_seed.to_csv(
    OUTPUT_DIR / "method_seed_latent_summary.csv",
    index=False, encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 21. Selection
# ------------------------------------------------------------
if not all(overall["Complete_5_Seeds"]):
    bad = overall.loc[~overall["Complete_5_Seeds"], ["Latent_Dimension", "N_Seeds"]]
    raise RuntimeError(
        "Cannot select latent dimension: every candidate must contain "
        "all 5 seeds and each seed must contain all 3 methods.\n" +
        bad.to_string(index=False)
    )

best_loss = float(overall["Mean_Validation_Reconstruction_Loss"].min())
overall["Relative_Difference_From_Best"] = (
    overall["Mean_Validation_Reconstruction_Loss"] - best_loss
) / max(abs(best_loss), 1e-12)

eligible = overall[
    overall["Relative_Difference_From_Best"] <= PRACTICAL_EQUIVALENCE
].sort_values("Latent_Dimension")

if len(eligible):
    selected_latent = int(eligible.iloc[0]["Latent_Dimension"])
else:
    selected_latent = int(
        overall.loc[
            overall["Mean_Validation_Reconstruction_Loss"].idxmin(),
            "Latent_Dimension"
        ]
    )

overall["Rank"] = overall["Mean_Validation_Reconstruction_Loss"].rank(
    ascending=True, method="min"
).astype(int)
overall["Selected"] = overall["Latent_Dimension"] == selected_latent

overall.sort_values(["Rank", "Latent_Dimension"]).to_csv(
    OUTPUT_DIR / "latent_dimension_ranking.csv",
    index=False, encoding="utf-8-sig"
)

selected_row = overall.loc[
    overall["Latent_Dimension"] == selected_latent
].iloc[0]

selection_result = {
    "Stage": "Step_5A_Latent_Dimension_Screening",
    "Recommended_Latent_Dimension": selected_latent,
    "Candidate_Latent_Dimensions": LATENT_DIMS,
    "Methods": METHODS,
    "Seeds": SEEDS,
    "Total_Experiments": TOTAL_EXPERIMENTS,
    "Completed_Experiments": int(len(completed)),
    "Validation_Fraction": VALIDATION_FRACTION,
    "Max_Training_Samples": MAX_TRAIN_SAMPLES,
    "Max_Validation_Samples": MAX_VALIDATION_SAMPLES,
    "Primary_Criterion": "Overall 5-seed mean validation reconstruction loss after combining 3 methods within each seed",
    "Seed_Level": "Random + Scaffold + MaxMin",
    "Overall_Level": "Seed 1 + Seed 2 + Seed 3 + Seed 4 + Seed 5",
    "Practical_Equivalence": PRACTICAL_EQUIVALENCE,
    "Best_Overall_Mean_Validation_Reconstruction_Loss": best_loss,
    "Selected_Overall_Mean_Validation_Reconstruction_Loss": float(selected_row["Mean_Validation_Reconstruction_Loss"]),
    "Test_Set_Used": False,
    "RT_Used_As_Encoder_Input": False,
    "Final_Model_Training": False,
    "Timestamp": datetime.now().isoformat()
}

with open(OUTPUT_DIR / "RECOMMENDED_LATENT_DIMENSION.json", "w", encoding="utf-8") as f:
    json.dump(selection_result, f, indent=2, ensure_ascii=False)

# ------------------------------------------------------------
# 22. Plots
# ------------------------------------------------------------
plt.figure(figsize=(8, 6))
plt.errorbar(
    overall["Latent_Dimension"],
    overall["Mean_Validation_Reconstruction_Loss"],
    yerr=overall["SD_Validation_Reconstruction_Loss"],
    marker="o"
)
plt.axvline(selected_latent, linestyle="--")
plt.xlabel("Latent Dimension")
plt.ylabel("Overall Mean Validation Reconstruction Loss")
plt.title("Latent Dimension Screening: Overall 5-Seed Result")
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "latent_dimension_vs_reconstruction_loss.png",
    dpi=300, bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(9, 6))
for seed in SEEDS:
    x = complete_seed[complete_seed["Seed"] == seed].sort_values("Latent_Dimension")
    if len(x):
        plt.plot(
            x["Latent_Dimension"],
            x["Mean_Validation_Reconstruction_Loss"],
            marker="o", label=f"Seed {seed}"
        )
plt.xlabel("Latent Dimension")
plt.ylabel("Seed-Combined Validation Reconstruction Loss")
plt.title("Seed-Level Results: Random + Scaffold + MaxMin")
plt.legend()
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "seed_combined_latent_comparison.png",
    dpi=300, bbox_inches="tight"
)
plt.close()

# ------------------------------------------------------------
# 23. Final report
# ------------------------------------------------------------
print("\n" + "=" * 80)
print("LATENT DIMENSION SCREENING COMPLETED")
print("=" * 80)
print(f"Completed: {len(completed)}/{TOTAL_EXPERIMENTS}")
print("\nSEED-LEVEL RESULTS")
print(seed_summary.to_string(index=False))
print("\nOVERALL 5-SEED RESULTS")
print(overall.to_string(index=False))
print("\n" + "=" * 80)
print(f"RECOMMENDED LATENT DIMENSION: {selected_latent}")
print("=" * 80)
print("Selection hierarchy:")
print("  Seed 1-5 = Random + Scaffold + MaxMin")
print("  Overall   = Seed 1 + Seed 2 + Seed 3 + Seed 4 + Seed 5")
print("Test used: NO")
print("RT used as encoder input: NO")
print("Final production training: NO")
print("\nFiles are saved incrementally under:")
print(OUTPUT_DIR)
print("\nKey files:")
print(OUTPUT_DIR / "latent_screening_results.csv")
print(OUTPUT_DIR / "seed_combined_summary.csv")
print(OUTPUT_DIR / "overall_5_seed_summary.csv")
print(OUTPUT_DIR / "latent_dimension_ranking.csv")
print(OUTPUT_DIR / "RECOMMENDED_LATENT_DIMENSION.json")
print("=" * 80)
