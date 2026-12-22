
# ============================================================
# STEP 1D
# INTEGRATED READINESS AUDIT + BASELINE PREDICTION
#
# Purpose:
# 1. Read 10 new compounds and their experimental RT values.
# 2. Recreate the original descriptor, Morgan and graph features.
# 3. Load the original preprocessing for each method and seed.
# 4. Load the original encoder and generate 256-dimensional latent vectors.
# 5. Load the original M2 model and predict baseline RT.
# 6. Save all outputs in a new Transfer folder.
#
# IMPORTANT:
# - NO fine-tuning
# - NO M3 creation
# - NO modification of original M2 checkpoints
# - NO modification of original Encoder checkpoints
# - NO modification of original Train/Test splits
# - RT is never used as an input feature
# - Original preprocessing is reused without refitting
# ============================================================


# ============================================================
# 0. INSTALL / IMPORT
# ============================================================

import os
import sys
import json
import math
import random
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import (
    Descriptors,
    Lipinski,
    rdMolDescriptors,
    rdFingerprintGenerator
)

from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv, global_mean_pool

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    "/content/drive/MyDrive/QSRR_Project"
)

TRANSFER_DIR = PROJECT_DIR / "Transfer"

INPUT_FILE = TRANSFER_DIR / "HPLCRT.csv"

M2_ROOT = (
    PROJECT_DIR /
    "QSRR_Model_Results" /
    "STEP9_FINAL_MODELS"
)

ENCODER_ROOT = (
    PROJECT_DIR /
    "QSRR_Latent_Results_EndToEnd" /
    "final_model"
)

METHODS = [
    "Random",
    "Scaffold",
    "MaxMin"
]

SEEDS = [1, 2, 3, 4, 5]

LATENT_DIM = 256

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = (
    TRANSFER_DIR /
    "Step1D_Integrated_Readiness_Audit"
)

FORCE_RERUN = False

RANDOM_SEED = 42

CSV_ENCODING = "utf-8-sig"

# Exact descriptor order from the original project.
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
    "ExactMolWt"
]

assert len(DESCRIPTOR_COLUMNS) == 30


# ============================================================
# 2. RANDOM SEED
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_SEED)


# ============================================================
# 3. DRIVE AND INPUT CHECK
# ============================================================

import os

def initialize_google_drive():

    try:
        from google.colab import drive

        drive_path = "/content/drive/MyDrive"

        if os.path.isdir(drive_path):
            print("[DRIVE] Google Drive is already mounted.")

        else:
            print("[DRIVE] Mounting Google Drive...")

            drive.mount(
                "/content/drive",
                force_remount=False
            )

        project_path = (
            "/content/drive/MyDrive/QSRR_Project"
        )

        if not os.path.isdir(project_path):
            raise FileNotFoundError(
                f"Project directory not found: {project_path}"
            )

        print("[DRIVE] Google Drive mounted successfully.")
        print("[DRIVE] Project directory verified.")

        return project_path

    except ImportError:
        raise RuntimeError(
            "Google Colab environment is required "
            "for this Drive configuration."
        )

    except Exception as e:
        raise RuntimeError(
            "Google Drive initialization failed. "
            "Please restart the Colab runtime and try again.\n"
            f"Details: {e}"
        )


PROJECT_DIR = Path(initialize_google_drive())


print("=" * 70)
print("STEP 1D - INTEGRATED READINESS AUDIT")
print("=" * 70)

print("Project:", PROJECT_DIR)
print("Device:", DEVICE)
print("Input:", INPUT_FILE)

if not PROJECT_DIR.exists():
    raise FileNotFoundError(
        f"Project directory not found: {PROJECT_DIR}"
    )

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

if not M2_ROOT.exists():
    raise FileNotFoundError(
        f"M2 directory not found: {M2_ROOT}"
    )

if not ENCODER_ROOT.exists():
    raise FileNotFoundError(
        f"Encoder directory not found: {ENCODER_ROOT}"
    )

print("[PASS] All required directories and input files verified.")


# ============================================================
# 4. OUTPUT SAFETY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILES = [
    "Step1D_Model_Readiness_Audit.csv",
    "Step1D_Baseline_Predictions_150.csv",
    "Step1D_Latent_Vectors_150.csv",
    "Step1D_Summary.json"
]

existing_files = [
    OUTPUT_DIR / name
    for name in OUTPUT_FILES
    if (OUTPUT_DIR / name).exists()
]

if existing_files and not FORCE_RERUN:

    raise FileExistsError(
        "Output files already exist. "
        "To protect previous results, this run was stopped.\n"
        + "\n".join(str(p) for p in existing_files)
        + "\nSet FORCE_RERUN=True only if you intentionally "
          "want to replace these Step1D outputs."
    )


# ============================================================
# 5. SAFE CHECKPOINT LOADER
# ============================================================

def safe_torch_load(path, map_location="cpu"):

    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=True
        )

    except TypeError:
        # Compatibility fallback for older PyTorch versions.
        return torch.load(
            path,
            map_location=map_location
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
    col for col in required_columns
    if col not in df_new.columns
]

if missing:
    raise ValueError(
        f"Missing required input columns: {missing}"
    )

df_new = df_new[required_columns].copy()

df_new["number"] = pd.to_numeric(
    df_new["number"],
    errors="raise"
)

df_new["rt (Seconds)"] = pd.to_numeric(
    df_new["rt (Seconds)"],
    errors="raise"
)

df_new["pubchem.smiles.isomeric"] = (
    df_new["pubchem.smiles.isomeric"]
    .astype(str)
    .str.strip()
)

if len(df_new) != 10:
    raise ValueError(
        f"Expected 10 compounds, found {len(df_new)}."
    )

if df_new["rt (Seconds)"].isna().any():
    raise ValueError("Missing experimental RT values.")

if (df_new["rt (Seconds)"] <= 0).any():
    raise ValueError("RT values must be positive.")

if df_new["pubchem.smiles.isomeric"].eq("").any():
    raise ValueError("Empty SMILES detected.")

if df_new["number"].duplicated().any():
    raise ValueError("Duplicate compound numbers detected.")


print("\nInput compounds:", len(df_new))

print(
    df_new[
        ["number", "name", "rt (Seconds)"]
    ].to_string(index=False)
)


# ============================================================
# 7. DESCRIPTOR CALCULATION
# ============================================================

def calculate_descriptors(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            f"Invalid SMILES: {smiles}"
        )

    values = {}

    values["MolWt"] = Descriptors.MolWt(mol)
    values["MolLogP"] = Descriptors.MolLogP(mol)
    values["MolMR"] = Descriptors.MolMR(mol)
    values["TPSA"] = rdMolDescriptors.CalcTPSA(mol)

    values["NumHDonors"] = Lipinski.NumHDonors(mol)
    values["NumHAcceptors"] = Lipinski.NumHAcceptors(mol)
    values["NumRotatableBonds"] = Lipinski.NumRotatableBonds(mol)

    values["RingCount"] = Lipinski.RingCount(mol)
    values["NumAromaticRings"] = Lipinski.NumAromaticRings(mol)
    values["NumAliphaticRings"] = Lipinski.NumAliphaticRings(mol)
    values["NumSaturatedRings"] = Lipinski.NumSaturatedRings(mol)

    values["FractionCSP3"] = rdMolDescriptors.CalcFractionCSP3(mol)

    values["HeavyAtomCount"] = Lipinski.HeavyAtomCount(mol)

    values["NHOHCount"] = Lipinski.NHOHCount(mol)
    values["NOCount"] = Lipinski.NOCount(mol)

    values["LabuteASA"] = rdMolDescriptors.CalcLabuteASA(mol)

    values["BalabanJ"] = Descriptors.BalabanJ(mol)
    values["BertzCT"] = Descriptors.BertzCT(mol)

    values["Chi0v"] = Descriptors.Chi0v(mol)
    values["Chi1v"] = Descriptors.Chi1v(mol)
    values["Chi2v"] = Descriptors.Chi2v(mol)
    values["Chi3v"] = Descriptors.Chi3v(mol)
    values["Chi4v"] = Descriptors.Chi4v(mol)

    values["Kappa1"] = Descriptors.Kappa1(mol)
    values["Kappa2"] = Descriptors.Kappa2(mol)
    values["Kappa3"] = Descriptors.Kappa3(mol)

    values["MolNumAromaticHeterocycles"] = (
        Lipinski.NumAromaticHeterocycles(mol)
    )

    values["MolNumAliphaticHeterocycles"] = (
        Lipinski.NumAliphaticHeterocycles(mol)
    )

    values["NumHeteroatoms"] = Lipinski.NumHeteroatoms(mol)

    values["ExactMolWt"] = Descriptors.ExactMolWt(mol)

    result = [
        float(values[name])
        for name in DESCRIPTOR_COLUMNS
    ]

    return np.asarray(
        result,
        dtype=np.float64
    )


# ============================================================
# 8. MORGAN FINGERPRINT
# ============================================================

MORGAN_GENERATOR = (
    rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
        includeChirality=True,
        useBondTypes=True,
        countSimulation=False,
        includeRingMembership=True,
        onlyNonzeroInvariants=False,
        includeRedundantEnvironments=False
    )
)


def calculate_morgan(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            f"Invalid SMILES: {smiles}"
        )

    fp = MORGAN_GENERATOR.GetFingerprint(mol)

    array = np.zeros(
        (2048,),
        dtype=np.float32
    )

    DataStructs.ConvertToNumpyArray(
        fp,
        array
    )

    return array


# ============================================================
# 9. GRAPH FEATURE DEFINITIONS
# ============================================================

ATOM_DEGREE_VALUES = [
    0, 1, 2, 3, 4, 5, 6
]

FORMAL_CHARGE_VALUES = [
    -3, -2, -1, 0, 1, 2, 3
]

HYBRIDIZATION_VALUES = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.UNSPECIFIED
]

TOTAL_H_VALUES = [
    0, 1, 2, 3, 4
]

CHIRALITY_VALUES = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW
]

BOND_TYPE_VALUES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC
]

BOND_STEREO_VALUES = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS
]


def one_hot_with_other(value, choices):

    result = [0.0] * (len(choices) + 1)

    if value in choices:
        result[choices.index(value)] = 1.0
    else:
        result[-1] = 1.0

    return result


def get_atom_features(atom):

    features = []

    # Atomic number
    features.append(
        float(atom.GetAtomicNum())
    )

    # Degree: 8
    features.extend(
        one_hot_with_other(
            atom.GetDegree(),
            ATOM_DEGREE_VALUES
        )
    )

    # Formal charge: 8
    features.extend(
        one_hot_with_other(
            atom.GetFormalCharge(),
            FORMAL_CHARGE_VALUES
        )
    )

    # Hybridization: 8
    features.extend(
        one_hot_with_other(
            atom.GetHybridization(),
            HYBRIDIZATION_VALUES
        )
    )

    # Aromaticity: 1
    features.append(
        float(atom.GetIsAromatic())
    )

    # Total hydrogen count: 6
    features.extend(
        one_hot_with_other(
            atom.GetTotalNumHs(),
            TOTAL_H_VALUES
        )
    )

    # Ring membership: 1
    features.append(
        float(atom.IsInRing())
    )

    # Chirality: 4
    features.extend(
        one_hot_with_other(
            atom.GetChiralTag(),
            CHIRALITY_VALUES
        )
    )

    if len(features) != 37:
        raise ValueError(
            f"Atom feature dimension error: {len(features)}"
        )

    return features


def get_bond_features(bond):

    features = []

    # Bond type: 5
    features.extend(
        one_hot_with_other(
            bond.GetBondType(),
            BOND_TYPE_VALUES
        )
    )

    # Bond order: 1
    features.append(
        float(bond.GetBondTypeAsDouble())
    )

    # Aromatic: 1
    features.append(
        float(bond.GetIsAromatic())
    )

    # Conjugation: 1
    features.append(
        float(bond.GetIsConjugated())
    )

    # Ring membership: 1
    features.append(
        float(bond.IsInRing())
    )

    # Stereo: 7
    features.extend(
        one_hot_with_other(
            bond.GetStereo(),
            BOND_STEREO_VALUES
        )
    )

    if len(features) != 16:
        raise ValueError(
            f"Bond feature dimension error: {len(features)}"
        )

    return features


def smiles_to_graph(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            f"Invalid SMILES: {smiles}"
        )

    atom_features = [
        get_atom_features(atom)
        for atom in mol.GetAtoms()
    ]

    x = torch.tensor(
        atom_features,
        dtype=torch.float32
    )

    edge_indices = []
    edge_features = []

    for bond in mol.GetBonds():

        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        bond_feature = get_bond_features(bond)

        # Bidirectional edges
        edge_indices.append([i, j])
        edge_features.append(bond_feature)

        edge_indices.append([j, i])
        edge_features.append(bond_feature)

    if len(edge_indices) == 0:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

        edge_attr = torch.empty(
            (0, 16),
            dtype=torch.float32
        )

    else:

        edge_index = torch.tensor(
            edge_indices,
            dtype=torch.long
        ).t().contiguous()

        edge_attr = torch.tensor(
            edge_features,
            dtype=torch.float32
        )

    if x.shape[1] != 37:
        raise ValueError("Graph node dimension is not 37.")

    if edge_attr.shape[1] != 16:
        raise ValueError("Graph edge dimension is not 16.")

    # RT is deliberately NOT attached to graph data.
    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr
    )

    return graph


# ============================================================
# 10. EXACT ORIGINAL PREPROCESSING LOADER
# ============================================================

def find_preprocessing_file(method, seed):

    candidates = [
        ENCODER_ROOT /
        method /
        f"seed_{seed}" /
        "descriptor_preprocessing.json",

        ENCODER_ROOT /
        "checkpoints" /
        method /
        f"seed_{seed}" /
        "descriptor_preprocessing.json"
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Preprocessing not found for {method} Seed {seed}."
    )


def load_preprocessing(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        info = json.load(f)

    required = [
        "fit_on",
        "training_medians",
        "mean",
        "scale"
    ]

    for key in required:

        if key not in info:
            raise ValueError(
                f"Missing preprocessing key: {key}"
            )

    if not isinstance(
        info["training_medians"],
        dict
    ):
        raise TypeError(
            "training_medians must be a dictionary."
        )

    missing = [
        name
        for name in DESCRIPTOR_COLUMNS
        if name not in info["training_medians"]
    ]

    if missing:
        raise ValueError(
            f"Missing descriptor medians: {missing}"
        )

    # IMPORTANT FIX:
    # Read dictionary values using exact descriptor order.
    medians = np.asarray(
        [
            info["training_medians"][name]
            for name in DESCRIPTOR_COLUMNS
        ],
        dtype=np.float64
    )

    mean = np.asarray(
        info["mean"],
        dtype=np.float64
    )

    scale = np.asarray(
        info["scale"],
        dtype=np.float64
    )

    if medians.shape != (30,):
        raise ValueError("Median dimension must be 30.")

    if mean.shape != (30,):
        raise ValueError("Mean dimension must be 30.")

    if scale.shape != (30,):
        raise ValueError("Scale dimension must be 30.")

    if not np.isfinite(medians).all():
        raise ValueError("Non-finite median values.")

    if not np.isfinite(mean).all():
        raise ValueError("Non-finite mean values.")

    if not np.isfinite(scale).all():
        raise ValueError("Non-finite scale values.")

    if np.any(scale == 0):
        raise ValueError("Zero scale detected.")

    return info


def prepare_descriptor(smiles, preprocessing):

    raw = calculate_descriptors(smiles)

    medians = np.asarray(
        [
            preprocessing["training_medians"][name]
            for name in DESCRIPTOR_COLUMNS
        ],
        dtype=np.float64
    )

    mean = np.asarray(
        preprocessing["mean"],
        dtype=np.float64
    )

    scale = np.asarray(
        preprocessing["scale"],
        dtype=np.float64
    )

    # Use original training medians only.
    raw = np.where(
        np.isfinite(raw),
        raw,
        medians
    )

    standardized = (
        raw - mean
    ) / scale

    if not np.isfinite(standardized).all():
        raise ValueError(
            "Invalid standardized descriptor values."
        )

    return torch.tensor(
        standardized,
        dtype=torch.float32
    ).reshape(1, 30)


# ============================================================
# 11. ORIGINAL ENCODER ARCHITECTURE
# ============================================================

class DescriptorEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(30, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )

    def forward(self, x):
        return self.net(x)


class MorganEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

    def forward(self, x):
        return self.net(x)


class GraphEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        node_mlp_1 = nn.Sequential(
            nn.Linear(37, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )

        node_mlp_2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )

        self.conv1 = GINEConv(
            nn=node_mlp_1,
            edge_dim=16
        )

        self.conv2 = GINEConv(
            nn=node_mlp_2,
            edge_dim=16
        )

        self.norm1 = nn.BatchNorm1d(128)
        self.norm2 = nn.BatchNorm1d(128)

    def forward(self, graph):

        x = graph.x
        edge_index = graph.edge_index
        edge_attr = graph.edge_attr
        batch = graph.batch

        x = self.conv1(
            x,
            edge_index,
            edge_attr
        )

        x = self.norm1(x)
        x = F.relu(x)

        x = self.conv2(
            x,
            edge_index,
            edge_attr
        )

        x = self.norm2(x)
        x = F.relu(x)

        return global_mean_pool(
            x,
            batch
        )


class MultimodalAutoencoder(nn.Module):

    def __init__(self, latent_size=256):

        super().__init__()

        self.descriptor_encoder = DescriptorEncoder()

        self.morgan_encoder = MorganEncoder()

        self.graph_encoder = GraphEncoder()

        self.fusion = nn.Linear(
            384,
            latent_size
        )

        self.decoder_shared = nn.Sequential(
            nn.Linear(latent_size, 384),
            nn.ReLU()
        )

        self.descriptor_decoder = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 30)
        )

        self.morgan_decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 2048)
        )

        self.graph_decoder = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )

    def encode(
        self,
        descriptor,
        morgan,
        graphs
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
                z_graph
            ],
            dim=1
        )

        return self.fusion(combined)


# ============================================================
# 12. ORIGINAL M2 ARCHITECTURE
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

    def forward(self, x):

        z = self.backbone(x)

        interaction = (
            self.a(z) * self.b(z)
        )

        fused = self.fusion(
            torch.cat(
                [z, interaction],
                dim=1
            )
        )

        return self.head(fused)


# ============================================================
# 13. CHECKPOINT PATHS
# ============================================================

def find_encoder_checkpoint(method, seed):

    candidates = [
        ENCODER_ROOT /
        method /
        f"seed_{seed}" /
        "final_model.pt",

        ENCODER_ROOT /
        "checkpoints" /
        method /
        f"seed_{seed}" /
        "final_model.pt"
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Encoder checkpoint missing: {method} Seed {seed}"
    )


def find_m2_checkpoint(method, seed):

    path = (
        M2_ROOT /
        method /
        f"seed_{seed}" /
        "M2" /
        "model.pt"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"M2 checkpoint missing: {path}"
        )

    return path


# ============================================================
# 14. LOAD ENCODER
# ============================================================

def load_encoder(method, seed):

    path = find_encoder_checkpoint(
        method,
        seed
    )

    checkpoint = safe_torch_load(
        path,
        map_location="cpu"
    )

    model = MultimodalAutoencoder(
        latent_size=LATENT_DIM
    )

    # The original encoder checkpoint is expected
    # to contain the direct state dictionary.
    if (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        state_dict = checkpoint["state_dict"]

    elif (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]

    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model, path


# ============================================================
# 15. LOAD M2
# ============================================================

def load_m2(method, seed):

    path = find_m2_checkpoint(
        method,
        seed
    )

    checkpoint = safe_torch_load(
        path,
        map_location="cpu"
    )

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
                f"M2 checkpoint missing key: {key}"
            )

    if checkpoint["architecture"] != (
        "M2_backbone_interaction_fusion_head"
    ):
        raise ValueError(
            "Unexpected M2 architecture."
        )

    input_dim = int(checkpoint["input_dim"])
    h_dim = int(checkpoint["h_dim"])
    dropout = float(checkpoint["dropout"])

    if input_dim != LATENT_DIM:
        raise ValueError(
            f"Expected M2 input dimension 256, got {input_dim}"
        )

    model = M2Model(
        input_dim=input_dim,
        h_dim=h_dim,
        dropout=dropout
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model, checkpoint, path


# ============================================================
# 16. PREPARE FEATURES FOR THE 10 COMPOUNDS
# ============================================================

feature_cache = {}

print("\n" + "=" * 70)
print("GENERATING FEATURES FOR 10 COMPOUNDS")
print("=" * 70)

for _, row in df_new.iterrows():

    number = int(row["number"])
    name = str(row["name"])
    smiles = str(row["pubchem.smiles.isomeric"])

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            f"Invalid SMILES for compound {number}: {name}"
        )

    descriptor_raw = calculate_descriptors(
        smiles
    )

    morgan = calculate_morgan(
        smiles
    )

    graph = smiles_to_graph(
        smiles
    )

    feature_cache[number] = {
        "name": name,
        "smiles": smiles,
        "descriptor_raw": descriptor_raw,
        "morgan": morgan,
        "graph": graph
    }

    print(
        f"{number:02d} | {name:30s} "
        f"| Nodes={graph.x.shape[0]} "
        f"| Edges={graph.edge_index.shape[1]}"
    )


# ============================================================
# 17. RUN ALL 15 M2 + ENCODER COMBINATIONS
# ============================================================

audit_rows = []
prediction_rows = []
latent_rows = []

successful_runs = 0

print("\n" + "=" * 70)
print("RUNNING 15 ORIGINAL M2 MODELS")
print("=" * 70)


for method in METHODS:

    for seed in SEEDS:

        print("\n" + "-" * 70)
        print(
            f"METHOD: {method} | SEED: {seed}"
        )
        print("-" * 70)

        encoder_path = None
        m2_path = None
        preprocessing_path = None

        try:

            # ------------------------------------------------
            # A. Load original preprocessing
            # ------------------------------------------------

            preprocessing_path = find_preprocessing_file(
                method,
                seed
            )

            preprocessing = load_preprocessing(
                preprocessing_path
            )

            # ------------------------------------------------
            # B. Load original Encoder
            # ------------------------------------------------

            encoder, encoder_path = load_encoder(
                method,
                seed
            )

            # ------------------------------------------------
            # C. Load original M2
            # ------------------------------------------------

            m2, m2_checkpoint, m2_path = load_m2(
                method,
                seed
            )

            # ------------------------------------------------
            # D. Generate latent vectors and predictions
            # ------------------------------------------------

            model_predictions = []

            for _, row in df_new.iterrows():

                number = int(row["number"])
                name = str(row["name"])
                smiles = str(
                    row["pubchem.smiles.isomeric"]
                )

                experimental_rt = float(
                    row["rt (Seconds)"]
                )

                cached = feature_cache[number]

                descriptor = prepare_descriptor(
                    smiles,
                    preprocessing
                ).to(DEVICE)

                morgan = torch.tensor(
                    cached["morgan"],
                    dtype=torch.float32
                ).reshape(1, 2048).to(DEVICE)

                graph = Batch.from_data_list(
                    [cached["graph"]]
                ).to(DEVICE)

                with torch.no_grad():

                    latent = encoder.encode(
                        descriptor,
                        morgan,
                        graph
                    )

                    if latent.shape != (1, LATENT_DIM):
                        raise ValueError(
                            f"Unexpected latent shape: {latent.shape}"
                        )

                    predicted_rt = m2(
                        latent
                    ).reshape(-1)[0].item()

                residual = (
                    predicted_rt - experimental_rt
                )

                absolute_error = abs(residual)

                model_predictions.append(
                    predicted_rt
                )

                # --------------------------------------------
                # Save prediction row
                # --------------------------------------------

                prediction_rows.append({

                    "Method": method,

                    "Seed": seed,

                    "Compound_Number": number,

                    "Compound_Name": name,

                    "SMILES": smiles,

                    "Experimental_RT_Seconds": (
                        experimental_rt
                    ),

                    "M2_Predicted_RT_Seconds": (
                        predicted_rt
                    ),

                    "Residual_Seconds": residual,

                    "Absolute_Error_Seconds": (
                        absolute_error
                    ),

                    "Encoder_Checkpoint": str(
                        encoder_path
                    ),

                    "M2_Checkpoint": str(
                        m2_path
                    )

                })

                # --------------------------------------------
                # Save latent vector
                # --------------------------------------------

                latent_values = (
                    latent.detach()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

                latent_record = {

                    "Method": method,

                    "Seed": seed,

                    "Compound_Number": number,

                    "Compound_Name": name

                }

                for i, value in enumerate(
                    latent_values,
                    start=1
                ):

                    latent_record[
                        f"Latent_{i:03d}"
                    ] = float(value)

                latent_rows.append(
                    latent_record
                )

            # ------------------------------------------------
            # E. Calculate baseline summary
            # ------------------------------------------------

            experimental_values = (
                df_new["rt (Seconds)"]
                .to_numpy(dtype=float)
            )

            predicted_values = np.asarray(
                model_predictions,
                dtype=float
            )

            mae = float(
                np.mean(
                    np.abs(
                        predicted_values -
                        experimental_values
                    )
                )
            )

            rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            predicted_values -
                            experimental_values
                        ) ** 2
                    )
                )
            )

            bias = float(
                np.mean(
                    predicted_values -
                    experimental_values
                )
            )

            audit_rows.append({

                "Method": method,

                "Seed": seed,

                "Status": "PASS",

                "Latent_Dimension": LATENT_DIM,

                "M2_Input_Dimension": (
                    m2_checkpoint["input_dim"]
                ),

                "M2_Hidden_Dimension": (
                    m2_checkpoint["h_dim"]
                ),

                "Preprocessing_Fit_On": (
                    preprocessing["fit_on"]
                ),

                "Number_of_Compounds": len(df_new),

                "Number_of_Predictions": len(
                    model_predictions
                ),

                "Baseline_MAE_Seconds": mae,

                "Baseline_RMSE_Seconds": rmse,

                "Baseline_Bias_Seconds": bias,

                "Encoder_Checkpoint": str(
                    encoder_path
                ),

                "M2_Checkpoint": str(
                    m2_path
                ),

                "Preprocessing_File": str(
                    preprocessing_path
                )

            })

            successful_runs += 1

            print(
                f"PASS | {method} Seed {seed}"
            )

            print(
                f"MAE  = {mae:.4f} seconds"
            )

            print(
                f"RMSE = {rmse:.4f} seconds"
            )

            print(
                f"Bias = {bias:.4f} seconds"
            )

        except Exception as e:

            audit_rows.append({

                "Method": method,

                "Seed": seed,

                "Status": "FAIL",

                "Error": str(e),

                "Latent_Dimension": LATENT_DIM

            })

            print(
                f"FAIL | {method} Seed {seed}"
            )

            print(
                "Error:", str(e)
            )

            raise


# ============================================================
# 18. CREATE OUTPUT DATAFRAMES
# ============================================================

audit_df = pd.DataFrame(
    audit_rows
)

prediction_df = pd.DataFrame(
    prediction_rows
)

latent_df = pd.DataFrame(
    latent_rows
)


# ============================================================
# 19. FINAL INTEGRITY CHECKS
# ============================================================

expected_models = (
    len(METHODS) * len(SEEDS)
)

expected_predictions = (
    expected_models * len(df_new)
)

if successful_runs != expected_models:

    raise RuntimeError(
        f"Expected {expected_models} successful models, "
        f"got {successful_runs}."
    )

if len(prediction_df) != expected_predictions:

    raise RuntimeError(
        f"Expected {expected_predictions} predictions, "
        f"got {len(prediction_df)}."
    )

if len(latent_df) != expected_predictions:

    raise RuntimeError(
        f"Expected {expected_predictions} latent vectors, "
        f"got {len(latent_df)}."
    )

if audit_df["Status"].ne("PASS").any():

    raise RuntimeError(
        "At least one model failed."
    )

if prediction_df[
    "M2_Predicted_RT_Seconds"
].isna().any():

    raise RuntimeError(
        "Missing baseline predictions."
    )

latent_columns = [
    col for col in latent_df.columns
    if col.startswith("Latent_")
]

if len(latent_columns) != LATENT_DIM:

    raise RuntimeError(
        "Latent dimension integrity check failed."
    )

if not np.isfinite(
    latent_df[latent_columns].to_numpy()
).all():

    raise RuntimeError(
        "Non-finite latent values detected."
    )


# ============================================================
# 20. SAVE OUTPUTS
# ============================================================

def save_csv_safely(df, path):

    temp_path = path.with_name(
        path.stem + ".tmp" + path.suffix
    )

    df.to_csv(
        temp_path,
        index=False,
        encoding=CSV_ENCODING
    )

    os.replace(
        temp_path,
        path
    )


audit_path = (
    OUTPUT_DIR /
    "Step1D_Model_Readiness_Audit.csv"
)

prediction_path = (
    OUTPUT_DIR /
    "Step1D_Baseline_Predictions_150.csv"
)

latent_path = (
    OUTPUT_DIR /
    "Step1D_Latent_Vectors_150.csv"
)

summary_path = (
    OUTPUT_DIR /
    "Step1D_Summary.json"
)

save_csv_safely(
    audit_df,
    audit_path
)

save_csv_safely(
    prediction_df,
    prediction_path
)

save_csv_safely(
    latent_df,
    latent_path
)


# ============================================================
# 21. SUMMARY JSON
# ============================================================

summary = {

    "Step": "Step 1D",

    "Purpose": (
        "Integrated Readiness Audit and Baseline Prediction"
    ),

    "Status": "PASS",

    "Number_of_Methods": len(METHODS),

    "Number_of_Seeds": len(SEEDS),

    "Number_of_Original_M2_Models": (
        expected_models
    ),

    "Number_of_New_Compounds": len(df_new),

    "Number_of_Baseline_Predictions": (
        len(prediction_df)
    ),

    "Number_of_Latent_Vectors": (
        len(latent_df)
    ),

    "Latent_Dimension": LATENT_DIM,

    "RT_Unit": "Seconds",

    "RT_Used_As_Model_Input": False,

    "Fine_Tuning_Performed": False,

    "M3_Created": False,

    "Original_M2_Modified": False,

    "Original_Encoder_Modified": False,

    "Original_Train_Test_Modified": False,

    "Preprocessing_Refitted": False,

    "Successful_Model_Runs": successful_runs,

    "Output_Directory": str(OUTPUT_DIR),

    "Output_Files": [

        audit_path.name,

        prediction_path.name,

        latent_path.name,

        summary_path.name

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
# 22. FINAL REPORT
# ============================================================

print("\n")
print("=" * 70)
print("STEP 1D COMPLETED")
print("=" * 70)

print(
    f"Successful M2 models: "
    f"{successful_runs}/{expected_models}"
)

print(
    f"New compounds: {len(df_new)}"
)

print(
    f"Baseline predictions: {len(prediction_df)}"
)

print(
    f"Latent vectors: {len(latent_df)}"
)

print(
    f"Latent dimension: {LATENT_DIM}"
)

print("\nOUTPUT FILES")

print(audit_path)
print(prediction_path)
print(latent_path)
print(summary_path)

print("\nMODEL AUDIT")

print(
    audit_df[
        [
            "Method",
            "Seed",
            "Status",
            "Baseline_MAE_Seconds",
            "Baseline_RMSE_Seconds"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("IMPORTANT")
print("=" * 70)

print("This step did NOT create M3.")
print("This step did NOT fine-tune any model.")
print("All original M2 checkpoints were loaded read-only.")
print("Original Train/Test files were not used or modified.")
print("RT was used only as the prediction target for evaluation.")
print("=" * 70)
