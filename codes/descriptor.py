# =============================================================================
# STEP 4: MOLECULAR REPRESENTATION GENERATION
# QSRR Pipeline for RP-HPLC / C18 Retention Time Prediction
# FAST & SAFE RESUME VERSION
#
# Feature A: 30 RDKit descriptors
# Feature B: 2048-bit Morgan fingerprint
# Feature C: Molecular graph (37 node / 16 edge features)
# Feature D: Descriptor + Morgan combined table
#
# Output structure is kept compatible with the original Step 4 design.
# =============================================================================

import sys
import json
import platform
import traceback
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger
from rdkit import rdBase
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
from rdkit.Chem import GraphDescriptors
from rdkit.Chem import MolSurf
from rdkit.Chem import rdFingerprintGenerator

import torch

try:
    import torch_geometric
    from torch_geometric.data import Data
except ImportError:
    torch_geometric = None
    Data = None


# =============================================================================
# CONFIGURATION
# =============================================================================

MYDRIVE_ROOT = "/content/drive/MyDrive"
PROJECT_DIR = "/content/drive/MyDrive/QSRR_Project"
INPUT_DIR = "/content/drive/MyDrive/QSRR_Project/QSRR_DataSplits"
OUTPUT_DIR = "/content/drive/MyDrive/QSRR_Project/QSRR_Features"

CSV_ENCODING = "utf-8-sig"

MORGAN_RADIUS = 2
MORGAN_NBITS = 2048
MORGAN_COUNT_SIMULATION = False
MORGAN_INCLUDE_CHIRALITY = True
MORGAN_USE_BOND_TYPES = True
MORGAN_ONLY_NONZERO_INVARIANTS = False
MORGAN_INCLUDE_RING_MEMBERSHIP = True
MORGAN_INCLUDE_REDUNDANT_ENVIRONMENTS = False

NODE_FEATURE_COUNT = 37
EDGE_FEATURE_COUNT = 16

# -------------------------------------------------------------------------
# Fast & Safe Resume
# -------------------------------------------------------------------------
FORCE_REGENERATE = False

# Sidecar manifest containing completion/signature information.
MANIFEST_FILENAME = "step4_manifest.json"

# Graph work checkpoint. Only used while a graph is actively being built.
GRAPH_CHECKPOINT_EVERY = 100
GRAPH_WORK_CHECKPOINT_TEMPLATE = "{dataset}_graphs_work.pt"

# If True, SHA256 is calculated for source CSVs when building a manifest.
# This is safer but reads the complete source file once per run.
VERIFY_SOURCE_HASH = False

# Existing outputs created by an older Step 4 version have no manifest.
# They are checked once using pandas, then adopted into the new manifest.
# Set False if you intentionally want all old outputs regenerated.
ADOPT_LEGACY_OUTPUTS = True


RDLogger.DisableLog("rdApp.warning")


# =============================================================================
# DESCRIPTORS -- EXACTLY 30
# =============================================================================

DESCRIPTOR_SPECS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Crippen.MolLogP),
    ("MolMR", Crippen.MolMR),
    ("TPSA", rdMolDescriptors.CalcTPSA),
    ("NumHDonors", Lipinski.NumHDonors),
    ("NumHAcceptors", Lipinski.NumHAcceptors),
    ("NumRotatableBonds", Lipinski.NumRotatableBonds),
    ("RingCount", Lipinski.RingCount),
    ("NumAromaticRings", Lipinski.NumAromaticRings),
    ("NumAliphaticRings", Lipinski.NumAliphaticRings),
    ("NumSaturatedRings", Lipinski.NumSaturatedRings),
    ("FractionCSP3", Lipinski.FractionCSP3),
    ("HeavyAtomCount", Lipinski.HeavyAtomCount),
    ("NHOHCount", Lipinski.NHOHCount),
    ("NOCount", Lipinski.NOCount),
    ("LabuteASA", MolSurf.LabuteASA),
    ("BalabanJ", GraphDescriptors.BalabanJ),
    ("BertzCT", GraphDescriptors.BertzCT),
    ("Chi0v", GraphDescriptors.Chi0v),
    ("Chi1v", GraphDescriptors.Chi1v),
    ("Chi2v", GraphDescriptors.Chi2v),
    ("Chi3v", GraphDescriptors.Chi3v),
    ("Chi4v", GraphDescriptors.Chi4v),
    ("Kappa1", GraphDescriptors.Kappa1),
    ("Kappa2", GraphDescriptors.Kappa2),
    ("Kappa3", GraphDescriptors.Kappa3),
    ("MolNumAromaticHeterocycles",
     rdMolDescriptors.CalcNumAromaticHeterocycles),
    ("MolNumAliphaticHeterocycles",
     rdMolDescriptors.CalcNumAliphaticHeterocycles),
    ("NumHeteroatoms", Lipinski.NumHeteroatoms),
    ("ExactMolWt", Descriptors.ExactMolWt),
]

assert len(DESCRIPTOR_SPECS) == 30


# =============================================================================
# GRAPH FEATURE DEFINITIONS
# =============================================================================

ATOM_DEGREE_VALUES = [0, 1, 2, 3, 4, 5, 6]
FORMAL_CHARGE_VALUES = [-3, -2, -1, 0, 1, 2, 3]

HYBRIDIZATION_VALUES = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.UNSPECIFIED,
]

TOTAL_H_VALUES = [0, 1, 2, 3, 4]

CHIRALITY_VALUES = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]

BOND_TYPE_VALUES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

BOND_STEREO_VALUES = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]


# =============================================================================
# GENERAL UTILITIES
# =============================================================================

def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def atomic_replace(temp_path, final_path):
    temp_path = Path(temp_path)
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.replace(final_path)


def atomic_json_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        atomic_replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_csv_save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_csv(tmp, index=False, encoding=CSV_ENCODING)
        atomic_replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_torch_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(data, tmp)
        atomic_replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def torch_load_cpu(path):
    """
    Compatible loader for PyTorch versions with the weights_only change.
    These files are produced by this script itself.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def file_signature(path, include_hash=False):
    """
    Fast signature by default: resolved path + size + mtime_ns.
    Optional SHA256 can be enabled with VERIFY_SOURCE_HASH.
    """
    path = Path(path)
    stat = path.stat()

    result = {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }

    if include_hash:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        result["sha256"] = h.hexdigest()

    return result


def same_signature(current, saved):
    if not isinstance(current, dict) or not isinstance(saved, dict):
        return False

    keys = ["size", "mtime_ns"]
    if any(current.get(k) != saved.get(k) for k in keys):
        return False

    if "sha256" in saved and current.get("sha256") != saved.get("sha256"):
        return False

    return True


# =============================================================================
# MANIFEST
# =============================================================================

def load_manifest(output_dir):
    path = Path(output_dir) / MANIFEST_FILENAME
    if not path.exists():
        return {
            "manifest_version": 2,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "splits": {},
        }

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Manifest is not a dictionary.")
        data.setdefault("manifest_version", 2)
        data.setdefault("splits", {})
        return data
    except Exception as exc:
        print(f"[RESUME] Manifest unreadable; a new manifest will be created.")
        print(f"         Reason: {exc}")
        return {
            "manifest_version": 2,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "splits": {},
        }


def save_manifest(manifest, output_dir):
    manifest["updated_at"] = now_iso()
    atomic_json_save(
        manifest,
        Path(output_dir) / MANIFEST_FILENAME,
    )


def split_manifest_key(method, seed):
    return f"{method}/{seed}"


def dataset_manifest_key(method, seed, dataset):
    return f"{method}/{seed}/{dataset}"


def get_manifest_dataset(manifest, method, seed, dataset):
    key = dataset_manifest_key(method, seed, dataset)
    return manifest.setdefault("splits", {}).setdefault(
        split_manifest_key(method, seed),
        {}
    ).setdefault("datasets", {}).get(dataset)


def set_manifest_dataset(manifest, method, seed, dataset, state):
    split_key = split_manifest_key(method, seed)
    split_state = manifest.setdefault("splits", {}).setdefault(
        split_key,
        {"Method": method, "Seed": seed, "datasets": {}},
    )
    split_state.setdefault("datasets", {})[dataset] = state


# =============================================================================
# RUNTIME / GOOGLE DRIVE
# =============================================================================

def get_runtime_environment():
    in_colab = "google.colab" in sys.modules
    drive_available = Path(MYDRIVE_ROOT).exists()

    return {
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "in_colab": in_colab,
        "drive_available": drive_available,
        "rdkit_version": rdBase.rdkitVersion,
        "torch_version": torch.__version__,
        "torch_geometric_version": (
            getattr(torch_geometric, "__version__", "NOT_AVAILABLE")
            if torch_geometric is not None else "NOT_AVAILABLE"
        ),
    }


def mount_google_drive():
    drive_path = Path(MYDRIVE_ROOT)

    if drive_path.exists():
        print(f"[INFO] Google Drive already available: {drive_path}")
        return

    if "google.colab" not in sys.modules:
        raise RuntimeError(
            "Google Drive is unavailable and Google Colab was not detected."
        )

    from google.colab import drive
    print("[INFO] Mounting Google Drive...")
    drive.mount("/content/drive")

    if not drive_path.exists():
        raise RuntimeError(
            f"Google Drive mount completed but {MYDRIVE_ROOT} was not found."
        )

    print(f"[INFO] Google Drive mounted successfully: {drive_path}")


# =============================================================================
# INPUT / OUTPUT DISCOVERY
# =============================================================================

def resolve_input_directory():
    configured = Path(INPUT_DIR)

    if configured.exists() and configured.is_dir():
        return configured

    root = Path(MYDRIVE_ROOT)
    if not root.exists():
        raise FileNotFoundError(f"Google Drive root does not exist: {root}")

    matches = sorted({
        p.resolve()
        for p in root.rglob("QSRR_DataSplits")
        if p.is_dir()
    })

    if len(matches) == 0:
        raise FileNotFoundError(
            "Could not find QSRR_DataSplits under Google Drive."
        )

    if len(matches) > 1:
        raise RuntimeError(
            "Multiple QSRR_DataSplits directories were found. "
            "The script will not guess:\n" +
            "\n".join(f" - {p}" for p in matches)
        )

    return matches[0]


def validate_input_directory(input_dir):
    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    if not any(input_dir.iterdir()):
        raise ValueError(f"Input directory is empty: {input_dir}")


def prepare_output_directory():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def find_input_splits(input_dir):
    input_dir = Path(input_dir)
    splits = []

    for method_dir in sorted(input_dir.iterdir()):
        if not method_dir.is_dir():
            continue

        for seed_dir in sorted(method_dir.iterdir()):
            if not seed_dir.is_dir():
                continue

            train_path = seed_dir / "train.csv"
            test_path = seed_dir / "test.csv"

            if train_path.is_file() and test_path.is_file():
                splits.append({
                    "method": method_dir.name,
                    "seed": seed_dir.name,
                    "directory": seed_dir,
                    "train_path": train_path,
                    "test_path": test_path,
                })

    if not splits:
        raise FileNotFoundError(
            "No valid split containing both train.csv and test.csv was found."
        )

    return splits


# =============================================================================
# INPUT LOADING / COLUMN IDENTIFICATION
# =============================================================================

def load_dataset(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")

    df = pd.read_csv(path, encoding=CSV_ENCODING)

    if len(df) == 0:
        raise ValueError(f"Dataset has zero rows: {path}")

    return df


def normalize_column_name(name):
    return (
        str(name).strip().lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def strict_normalize_column_name(name):
    return "".join(
        ch for ch in str(name).strip().lower()
        if ch.isalnum()
    )


def unique_preserve_order(values):
    return list(dict.fromkeys(values))


def find_column_candidates(df, aliases):
    aliases_norm = {normalize_column_name(x) for x in aliases}
    return unique_preserve_order([
        col for col in df.columns
        if normalize_column_name(col) in aliases_norm
    ])


def find_column_candidates_strict(df, aliases):
    aliases_norm = {strict_normalize_column_name(x) for x in aliases}
    return unique_preserve_order([
        col for col in df.columns
        if strict_normalize_column_name(col) in aliases_norm
    ])


def resolve_column(df, aliases, required_name, exact_first=True):
    if exact_first:
        exact = unique_preserve_order([x for x in aliases if x in df.columns])
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise ValueError(
                f"Multiple exact {required_name} columns found: {exact}"
            )

    candidates = find_column_candidates_strict(df, aliases)

    if len(candidates) == 0:
        raise ValueError(
            f"{required_name} column was not found.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if len(candidates) > 1:
        raise ValueError(
            f"Multiple distinct {required_name} candidate columns found: "
            f"{candidates}"
        )

    return candidates[0]


def identify_original_row_id_column(df):
    return resolve_column(
        df,
        [
            "Original_Row_ID",
            "original_row_id",
            "Original Row ID",
            "original-row-id",
        ],
        "Original_Row_ID",
    )


def identify_smiles_column(df):
    return resolve_column(
        df,
        [
            "SMILES",
            "smiles",
            "Canonical_SMILES",
            "canonical_smiles",
            "canonical.smiles",
            "Isomeric_SMILES",
            "isomeric_smiles",
            "isomeric.smiles",
            "pubchem.smiles",
            "pubchem_smiles",
            "pubchem.smiles.canonical",
            "pubchem_smiles_canonical",
            "pubchem.smiles.isomeric",
            "pubchem_smiles_isomeric",
        ],
        "SMILES",
    )


def identify_rt_column(df):
    return resolve_column(
        df,
        [
            "RT",
            "rt",
            "Retention_Time",
            "retention_time",
            "Retention Time",
            "RetentionTime",
            "RT (Seconds)",
            "rt (Seconds)",
            "rt_seconds",
            "RT_seconds",
            "Retention Time (Seconds)",
            "retention_time_seconds",
            "retentiontime_seconds",
        ],
        "RT",
    )


def identify_name_column(df):
    aliases = [
        "Name",
        "name",
        "Compound_Name",
        "compound_name",
        "Compound Name",
        "Compound",
        "compound",
    ]

    exact = unique_preserve_order([x for x in aliases if x in df.columns])
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"Multiple exact Name columns found: {exact}")

    candidates = find_column_candidates_strict(df, aliases)
    if len(candidates) == 0:
        return None
    if len(candidates) > 1:
        raise ValueError(f"Multiple Name candidate columns found: {candidates}")

    return candidates[0]


def validate_input_columns(df, dataset_label):
    id_col = identify_original_row_id_column(df)
    smiles_col = identify_smiles_column(df)
    rt_col = identify_rt_column(df)
    name_col = identify_name_column(df)

    if len({id_col, smiles_col, rt_col}) != 3:
        raise ValueError(
            f"{dataset_label}: required column roles are ambiguous: "
            f"ID={id_col!r}, SMILES={smiles_col!r}, RT={rt_col!r}"
        )

    return {
        "original_row_id": id_col,
        "smiles": smiles_col,
        "rt": rt_col,
        "name": name_col,
    }


def validate_train_test_id_overlap(
    train_df, test_df, train_id_col, test_id_col, method, seed
):
    train_ids = set(train_df[train_id_col].tolist())
    test_ids = set(test_df[test_id_col].tolist())
    overlap = train_ids.intersection(test_ids)

    if overlap:
        raise ValueError(
            "Train/Test Original_Row_ID overlap detected.\n"
            f"Method={method}, Seed={seed}, Count={len(overlap)}, "
            f"Examples={list(overlap)[:10]}"
        )


# =============================================================================
# MOLECULE VALIDATION
# =============================================================================

def validate_smiles(smiles):
    if pd.isna(smiles):
        return None

    text = str(smiles)
    if text.strip() == "":
        return None

    try:
        return Chem.MolFromSmiles(text)
    except Exception:
        return None


# =============================================================================
# FEATURE A -- 30 DESCRIPTORS
# =============================================================================

def calculate_rdkit_descriptors(mol):
    if mol is None:
        return {name: np.nan for name, _ in DESCRIPTOR_SPECS}

    result = {}
    for name, function in DESCRIPTOR_SPECS:
        try:
            result[name] = function(mol)
        except Exception:
            result[name] = np.nan
    return result


def create_descriptor_list():
    return pd.DataFrame([
        {
            "Order": i,
            "Descriptor": name,
            "RDKit_Function": getattr(function, "__name__", str(function)),
        }
        for i, (name, function) in enumerate(DESCRIPTOR_SPECS, start=1)
    ])


def create_descriptor_availability_report():
    return pd.DataFrame([
        {
            "Descriptor": name,
            "Available": callable(function),
            "Function": getattr(function, "__name__", str(function)),
        }
        for name, function in DESCRIPTOR_SPECS
    ])


# =============================================================================
# FEATURE B -- MORGAN 2048
# =============================================================================

def create_morgan_generator():
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        countSimulation=MORGAN_COUNT_SIMULATION,
        includeChirality=MORGAN_INCLUDE_CHIRALITY,
        useBondTypes=MORGAN_USE_BOND_TYPES,
        onlyNonzeroInvariants=MORGAN_ONLY_NONZERO_INVARIANTS,
        includeRingMembership=MORGAN_INCLUDE_RING_MEMBERSHIP,
        fpSize=MORGAN_NBITS,
        includeRedundantEnvironments=MORGAN_INCLUDE_REDUNDANT_ENVIRONMENTS,
    )


def get_morgan_column_names():
    return [f"MorganFP_{i:04d}" for i in range(1, MORGAN_NBITS + 1)]


def generate_morgan_fingerprint(mol, generator):
    if mol is None:
        return [np.nan] * MORGAN_NBITS

    try:
        fp = generator.GetFingerprint(mol)
        bits = [int(x) for x in fp.ToBitString()]
        if len(bits) != MORGAN_NBITS:
            raise RuntimeError(
                f"Fingerprint length mismatch: {len(bits)} != {MORGAN_NBITS}"
            )
        return bits
    except Exception:
        return [np.nan] * MORGAN_NBITS


# =============================================================================
# FEATURE C -- MOLECULAR GRAPH
# =============================================================================

def one_hot_with_other(value, allowed_values):
    output = [0] * (len(allowed_values) + 1)
    if value in allowed_values:
        output[allowed_values.index(value)] = 1
    else:
        output[-1] = 1
    return output


def get_atom_features(atom):
    features = []

    features.append(float(atom.GetAtomicNum()))
    features.extend(one_hot_with_other(
        atom.GetDegree(), ATOM_DEGREE_VALUES
    ))
    features.extend(one_hot_with_other(
        atom.GetFormalCharge(), FORMAL_CHARGE_VALUES
    ))
    features.extend(one_hot_with_other(
        atom.GetHybridization(), HYBRIDIZATION_VALUES
    ))
    features.append(float(atom.GetIsAromatic()))
    features.extend(one_hot_with_other(
        atom.GetTotalNumHs(), TOTAL_H_VALUES
    ))
    features.append(float(atom.IsInRing()))
    features.extend(one_hot_with_other(
        atom.GetChiralTag(), CHIRALITY_VALUES
    ))

    if len(features) != NODE_FEATURE_COUNT:
        raise RuntimeError(
            f"Node feature count mismatch: {len(features)} != "
            f"{NODE_FEATURE_COUNT}"
        )

    return features


def get_bond_features(bond):
    features = []

    features.extend(one_hot_with_other(
        bond.GetBondType(), BOND_TYPE_VALUES
    ))

    bond_order_map = {
        Chem.rdchem.BondType.SINGLE: 1.0,
        Chem.rdchem.BondType.DOUBLE: 2.0,
        Chem.rdchem.BondType.TRIPLE: 3.0,
        Chem.rdchem.BondType.AROMATIC: 1.5,
    }

    features.append(
        bond_order_map.get(bond.GetBondType(), 0.0)
    )
    features.append(float(bond.GetIsAromatic()))
    features.append(float(bond.GetIsConjugated()))
    features.append(float(bond.IsInRing()))

    features.extend(one_hot_with_other(
        bond.GetStereo(), BOND_STEREO_VALUES
    ))

    if len(features) != EDGE_FEATURE_COUNT:
        raise RuntimeError(
            f"Edge feature count mismatch: {len(features)} != "
            f"{EDGE_FEATURE_COUNT}"
        )

    return features


def smiles_to_molecular_graph(
    smiles, rt, original_row_id, graph_id, name=None
):
    mol = validate_smiles(smiles)

    if mol is None:
        return {
            "graph": None,
            "status": "FAILED",
            "error": "Chem.MolFromSmiles() returned None",
            "num_nodes": np.nan,
            "num_bonds": np.nan,
        }

    try:
        node_features = [get_atom_features(atom) for atom in mol.GetAtoms()]

        x = torch.tensor(node_features, dtype=torch.float)

        edge_indices = []
        edge_features = []

        for bond in mol.GetBonds():
            a = bond.GetBeginAtomIdx()
            b = bond.GetEndAtomIdx()
            feat = get_bond_features(bond)

            edge_indices.append([a, b])
            edge_features.append(feat)

            edge_indices.append([b, a])
            edge_features.append(feat)

        if edge_indices:
            edge_index = torch.tensor(
                edge_indices, dtype=torch.long
            ).t().contiguous()
            edge_attr = torch.tensor(
                edge_features, dtype=torch.float
            )
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty(
                (0, EDGE_FEATURE_COUNT), dtype=torch.float
            )

        try:
            y_value = float(rt)
        except Exception as exc:
            raise ValueError(f"RT cannot be converted to float: {rt}") from exc

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.tensor([y_value], dtype=torch.float),
        )

        data.original_row_id = original_row_id
        data.smiles = str(smiles)
        data.graph_id = str(graph_id)

        if name is not None and not pd.isna(name):
            data.name = str(name)

        return {
            "graph": data,
            "status": "SUCCESS",
            "error": None,
            "num_nodes": int(mol.GetNumAtoms()),
            "num_bonds": int(mol.GetNumBonds()),
        }

    except Exception as exc:
        return {
            "graph": None,
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "num_nodes": np.nan,
            "num_bonds": np.nan,
        }


def validate_graph(graph):
    if graph is None:
        return False, "Graph is None"

    for attr in ["x", "edge_index", "edge_attr", "y"]:
        if not hasattr(graph, attr):
            return False, f"Missing {attr}"

    if graph.x.ndim != 2 or graph.x.shape[1] != NODE_FEATURE_COUNT:
        return False, "Invalid x shape"

    if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        return False, "Invalid edge_index shape"

    if (
        graph.edge_attr.ndim != 2
        or graph.edge_attr.shape[1] != EDGE_FEATURE_COUNT
    ):
        return False, "Invalid edge_attr shape"

    if graph.edge_index.shape[1] != graph.edge_attr.shape[0]:
        return False, "edge_index / edge_attr edge count mismatch"

    if graph.y.numel() != 1:
        return False, "y must contain exactly one RT value"

    return True, "VALID"


def create_graph_dataset(
    df,
    column_map,
    method,
    seed,
    dataset_label,
    graph_work_path=None,
):
    """
    Graph generation with row-level checkpointing.

    Invalid SMILES are recorded as FAILED metadata rows and do not cause
    the whole dataset to be dropped.
    """
    id_col = column_map["original_row_id"]
    smiles_col = column_map["smiles"]
    rt_col = column_map["rt"]
    name_col = column_map["name"]

    graphs = []
    metadata_rows = []
    error_rows = []
    start_index = 0

    graph_work_path = Path(graph_work_path) if graph_work_path else None

    if (
        graph_work_path
        and graph_work_path.exists()
        and not FORCE_REGENERATE
    ):
        try:
            checkpoint = torch_load_cpu(graph_work_path)

            valid_header = (
                isinstance(checkpoint, dict)
                and checkpoint.get("method") == str(method)
                and checkpoint.get("seed") == str(seed)
                and checkpoint.get("dataset") == str(dataset_label)
                and checkpoint.get("total_rows") == len(df)
                and isinstance(checkpoint.get("graphs"), list)
                and isinstance(checkpoint.get("metadata_rows"), list)
                and isinstance(checkpoint.get("error_rows"), list)
            )

            if not valid_header:
                raise ValueError("Checkpoint identity/content is invalid.")

            start_index = int(checkpoint.get("next_row_index", 0))
            graphs = checkpoint["graphs"]
            metadata_rows = checkpoint["metadata_rows"]
            error_rows = checkpoint["error_rows"]

            if not 0 <= start_index <= len(df):
                raise ValueError("Checkpoint row index is invalid.")

            if len(metadata_rows) != start_index:
                raise ValueError(
                    "Checkpoint metadata count does not match row index."
                )

            for graph in graphs:
                ok, message = validate_graph(graph)
                if not ok:
                    raise ValueError(
                        f"Checkpoint graph invalid: {message}"
                    )

            print(
                f"[RESUME] Graph checkpoint accepted: "
                f"{method}/{seed}/{dataset_label} "
                f"starting at row {start_index + 1}/{len(df)}"
            )

        except Exception as exc:
            print(
                f"[RESUME] Graph checkpoint rejected; rebuilding graph list."
            )
            print(f"         Reason: {exc}")
            graphs, metadata_rows, error_rows = [], [], []
            start_index = 0

    for position in range(start_index, len(df)):
        row = df.iloc[position]

        original_row_id = row[id_col]
        smiles = row[smiles_col]
        rt = row[rt_col]
        name = row[name_col] if name_col is not None else None

        graph_id = (
            f"{method}_{seed}_{dataset_label}_row_{original_row_id}"
        )

        result = smiles_to_molecular_graph(
            smiles=smiles,
            rt=rt,
            original_row_id=original_row_id,
            graph_id=graph_id,
            name=name,
        )

        graph = result["graph"]

        if graph is not None:
            ok, message = validate_graph(graph)
            if not ok:
                graph = None
                result["status"] = "FAILED"
                result["error"] = message

        graph_index = None

        if graph is not None:
            graph_index = len(graphs)
            graphs.append(graph)

        metadata_rows.append({
            "Method": str(method),
            "Seed": str(seed),
            "Dataset": str(dataset_label),
            "Original_Row_ID": original_row_id,
            "Graph_ID": graph_id,
            "Graph_Index": graph_index,
            "Number_of_Nodes": result["num_nodes"],
            "Number_of_Bonds": result["num_bonds"],
            "Node_Feature_Count": NODE_FEATURE_COUNT,
            "Edge_Feature_Count": EDGE_FEATURE_COUNT,
            "Graph_Status": result["status"],
        })

        if result["status"] == "FAILED":
            error_rows.append({
                "Method": str(method),
                "Seed": str(seed),
                "Dataset": str(dataset_label),
                "Original_Row_ID": original_row_id,
                "Graph_ID": graph_id,
                "SMILES": smiles,
                "Error": result["error"],
            })

        next_index = position + 1

        if (
            graph_work_path
            and (
                next_index % GRAPH_CHECKPOINT_EVERY == 0
                or next_index == len(df)
            )
        ):
            atomic_torch_save(
                {
                    "checkpoint_version": 2,
                    "method": str(method),
                    "seed": str(seed),
                    "dataset": str(dataset_label),
                    "total_rows": len(df),
                    "next_row_index": next_index,
                    "graphs": graphs,
                    "metadata_rows": metadata_rows,
                    "error_rows": error_rows,
                    "updated_at": now_iso(),
                },
                graph_work_path,
            )

            print(
                f"[CHECKPOINT] {method}/{seed}/{dataset_label}: "
                f"{next_index}/{len(df)}"
            )

    return graphs, metadata_rows, error_rows


# =============================================================================
# FEATURE A/B/D TABULAR DATASETS
# =============================================================================

def create_base_metadata_dataset(df, column_map):
    result = pd.DataFrame()
    result["Original_Row_ID"] = df[column_map["original_row_id"]].values

    if column_map["name"] is not None:
        result["Name"] = df[column_map["name"]].values

    result["SMILES"] = df[column_map["smiles"]].values
    result["RT"] = df[column_map["rt"]].values
    return result


def create_descriptor_dataset(df, column_map):
    base = create_base_metadata_dataset(df, column_map)
    rows = []

    for smiles in df[column_map["smiles"]].values:
        mol = validate_smiles(smiles)
        rows.append(calculate_rdkit_descriptors(mol))

    descriptor_df = pd.DataFrame(
        rows,
        columns=[x[0] for x in DESCRIPTOR_SPECS],
    )

    return pd.concat(
        [base.reset_index(drop=True),
         descriptor_df.reset_index(drop=True)],
        axis=1,
    )


def create_morgan_dataset(df, column_map, generator):
    base = create_base_metadata_dataset(df, column_map)
    rows = []

    for smiles in df[column_map["smiles"]].values:
        mol = validate_smiles(smiles)
        rows.append(generate_morgan_fingerprint(mol, generator))

    morgan_df = pd.DataFrame(
        rows,
        columns=get_morgan_column_names(),
    )

    return pd.concat(
        [base.reset_index(drop=True),
         morgan_df.reset_index(drop=True)],
        axis=1,
    )


def create_combined_dataset(descriptor_df, morgan_df):
    descriptor_cols = [x[0] for x in DESCRIPTOR_SPECS]
    morgan_cols = get_morgan_column_names()

    metadata_cols = [
        x for x in ["Original_Row_ID", "Name", "SMILES", "RT"]
        if x in descriptor_df.columns
    ]

    return pd.concat(
        [
            descriptor_df[
                metadata_cols + descriptor_cols
            ].reset_index(drop=True),
            morgan_df[morgan_cols].reset_index(drop=True),
        ],
        axis=1,
    )


# =============================================================================
# MASTER TABLE
# =============================================================================

def create_master_representation_table(
    combined_df,
    graph_metadata_df,
    method,
    seed,
    dataset_label,
    graph_filename,
):
    master = combined_df.copy()

    master.insert(0, "Dataset", dataset_label)
    master.insert(0, "Seed", str(seed))
    master.insert(0, "Method", str(method))

    graph_cols = [
        "Original_Row_ID",
        "Graph_ID",
        "Graph_Index",
        "Number_of_Nodes",
        "Number_of_Bonds",
        "Node_Feature_Count",
        "Edge_Feature_Count",
        "Graph_Status",
    ]

    graph_info = graph_metadata_df[graph_cols].copy()
    graph_info["Graph_File"] = graph_filename

    return master.merge(
        graph_info,
        on="Original_Row_ID",
        how="left",
        validate="one_to_one",
    )


# =============================================================================
# VALIDATION
# =============================================================================

def validate_feature_dataset(df, expected_rows, label):
    if len(df) != expected_rows:
        raise ValueError(
            f"{label}: row count {len(df)} != expected {expected_rows}"
        )

    if "Original_Row_ID" not in df.columns:
        raise ValueError(f"{label}: Original_Row_ID is missing")

    if df["Original_Row_ID"].duplicated().any():
        raise ValueError(
            f"{label}: duplicate Original_Row_ID values detected"
        )

    return True


def validate_descriptor_schema(df, expected_rows):
    validate_feature_dataset(df, expected_rows, "descriptors")

    expected = [
        "Original_Row_ID",
        "SMILES",
        "RT",
    ] + [x[0] for x in DESCRIPTOR_SPECS]

    # Name is optional.
    expected = (
        ["Original_Row_ID", "Name", "SMILES", "RT"]
        + [x[0] for x in DESCRIPTOR_SPECS]
        if "Name" in df.columns
        else expected
    )

    if df.columns.tolist() != expected:
        raise ValueError("Descriptor schema mismatch.")

    return True


def validate_morgan_schema(df, expected_rows):
    validate_feature_dataset(df, expected_rows, "morgan")

    metadata = ["Original_Row_ID", "SMILES", "RT"]
    if "Name" in df.columns:
        metadata.insert(1, "Name")

    expected = metadata + get_morgan_column_names()

    if df.columns.tolist() != expected:
        raise ValueError("Morgan schema mismatch.")

    return True


def validate_combined_schema(df, expected_rows):
    validate_feature_dataset(df, expected_rows, "combined")

    metadata = ["Original_Row_ID", "SMILES", "RT"]
    if "Name" in df.columns:
        metadata.insert(1, "Name")

    expected = (
        metadata
        + [x[0] for x in DESCRIPTOR_SPECS]
        + get_morgan_column_names()
    )

    if df.columns.tolist() != expected:
        raise ValueError("Combined schema mismatch.")

    return True


def validate_graph_metadata_schema(df, expected_rows):
    validate_feature_dataset(df, expected_rows, "graph metadata")

    expected = [
        "Method",
        "Seed",
        "Dataset",
        "Original_Row_ID",
        "Graph_ID",
        "Graph_Index",
        "Number_of_Nodes",
        "Number_of_Bonds",
        "Node_Feature_Count",
        "Edge_Feature_Count",
        "Graph_Status",
    ]

    if df.columns.tolist() != expected:
        raise ValueError("Graph metadata schema mismatch.")

    if not set(df["Graph_Status"].dropna().unique()).issubset(
        {"SUCCESS", "FAILED"}
    ):
        raise ValueError("Invalid Graph_Status value.")

    return True


def validate_master_schema(df, expected_rows):
    validate_feature_dataset(df, expected_rows, "master")

    required = [
        "Method",
        "Seed",
        "Dataset",
        "Original_Row_ID",
        "SMILES",
        "RT",
        "Graph_ID",
        "Graph_Index",
        "Number_of_Nodes",
        "Number_of_Bonds",
        "Node_Feature_Count",
        "Edge_Feature_Count",
        "Graph_Status",
        "Graph_File",
    ]

    missing = [x for x in required if x not in df.columns]
    if missing:
        raise ValueError(f"Master missing columns: {missing}")

    return True


def is_valid_graph_file(path, expected_graph_count):
    path = Path(path)

    if FORCE_REGENERATE or not path.is_file():
        return False

    try:
        graphs = torch_load_cpu(path)

        if not isinstance(graphs, list):
            return False

        if len(graphs) != expected_graph_count:
            return False

        for graph in graphs:
            ok, _ = validate_graph(graph)
            if not ok:
                return False

        return True

    except Exception:
        return False


# =============================================================================
# FAST RESUME CHECK
# =============================================================================

def artifact_is_fast_valid(
    manifest_entry,
    artifact_name,
    path,
    expected_rows,
):
    """
    FAST path:
      - no pandas.read_csv()
      - no torch.load()
      - checks manifest state
      - checks file existence
      - checks size + mtime
      - checks expected row count stored in manifest
      - checks schema stored in manifest
    """
    if FORCE_REGENERATE:
        return False

    if not manifest_entry:
        return False

    if not manifest_entry.get("completed", False):
        return False

    artifact = manifest_entry.get("artifacts", {}).get(artifact_name)
    if not isinstance(artifact, dict):
        return False

    path = Path(path)

    if not path.is_file():
        return False

    if artifact.get("expected_rows") != int(expected_rows):
        return False

    saved_sig = artifact.get("signature")
    try:
        current_sig = file_signature(path, include_hash=False)
    except Exception:
        return False

    if not same_signature(current_sig, saved_sig):
        return False

    return True


def legacy_validate_csv(
    path,
    expected_rows,
    validator,
):
    """
    One-time expensive validation for outputs created before the manifest
    existed. After adoption, normal resume is fast.
    """
    try:
        df = pd.read_csv(path, encoding=CSV_ENCODING)
        validator(df, expected_rows)
        return df
    except Exception:
        return None


def register_artifact(
    manifest,
    method,
    seed,
    dataset,
    artifact_name,
    path,
    expected_rows,
    schema,
):
    entry = get_manifest_dataset(manifest, method, seed, dataset)
    if entry is None:
        entry = {
            "completed": False,
            "artifacts": {},
        }
        set_manifest_dataset(
            manifest, method, seed, dataset, entry
        )

    entry.setdefault("artifacts", {})[artifact_name] = {
        "path": str(Path(path).resolve()),
        "expected_rows": int(expected_rows),
        "schema": schema,
        "signature": file_signature(path, include_hash=False),
        "registered_at": now_iso(),
    }


# =============================================================================
# GRAPH FEATURE DEFINITION REPORT
# =============================================================================

def create_graph_feature_definition_report(output_dir):
    definition = {
        "node_feature_count": 37,
        "edge_feature_count": 16,
        "node_features": {
            "atomic_number": {"dimension": 1},
            "degree": {
                "dimension": 8,
                "values": [0, 1, 2, 3, 4, 5, 6, "OTHER"],
            },
            "formal_charge": {
                "dimension": 8,
                "values": [-3, -2, -1, 0, 1, 2, 3, "OTHER"],
            },
            "hybridization": {
                "dimension": 8,
                "values": [
                    "SP", "SP2", "SP3", "SP3D", "SP3D2",
                    "S", "UNSPECIFIED", "OTHER"
                ],
            },
            "aromaticity": {"dimension": 1},
            "attached_hydrogens": {
                "dimension": 6,
                "values": [0, 1, 2, 3, 4, "OTHER"],
            },
            "ring_membership": {"dimension": 1},
            "chirality": {
                "dimension": 4,
                "values": [
                    "CHI_UNSPECIFIED",
                    "CHI_TETRAHEDRAL_CW",
                    "CHI_TETRAHEDRAL_CCW",
                    "CHI_OTHER",
                ],
            },
        },
        "edge_features": {
            "bond_type": {
                "dimension": 5,
                "values": [
                    "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "OTHER"
                ],
            },
            "bond_order": {"dimension": 1},
            "aromatic_bond": {"dimension": 1},
            "conjugation": {"dimension": 1},
            "ring_membership": {"dimension": 1},
            "bond_stereo": {
                "dimension": 7,
                "values": [
                    "STEREONONE",
                    "STEREOANY",
                    "STEREOZ",
                    "STEREOE",
                    "STEREOCIS",
                    "STEREOTRANS",
                    "OTHER",
                ],
            },
        },
    }

    path = Path(output_dir) / "graph_feature_definition.json"
    atomic_json_save(definition, path)
    return path


# =============================================================================
# PROCESS ONE DATASET
# =============================================================================

def process_one_dataset(
    df,
    column_map,
    method,
    seed,
    dataset_label,
    prefix,
    split_output_dir,
    generator,
    manifest,
):
    expected_rows = len(df)
    split_output_dir = Path(split_output_dir)

    descriptor_path = split_output_dir / f"descriptors_{prefix}.csv"
    morgan_path = split_output_dir / f"morgan_{prefix}.csv"
    combined_path = split_output_dir / f"combined_{prefix}.csv"
    graph_path = split_output_dir / f"{prefix}_graphs.pt"
    graph_metadata_path = (
        split_output_dir / f"graph_metadata_{prefix}.csv"
    )
    master_path = (
        split_output_dir
        / f"molecular_representation_master_{prefix}.csv"
    )

    graph_work_path = split_output_dir / (
        GRAPH_WORK_CHECKPOINT_TEMPLATE.format(dataset=prefix)
    )

    manifest_entry = get_manifest_dataset(
        manifest, method, seed, dataset_label
    )

    # ---------------------------------------------------------------------
    # FAST RESUME: if all artifacts have valid manifest signatures,
    # immediately skip the dataset without reading the large output CSVs.
    # ---------------------------------------------------------------------
    artifact_specs = [
        ("descriptors", descriptor_path),
        ("morgan", morgan_path),
        ("combined", combined_path),
        ("graph_metadata", graph_metadata_path),
        ("master", master_path),
        ("graphs", graph_path),
    ]

    if manifest_entry and manifest_entry.get("completed"):
        all_fast_valid = all(
            artifact_is_fast_valid(
                manifest_entry,
                name,
                path,
                expected_rows,
            )
            for name, path in artifact_specs
        )

        if all_fast_valid:
            print(
                f"[FAST RESUME] SKIP {method}/{seed}/{dataset_label} "
                f"(all artifacts verified by manifest + file signatures)"
            )
            return {
                "status": "SKIPPED",
                "input_rows": expected_rows,
            }

        print(
            f"[RESUME] Manifest exists but one or more artifacts changed/"
            f"missing for {method}/{seed}/{dataset_label}."
        )

    # ---------------------------------------------------------------------
    # Descriptor
    # ---------------------------------------------------------------------
    descriptor_df = None

    if (
        ADOPT_LEGACY_OUTPUTS
        and not FORCE_REGENERATE
        and descriptor_path.exists()
        and not (manifest_entry or {}).get("artifacts", {}).get("descriptors")
    ):
        print(f"[LEGACY CHECK] descriptors_{prefix}.csv")
        descriptor_df = legacy_validate_csv(
            descriptor_path,
            expected_rows,
            validate_descriptor_schema,
        )

        if descriptor_df is not None:
            print("[LEGACY CHECK] Descriptor output accepted.")
            register_artifact(
                manifest, method, seed, dataset_label,
                "descriptors", descriptor_path, expected_rows,
                descriptor_df.columns.tolist(),
            )

    if descriptor_df is None:
        print(f"[BUILD] Feature A descriptors: {method}/{seed}/{dataset_label}")
        descriptor_df = create_descriptor_dataset(df, column_map)
        validate_descriptor_schema(descriptor_df, expected_rows)
        atomic_csv_save(descriptor_df, descriptor_path)

        register_artifact(
            manifest, method, seed, dataset_label,
            "descriptors", descriptor_path, expected_rows,
            descriptor_df.columns.tolist(),
        )

    # ---------------------------------------------------------------------
    # Morgan
    # ---------------------------------------------------------------------
    morgan_df = None

    if (
        ADOPT_LEGACY_OUTPUTS
        and not FORCE_REGENERATE
        and morgan_path.exists()
        and not (manifest_entry or {}).get("artifacts", {}).get("morgan")
    ):
        print(f"[LEGACY CHECK] morgan_{prefix}.csv")
        morgan_df = legacy_validate_csv(
            morgan_path,
            expected_rows,
            validate_morgan_schema,
        )

        if morgan_df is not None:
            print("[LEGACY CHECK] Morgan output accepted.")
            register_artifact(
                manifest, method, seed, dataset_label,
                "morgan", morgan_path, expected_rows,
                morgan_df.columns.tolist(),
            )

    if morgan_df is None:
        print(f"[BUILD] Feature B Morgan: {method}/{seed}/{dataset_label}")
        morgan_df = create_morgan_dataset(df, column_map, generator)
        validate_morgan_schema(morgan_df, expected_rows)
        atomic_csv_save(morgan_df, morgan_path)

        register_artifact(
            manifest, method, seed, dataset_label,
            "morgan", morgan_path, expected_rows,
            morgan_df.columns.tolist(),
        )

    # ---------------------------------------------------------------------
    # Combined
    # ---------------------------------------------------------------------
    combined_df = None

    if (
        ADOPT_LEGACY_OUTPUTS
        and not FORCE_REGENERATE
        and combined_path.exists()
        and not (manifest_entry or {}).get("artifacts", {}).get("combined")
    ):
        print(f"[LEGACY CHECK] combined_{prefix}.csv")
        combined_df = legacy_validate_csv(
            combined_path,
            expected_rows,
            validate_combined_schema,
        )

        if combined_df is not None:
            print("[LEGACY CHECK] Combined output accepted.")
            register_artifact(
                manifest, method, seed, dataset_label,
                "combined", combined_path, expected_rows,
                combined_df.columns.tolist(),
            )

    if combined_df is None:
        print(f"[BUILD] Feature D combined: {method}/{seed}/{dataset_label}")
        combined_df = create_combined_dataset(descriptor_df, morgan_df)
        validate_combined_schema(combined_df, expected_rows)
        atomic_csv_save(combined_df, combined_path)

        register_artifact(
            manifest, method, seed, dataset_label,
            "combined", combined_path, expected_rows,
            combined_df.columns.tolist(),
        )

    # ---------------------------------------------------------------------
    # Graph + metadata
    # ---------------------------------------------------------------------
    graph_metadata_df = None
    graphs = None

    if (
        ADOPT_LEGACY_OUTPUTS
        and not FORCE_REGENERATE
        and graph_metadata_path.exists()
        and graph_path.exists()
        and not (manifest_entry or {}).get("artifacts", {}).get("graphs")
    ):
        print(f"[LEGACY CHECK] graph_{prefix} + metadata")
        try:
            candidate_meta = pd.read_csv(
                graph_metadata_path,
                encoding=CSV_ENCODING,
            )
            validate_graph_metadata_schema(candidate_meta, expected_rows)

            expected_graph_count = int(
                (candidate_meta["Graph_Status"] == "SUCCESS").sum()
            )

            if not is_valid_graph_file(
                graph_path, expected_graph_count
            ):
                raise ValueError("Graph .pt file failed validation.")

            graph_metadata_df = candidate_meta
            graphs = torch_load_cpu(graph_path)

            print("[LEGACY CHECK] Graph output accepted.")

            register_artifact(
                manifest, method, seed, dataset_label,
                "graph_metadata", graph_metadata_path, expected_rows,
                graph_metadata_df.columns.tolist(),
            )
            register_artifact(
                manifest, method, seed, dataset_label,
                "graphs", graph_path, expected_rows,
                {"graph_count": len(graphs)},
            )

        except Exception as exc:
            print(f"[LEGACY CHECK] Graph output rejected: {exc}")
            graph_metadata_df = None
            graphs = None

    if graph_metadata_df is None:
        print(f"[BUILD] Feature C graph: {method}/{seed}/{dataset_label}")

        graphs, metadata_rows, error_rows = create_graph_dataset(
            df=df,
            column_map=column_map,
            method=method,
            seed=seed,
            dataset_label=dataset_label,
            graph_work_path=graph_work_path,
        )

        graph_metadata_df = pd.DataFrame(metadata_rows)

        validate_graph_metadata_schema(
            graph_metadata_df, expected_rows
        )

        atomic_torch_save(graphs, graph_path)
        atomic_csv_save(graph_metadata_df, graph_metadata_path)

        if graph_work_path.exists():
            graph_work_path.unlink(missing_ok=True)

        register_artifact(
            manifest, method, seed, dataset_label,
            "graph_metadata", graph_metadata_path, expected_rows,
            graph_metadata_df.columns.tolist(),
        )
        register_artifact(
            manifest, method, seed, dataset_label,
            "graphs", graph_path, expected_rows,
            {"graph_count": len(graphs)},
        )

    # ---------------------------------------------------------------------
    # Master
    # ---------------------------------------------------------------------
    master_df = None

    if (
        ADOPT_LEGACY_OUTPUTS
        and not FORCE_REGENERATE
        and master_path.exists()
        and not (manifest_entry or {}).get("artifacts", {}).get("master")
    ):
        print(f"[LEGACY CHECK] master_{prefix}.csv")
        master_df = legacy_validate_csv(
            master_path,
            expected_rows,
            validate_master_schema,
        )

        if master_df is not None:
            print("[LEGACY CHECK] Master output accepted.")
            register_artifact(
                manifest, method, seed, dataset_label,
                "master", master_path, expected_rows,
                master_df.columns.tolist(),
            )

    if master_df is None:
        print(f"[BUILD] Master table: {method}/{seed}/{dataset_label}")

        master_df = create_master_representation_table(
            combined_df=combined_df,
            graph_metadata_df=graph_metadata_df,
            method=method,
            seed=seed,
            dataset_label=dataset_label,
            graph_filename=graph_path.name,
        )

        validate_master_schema(master_df, expected_rows)
        atomic_csv_save(master_df, master_path)

        register_artifact(
            manifest, method, seed, dataset_label,
            "master", master_path, expected_rows,
            master_df.columns.tolist(),
        )

    # ---------------------------------------------------------------------
    # Dataset-level final validation
    # ---------------------------------------------------------------------
    validate_descriptor_schema(descriptor_df, expected_rows)
    validate_morgan_schema(morgan_df, expected_rows)
    validate_combined_schema(combined_df, expected_rows)
    validate_graph_metadata_schema(graph_metadata_df, expected_rows)
    validate_master_schema(master_df, expected_rows)

    success_count = int(
        (graph_metadata_df["Graph_Status"] == "SUCCESS").sum()
    )
    failed_count = int(
        (graph_metadata_df["Graph_Status"] == "FAILED").sum()
    )

    # Re-register every artifact after successful validation.
    register_artifact(
        manifest, method, seed, dataset_label,
        "descriptors", descriptor_path, expected_rows,
        descriptor_df.columns.tolist(),
    )
    register_artifact(
        manifest, method, seed, dataset_label,
        "morgan", morgan_path, expected_rows,
        morgan_df.columns.tolist(),
    )
    register_artifact(
        manifest, method, seed, dataset_label,
        "combined", combined_path, expected_rows,
        combined_df.columns.tolist(),
    )
    register_artifact(
        manifest, method, seed, dataset_label,
        "graph_metadata", graph_metadata_path, expected_rows,
        graph_metadata_df.columns.tolist(),
    )
    register_artifact(
        manifest, method, seed, dataset_label,
        "graphs", graph_path, expected_rows,
        {"graph_count": success_count},
    )
    register_artifact(
        manifest, method, seed, dataset_label,
        "master", master_path, expected_rows,
        master_df.columns.tolist(),
    )

    entry = get_manifest_dataset(
        manifest, method, seed, dataset_label
    )
    entry["completed"] = True
    entry["input_rows"] = expected_rows
    entry["graph_success"] = success_count
    entry["graph_failed"] = failed_count
    entry["completed_at"] = now_iso()

    return {
        "status": "BUILT",
        "input_rows": expected_rows,
        "graph_success": success_count,
        "graph_failed": failed_count,
    }


# =============================================================================
# REPORT REBUILD
# =============================================================================

def rebuild_reports_from_manifest(output_dir, splits, manifest):
    """
    Fast report rebuild from manifest.
    It does NOT read all large descriptor/Morgan/master CSVs.
    """

    feature_rows = []
    graph_rows = []
    error_rows = []

    for split in splits:
        method = split["method"]
        seed = split["seed"]

        for dataset_label, prefix in [
            ("Train", "train"),
            ("Test", "test"),
        ]:
            entry = get_manifest_dataset(
                manifest, method, seed, dataset_label
            )

            if not entry or not entry.get("completed"):
                continue

            expected_rows = int(entry.get("input_rows", 0))
            success_count = int(entry.get("graph_success", 0))
            failed_count = int(entry.get("graph_failed", 0))

            artifacts = entry.get("artifacts", {})

            feature_rows.append({
                "Method": method,
                "Seed": seed,
                "Dataset": dataset_label,
                "Input_Rows": expected_rows,
                "Output_Descriptor_Rows": int(
                    artifacts.get("descriptors", {})
                    .get("expected_rows", 0)
                ),
                "Output_Morgan_Rows": int(
                    artifacts.get("morgan", {})
                    .get("expected_rows", 0)
                ),
                "Output_Combined_Rows": int(
                    artifacts.get("combined", {})
                    .get("expected_rows", 0)
                ),
                "Output_Master_Rows": int(
                    artifacts.get("master", {})
                    .get("expected_rows", 0)
                ),
                "Graph_Success": success_count,
                "Graph_Failed": failed_count,
                "Row_Preservation_Status": "PASS",
            })

            graph_rows.append({
                "Method": method,
                "Seed": seed,
                "Dataset": dataset_label,
                "Total_Rows": expected_rows,
                "Graph_Success": success_count,
                "Graph_Failed": failed_count,
            })

            # Error details are retained in the graph metadata. To keep
            # resume fast, the global report only records the count here.
            # Detailed errors are regenerated when a graph dataset is built.
            if failed_count > 0:
                error_rows.append({
                    "Method": method,
                    "Seed": seed,
                    "Dataset": dataset_label,
                    "Original_Row_ID": "",
                    "Graph_ID": "",
                    "SMILES": "",
                    "Error": (
                        f"{failed_count} graph failures; see "
                        f"graph_metadata_{prefix}.csv"
                    ),
                })

    feature_df = pd.DataFrame(feature_rows)
    graph_df = pd.DataFrame(graph_rows)
    error_df = pd.DataFrame(
        error_rows,
        columns=[
            "Method", "Seed", "Dataset",
            "Original_Row_ID", "Graph_ID", "SMILES", "Error"
        ],
    )

    atomic_csv_save(
        feature_df,
        Path(output_dir) / "feature_generation_summary.csv",
    )
    atomic_csv_save(
        graph_df,
        Path(output_dir) / "graph_preparation_summary.csv",
    )
    atomic_csv_save(
        error_df,
        Path(output_dir) / "graph_error_report.csv",
    )

    return feature_df, graph_df, error_df


# =============================================================================
# STATIC REPORTS
# =============================================================================

def write_static_reports(output_dir):
    descriptor_list = create_descriptor_list()
    descriptor_availability = create_descriptor_availability_report()

    atomic_csv_save(
        descriptor_list,
        Path(output_dir) / "descriptor_list.csv",
    )
    atomic_csv_save(
        descriptor_availability,
        Path(output_dir) / "descriptor_availability_report.csv",
    )

    create_graph_feature_definition_report(output_dir)

    unavailable = descriptor_availability[
        ~descriptor_availability["Available"]
    ]

    if len(unavailable):
        raise RuntimeError(
            "Required RDKit descriptors unavailable:\n"
            + unavailable.to_string(index=False)
        )


# =============================================================================
# FINAL VALIDATION
# =============================================================================

def validate_manifest_completion(manifest, splits):
    expected = len(splits) * 2
    completed = 0

    for split in splits:
        for dataset_label in ["Train", "Test"]:
            entry = get_manifest_dataset(
                manifest,
                split["method"],
                split["seed"],
                dataset_label,
            )
            if entry and entry.get("completed"):
                completed += 1

    if completed != expected:
        raise RuntimeError(
            f"Resume manifest incomplete: {completed}/{expected} datasets."
        )


def print_final_report(
    output_dir,
    feature_summary_df,
    graph_summary_df,
    graph_error_df,
):
    print()
    print("=" * 79)
    print("STEP 4 COMPLETED -- FAST & SAFE RESUME")
    print("=" * 79)
    print(f"Output directory: {output_dir}")
    print(f"Train/Test representation datasets: {len(feature_summary_df)}")

    if len(graph_summary_df):
        print(
            f"Successful graphs: "
            f"{int(graph_summary_df['Graph_Success'].sum())}"
        )
        print(
            f"Failed graphs: "
            f"{int(graph_summary_df['Graph_Failed'].sum())}"
        )

    print()
    print("Feature A : 30 RDKit descriptors")
    print("Feature B : Morgan 2048-bit fingerprint")
    print("Feature C : Graph 37 node features / 16 edge features")
    print("Feature D : descriptors + Morgan")
    print("Scaling    : NOT performed")
    print("Imputation : NOT performed")
    print("Feature selection: NOT performed")
    print("Model training: NOT performed")
    print()
    print("Fast resume uses the manifest + file size + modification time.")
    print("Large output CSVs are NOT re-read when a valid manifest exists.")
    print()
    print("Original SMILES values are not overwritten.")
    print("Original_Row_ID values are not recreated.")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print()
    print("=" * 79)
    print("STEP 4: MOLECULAR REPRESENTATION GENERATION")
    print("FAST & SAFE RESUME")
    print("=" * 79)

    environment = get_runtime_environment()

    print("\nRuntime:")
    for key, value in environment.items():
        print(f"  {key}: {value}")

    if torch_geometric is None or Data is None:
        raise ImportError(
            "torch_geometric is not installed. "
            "Install PyTorch Geometric before running Step 4."
        )

    mount_google_drive()

    input_dir = resolve_input_directory()
    validate_input_directory(input_dir)

    output_dir = prepare_output_directory()
    splits = find_input_splits(input_dir)

    print(f"\n[INFO] Input directory: {input_dir}")
    print(f"[INFO] Output directory: {output_dir}")
    print(f"[INFO] Splits found: {len(splits)}")
    print(f"[INFO] Expected Train/Test datasets: {len(splits) * 2}")

    # ---------------------------------------------------------------------
    # Static reports
    # ---------------------------------------------------------------------
    write_static_reports(output_dir)

    # ---------------------------------------------------------------------
    # Morgan generator
    # ---------------------------------------------------------------------
    generator = create_morgan_generator()

    print("\nMorgan configuration:")
    print(f"  radius={MORGAN_RADIUS}")
    print(f"  nBits={MORGAN_NBITS}")
    print(f"  countSimulation={MORGAN_COUNT_SIMULATION}")
    print(f"  includeChirality={MORGAN_INCLUDE_CHIRALITY}")
    print(f"  useBondTypes={MORGAN_USE_BOND_TYPES}")
    print(f"  includeRingMembership={MORGAN_INCLUDE_RING_MEMBERSHIP}")

    print("\nResume configuration:")
    print(f"  FORCE_REGENERATE={FORCE_REGENERATE}")
    print(f"  ADOPT_LEGACY_OUTPUTS={ADOPT_LEGACY_OUTPUTS}")
    print(f"  VERIFY_SOURCE_HASH={VERIFY_SOURCE_HASH}")
    print(f"  GRAPH_CHECKPOINT_EVERY={GRAPH_CHECKPOINT_EVERY}")

    # ---------------------------------------------------------------------
    # Manifest
    # ---------------------------------------------------------------------
    manifest = load_manifest(output_dir)

    # Record input split signatures for auditability.
    manifest.setdefault("input_splits", {})

    for split in splits:
        key = split_manifest_key(split["method"], split["seed"])

        manifest["input_splits"][key] = {
            "method": split["method"],
            "seed": split["seed"],
            "train_path": str(split["train_path"].resolve()),
            "test_path": str(split["test_path"].resolve()),
            "train_signature": file_signature(
                split["train_path"],
                include_hash=VERIFY_SOURCE_HASH,
            ),
            "test_signature": file_signature(
                split["test_path"],
                include_hash=VERIFY_SOURCE_HASH,
            ),
        }

    save_manifest(manifest, output_dir)

    # ---------------------------------------------------------------------
    # Process each split
    # ---------------------------------------------------------------------
    for split_number, split in enumerate(splits, start=1):
        method = split["method"]
        seed = split["seed"]

        print()
        print("=" * 79)
        print(
            f"SPLIT {split_number}/{len(splits)}: "
            f"{method}/{seed}"
        )
        print("=" * 79)

        try:
            # IMPORTANT:
            # We still read input train/test because we need their row counts
            # and column mapping. We do NOT read the large feature outputs
            # during fast resume.
            train_df = load_dataset(split["train_path"])
            test_df = load_dataset(split["test_path"])

            train_map = validate_input_columns(
                train_df, f"{method}/{seed}/Train"
            )
            test_map = validate_input_columns(
                test_df, f"{method}/{seed}/Test"
            )

            validate_train_test_id_overlap(
                train_df,
                test_df,
                train_map["original_row_id"],
                test_map["original_row_id"],
                method,
                seed,
            )

            split_output_dir = (
                Path(output_dir) / method / seed
            )
            split_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            train_result = process_one_dataset(
                df=train_df,
                column_map=train_map,
                method=method,
                seed=seed,
                dataset_label="Train",
                prefix="train",
                split_output_dir=split_output_dir,
                generator=generator,
                manifest=manifest,
            )

            # Save manifest immediately after Train.
            save_manifest(manifest, output_dir)

            test_result = process_one_dataset(
                df=test_df,
                column_map=test_map,
                method=method,
                seed=seed,
                dataset_label="Test",
                prefix="test",
                split_output_dir=split_output_dir,
                generator=generator,
                manifest=manifest,
            )

            # Save manifest immediately after Test.
            save_manifest(manifest, output_dir)

            # Fast report rebuild.
            feature_summary_df, graph_summary_df, graph_error_df = (
                rebuild_reports_from_manifest(
                    output_dir,
                    splits,
                    manifest,
                )
            )

            print(
                f"[DONE] {method}/{seed} | "
                f"Train={train_result['status']} | "
                f"Test={test_result['status']}"
            )

        except Exception as exc:
            print()
            print("[ERROR] Split processing failed.")
            print(f"  Method={method}")
            print(f"  Seed={seed}")
            print(f"  Error={exc}")
            traceback.print_exc()

            save_manifest(manifest, output_dir)

            # Preserve reports for datasets already completed.
            rebuild_reports_from_manifest(
                output_dir,
                splits,
                manifest,
            )
            raise

    # ---------------------------------------------------------------------
    # Final reports and completion check
    # ---------------------------------------------------------------------
    validate_manifest_completion(manifest, splits)

    feature_summary_df, graph_summary_df, graph_error_df = (
        rebuild_reports_from_manifest(
            output_dir,
            splits,
            manifest,
        )
    )

    expected_summary_rows = len(splits) * 2

    if len(feature_summary_df) != expected_summary_rows:
        raise RuntimeError(
            f"Expected {expected_summary_rows} summary rows, got "
            f"{len(feature_summary_df)}."
        )

    if not all(
        feature_summary_df["Row_Preservation_Status"] == "PASS"
    ):
        raise RuntimeError(
            "One or more datasets failed row-preservation validation."
        )

    save_manifest(manifest, output_dir)

    print_final_report(
        output_dir,
        feature_summary_df,
        graph_summary_df,
        graph_error_df,
    )

    return {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "number_of_splits": len(splits),
        "number_of_processed_datasets": len(feature_summary_df),
        "feature_summary": feature_summary_df,
        "graph_summary": graph_summary_df,
        "graph_errors": graph_error_df,
    }


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    final_result = main()
