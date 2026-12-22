# =============================================================================
# HPLC QSRR DATA SPLITTING PIPELINE
# Corrected full version
#
# Methods:
#   1. Random split with molecule-group integrity
#   2. Bemis-Murcko Scaffold split
#   3. MaxMin diversity split using Morgan fingerprints
#
# Features:
#   - 80/20 target split
#   - Seeds 1-5
#   - Original_Row_ID audit trail
#   - No RT modification
#   - No SMILES modification in output
#   - Duplicate molecules kept in the same split
#   - Resume/checkpoint
#   - Atomic output saving
# =============================================================================

import json
import math
import os
import shutil
import sys
import traceback
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_DIR = Path("/content/drive/MyDrive/QSRR_Project")
INPUT_FILE = PROJECT_DIR / "HPLCsmiles_clean.csv"
OUTPUT_DIR = PROJECT_DIR / "QSRR_DataSplits"

TEST_SIZE = 0.20
SEEDS = [1, 2, 3, 4, 5]

MORGAN_RADIUS = 2
MORGAN_NBITS = 2048

FINGERPRINT_TYPE = "Morgan"
SIMILARITY_METRIC = "Tanimoto"
DISTANCE_METRIC = "1 - Tanimoto"
SELECTION_METHOD = "MaxMin"

CSV_ENCODING = "utf-8-sig"
SD_DDOF = 1

CHECKPOINT_DIR = OUTPUT_DIR / "_checkpoints"
SUMMARY_FILE = OUTPUT_DIR / "summary.csv"
SEED_OVERLAP_FILE = OUTPUT_DIR / "seed_overlap_report.csv"
SEED_SIMILARITY_FILE = OUTPUT_DIR / "seed_similarity_report.csv"
FINAL_VALIDATION_FILE = OUTPUT_DIR / "final_validation_report.csv"
RUN_INFO_FILE = OUTPUT_DIR / "run_info.json"

# None = use all unique molecule groups.
# IMPORTANT: this corrected version does not limit candidates to 10,000.
MAXMIN_CANDIDATE_POOL = None

# Batch size for fingerprint similarity calculations.
MAXMIN_BATCH_SIZE = 2000

# Floating-point tolerance used for MaxMin ties.
MAXMIN_TIE_RTOL = 1e-7
MAXMIN_TIE_ATOL = 1e-8


# =============================================================================
# CUSTOM EXCEPTIONS
# =============================================================================

class InputValidationError(Exception):
    """Error related to the input file or data."""


class SplitValidationError(Exception):
    """Error related to dataset splitting."""


class ResumeError(Exception):
    """Error related to Resume/Checkpoint."""


# =============================================================================
# GENERAL UTILITY FUNCTIONS
# =============================================================================

def print_separator(char="=", length=78):
    """Print a separator line for readability."""
    print(char * length)


def print_function(name):
    """Print the name of the currently executing function."""
    print()
    print(f"[FUNCTION] {name}()")


def get_timestamp():
    """Return the current timestamp for the audit trail."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_directory(directory):
    """Create the directory if it does not already exist."""
    try:
        Path(directory).mkdir(parents=True, exist_ok=True)
    except Exception as error:
        raise RuntimeError(
            f"Unable to create directory: {directory}\n"
            f"Reason: {error}"
        ) from error


def atomic_save_csv(dataframe, output_path, index=False):
    """Save CSV atomically to reduce the risk of corrupted files."""
    output_path = Path(output_path)
    ensure_directory(output_path.parent)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    try:
        dataframe.to_csv(
            temp_path,
            index=index,
            encoding=CSV_ENCODING
        )
        os.replace(temp_path, output_path)
    except Exception as error:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise RuntimeError(
            f"Unable to save CSV: {output_path}\n"
            f"Reason: {error}"
        ) from error


def atomic_save_json(data, output_path):
    """Save JSON atomically."""
    output_path = Path(output_path)
    ensure_directory(output_path.parent)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
        os.replace(temp_path, output_path)
    except Exception as error:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        raise RuntimeError(
            f"Unable to save JSON: {output_path}\n"
            f"Reason: {error}"
        ) from error


def safe_read_csv(file_path):
    """Read CSV with error handling."""
    encodings = [None, "utf-8-sig", "utf-8", "latin1"]

    last_error = None
    for encoding in encodings:
        try:
            if encoding is None:
                return pd.read_csv(file_path)
            return pd.read_csv(file_path, encoding=encoding)
        except Exception as error:
            last_error = error

    raise InputValidationError(
        f"Unable to read CSV: {file_path}\n"
        f"Last error: {last_error}"
    )


# =============================================================================
# INPUT FUNCTIONS
# =============================================================================

def load_data(input_file):
    """Validate and read the input file."""
    print_function("load_data")
    input_file = Path(input_file)

    print(f"Input file: {input_file}")

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_file}"
        )

    if not input_file.is_file():
        raise InputValidationError(
            f"Input path is not a file: {input_file}"
        )

    dataframe = safe_read_csv(input_file)

    if dataframe.empty:
        raise InputValidationError(
            "Input file does not contain at least 1 row of data"
        )

    print("File loaded successfully")
    print(f"Rows: {len(dataframe):,}")
    print(f"Columns: {len(dataframe.columns)}")

    return dataframe


def display_columns(dataframe):
    """Display all column names from the actual input file."""
    print_function("display_columns")
    print("Column names from actual input file:")

    for number, column in enumerate(dataframe.columns, start=1):
        print(f"  {number}. {column}")


def normalize_column_name(column_name):
    """Normalize column name for searching without altering the original name."""
    return (
        str(column_name)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "")
    )


def identify_smiles_column(dataframe):
    """Identify the SMILES column from actual column names."""
    print_function("identify_smiles_column")

    normalized_mapping = {
        normalize_column_name(column): column
        for column in dataframe.columns
    }

    candidates = [
        "smiles",
        "isomericsmiles",
        "canonicalsmiles",
        "pubchemsmilesisomeric",
        "pubchemsmilescanonical",
        "molecularsmiles",
        "structure",
    ]

    for candidate in candidates:
        if candidate in normalized_mapping:
            column = normalized_mapping[candidate]
            print(f"SMILES column identified: {column}")
            return column

    possible = [
        column for column in dataframe.columns
        if "smiles" in normalize_column_name(column)
    ]

    if len(possible) == 1:
        print(f"SMILES column identified: {possible[0]}")
        return possible[0]

    if len(possible) > 1:
        raise InputValidationError(
            "Found more than 1 SMILES column and could not select one:\n"
            f"{possible}"
        )

    raise InputValidationError(
        "Molecular Structure / SMILES column not found"
    )


def identify_rt_column(dataframe):
    """Identify the Target/Retention Time column."""
    print_function("identify_rt_column")

    normalized_mapping = {
        normalize_column_name(column): column
        for column in dataframe.columns
    }

    exact_candidates = [
        "rt",
        "rtseconds",
        "rtminutes",
        "retentiontime",
        "retentiontimeseconds",
        "retentiontimeminutes",
        "retention",
    ]

    for candidate in exact_candidates:
        if candidate in normalized_mapping:
            column = normalized_mapping[candidate]
            print(f"RT column identified: {column}")
            return column

    possible = []
    for column in dataframe.columns:
        normalized = normalize_column_name(column)
        if normalized.startswith("rt") or "retention" in normalized:
            possible.append(column)

    if len(possible) == 1:
        print(f"RT column identified: {possible[0]}")
        return possible[0]

    if len(possible) > 1:
        raise InputValidationError(
            "Found more than 1 RT column and could not select one:\n"
            f"{possible}"
        )

    raise InputValidationError(
        "Target / Retention Time (RT) column not found"
    )


def validate_input(dataframe, smiles_column, rt_column):
    """Validate input structure."""
    print_function("validate_input")

    if dataframe.empty:
        raise InputValidationError("Input DataFrame is empty")

    if dataframe.columns.duplicated().any():
        duplicates = dataframe.columns[
            dataframe.columns.duplicated()
        ].tolist()
        raise InputValidationError(
            f"Duplicate column names found: {duplicates}"
        )

    if smiles_column not in dataframe.columns:
        raise InputValidationError(
            f"SMILES column not found: {smiles_column}"
        )

    if rt_column not in dataframe.columns:
        raise InputValidationError(
            f"RT column not found: {rt_column}"
        )

    print("Input validation: PASS")
    print(f"SMILES column: {smiles_column}")
    print(f"RT column: {rt_column}")


def add_original_row_id(dataframe):
    """Create or preserve Original_Row_ID for the audit trail."""
    print_function("add_original_row_id")
    dataframe = dataframe.copy()

    if "Original_Row_ID" in dataframe.columns:
        if dataframe["Original_Row_ID"].isna().any():
            raise InputValidationError(
                "Existing Original_Row_ID contains missing values"
            )

        if dataframe["Original_Row_ID"].duplicated().any():
            raise InputValidationError(
                "Existing Original_Row_ID contains duplicate values"
            )

        print("Existing Original_Row_ID found; keeping original values")
        return dataframe

    dataframe.insert(
        0,
        "Original_Row_ID",
        np.arange(len(dataframe), dtype=np.int64)
    )

    print("Created Original_Row_ID from input row order")
    print(
        f"Original_Row_ID range: "
        f"{dataframe['Original_Row_ID'].min()} - "
        f"{dataframe['Original_Row_ID'].max()}"
    )

    return dataframe


def validate_duplicate_original_row_ids(dataframe):
    """Validate that there are no duplicate Original_Row_ID values."""
    print_function("validate_duplicate_original_row_ids")

    duplicate_count = dataframe["Original_Row_ID"].duplicated().sum()

    if duplicate_count > 0:
        raise InputValidationError(
            f"Duplicate Original_Row_ID found: {duplicate_count}"
        )

    print("Duplicate Original_Row_ID: 0")
    print("Validation: PASS")


# =============================================================================
# MOLECULE FUNCTIONS
# =============================================================================

def validate_smiles(dataframe, smiles_column):
    """Validate SMILES with RDKit without modifying original SMILES values."""
    print_function("validate_smiles")

    dataframe = dataframe.copy()
    molecules = []
    invalid_rows = []
    total = len(dataframe)

    for position, (row_id, smiles) in enumerate(
        zip(
            dataframe["Original_Row_ID"],
            dataframe[smiles_column]
        ),
        start=1
    ):
        molecule = None

        if pd.isna(smiles) or not str(smiles).strip():
            invalid_rows.append(
                (row_id, smiles, "Empty SMILES")
            )
        else:
            try:
                molecule = Chem.MolFromSmiles(str(smiles))
            except Exception as error:
                invalid_rows.append(
                    (row_id, smiles, f"RDKit error: {error}")
                )

            if molecule is None:
                if not invalid_rows or invalid_rows[-1][0] != row_id:
                    invalid_rows.append(
                        (row_id, smiles, "Invalid SMILES")
                    )

        molecules.append(molecule)

        if position % 10000 == 0 or position == total:
            print(f"  Checked: {position:,}/{total:,}")

    dataframe["_RDKit_Mol"] = molecules
    invalid_count = dataframe["_RDKit_Mol"].isna().sum()

    print(f"Invalid SMILES: {invalid_count}")

    if invalid_count > 0:
        preview = invalid_rows[:20]
        message = (
            "Invalid SMILES found in input; this script will not automatically remove or modify them\n"
            f"Invalid count: {invalid_count}\n"
            f"Examples: {preview}"
        )
        raise InputValidationError(message)

    print("SMILES validation: PASS")
    return dataframe, int(invalid_count)


def create_molecule_keys(dataframe):
    """Create internal molecular identity key using canonical isomeric SMILES."""
    print_function("create_molecule_keys")

    dataframe = dataframe.copy()
    keys = []
    total = len(dataframe)

    for position, molecule in enumerate(
        dataframe["_RDKit_Mol"],
        start=1
    ):
        if molecule is None:
            raise InputValidationError(
                "Found RDKit molecule as None"
            )

        keys.append(
            Chem.MolToSmiles(
                molecule,
                canonical=True,
                isomericSmiles=True
            )
        )

        if position % 10000 == 0 or position == total:
            print(f"  Created keys: {position:,}/{total:,}")

    dataframe["_Molecule_Key"] = keys

    unique_count = dataframe["_Molecule_Key"].nunique()
    duplicate_rows = len(dataframe) - unique_count

    print(f"Unique molecules: {unique_count:,}")
    print(
        f"Rows belonging to duplicate molecules: "
        f"{duplicate_rows:,}"
    )

    return dataframe


def create_scaffolds(dataframe):
    """Create Bemis-Murcko scaffold for every molecule."""
    print_function("create_scaffolds")

    dataframe = dataframe.copy()
    scaffolds = []
    total = len(dataframe)

    for position, molecule in enumerate(
        dataframe["_RDKit_Mol"],
        start=1
    ):
        if molecule is None:
            raise InputValidationError(
                "Found RDKit molecule as None while creating scaffolds"
            )

        try:
            scaffold_molecule = MurckoScaffold.GetScaffoldForMol(
                molecule
            )
            scaffold = Chem.MolToSmiles(
                scaffold_molecule,
                canonical=True,
                isomericSmiles=True
            )
        except Exception as error:
            raise InputValidationError(
                f"Failed to create scaffold: {error}"
            ) from error

        scaffolds.append(scaffold)

        if position % 10000 == 0 or position == total:
            print(f"  Created scaffolds: {position:,}/{total:,}")

    dataframe["_Scaffold"] = scaffolds

    print(
        f"Total unique scaffolds: "
        f"{dataframe['_Scaffold'].nunique():,}"
    )

    return dataframe


def create_morgan_fingerprints(dataframe):
    """Create Morgan/ECFP-like fingerprints from RDKit molecules."""
    print_function("create_morgan_fingerprints")

    fingerprints = []
    total = len(dataframe)

    for position, molecule in enumerate(
        dataframe["_RDKit_Mol"],
        start=1
    ):
        try:
            fingerprint = AllChem.GetMorganFingerprintAsBitVect(
                molecule,
                radius=MORGAN_RADIUS,
                nBits=MORGAN_NBITS
            )
        except Exception as error:
            raise RuntimeError(
                f"Fingerprint creation failed at position "
                f"{position - 1}: {error}"
            ) from error

        fingerprints.append(fingerprint)

        if position % 10000 == 0 or position == total:
            print(f"  Created fingerprints: {position:,}/{total:,}")

    print("Fingerprint creation: PASS")
    return fingerprints


# =============================================================================
# GROUP HELPERS
# =============================================================================

def build_molecule_groups(dataframe):
    """Build molecule groups so all rows of the same molecule stay together."""
    groups = {}

    for position, molecule_key in enumerate(
        dataframe["_Molecule_Key"].tolist()
    ):
        groups.setdefault(molecule_key, []).append(position)

    group_list = list(groups.values())

    print(
        f"Molecule groups: {len(group_list):,}"
    )

    return group_list


def calculate_test_count(total_rows, test_size):
    """Calculate the number of test rows using ceil."""
    if total_rows < 2:
        raise SplitValidationError(
            "Dataset must contain at least 2 rows"
        )

    count = int(math.ceil(total_rows * test_size))

    if count <= 0 or count >= total_rows:
        raise SplitValidationError(
            f"Invalid test row count: {count}"
        )

    return count


def choose_groups_near_target(ordered_groups, target_rows):
    """
    Select groups in the given order so that the test row count is closest to target.

    Uses a greedy objective:
    - Add a group if it improves the absolute deviation
    - If target is not reached and nothing is selected, add the first group
    """
    selected = []
    selected_rows = 0

    for group in ordered_groups:
        group_size = len(group)

        current_diff = abs(selected_rows - target_rows)
        new_diff = abs(
            selected_rows + group_size - target_rows
        )

        if new_diff < current_diff:
            selected.append(group)
            selected_rows += group_size

    if not selected and ordered_groups:
        selected = [ordered_groups[0]]
        selected_rows = len(ordered_groups[0])

    return selected, selected_rows


# =============================================================================
# RANDOM SPLIT
# =============================================================================

def random_split(dataframe, seed):
    """
    Random split using molecule groups as the unit.

    This method differs from row-level train_test_split to prevent
    the same molecule from crossing Train/Test when the dataset contains duplicate molecules.
    """
    print_function("random_split")

    groups = build_molecule_groups(dataframe)
    target_test_rows = calculate_test_count(
        len(dataframe),
        TEST_SIZE
    )

    group_indices = np.arange(len(groups))

    train_group_ids, test_group_ids = train_test_split(
        group_indices,
        test_size=TEST_SIZE,
        random_state=seed,
        shuffle=True
    )

    ordered_test_groups = [
        groups[index]
        for index in test_group_ids
    ]

    # Adjust row count close to target using seed-controlled order
    selected_groups, selected_rows = choose_groups_near_target(
        ordered_test_groups,
        target_test_rows
    )

    # If the greedy selection from the sklearn subset is not close enough to target,
    # use a permutation of all groups as a fallback.
    if selected_rows == 0:
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(groups))
        ordered_all = [groups[index] for index in order]
        selected_groups, selected_rows = choose_groups_near_target(
            ordered_all,
            target_test_rows
        )

    test_positions = sorted(
        position
        for group in selected_groups
        for position in group
    )

    test_position_set = set(test_positions)
    train_positions = [
        position
        for position in range(len(dataframe))
        if position not in test_position_set
    ]

    train_df = dataframe.iloc[train_positions].copy()
    test_df = dataframe.iloc[test_positions].copy()

    print(f"Seed: {seed}")
    print(f"Target test rows: {target_test_rows:,}")
    print(f"Actual test rows: {len(test_df):,}")

    return train_df, test_df


# =============================================================================
# SCAFFOLD SPLIT
# =============================================================================

def scaffold_split(dataframe, seed):
    """
    Scaffold split ensuring the same scaffold never crosses Train/Test.

    Uses the seed to shuffle scaffold groups and greedily
    selects groups so that test size is as close to 20% as possible.
    """
    print_function("scaffold_split")

    target_test_rows = calculate_test_count(
        len(dataframe),
        TEST_SIZE
    )

    scaffold_groups = []

    for _, group in dataframe.groupby(
        "_Scaffold",
        sort=False
    ):
        scaffold_groups.append(
            group.index.to_list()
        )

    # DataFrame index labels may not equal iloc positions
    index_to_position = {
        index: position
        for position, index in enumerate(dataframe.index)
    }

    position_groups = [
        [
            index_to_position[index]
            for index in group
        ]
        for group in scaffold_groups
    ]

    rng = np.random.RandomState(seed)
    order = rng.permutation(len(position_groups))

    ordered_groups = [
        position_groups[index]
        for index in order
    ]

    selected_groups, _ = choose_groups_near_target(
        ordered_groups,
        target_test_rows
    )

    test_positions = sorted(
        position
        for group in selected_groups
        for position in group
    )

    test_position_set = set(test_positions)

    train_positions = [
        position
        for position in range(len(dataframe))
        if position not in test_position_set
    ]

    train_df = dataframe.iloc[train_positions].copy()
    test_df = dataframe.iloc[test_positions].copy()

    print(f"Seed: {seed}")
    print(f"Target test rows: {target_test_rows:,}")
    print(f"Actual test rows: {len(test_df):,}")

    return train_df, test_df


# =============================================================================
# MAXMIN FUNCTIONS
# =============================================================================

def get_maxmin_candidate_indices(dataframe, seed):
    """
    Generate candidate positions for MaxMin.

    IMPORTANT:
    - Uses 1 representative per unique molecule group
    - Does not limit the candidate pool to 10,000
    - Seed controls the order of candidate representatives
    """
    print_function("get_maxmin_candidate_indices")

    molecule_groups = build_molecule_groups(dataframe)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(molecule_groups))

    candidate_positions = [
        molecule_groups[group_index][0]
        for group_index in order
    ]

    print(
        f"Total candidate molecules: "
        f"{len(candidate_positions):,}"
    )

    return candidate_positions


def calculate_maxmin_test_indices(
    fingerprints,
    candidate_indices,
    target_count,
    seed
):
    """
    Select representative molecules using iterative MaxMin.

    Algorithm:
    1. Seed selects the initial molecule
    2. Compute minimum Tanimoto distance of every candidate
       to the selected set
    3. Select the candidate with the highest minimum distance
    4. Use seed-controlled tie breaking if distances are equal
    5. Repeat until target_count is reached

    IMPORTANT:
    - Does not use RT
    - Does not substitute random split for MaxMin
    - Uses all unique molecule candidates
    """
    print_function("calculate_maxmin_test_indices")

    if target_count <= 0:
        raise SplitValidationError(
            "MaxMin target_count must be greater than 0"
        )

    if not candidate_indices:
        raise SplitValidationError(
            "MaxMin candidate list is empty"
        )

    if target_count > len(candidate_indices):
        raise SplitValidationError(
            f"MaxMin target_count ({target_count:,}) is greater than "
            f"the number of unique molecule candidates "
            f"({len(candidate_indices):,})"
        )

    rng = np.random.RandomState(seed)
    candidate_indices = list(candidate_indices)

    first_position = rng.randint(len(candidate_indices))
    first_index = candidate_indices[first_position]

    selected_indices = [first_index]

    remaining_indices = [
        index
        for index in candidate_indices
        if index != first_index
    ]

    first_fp = fingerprints[first_index]
    minimum_distances = np.empty(
        len(remaining_indices),
        dtype=np.float32
    )

    for start in range(
        0,
        len(remaining_indices),
        MAXMIN_BATCH_SIZE
    ):
        end = min(
            start + MAXMIN_BATCH_SIZE,
            len(remaining_indices)
        )

        batch = remaining_indices[start:end]

        similarities = DataStructs.BulkTanimotoSimilarity(
            first_fp,
            [fingerprints[index] for index in batch]
        )

        minimum_distances[start:end] = (
            1.0 - np.asarray(similarities, dtype=np.float32)
        )

    while len(selected_indices) < target_count:
        if not remaining_indices:
            break

        best_distance = np.max(minimum_distances)

        best_positions = np.flatnonzero(
            np.isclose(
                minimum_distances,
                best_distance,
                rtol=MAXMIN_TIE_RTOL,
                atol=MAXMIN_TIE_ATOL
            )
        )

        # Corrected: do not use np.argmax alone.
        # Seed controls tie breaking.
        best_position = int(rng.choice(best_positions))
        best_index = remaining_indices[best_position]

        selected_indices.append(best_index)
        selected_fp = fingerprints[best_index]

        remaining_indices.pop(best_position)
        minimum_distances = np.delete(
            minimum_distances,
            best_position
        )

        if not remaining_indices:
            break

        for start in range(
            0,
            len(remaining_indices),
            MAXMIN_BATCH_SIZE
        ):
            end = min(
                start + MAXMIN_BATCH_SIZE,
                len(remaining_indices)
            )

            batch = remaining_indices[start:end]

            similarities = DataStructs.BulkTanimotoSimilarity(
                selected_fp,
                [fingerprints[index] for index in batch]
            )

            distances = (
                1.0
                - np.asarray(
                    similarities,
                    dtype=np.float32
                )
            )

            minimum_distances[start:end] = np.minimum(
                minimum_distances[start:end],
                distances
            )

        if (
            len(selected_indices) % 100 == 0
            or len(selected_indices) == target_count
        ):
            print(
                f"  MaxMin selected: "
                f"{len(selected_indices):,}/"
                f"{target_count:,}"
            )

    print(
        f"MaxMin selection complete: "
        f"{len(selected_indices):,} molecules"
    )

    return selected_indices


def maxmin_split(dataframe, fingerprints, seed):
    """
    Create MaxMin diversity split while maintaining molecule-group integrity.

    Because duplicate molecules must remain on the same side:
    - MaxMin selects unique molecule representatives
    - Then all rows belonging to selected molecules are assigned to Test

    The test row count may therefore not match the target exactly
    when molecule groups contain more than 1 row.
    """
    print_function("maxmin_split")

    total_rows = len(dataframe)
    target_test_rows = calculate_test_count(
        total_rows,
        TEST_SIZE
    )

    print(f"Seed: {seed}")
    print(f"Target test rows: {target_test_rows:,}")
    print("Candidate pool: ALL unique molecule groups")

    groups = {}
    for position, key in enumerate(
        dataframe["_Molecule_Key"].tolist()
    ):
        groups.setdefault(key, []).append(position)

    unique_keys = list(groups.keys())
    print(f"Total molecule groups: {len(unique_keys):,}")

    candidate_positions = get_maxmin_candidate_indices(
        dataframe,
        seed
    )

    # Estimate number of unique molecule groups needed.
    # This is only the MaxMin selection count; final Test rows are
    # determined after expanding selected molecule groups.
    group_sizes = np.asarray(
        [len(groups[key]) for key in unique_keys],
        dtype=np.int64
    )

    average_group_size = group_sizes.mean()
    estimated_group_count = int(
        math.ceil(
            target_test_rows / max(average_group_size, 1.0)
        )
    )

    estimated_group_count = max(
        1,
        min(estimated_group_count, len(candidate_positions))
    )

    print(
        f"Estimated unique molecule target: "
        f"{estimated_group_count:,}"
    )

    selected_positions = calculate_maxmin_test_indices(
        fingerprints=fingerprints,
        candidate_indices=candidate_positions,
        target_count=estimated_group_count,
        seed=seed
    )

    # Convert selected representative positions to molecule keys.
    selected_keys = set(
        dataframe.iloc[position]["_Molecule_Key"]
        for position in selected_positions
    )

    # Expand to ALL rows belonging to selected molecules.
    test_mask = dataframe["_Molecule_Key"].isin(selected_keys)

    test_df = dataframe.loc[test_mask].copy()
    train_df = dataframe.loc[~test_mask].copy()

    # The selected count can differ from 20% rows because duplicate
    # molecule groups must never cross Train/Test.
    print(
        f"Actual Test rows after group expansion: "
        f"{len(test_df):,}"
    )

    return train_df, test_df


# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_split(original_df, train_df, test_df, method):
    """Validate split integrity and check for data leakage."""
    print_function("validate_split")

    original_ids = set(
        original_df["Original_Row_ID"].tolist()
    )
    train_ids = set(train_df["Original_Row_ID"].tolist())
    test_ids = set(test_df["Original_Row_ID"].tolist())

    row_overlap = len(train_ids.intersection(test_ids))
    all_assigned = train_ids.union(test_ids) == original_ids
    total_row_check = (
        len(train_df) + len(test_df) == len(original_df)
    )

    train_molecules = set(
        train_df["_Molecule_Key"].tolist()
    )
    test_molecules = set(
        test_df["_Molecule_Key"].tolist()
    )

    molecule_overlap = len(
        train_molecules.intersection(test_molecules)
    )

    if method == "Scaffold":
        train_scaffolds = set(
            train_df["_Scaffold"].tolist()
        )
        test_scaffolds = set(
            test_df["_Scaffold"].tolist()
        )

        scaffold_overlap = len(
            train_scaffolds.intersection(test_scaffolds)
        )
        scaffold_status = (
            "PASS" if scaffold_overlap == 0 else "ERROR"
        )
    else:
        scaffold_overlap = np.nan
        scaffold_status = "NA"

    row_status = "PASS" if row_overlap == 0 else "ERROR"
    molecule_status = (
        "PASS" if molecule_overlap == 0 else "ERROR"
    )

    errors = []

    if row_overlap != 0:
        errors.append(
            f"Original_Row_ID overlap = {row_overlap}"
        )

    if not all_assigned:
        errors.append(
            "Some Original_Row_IDs are missing or not fully assigned"
        )

    if not total_row_check:
        errors.append(
            "Train_Rows + Test_Rows != Total_Rows"
        )

    if molecule_overlap != 0:
        errors.append(
            f"Molecule overlap = {molecule_overlap}"
        )

    if method == "Scaffold" and scaffold_overlap != 0:
        errors.append(
            f"Scaffold overlap = {scaffold_overlap}"
        )

    validation_status = "PASS" if not errors else "ERROR"

    result = {
        "Original_Row_ID_Overlap": int(row_overlap),
        "Original_Row_ID_Overlap_Status": row_status,
        "Molecule_Overlap": int(molecule_overlap),
        "Molecule_Overlap_Status": molecule_status,
        "All_Rows_Assigned": bool(all_assigned),
        "Total_Row_Check": bool(total_row_check),
        "Scaffold_Overlap": scaffold_overlap,
        "Scaffold_Overlap_Status": scaffold_status,
        "Validation_Status": validation_status,
        "Error_Message": " | ".join(errors)
    }

    print(
        f"Original_Row_ID overlap: {row_overlap}"
    )
    print(
        f"Molecule overlap: {molecule_overlap}"
    )

    if method == "Scaffold":
        print(
            f"Scaffold overlap: {scaffold_overlap}"
        )

    print(f"Validation: {validation_status}")

    return result


def calculate_rt_statistics(dataframe, rt_column):
    """Calculate mean and sample SD strictly from actual RT values."""
    values = pd.to_numeric(
        dataframe[rt_column],
        errors="raise"
    )

    return {
        "mean": values.mean(),
        "sd": values.std(ddof=SD_DDOF)
    }


def calculate_split_statistics(
    original_df,
    train_df,
    test_df,
    method,
    seed,
    rt_column,
    validation
):
    """Collect statistics for summary.csv."""
    print_function("calculate_split_statistics")

    total_rows = len(original_df)
    train_rows = len(train_df)
    test_rows = len(test_df)

    total_rt = calculate_rt_statistics(
        original_df,
        rt_column
    )
    train_rt = calculate_rt_statistics(
        train_df,
        rt_column
    )
    test_rt = calculate_rt_statistics(
        test_df,
        rt_column
    )

    if method == "Scaffold":
        total_scaffolds = original_df["_Scaffold"].nunique()
        train_scaffolds = train_df["_Scaffold"].nunique()
        test_scaffolds = test_df["_Scaffold"].nunique()
    else:
        total_scaffolds = np.nan
        train_scaffolds = np.nan
        test_scaffolds = np.nan

    if method == "MaxMin":
        fp_type = FINGERPRINT_TYPE
        radius = MORGAN_RADIUS
        nbits = MORGAN_NBITS
        similarity = SIMILARITY_METRIC
        distance = DISTANCE_METRIC
        selection = SELECTION_METHOD
    else:
        fp_type = np.nan
        radius = np.nan
        nbits = np.nan
        similarity = np.nan
        distance = np.nan
        selection = np.nan

    warning_messages = []

    if abs((test_rows / total_rows) - TEST_SIZE) > 0.001:
        warning_messages.append(
            "Actual test percentage differs from 20% target because "
            "whole molecule/scaffold groups are kept together"
        )

    return {
        "Split_ID": f"{method}_seed{seed}",
        "Method": method,
        "Seed": seed,
        "Total_Rows": total_rows,
        "Train_Rows": train_rows,
        "Test_Rows": test_rows,
        "Rows_Accounted_For": train_rows + test_rows,
        "Train_Percentage": train_rows / total_rows * 100,
        "Test_Percentage": test_rows / total_rows * 100,
        "Target_Test_Percentage": TEST_SIZE * 100,
        "Test_Size_Deviation": (
            test_rows / total_rows * 100
            - TEST_SIZE * 100
        ),
        "Total_RT_Mean": total_rt["mean"],
        "Total_RT_SD": total_rt["sd"],
        "Train_RT_Mean": train_rt["mean"],
        "Train_RT_SD": train_rt["sd"],
        "Test_RT_Mean": test_rt["mean"],
        "Test_RT_SD": test_rt["sd"],
        "RT_Mean_Difference": abs(
            train_rt["mean"] - test_rt["mean"]
        ),
        "Original_Row_ID_Overlap": (
            validation["Original_Row_ID_Overlap"]
        ),
        "Original_Row_ID_Overlap_Status": (
            validation["Original_Row_ID_Overlap_Status"]
        ),
        "Molecule_Overlap": validation["Molecule_Overlap"],
        "Molecule_Overlap_Status": (
            validation["Molecule_Overlap_Status"]
        ),
        "All_Rows_Assigned": validation["All_Rows_Assigned"],
        "Total_Row_Check": validation["Total_Row_Check"],
        "Total_Scaffolds": total_scaffolds,
        "Train_Scaffolds": train_scaffolds,
        "Test_Scaffolds": test_scaffolds,
        "Scaffold_Overlap": validation["Scaffold_Overlap"],
        "Scaffold_Overlap_Status": (
            validation["Scaffold_Overlap_Status"]
        ),
        "Fingerprint_Type": fp_type,
        "Morgan_Radius": radius,
        "Morgan_NBits": nbits,
        "Similarity_Metric": similarity,
        "Distance_Metric": distance,
        "Selection_Method": selection,
        "Validation_Status": validation["Validation_Status"],
        "Warning_Message": " | ".join(warning_messages),
        "Error_Message": validation["Error_Message"]
    }


# =============================================================================
# OUTPUT AND RESUME FUNCTIONS
# =============================================================================

def prepare_output_dataframe(dataframe):
    """Drop internal columns only before saving output."""
    internal_columns = [
        "_RDKit_Mol",
        "_Molecule_Key",
        "_Scaffold"
    ]

    columns_to_drop = [
        column for column in internal_columns
        if column in dataframe.columns
    ]

    return dataframe.drop(
        columns=columns_to_drop
    ).copy()


def get_split_directory(method, seed):
    """Return the split directory."""
    return OUTPUT_DIR / method / f"seed_{seed}"


def get_checkpoint_file(method, seed):
    """Return the checkpoint file path for a split."""
    return CHECKPOINT_DIR / f"{method}_seed{seed}.json"


def save_split_files(train_df, test_df, method, seed):
    """Save train.csv and test.csv."""
    print_function("save_split_files")

    split_directory = get_split_directory(method, seed)
    ensure_directory(split_directory)

    train_file = split_directory / "train.csv"
    test_file = split_directory / "test.csv"

    atomic_save_csv(
        prepare_output_dataframe(train_df),
        train_file,
        index=False
    )

    atomic_save_csv(
        prepare_output_dataframe(test_df),
        test_file,
        index=False
    )

    print(f"Saved: {train_file}")
    print(f"Saved: {test_file}")

    return train_file, test_file


def split_files_exist(method, seed):
    """Check whether train/test files for the split already exist."""
    directory = get_split_directory(method, seed)

    return (
        (directory / "train.csv").exists()
        and (directory / "test.csv").exists()
    )


def save_checkpoint(method, seed, statistics):
    """Save checkpoint after a split succeeds."""
    checkpoint = {
        "method": method,
        "seed": seed,
        "completed_at": get_timestamp(),
        "statistics": statistics
    }

    atomic_save_json(
        checkpoint,
        get_checkpoint_file(method, seed)
    )


def load_checkpoint(method, seed):
    """Load checkpoint if it exists."""
    file_path = get_checkpoint_file(method, seed)

    if not file_path.exists():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        raise ResumeError(
            f"Unable to read checkpoint: {file_path}\n"
            f"Reason: {error}"
        ) from error


def load_existing_split(method, seed):
    """Load an already completed split for resuming."""
    directory = get_split_directory(method, seed)
    train_file = directory / "train.csv"
    test_file = directory / "test.csv"

    if not train_file.exists() or not test_file.exists():
        return None

    train_df = safe_read_csv(train_file)
    test_df = safe_read_csv(test_file)

    return train_df, test_df


def save_run_info(smiles_column, rt_column, total_rows):
    """Save configuration metadata for the run."""
    info = {
        "created_at": get_timestamp(),
        "input_file": str(INPUT_FILE),
        "output_dir": str(OUTPUT_DIR),
        "total_rows": int(total_rows),
        "smiles_column": smiles_column,
        "rt_column": rt_column,
        "test_size": TEST_SIZE,
        "seeds": SEEDS,
        "morgan_radius": MORGAN_RADIUS,
        "morgan_nbits": MORGAN_NBITS,
        "rdkit_version": rdBase.rdkitVersion,
        "maxmin_candidate_pool": "ALL_UNIQUE_MOLECULES",
        "seed_similarity_report": str(SEED_SIMILARITY_FILE),
        "seed_similarity_fingerprint_type": FINGERPRINT_TYPE,
        "seed_similarity_morgan_radius": MORGAN_RADIUS,
        "seed_similarity_morgan_nbits": MORGAN_NBITS,
        "seed_similarity_metric": SIMILARITY_METRIC
    }

    atomic_save_json(info, RUN_INFO_FILE)


# =============================================================================
# SEED COMPARISON
# =============================================================================

# -----------------------------------------------------------------------------
# MAXIMUM TANIMOTO SEED SIMILARITY
# -----------------------------------------------------------------------------

def create_fingerprints_from_split(dataframe, smiles_column):
    """Create Morgan fingerprints from SMILES in Train/Test output files.

    Uses original SMILES values from output files without modification and uses
    the same parameters as MaxMin: radius=2, nBits=2048. Stops and reports
    Original_Row_ID if a molecule/fingerprint cannot be generated to prevent
    reporting similarity from incomplete data.
    """
    print_function("create_fingerprints_from_split")

    if smiles_column not in dataframe.columns:
        raise ResumeError(
            f"Split output is missing SMILES column: {smiles_column}"
        )

    if "Original_Row_ID" not in dataframe.columns:
        raise ResumeError(
            "Split output is missing Original_Row_ID"
        )

    fingerprints = []
    total = len(dataframe)

    for position, (_, row) in enumerate(dataframe.iterrows(), start=1):
        smiles = row[smiles_column]
        mol = Chem.MolFromSmiles(str(smiles))

        if mol is None:
            raise ResumeError(
                "Unable to create RDKit molecule for similarity analysis: "
                f"Original_Row_ID={row['Original_Row_ID']}, SMILES={smiles}"
            )

        try:
            fingerprint = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                radius=MORGAN_RADIUS,
                nBits=MORGAN_NBITS
            )
        except Exception as error:
            raise RuntimeError(
                "Failed to create Morgan fingerprint for similarity analysis: "
                f"Original_Row_ID={row['Original_Row_ID']}"
            ) from error

        fingerprints.append(fingerprint)

        if position % 10000 == 0 or position == total:
            print(
                f"  Similarity fingerprints: {position:,}/{total:,}"
            )

    return fingerprints


def calculate_max_tanimoto(source_fingerprints, target_fingerprints):
    """Calculate Maximum Tanimoto from every molecule in Source to Target.

    For each molecule in Source, computes Tanimoto similarity against all
    fingerprints in Target and keeps only the maximum value. This metric is
    therefore directional:

        A -> B may not equal B -> A

    Returns an array of maximum similarity values (one per source molecule).
    Uses RDKit BulkTanimotoSimilarity to avoid allocating a large similarity
    matrix in memory.
    """
    if not source_fingerprints:
        raise ValueError("Source fingerprint set is empty")

    if not target_fingerprints:
        raise ValueError("Target fingerprint set is empty")

    max_similarities = np.empty(
        len(source_fingerprints),
        dtype=np.float32
    )

    total = len(source_fingerprints)

    for start in range(0, total, MAXMIN_BATCH_SIZE):
        end = min(start + MAXMIN_BATCH_SIZE, total)

        for offset, fingerprint in enumerate(
            source_fingerprints[start:end],
            start=start
        ):
            similarities = DataStructs.BulkTanimotoSimilarity(
                fingerprint,
                target_fingerprints
            )
            max_similarities[offset] = max(similarities)

        print(
            f"  MaxTanimoto progress: {end:,}/{total:,}"
        )

    return max_similarities


def summarize_max_tanimoto(max_similarities):
    """Summarize the distribution of Maximum Tanimoto similarities."""
    values = np.asarray(max_similarities, dtype=float)

    return {
        "Source_Molecules": int(values.size),
        "Mean_MaxTanimoto": float(np.mean(values)),
        "Median_MaxTanimoto": float(np.median(values)),
        "SD_MaxTanimoto": float(np.std(values, ddof=SD_DDOF))
        if values.size > 1 else 0.0,
        "Min_MaxTanimoto": float(np.min(values)),
        "Max_MaxTanimoto": float(np.max(values)),
        "Exact_MaxTanimoto_1_Count": int(
            np.isclose(values, 1.0, rtol=0.0, atol=1e-12).sum()
        ),
        "Exact_MaxTanimoto_1_Percentage": float(
            np.isclose(values, 1.0, rtol=0.0, atol=1e-12).mean() * 100
        )
    }


def build_similarity_row(
    method,
    seed_a,
    seed_b,
    comparison,
    source_label,
    target_label,
    source_fingerprints,
    target_fingerprints
):
    """Build a MaxTanimoto result row for one directional comparison."""
    print(
        f"Calculating {method} | Seed {seed_a} vs {seed_b} | "
        f"{comparison}"
    )
    print(
        f"  Source: {source_label} ({len(source_fingerprints):,} molecules)"
    )
    print(
        f"  Target: {target_label} ({len(target_fingerprints):,} molecules)"
    )

    values = calculate_max_tanimoto(
        source_fingerprints,
        target_fingerprints
    )
    statistics = summarize_max_tanimoto(values)

    row = {
        "Method": method,
        "Seed_A": int(seed_a),
        "Seed_B": int(seed_b),
        "Comparison": comparison,
        "Source_Set": source_label,
        "Target_Set": target_label,
        "Fingerprint_Type": FINGERPRINT_TYPE,
        "Morgan_Radius": MORGAN_RADIUS,
        "Morgan_NBits": MORGAN_NBITS,
        "Similarity_Metric": SIMILARITY_METRIC
    }
    row.update(statistics)

    print(
        "  Mean MaxTanimoto: "
        f"{row['Mean_MaxTanimoto']:.6f}"
    )
    print(
        "  Median MaxTanimoto: "
        f"{row['Median_MaxTanimoto']:.6f}"
    )
    print(
        "  Exact similarity = 1.0: "
        f"{row['Exact_MaxTanimoto_1_Count']:,} "
        f"({row['Exact_MaxTanimoto_1_Percentage']:.2f}%)"
    )

    return row


def load_existing_seed_similarity_results():
    """Load existing similarity results to allow resuming if runtime stops."""
    if not SEED_SIMILARITY_FILE.exists():
        return pd.DataFrame()

    try:
        report = safe_read_csv(SEED_SIMILARITY_FILE)
    except Exception as error:
        raise ResumeError(
            f"Unable to read existing similarity report: {SEED_SIMILARITY_FILE}"
        ) from error

    required_columns = {
        "Method", "Seed_A", "Seed_B", "Comparison",
        "Source_Set", "Target_Set",
        "Fingerprint_Type", "Morgan_Radius", "Morgan_NBits",
        "Similarity_Metric"
    }

    if not required_columns.issubset(report.columns):
        print(
            "[WARNING] Existing similarity report schema does not match the current version; "
            "starting a new report"
        )
        return pd.DataFrame()

    return report


def similarity_result_exists(
    report,
    method,
    seed_a,
    seed_b,
    comparison
):
    """Check whether this comparison is already completed with matching config."""
    if report.empty:
        return False

    match = report[
        (report["Method"] == method)
        & (report["Seed_A"] == seed_a)
        & (report["Seed_B"] == seed_b)
        & (report["Comparison"] == comparison)
        & (report["Fingerprint_Type"] == FINGERPRINT_TYPE)
        & (pd.to_numeric(report["Morgan_Radius"], errors="coerce") == MORGAN_RADIUS)
        & (pd.to_numeric(report["Morgan_NBits"], errors="coerce") == MORGAN_NBITS)
        & (report["Similarity_Metric"] == SIMILARITY_METRIC)
    ]

    return not match.empty


def append_similarity_result(existing_report, new_row):
    """Append one result and save immediately to support resuming after interruption."""
    new_report = pd.concat(
        [existing_report, pd.DataFrame([new_row])],
        ignore_index=True
    )

    atomic_save_csv(
        new_report,
        SEED_SIMILARITY_FILE,
        index=False
    )

    return new_report


def compare_seed_similarity(split_sets, smiles_column):
    """Compare structural similarity between every pair of seeds.

    Compares within each method across all 10 seed pairs and 2 types per pair:

    1. Train_vs_Train : compare Training chemical space between seeds
    2. Test_vs_Test   : compare Test chemical space between seeds

    Skips TrainA_vs_TestB and TestA_vs_TrainB as they are not required for the
    primary objective of assessing seed variation effects.

    Each comparison is saved immediately to seed_similarity_report.csv so the
    program can resume from the last completed entry if Colab/internet/runtime stops.
    """
    print_function("compare_seed_similarity")

    report = load_existing_seed_similarity_results()

    # The updated version uses only Train_vs_Train and Test_vs_Test.
    # Remove any legacy cross-seed Train/Test comparisons so that
    # seed_similarity_report.csv retains only the 60 new-format comparisons.
    allowed_comparisons = {"Train_vs_Train", "Test_vs_Test"}
    if not report.empty and "Comparison" in report.columns:
        original_count = len(report)
        report = report[report["Comparison"].isin(allowed_comparisons)].copy()
        if len(report) != original_count:
            atomic_save_csv(report, SEED_SIMILARITY_FILE, index=False)
            print(
                f"[UPDATE] Removed legacy comparison results: "
                f"{original_count - len(report):,} rows"
            )

    if not report.empty:
        print(
            f"[RESUME] Found existing similarity results: {len(report):,} rows"
        )

    total_expected = len(["Random", "Scaffold", "MaxMin"]) * 10 * 2
    completed = 0

    for method in ["Random", "Scaffold", "MaxMin"]:
        for seed_a, seed_b in combinations(SEEDS, 2):
            if (method, seed_a) not in split_sets or (method, seed_b) not in split_sets:
                raise ResumeError(
                    f"Missing split data for {method} seed {seed_a} or {seed_b}"
                )

            # Compare between seeds using only the 2 necessary modes:
            # 1. Train_vs_Train = examine Training chemical space differences
            # 2. Test_vs_Test   = examine Test chemical space differences
            comparisons = [
                (
                    "Train_vs_Train",
                    "Train",
                    "Train",
                    split_sets[(method, seed_a)]["train"],
                    split_sets[(method, seed_b)]["train"]
                ),
                (
                    "Test_vs_Test",
                    "Test",
                    "Test",
                    split_sets[(method, seed_a)]["test"],
                    split_sets[(method, seed_b)]["test"]
                )
            ]

            for (
                comparison,
                source_label,
                target_label,
                source_df,
                target_df
            ) in comparisons:
                completed += 1

                print()
                print(
                    f"[SIMILARITY {completed}/{total_expected}] "
                    f"{method} - Seed {seed_a} vs {seed_b} - {comparison}"
                )

                if similarity_result_exists(
                    report,
                    method,
                    seed_a,
                    seed_b,
                    comparison
                ):
                    print("[RESUME] Comparison already completed - skipping")
                    continue

                source_fingerprints = create_fingerprints_from_split(
                    source_df,
                    smiles_column
                )
                target_fingerprints = create_fingerprints_from_split(
                    target_df,
                    smiles_column
                )

                row = build_similarity_row(
                    method=method,
                    seed_a=seed_a,
                    seed_b=seed_b,
                    comparison=comparison,
                    source_label=source_label,
                    target_label=target_label,
                    source_fingerprints=source_fingerprints,
                    target_fingerprints=target_fingerprints
                )

                report = append_similarity_result(report, row)

    if report.empty:
        raise RuntimeError("Unable to create seed similarity report")

    expected_keys = {
        (method, seed_a, seed_b, comparison)
        for method in ["Random", "Scaffold", "MaxMin"]
        for seed_a, seed_b in combinations(SEEDS, 2)
        for comparison in [
            "Train_vs_Train",
            "Test_vs_Test"
        ]
    }

    actual_keys = set(
        zip(
            report["Method"],
            report["Seed_A"].astype(int),
            report["Seed_B"].astype(int),
            report["Comparison"]
        )
    )

    missing = expected_keys - actual_keys
    if missing:
        raise RuntimeError(
            f"Seed similarity report is incomplete; missing {len(missing)} comparisons"
        )

    report = report.sort_values(
        ["Method", "Seed_A", "Seed_B", "Comparison"]
    ).reset_index(drop=True)

    atomic_save_csv(
        report,
        SEED_SIMILARITY_FILE,
        index=False
    )

    print()
    print(
        f"Seed similarity report completed: {len(report):,} rows"
    )
    print(f"Saved: {SEED_SIMILARITY_FILE}")

    return report


def compare_seed_splits(split_results):
    """Compare Test sets for every pair of seeds within each method."""
    print_function("compare_seed_splits")

    rows = []

    for method in ["Random", "Scaffold", "MaxMin"]:
        method_results = {
            seed: split_results[(method, seed)]
            for seed in SEEDS
            if (method, seed) in split_results
        }

        for seed_a, seed_b in combinations(
            sorted(method_results),
            2
        ):
            test_a = set(
                method_results[seed_a]["test_ids"]
            )
            test_b = set(
                method_results[seed_b]["test_ids"]
            )

            same = len(test_a.intersection(test_b))
            union = len(test_a.union(test_b))
            different = len(test_a.symmetric_difference(test_b))

            overlap_percentage = (
                same / union * 100
                if union > 0 else 0.0
            )

            identical = test_a == test_b

            rows.append(
                {
                    "Method": method,
                    "Seed_A": seed_a,
                    "Seed_B": seed_b,
                    "Same_Test_Rows": same,
                    "Different_Test_Rows": different,
                    "Test_Overlap_Percentage": overlap_percentage,
                    "Identical_Test_Split": bool(identical)
                }
            )

    report = pd.DataFrame(rows)
    atomic_save_csv(
        report,
        SEED_OVERLAP_FILE,
        index=False
    )

    identical_count = (
        report["Identical_Test_Split"].sum()
        if not report.empty else 0
    )

    if identical_count > 0:
        print(
            f"WARNING: Found {identical_count} pairs where "
            "different seeds produced identical Test splits"
        )
    else:
        print("Seed comparison: No pairs produced identical Test splits")

    print(f"Saved: {SEED_OVERLAP_FILE}")

    return report


def save_summary(summary_rows):
    """Create summary.csv."""
    print_function("save_summary")

    summary = pd.DataFrame(summary_rows)

    summary_columns = [
        "Split_ID", "Method", "Seed",
        "Total_Rows", "Train_Rows", "Test_Rows",
        "Rows_Accounted_For",
        "Train_Percentage", "Test_Percentage",
        "Target_Test_Percentage", "Test_Size_Deviation",
        "Total_RT_Mean", "Total_RT_SD",
        "Train_RT_Mean", "Train_RT_SD",
        "Test_RT_Mean", "Test_RT_SD",
        "RT_Mean_Difference",
        "Original_Row_ID_Overlap",
        "Original_Row_ID_Overlap_Status",
        "Molecule_Overlap",
        "Molecule_Overlap_Status",
        "All_Rows_Assigned",
        "Total_Row_Check",
        "Total_Scaffolds",
        "Train_Scaffolds",
        "Test_Scaffolds",
        "Scaffold_Overlap",
        "Scaffold_Overlap_Status",
        "Fingerprint_Type",
        "Morgan_Radius",
        "Morgan_NBits",
        "Similarity_Metric",
        "Distance_Metric",
        "Selection_Method",
        "Validation_Status",
        "Warning_Message",
        "Error_Message"
    ]

    summary = summary.reindex(columns=summary_columns)

    atomic_save_csv(
        summary,
        SUMMARY_FILE,
        index=False
    )

    print(f"Summary saved: {SUMMARY_FILE}")

    return summary


# =============================================================================
# FINAL VALIDATION REPORT
# =============================================================================

def create_final_validation_report(
    original_df,
    invalid_smiles_count,
    summary_df,
    seed_report
):
    """Create final_validation_report.csv."""
    print_function("create_final_validation_report")

    rows = []

    rows.append({
        "Category": "Input",
        "Item": "Input_Rows",
        "Value": len(original_df),
        "Status": "PASS",
        "Message": ""
    })

    rows.append({
        "Category": "Input",
        "Item": "Invalid_SMILES",
        "Value": invalid_smiles_count,
        "Status": (
            "PASS" if invalid_smiles_count == 0 else "ERROR"
        ),
        "Message": ""
    })

    for method in ["Random", "Scaffold", "MaxMin"]:
        method_summary = summary_df[
            summary_df["Method"] == method
        ]

        rows.append({
            "Category": method,
            "Item": "Completed_Splits",
            "Value": len(method_summary),
            "Status": (
                "PASS"
                if len(method_summary) == len(SEEDS)
                else "ERROR"
            ),
            "Message": ""
        })

        for _, item in method_summary.iterrows():
            rows.append({
                "Category": method,
                "Item": item["Split_ID"],
                "Value": (
                    f"Train={item['Train_Rows']}; "
                    f"Test={item['Test_Rows']}; "
                    f"Test%={item['Test_Percentage']:.4f}; "
                    f"MolOverlap={item['Molecule_Overlap']}; "
                    f"RowOverlap={item['Original_Row_ID_Overlap']}"
                ),
                "Status": item["Validation_Status"],
                "Message": (
                    item["Warning_Message"]
                    if pd.isna(item["Error_Message"])
                    or item["Error_Message"] == ""
                    else item["Error_Message"]
                )
            })

    identical_pairs = (
        int(seed_report["Identical_Test_Split"].sum())
        if not seed_report.empty else 0
    )

    rows.append({
        "Category": "Seed_Comparison",
        "Item": "Identical_Test_Split_Pairs",
        "Value": identical_pairs,
        "Status": (
            "WARNING" if identical_pairs > 0 else "PASS"
        ),
        "Message": (
            "Different seeds produced identical test sets"
            if identical_pairs > 0 else ""
        )
    })

    report = pd.DataFrame(rows)

    atomic_save_csv(
        report,
        FINAL_VALIDATION_FILE,
        index=False
    )

    print(
        f"Final validation report saved: "
        f"{FINAL_VALIDATION_FILE}"
    )

    return report


# =============================================================================
# DISPLAY FUNCTIONS
# =============================================================================

def print_header():
    """Display header information before starting the pipeline."""
    print()
    print_separator()
    print("HPLC QSRR DATA SPLITTING")
    print_separator()
    print(f"Input file: {INPUT_FILE}")
    print(f"Test size: {TEST_SIZE * 100:.0f}%")
    print("Seeds: " + ", ".join(map(str, SEEDS)))
    print("Methods:")
    print("  - Random")
    print("  - Scaffold")
    print("  - MaxMin")
    print()


def print_split_status(
    split_number,
    total_splits,
    method,
    seed,
    train_df=None,
    test_df=None,
    validation=None
):
    """Display the status of each split iteration."""
    print()
    print(
        f"[{split_number}/{total_splits}] "
        f"{method} - Seed {seed}"
    )
    print()

    if train_df is not None and test_df is not None:
        total = len(train_df) + len(test_df)

        print(f"Total: {total:,}")
        print(
            f"Train: {len(train_df):,} "
            f"({len(train_df) / total * 100:.2f}%)"
        )
        print(
            f"Test: {len(test_df):,} "
            f"({len(test_df) / total * 100:.2f}%)"
        )

    if validation is not None:
        print()
        print(
            "Original_Row_ID overlap: "
            f"{validation['Original_Row_ID_Overlap']}"
        )
        print(
            "Molecule overlap: "
            f"{validation['Molecule_Overlap']}"
        )

        if validation["Scaffold_Overlap_Status"] != "NA":
            print(
                "Scaffold overlap: "
                f"{validation['Scaffold_Overlap']}"
            )

        print(
            f"Validation: "
            f"{validation['Validation_Status']}"
        )


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_one_split(
    original_df,
    method,
    seed,
    smiles_column,
    rt_column,
    fingerprints=None
):
    """Execute one split with validation, saving, and checkpointing."""
    if split_files_exist(method, seed):
        print()
        print(
            f"[RESUME] {method} - Seed {seed} "
            "found existing train/test files"
        )

        checkpoint = load_checkpoint(method, seed)

        if checkpoint is not None:
            print(
                "[RESUME] Checkpoint found; "
                "skipping split regeneration"
            )
            return checkpoint["statistics"]

        print(
            "[RESUME] Files found without checkpoint; "
            "re-running split to ensure valid verification"
        )

    if method == "Random":
        train_df, test_df = random_split(
            original_df,
            seed
        )
    elif method == "Scaffold":
        train_df, test_df = scaffold_split(
            original_df,
            seed
        )
    elif method == "MaxMin":
        if fingerprints is None:
            raise RuntimeError(
                "MaxMin requires fingerprints"
            )
        train_df, test_df = maxmin_split(
            original_df,
            fingerprints,
            seed
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    validation = validate_split(
        original_df,
        train_df,
        test_df,
        method
    )

    if validation["Validation_Status"] != "PASS":
        raise SplitValidationError(
            f"{method}_seed{seed} validation failed: "
            f"{validation['Error_Message']}"
        )

    statistics = calculate_split_statistics(
        original_df=original_df,
        train_df=train_df,
        test_df=test_df,
        method=method,
        seed=seed,
        rt_column=rt_column,
        validation=validation
    )

    save_split_files(
        train_df,
        test_df,
        method,
        seed
    )

    save_checkpoint(
        method,
        seed,
        statistics
    )

    return statistics


def main():
    """Control the entire pipeline."""
    print_header()

    ensure_directory(PROJECT_DIR)
    ensure_directory(OUTPUT_DIR)
    ensure_directory(CHECKPOINT_DIR)

    dataframe = load_data(INPUT_FILE)
    display_columns(dataframe)

    smiles_column = identify_smiles_column(dataframe)
    rt_column = identify_rt_column(dataframe)

    validate_input(
        dataframe,
        smiles_column,
        rt_column
    )

    dataframe = add_original_row_id(dataframe)

    validate_duplicate_original_row_ids(dataframe)

    dataframe, invalid_smiles_count = validate_smiles(
        dataframe,
        smiles_column
    )

    dataframe = create_molecule_keys(dataframe)
    dataframe = create_scaffolds(dataframe)

    save_run_info(
        smiles_column,
        rt_column,
        len(dataframe)
    )

    # Fingerprints are created once and reused across all MaxMin seeds.
    fingerprints = create_morgan_fingerprints(dataframe)

    all_jobs = [
        ("Random", seed)
        for seed in SEEDS
    ] + [
        ("Scaffold", seed)
        for seed in SEEDS
    ] + [
        ("MaxMin", seed)
        for seed in SEEDS
    ]

    summary_rows = []

    for split_number, (method, seed) in enumerate(
        all_jobs,
        start=1
    ):
        print_split_status(
            split_number,
            len(all_jobs),
            method,
            seed
        )

        statistics = run_one_split(
            original_df=dataframe,
            method=method,
            seed=seed,
            smiles_column=smiles_column,
            rt_column=rt_column,
            fingerprints=fingerprints
        )

        summary_rows.append(statistics)

        print(
            f"Completed: {method}_seed{seed}"
        )

    summary_df = save_summary(summary_rows)

    # Load Train/Test outputs from all splits to compare both row overlap
    # and Maximum Tanimoto similarity, even if some splits were resumed.
    split_results = {}
    split_sets = {}

    for method, seed in all_jobs:
        loaded = load_existing_split(method, seed)

        if loaded is None:
            raise ResumeError(
                f"Output not found for {method}_seed{seed}"
            )

        train_output_df, test_output_df = loaded

        if "Original_Row_ID" not in train_output_df.columns:
            raise ResumeError(
                f"Train output {method}_seed{seed} is missing Original_Row_ID"
            )

        if "Original_Row_ID" not in test_output_df.columns:
            raise ResumeError(
                f"Test output {method}_seed{seed} is missing Original_Row_ID"
            )

        split_results[(method, seed)] = {
            "test_ids": test_output_df[
                "Original_Row_ID"
            ].tolist()
        }

        split_sets[(method, seed)] = {
            "train": train_output_df,
            "test": test_output_df
        }

    seed_report = compare_seed_splits(split_results)

    seed_similarity_report = compare_seed_similarity(
        split_sets=split_sets,
        smiles_column=smiles_column
    )

    final_report = create_final_validation_report(
        original_df=dataframe,
        invalid_smiles_count=invalid_smiles_count,
        summary_df=summary_df,
        seed_report=seed_report
    )

    all_validation_pass = (
        summary_df["Validation_Status"] == "PASS"
    ).all()

    print()
    print_separator()
    print("FINAL SUMMARY")
    print_separator()
    print(f"Total input rows: {len(dataframe):,}")
    print(f"Invalid SMILES: {invalid_smiles_count}")
    print(f"Total splits: {len(summary_df)}")
    print(
        f"Random: "
        f"{(summary_df['Method'] == 'Random').sum()}"
    )
    print(
        f"Scaffold: "
        f"{(summary_df['Method'] == 'Scaffold').sum()}"
    )
    print(
        f"MaxMin: "
        f"{(summary_df['Method'] == 'MaxMin').sum()}"
    )
    print(
        f"All validation: "
        f"{'PASS' if all_validation_pass else 'ERROR'}"
    )
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Seed overlap: {SEED_OVERLAP_FILE}")
    print(f"Seed similarity: {SEED_SIMILARITY_FILE}")
    print(f"Final report: {FINAL_VALIDATION_FILE}")

    return summary_df, seed_report, seed_similarity_report, final_report


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        print_separator()
        print("FATAL ERROR")
        print_separator()
        print(error)
        print()
        traceback.print_exc()
        sys.exit(1)