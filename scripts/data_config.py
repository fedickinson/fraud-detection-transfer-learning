"""
Data Configuration and Constants

This module contains all configuration parameters, file paths, and constants
used throughout the project for reproducibility.
"""

from pathlib import Path

# ============================================================================
# Random Seeds for Reproducibility
# ============================================================================
RANDOM_SEED = 42
TEST_SPLIT_SEED = 42  # Used for creating the held-out test set
TRAIN_SPLIT_SEED = 123  # Used for creating training splits

# ============================================================================
# File Paths
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "DATA"

# European Credit Card Dataset
EUROPEAN_DIR = DATA_DIR / "european_2013"
EUROPEAN_ORIGINAL = EUROPEAN_DIR / "creditcard.csv"
EUROPEAN_TEST = EUROPEAN_DIR / "test.csv"
EUROPEAN_TRAIN_FULL = EUROPEAN_DIR / "train_full.csv"  # 80% training pool

# European training splits
EUROPEAN_SPLITS = {
    "005": EUROPEAN_DIR / "train_005.csv",  # 5% of training pool
    "010": EUROPEAN_DIR / "train_010.csv",  # 10% of training pool
    "025": EUROPEAN_DIR / "train_025.csv",  # 25% of training pool
    "050": EUROPEAN_DIR / "train_050.csv",  # 50% of training pool
    "100": EUROPEAN_DIR / "train_100.csv",  # 100% of training pool
}

# IEEE-CIS Fraud Detection Dataset
IEEE_DIR = DATA_DIR / "ieee_2019"
IEEE_TRAIN_TRANSACTION = IEEE_DIR / "train_transaction.csv"
IEEE_TRAIN_IDENTITY = IEEE_DIR / "train_identity.csv"
IEEE_TEST_TRANSACTION = IEEE_DIR / "test_transaction.csv"
IEEE_TEST_IDENTITY = IEEE_DIR / "test_identity.csv"

# Text-converted datasets
TEXT_DIR = DATA_DIR / "text_datasets"
EUROPEAN_TEXT_DIR = TEXT_DIR / "european"
IEEE_TEXT_DIR = TEXT_DIR / "ieee"

# European text splits (both templates, compressed)
EUROPEAN_TEXT_SPLITS = {
    "simple": {
        split: EUROPEAN_TEXT_DIR / "simple" / f"{split}.jsonl.gz" 
        for split in ["005", "010", "025", "050", "100", "test"]
    },
    "natural": {
        split: EUROPEAN_TEXT_DIR / "natural" / f"{split}.jsonl.gz" 
        for split in ["005", "010", "025", "050", "100", "test"]
    },
}

# IEEE text (both templates, compressed)
IEEE_TEXT_TRAIN = {
    "simple": IEEE_TEXT_DIR / "simple" / "train.jsonl.gz",
    "natural": IEEE_TEXT_DIR / "natural" / "train.jsonl.gz",
}

# Output directories
DOCS_DIR = PROJECT_ROOT / "DOCS"
FIGURES_DIR = DOCS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# ============================================================================
# Split Configuration
# ============================================================================
TEST_SIZE = 0.20  # 20% of data for test set (held constant)
TRAIN_SIZE = 0.80  # 80% of data forms the training pool

# Training split percentages (as fraction of the training pool, not full dataset)
SPLIT_PERCENTAGES = {
    "005": 0.05,   # ~14K examples
    "010": 0.10,   # ~28K examples
    "025": 0.25,   # ~71K examples
    "050": 0.50,   # ~142K examples
    "100": 1.00,   # ~284K examples (full training pool)
}

# ============================================================================
# Dataset Metadata
# ============================================================================

# European Credit Card Dataset
EUROPEAN_META = {
    "total_transactions": 284807,
    "fraud_cases": 492,
    "fraud_rate": 0.00172,  # 0.172%
    "num_features": 30,  # V1-V28 + Time + Amount
    "feature_names": ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"],
    "target_column": "Class",
    "source": "Dal Pozzolo et al. (2015), ULB Machine Learning Group",
    "year": 2015,
}

# IEEE-CIS Fraud Detection Dataset
IEEE_META = {
    "total_transactions": 590540,
    "fraud_rate": 0.035,  # ~3.5%
    "num_features": 434,
    "target_column": "isFraud",
    "source": "Kaggle IEEE-CIS Competition",
    "year": 2019,
}

# ============================================================================
# Expected Split Sizes (approximate)
# ============================================================================

# Based on 80% training pool = 227,846 transactions
EXPECTED_SPLIT_SIZES = {
    "test": {
        "total": 56961,      # 20% of 284,807
        "fraud": 98,         # ~20% of 492 fraud cases
        "fraud_rate": 0.00172,
    },
    "train_full": {
        "total": 227846,     # 80% of 284,807
        "fraud": 394,        # ~80% of 492 fraud cases
        "fraud_rate": 0.00172,
    },
    "005": {
        "total": 11392,      # 5% of training pool
        "fraud": 20,         # approximate
        "fraud_rate": 0.00172,
    },
    "010": {
        "total": 22785,      # 10% of training pool
        "fraud": 39,         # approximate
        "fraud_rate": 0.00172,
    },
    "025": {
        "total": 56962,      # 25% of training pool
        "fraud": 98,         # approximate
        "fraud_rate": 0.00172,
    },
    "050": {
        "total": 113923,     # 50% of training pool
        "fraud": 197,        # approximate
        "fraud_rate": 0.00172,
    },
    "100": {
        "total": 227846,     # 100% of training pool
        "fraud": 394,        # approximate
        "fraud_rate": 0.00172,
    },
}

# ============================================================================
# Feature Groups (for IEEE dataset analysis)
# ============================================================================
IEEE_FEATURE_GROUPS = {
    "transaction": ["TransactionAmt", "TransactionDT"],
    "card": [f"card{i}" for i in range(1, 7)],
    "addr": ["addr1", "addr2"],
    "dist": ["dist1", "dist2"],
    "email": ["P_emaildomain", "R_emaildomain"],
    "device": ["DeviceType", "DeviceInfo"],
    "categorical_C": [f"C{i}" for i in range(1, 15)],
    "categorical_D": [f"D{i}" for i in range(1, 16)],
    "categorical_M": [f"M{i}" for i in range(1, 10)],
    "anonymized_V": [f"V{i}" for i in range(1, 340)],
}

# ============================================================================
# Visualization Settings
# ============================================================================
FIGURE_DPI = 300
FIGURE_FORMAT = "png"
PLOT_STYLE = "seaborn-v0_8-darkgrid"

# Color palette for consistent visualization
COLOR_PALETTE = {
    "fraud": "#e74c3c",      # Red
    "legitimate": "#2ecc71", # Green
    "primary": "#3498db",    # Blue
    "secondary": "#9b59b6",  # Purple
    "accent": "#f39c12",     # Orange
}

# ============================================================================
# Helper Functions
# ============================================================================

def get_split_path(split_name):
    """Get the file path for a specific split."""
    if split_name == "test":
        return EUROPEAN_TEST
    elif split_name == "train_full":
        return EUROPEAN_TRAIN_FULL
    else:
        return EUROPEAN_SPLITS.get(split_name)


def get_expected_size(split_name):
    """Get the expected size for a specific split."""
    return EXPECTED_SPLIT_SIZES.get(split_name, {})


def ensure_directories():
    """Ensure all required directories exist."""
    directories = [
        DATA_DIR,
        EUROPEAN_DIR,
        IEEE_DIR,
        TEXT_DIR,
        EUROPEAN_TEXT_DIR,
        IEEE_TEXT_DIR,
        DOCS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
        SCRIPTS_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def load_text_dataset(dataset: str, split: str, template: str):
    """
    Load a text-converted dataset from compressed JSONL.
    
    Args:
        dataset: 'european' or 'ieee'
        split: For European: '005', '010', '025', '050', '100', 'test'
               For IEEE: 'train'
        template: 'simple' or 'natural'
    
    Returns:
        List of dicts with 'text' and 'label' keys
    """
    import gzip
    import json
    
    if dataset == 'european':
        file_path = EUROPEAN_TEXT_SPLITS[template][split]
    elif dataset == 'ieee':
        if split != 'train':
            raise ValueError(f"IEEE only has 'train' split, got: {split}")
        file_path = IEEE_TEXT_TRAIN[template]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    if not file_path.exists():
        raise FileNotFoundError(f"Text dataset not found: {file_path}")
    
    data = []
    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    return data


def get_conversion_summary(dataset: str, split: str, template: str):
    """
    Load summary JSON stats for a text conversion.
    
    Args:
        dataset: 'european' or 'ieee'
        split: Split name
        template: 'simple' or 'natural'
    
    Returns:
        Dictionary with conversion statistics
    """
    import json
    
    if dataset == 'european':
        summary_path = EUROPEAN_TEXT_DIR / template / f"summary_{split}.json"
    elif dataset == 'ieee':
        summary_path = IEEE_TEXT_DIR / template / f"summary_{split}.json"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary not found: {summary_path}")
    
    with open(summary_path, 'r') as f:
        return json.load(f)


if __name__ == "__main__":
    # Print configuration summary
    print("=" * 60)
    print("Project Configuration Summary")
    print("=" * 60)
    print(f"\nProject Root: {PROJECT_ROOT}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"\nRandom Seed: {RANDOM_SEED}")
    print(f"Test Split Size: {TEST_SIZE * 100}%")
    print(f"\nSplit Percentages:")
    for name, pct in SPLIT_PERCENTAGES.items():
        expected = EXPECTED_SPLIT_SIZES[name]
        print(f"  {name}: {pct*100:5.1f}% -> ~{expected['total']:,} examples (~{expected['fraud']} fraud)")
    print("\n" + "=" * 60)

