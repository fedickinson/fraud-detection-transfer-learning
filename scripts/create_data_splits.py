#!/usr/bin/env python3
"""
Create Stratified Train/Test Splits for European Credit Card Dataset

This script creates:
1. A held-out test set (20% of data) - used for all experiments
2. A training pool (80% of data)
3. Multiple training splits (5%, 10%, 25%, 50%, 100% of training pool)

All splits are stratified to maintain the fraud rate distribution.
"""

import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys

# Add parent directory to path to import data_config
sys.path.insert(0, str(Path(__file__).parent))
from data_config import (
    EUROPEAN_ORIGINAL,
    EUROPEAN_TEST,
    EUROPEAN_TRAIN_FULL,
    EUROPEAN_SPLITS,
    EUROPEAN_DIR,
    TEST_SIZE,
    SPLIT_PERCENTAGES,
    TEST_SPLIT_SEED,
    TRAIN_SPLIT_SEED,
    EXPECTED_SPLIT_SIZES,
)


def load_data():
    """Load the original European credit card dataset."""
    print("Loading original dataset...")
    df = pd.read_csv(EUROPEAN_ORIGINAL)
    print(f"✓ Loaded {len(df):,} transactions")
    print(f"✓ Fraud cases: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
    return df


def create_test_split(df):
    """Create the held-out test set (20% of data)."""
    print("\n" + "=" * 60)
    print("Creating Test Set (20%, held constant)")
    print("=" * 60)
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Stratified split to maintain fraud rate
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=TEST_SPLIT_SEED,
        stratify=y
    )
    
    # Combine back into DataFrames
    train_full = pd.concat([X_train, y_train], axis=1)
    test = pd.concat([X_test, y_test], axis=1)
    
    # Save
    test.to_csv(EUROPEAN_TEST, index=False)
    train_full.to_csv(EUROPEAN_TRAIN_FULL, index=False)
    
    print(f"\n✓ Test set: {len(test):,} transactions")
    print(f"  - Fraud cases: {y_test.sum():,} ({y_test.mean()*100:.3f}%)")
    print(f"  - Saved to: {EUROPEAN_TEST}")
    
    print(f"\n✓ Training pool: {len(train_full):,} transactions")
    print(f"  - Fraud cases: {y_train.sum():,} ({y_train.mean()*100:.3f}%)")
    print(f"  - Saved to: {EUROPEAN_TRAIN_FULL}")
    
    return train_full


def create_training_splits(train_full):
    """Create multiple training splits from the training pool."""
    print("\n" + "=" * 60)
    print("Creating Training Splits")
    print("=" * 60)
    
    X_train = train_full.drop('Class', axis=1)
    y_train = train_full['Class']
    
    split_metadata = {}
    
    for split_name, percentage in SPLIT_PERCENTAGES.items():
        print(f"\nCreating {split_name} split ({percentage*100:.0f}% of training pool)...")
        
        if percentage == 1.0:
            # 100% split is just the full training pool
            split_df = train_full.copy()
        else:
            # Create stratified sample
            _, X_split, _, y_split = train_test_split(
                X_train, y_train,
                test_size=percentage,
                random_state=TRAIN_SPLIT_SEED,
                stratify=y_train
            )
            split_df = pd.concat([X_split, y_split], axis=1)
        
        # Save split
        output_path = EUROPEAN_SPLITS[split_name]
        split_df.to_csv(output_path, index=False)
        
        # Calculate statistics
        fraud_count = split_df['Class'].sum()
        fraud_rate = split_df['Class'].mean()
        
        split_metadata[split_name] = {
            "filename": output_path.name,
            "total_transactions": len(split_df),
            "fraud_cases": int(fraud_count),
            "fraud_rate": float(fraud_rate),
            "percentage_of_train_pool": percentage,
            "expected_size": EXPECTED_SPLIT_SIZES[split_name]["total"],
            "actual_vs_expected_diff": len(split_df) - EXPECTED_SPLIT_SIZES[split_name]["total"],
        }
        
        print(f"  ✓ {len(split_df):,} transactions ({fraud_count:,} fraud, {fraud_rate*100:.3f}%)")
        print(f"    Saved to: {output_path}")
    
    return split_metadata


def validate_splits():
    """Validate that all splits were created correctly."""
    print("\n" + "=" * 60)
    print("Validating Splits")
    print("=" * 60)
    
    # Check test set
    test_df = pd.read_csv(EUROPEAN_TEST)
    print(f"\n✓ Test set loaded: {len(test_df):,} rows")
    
    # Check training splits
    print("\nTraining splits:")
    for split_name, split_path in EUROPEAN_SPLITS.items():
        if split_path.exists():
            split_df = pd.read_csv(split_path)
            fraud_rate = split_df['Class'].mean()
            expected = EXPECTED_SPLIT_SIZES[split_name]
            
            diff = len(split_df) - expected["total"]
            status = "✓" if abs(diff) < 100 else "⚠"
            
            print(f"  {status} {split_name}: {len(split_df):,} rows "
                  f"({split_df['Class'].sum():,} fraud, {fraud_rate*100:.3f}%) "
                  f"[diff: {diff:+d}]")
        else:
            print(f"  ✗ {split_name}: File not found!")
    
    # Check for data leakage (no overlap between test and train)
    print("\nChecking for data leakage...")
    train_full = pd.read_csv(EUROPEAN_TRAIN_FULL)
    
    # Create a simple hash of each row to check uniqueness
    test_hashes = set(test_df.apply(lambda x: hash(tuple(x)), axis=1))
    train_hashes = set(train_full.apply(lambda x: hash(tuple(x)), axis=1))
    
    overlap = test_hashes.intersection(train_hashes)
    if len(overlap) == 0:
        print("  ✓ No data leakage detected (test and train are disjoint)")
    else:
        print(f"  ✗ WARNING: {len(overlap)} overlapping samples detected!")
    
    return True


def generate_summary_table(split_metadata):
    """Generate a summary table of all splits."""
    print("\n" + "=" * 60)
    print("Split Summary Table")
    print("=" * 60)
    
    print("\n| Split | Train Examples | Fraud Cases | Fraud Rate | Filename |")
    print("|-------|----------------|-------------|------------|----------|")
    
    for split_name in ["005", "010", "025", "050", "100"]:
        meta = split_metadata[split_name]
        print(f"| {split_name} | "
              f"{meta['total_transactions']:,} | "
              f"{meta['fraud_cases']} | "
              f"{meta['fraud_rate']*100:.3f}% | "
              f"{meta['filename']} |")
    
    # Save metadata to JSON
    metadata_file = EUROPEAN_DIR / "splits_metadata.json"
    
    # Add test set info
    test_df = pd.read_csv(EUROPEAN_TEST)
    full_metadata = {
        "test": {
            "filename": EUROPEAN_TEST.name,
            "total_transactions": len(test_df),
            "fraud_cases": int(test_df['Class'].sum()),
            "fraud_rate": float(test_df['Class'].mean()),
            "percentage": TEST_SIZE,
        },
        "train_splits": split_metadata,
        "random_seeds": {
            "test_split": TEST_SPLIT_SEED,
            "train_split": TRAIN_SPLIT_SEED,
        },
        "configuration": {
            "test_size": TEST_SIZE,
            "split_percentages": SPLIT_PERCENTAGES,
        }
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(full_metadata, f, indent=2)
    
    print(f"\n✓ Metadata saved to: {metadata_file}")


def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("European Credit Card Dataset - Split Creation")
    print("=" * 60)
    
    # Load data
    df = load_data()
    
    # Create test split and training pool
    train_full = create_test_split(df)
    
    # Create training splits
    split_metadata = create_training_splits(train_full)
    
    # Validate
    validate_splits()
    
    # Generate summary
    generate_summary_table(split_metadata)
    
    print("\n" + "=" * 60)
    print("✓ All splits created successfully!")
    print("=" * 60)
    print("\nFiles created:")
    print(f"  • {EUROPEAN_TEST}")
    print(f"  • {EUROPEAN_TRAIN_FULL}")
    for split_path in EUROPEAN_SPLITS.values():
        print(f"  • {split_path}")
    print(f"  • {EUROPEAN_DIR / 'splits_metadata.json'}")
    print()


if __name__ == "__main__":
    main()

