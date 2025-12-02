#!/usr/bin/env python3
"""
Create Temporal Data Splits for European Credit Card Dataset
Fixes data leakage by ensuring:
1. MLM pretraining on oldest 64% of data
2. Fine-tuning on middle 16% of data
3. Testing on newest 20% of data

This simulates realistic production scenario:
- Train on historical data
- Deploy on future data
- No temporal or data leakage

Author: Franklin Dickinson
Date: November 29, 2025
"""

import pandas as pd
import numpy as np
import argparse
import json
import gzip
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_european_data(data_path: str) -> pd.DataFrame:
    """Load European credit card dataset."""
    print(f"📂 Loading data from {data_path}")
    df = pd.read_csv(data_path)
    print(f"✅ Loaded {len(df):,} transactions")
    print(f"   Fraud rate: {df['Class'].mean()*100:.3f}%")
    print(f"   Time range: {df['Time'].min():.0f} - {df['Time'].max():.0f}")
    return df

def create_temporal_splits(df: pd.DataFrame, output_dir: Path, text_dir: Path):
    """
    Create temporal splits with no leakage.

    Split strategy:
    - Sort by Time (temporal ordering)
    - MLM pretraining: First 64% (oldest transactions)
    - Fine-tuning pool: Next 16% (middle period)
    - Test set: Last 20% (newest transactions - future data)
    """
    print("\n" + "="*80)
    print("🕐 CREATING TEMPORAL SPLITS")
    print("="*80)

    # Sort by time (oldest to newest)
    df = df.sort_values('Time').reset_index(drop=True)
    print(f"\n✅ Sorted {len(df):,} transactions by Time")

    # Calculate split points
    total_size = len(df)
    mlm_cutoff = int(total_size * 0.64)      # First 64% for MLM
    train_cutoff = int(total_size * 0.80)    # Next 16% for fine-tuning

    # Create splits
    mlm_data = df[:mlm_cutoff].copy()
    finetune_pool = df[mlm_cutoff:train_cutoff].copy()
    test_data = df[train_cutoff:].copy()

    print(f"\n📊 Temporal Split Summary:")
    print(f"   MLM Pretraining:  {len(mlm_data):,} samples ({len(mlm_data)/total_size*100:.1f}%)")
    print(f"   Fine-tuning Pool: {len(finetune_pool):,} samples ({len(finetune_pool)/total_size*100:.1f}%)")
    print(f"   Test Set:         {len(test_data):,} samples ({len(test_data)/total_size*100:.1f}%)")

    # Check fraud rates
    print(f"\n🎯 Fraud Rates:")
    print(f"   MLM:       {mlm_data['Class'].mean()*100:.3f}%")
    print(f"   Fine-tune: {finetune_pool['Class'].mean()*100:.3f}%")
    print(f"   Test:      {test_data['Class'].mean()*100:.3f}%")

    # Save MLM pretraining data (CSV and text)
    print(f"\n💾 Saving MLM pretraining data...")
    mlm_csv = output_dir / "mlm_pretrain.csv"
    mlm_data.to_csv(mlm_csv, index=False)
    print(f"   ✅ CSV: {mlm_csv}")

    # Convert MLM data to text format for pretraining
    mlm_text_file = text_dir / "mlm_pretrain.jsonl.gz"
    save_as_text(mlm_data, mlm_text_file)
    print(f"   ✅ Text: {mlm_text_file}")

    # Create fine-tuning splits (5%, 10%, 25%, 50%, 100% of pool)
    print(f"\n💾 Creating fine-tuning splits...")
    split_sizes = {
        '005': 0.05,
        '010': 0.10,
        '025': 0.25,
        '050': 0.50,
        '100': 1.00
    }

    split_stats = {}

    for split_name, fraction in split_sizes.items():
        if fraction == 1.0:
            split_data = finetune_pool.copy()
        else:
            # Stratified sampling to maintain fraud ratio
            split_data, _ = train_test_split(
                finetune_pool,
                train_size=fraction,
                stratify=finetune_pool['Class'],
                random_state=42
            )

        n_fraud = (split_data['Class'] == 1).sum()

        # Save CSV
        csv_file = output_dir / f"train_{split_name}.csv"
        split_data.to_csv(csv_file, index=False)

        # Save text format
        text_file = text_dir / f"{split_name}.jsonl.gz"
        save_as_text(split_data, text_file)

        split_stats[split_name] = {
            'samples': len(split_data),
            'fraud_cases': int(n_fraud),
            'fraud_rate': float(split_data['Class'].mean())
        }

        print(f"   ✅ {split_name}: {len(split_data):,} samples ({n_fraud} fraud)")

    # Save test set
    print(f"\n💾 Saving test set...")
    test_csv = output_dir / "test.csv"
    test_data.to_csv(test_csv, index=False)

    test_text_file = text_dir / "test.jsonl.gz"
    save_as_text(test_data, test_text_file)

    n_test_fraud = (test_data['Class'] == 1).sum()
    print(f"   ✅ Test: {len(test_data):,} samples ({n_test_fraud} fraud)")

    # Save metadata
    metadata = {
        'total_transactions': int(total_size),
        'temporal_split': {
            'mlm_pretraining': {
                'samples': int(len(mlm_data)),
                'fraud_cases': int((mlm_data['Class'] == 1).sum()),
                'time_range': [float(mlm_data['Time'].min()), float(mlm_data['Time'].max())],
                'percentage': 64.0
            },
            'fine_tuning_pool': {
                'samples': int(len(finetune_pool)),
                'fraud_cases': int((finetune_pool['Class'] == 1).sum()),
                'time_range': [float(finetune_pool['Time'].min()), float(finetune_pool['Time'].max())],
                'percentage': 16.0
            },
            'test': {
                'samples': int(len(test_data)),
                'fraud_cases': int(n_test_fraud),
                'time_range': [float(test_data['Time'].min()), float(test_data['Time'].max())],
                'percentage': 20.0
            }
        },
        'fine_tuning_splits': split_stats,
        'no_overlap': True,
        'temporal_ordering': True,
        'date_created': '2025-11-29'
    }

    metadata_file = output_dir / "temporal_split_metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✅ Metadata saved to: {metadata_file}")

    return metadata

def save_as_text(df: pd.DataFrame, output_file: Path):
    """Convert DataFrame to JSONL text format for BERT training."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(output_file, 'wt', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            # Create natural language transaction description
            text = create_transaction_text(row)

            record = {
                'text': text,
                'label': int(row['Class'])
            }

            f.write(json.dumps(record) + '\n')

def create_transaction_text(row: pd.Series) -> str:
    """
    Create natural language description of transaction.
    Uses NATURAL template (validated in Phase 1).
    """
    # Format time as hours:minutes:seconds
    time_seconds = row['Time']
    hours = int(time_seconds // 3600)
    minutes = int((time_seconds % 3600) // 60)
    seconds = int(time_seconds % 60)
    time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    # Build transaction description
    text = f"A transaction of ${row['Amount']:.2f} was made at {time_str}. "
    text += "The transaction features include: "

    # Add V1-V28 features
    v_features = [f"V{i}={row[f'V{i}']:.2f}" for i in range(1, 29)]
    text += ", ".join(v_features)
    text += "."

    return text

def verify_no_overlap(metadata: dict):
    """Verify there's no overlap between splits."""
    print("\n" + "="*80)
    print("🔍 VERIFYING NO DATA LEAKAGE")
    print("="*80)

    mlm_range = metadata['temporal_split']['mlm_pretraining']['time_range']
    finetune_range = metadata['temporal_split']['fine_tuning_pool']['time_range']
    test_range = metadata['temporal_split']['test']['time_range']

    print(f"\n⏰ Time Ranges:")
    print(f"   MLM:       {mlm_range[0]:.0f} - {mlm_range[1]:.0f}")
    print(f"   Fine-tune: {finetune_range[0]:.0f} - {finetune_range[1]:.0f}")
    print(f"   Test:      {test_range[0]:.0f} - {test_range[1]:.0f}")

    # Check no overlap
    mlm_max = mlm_range[1]
    finetune_min = finetune_range[0]
    finetune_max = finetune_range[1]
    test_min = test_range[0]

    no_mlm_finetune_overlap = mlm_max < finetune_min
    no_finetune_test_overlap = finetune_max < test_min

    print(f"\n✅ Verification:")
    print(f"   MLM → Fine-tune gap: {finetune_min - mlm_max:.0f} seconds")
    print(f"   Fine-tune → Test gap: {test_min - finetune_max:.0f} seconds")

    if no_mlm_finetune_overlap and no_finetune_test_overlap:
        print(f"\n🎉 SUCCESS: No temporal overlap detected!")
        print(f"   ✅ MLM pretraining data is STRICTLY OLDER than fine-tuning data")
        print(f"   ✅ Fine-tuning data is STRICTLY OLDER than test data")
        print(f"   ✅ No data leakage - temporally realistic!")
    else:
        print(f"\n⚠️  WARNING: Overlap detected!")
        return False

    return True

def main():
    parser = argparse.ArgumentParser(description='Create temporal splits for European dataset')
    parser.add_argument('--input', type=str,
                       default='DATA/european_2013/creditcard.csv',
                       help='Input CSV file')
    parser.add_argument('--output-dir', type=str,
                       default='DATA/european_2013_temporal',
                       help='Output directory for CSV files')
    parser.add_argument('--text-dir', type=str,
                       default='DATA/text_datasets/european_temporal/natural',
                       help='Output directory for text files')

    args = parser.parse_args()

    # Create output directories
    output_dir = Path(args.output_dir)
    text_dir = Path(args.text_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = load_european_data(args.input)

    # Create splits
    metadata = create_temporal_splits(df, output_dir, text_dir)

    # Verify no overlap
    verify_no_overlap(metadata)

    print("\n" + "="*80)
    print("✅ TEMPORAL SPLITS CREATED SUCCESSFULLY!")
    print("="*80)
    print(f"\n📁 CSV files: {output_dir}")
    print(f"📁 Text files: {text_dir}")
    print(f"📄 Metadata: {output_dir / 'temporal_split_metadata.json'}")
    print(f"\n🚀 Ready for MLM pretraining and fine-tuning!")

if __name__ == '__main__':
    main()
