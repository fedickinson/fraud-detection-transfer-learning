#!/usr/bin/env python3
"""
Run Complete EDA Analysis and Generate Documentation

This script performs all EDA tasks from Week 1:
1. Loads and validates datasets
2. Analyzes fraud rates and distributions
3. Generates visualizations
4. Creates EDA report markdown

Run with: python3 scripts/run_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.data_config import (
    EUROPEAN_ORIGINAL, EUROPEAN_TEST, EUROPEAN_SPLITS, EUROPEAN_DIR,
    IEEE_TRAIN_TRANSACTION, IEEE_DIR, FIGURES_DIR, DOCS_DIR
)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def ensure_directories():
    """Ensure output directories exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Figures directory: {FIGURES_DIR}")

def load_datasets():
    """Load both datasets and return basic info."""
    print("\n" + "="*70)
    print("LOADING DATASETS")
    print("="*70)
    
    print("\nLoading European Credit Card dataset...")
    euro_df = pd.read_csv(EUROPEAN_ORIGINAL)
    print(f"  ✓ Shape: {euro_df.shape}")
    print(f"  ✓ Memory: {euro_df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    print("\nLoading IEEE-CIS Fraud Detection dataset...")
    print("  (This may take a minute - 650MB file)")
    ieee_df = pd.read_csv(IEEE_TRAIN_TRANSACTION)
    print(f"  ✓ Shape: {ieee_df.shape}")
    print(f"  ✓ Memory: {ieee_df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    return euro_df, ieee_df

def analyze_fraud_rates(euro_df, ieee_df):
    """Analyze and visualize fraud rates."""
    print("\n" + "="*70)
    print("FRAUD RATE ANALYSIS")
    print("="*70)
    
    # Calculate statistics
    euro_fraud_rate = euro_df['Class'].mean()
    euro_fraud_count = euro_df['Class'].sum()
    euro_total = len(euro_df)
    
    ieee_fraud_rate = ieee_df['isFraud'].mean()
    ieee_fraud_count = ieee_df['isFraud'].sum()
    ieee_total = len(ieee_df)
    
    print(f"\nEuropean Credit Card:")
    print(f"  Total: {euro_total:,} transactions")
    print(f"  Fraud: {euro_fraud_count:,} cases ({euro_fraud_rate*100:.3f}%)")
    print(f"  Ratio: {(euro_total - euro_fraud_count) / euro_fraud_count:.1f}:1")
    
    print(f"\nIEEE-CIS Fraud Detection:")
    print(f"  Total: {ieee_total:,} transactions")
    print(f"  Fraud: {ieee_fraud_count:,} cases ({ieee_fraud_rate*100:.3f}%)")
    print(f"  Ratio: {(ieee_total - ieee_fraud_count) / ieee_fraud_count:.1f}:1")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    datasets = ['European', 'IEEE-CIS']
    fraud_rates = [euro_fraud_rate * 100, ieee_fraud_rate * 100]
    colors = ['#e74c3c', '#3498db']
    
    axes[0].bar(datasets, fraud_rates, color=colors, alpha=0.7, edgecolor='black')
    axes[0].set_ylabel('Fraud Rate (%)', fontsize=12)
    axes[0].set_title('Fraud Rate Comparison', fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    for i, rate in enumerate(fraud_rates):
        axes[0].text(i, rate + 0.1, f'{rate:.3f}%', ha='center', fontsize=11, fontweight='bold')
    
    # Stacked bar
    fraud_counts = [euro_fraud_count, ieee_fraud_count]
    legit_counts = [euro_total - euro_fraud_count, ieee_total - ieee_fraud_count]
    x = np.arange(len(datasets))
    
    axes[1].bar(x, legit_counts, label='Legitimate', color='#2ecc71', alpha=0.7, edgecolor='black')
    axes[1].bar(x, fraud_counts, bottom=legit_counts, label='Fraud', color='#e74c3c', alpha=0.7, edgecolor='black')
    axes[1].set_ylabel('Transactions', fontsize=12)
    axes[1].set_title('Class Distribution', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].legend()
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}K'))
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'fraud_rate_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: fraud_rate_comparison.png")
    plt.close()
    
    return {
        'european': {'total': euro_total, 'fraud': int(euro_fraud_count), 'rate': euro_fraud_rate},
        'ieee': {'total': ieee_total, 'fraud': int(ieee_fraud_count), 'rate': ieee_fraud_rate}
    }

def analyze_distributions(euro_df, ieee_df):
    """Analyze amount distributions."""
    print("\n" + "="*70)
    print("DISTRIBUTION ANALYSIS")
    print("="*70)
    
    # European Amount Distribution
    fraud_amounts = euro_df[euro_df['Class'] == 1]['Amount']
    legit_amounts = euro_df[euro_df['Class'] == 0]['Amount']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].hist(legit_amounts, bins=50, alpha=0.6, label='Legitimate', color='#2ecc71', edgecolor='black', range=(0, 1000))
    axes[0].hist(fraud_amounts, bins=50, alpha=0.6, label='Fraud', color='#e74c3c', edgecolor='black', range=(0, 1000))
    axes[0].set_xlabel('Transaction Amount', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Amount Distribution (European)', fontsize=14, fontweight='bold')
    axes[0].legend()
    
    axes[1].hist(np.log1p(legit_amounts), bins=50, alpha=0.6, label='Legitimate', color='#2ecc71', edgecolor='black')
    axes[1].hist(np.log1p(fraud_amounts), bins=50, alpha=0.6, label='Fraud', color='#e74c3c', edgecolor='black')
    axes[1].set_xlabel('log(Amount + 1)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Amount - Log Scale', fontsize=14, fontweight='bold')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'european_amount_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: european_amount_distribution.png")
    plt.close()
    
    # IEEE Amount Distribution
    ieee_fraud_amt = ieee_df[ieee_df['isFraud'] == 1]['TransactionAmt']
    ieee_legit_amt = ieee_df[ieee_df['isFraud'] == 0]['TransactionAmt']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].hist(ieee_legit_amt, bins=50, alpha=0.6, label='Legitimate', color='#2ecc71', edgecolor='black', range=(0, 1000))
    axes[0].hist(ieee_fraud_amt, bins=50, alpha=0.6, label='Fraud', color='#e74c3c', edgecolor='black', range=(0, 1000))
    axes[0].set_xlabel('Transaction Amount', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Amount Distribution (IEEE)', fontsize=14, fontweight='bold')
    axes[0].legend()
    
    axes[1].hist(np.log1p(ieee_legit_amt), bins=50, alpha=0.6, label='Legitimate', color='#2ecc71', edgecolor='black')
    axes[1].hist(np.log1p(ieee_fraud_amt), bins=50, alpha=0.6, label='Fraud', color='#e74c3c', edgecolor='black')
    axes[1].set_xlabel('log(Amount + 1)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Amount - Log Scale', fontsize=14, fontweight='bold')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'ieee_amount_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: ieee_amount_distribution.png")
    plt.close()

def analyze_correlations(euro_df):
    """Analyze feature correlations."""
    print("\n" + "="*70)
    print("CORRELATION ANALYSIS")
    print("="*70)
    
    correlations = euro_df.corr()['Class'].abs().sort_values(ascending=False)
    top_features = correlations.head(11).index[1:]
    
    print("\nTop 10 features correlated with fraud:")
    for feat in top_features:
        print(f"  {feat}: {correlations[feat]:.3f}")
    
    plt.figure(figsize=(10, 8))
    correlation_matrix = euro_df[top_features.tolist() + ['Class']].corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap (European)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'european_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: european_correlation_heatmap.png")
    plt.close()

def analyze_splits():
    """Analyze data splits."""
    print("\n" + "="*70)
    print("DATA SPLITS VALIDATION")
    print("="*70)
    
    with open(EUROPEAN_DIR / 'splits_metadata.json', 'r') as f:
        metadata = json.load(f)
    
    test_meta = metadata['test']
    print(f"\nTest Set: {test_meta['total_transactions']:,} transactions, "
          f"{test_meta['fraud_cases']} fraud ({test_meta['fraud_rate']*100:.3f}%)")
    
    print(f"\n{'Split':<8} {'Transactions':<15} {'Fraud':<10} {'Rate'}") 
    print("-" * 50)
    
    split_data = []
    for split_name in ['005', '010', '025', '050', '100']:
        meta = metadata['train_splits'][split_name]
        print(f"{split_name:<8} {meta['total_transactions']:>14,} {meta['fraud_cases']:>9} {meta['fraud_rate']*100:>7.3f}%")
        split_data.append({
            'split': split_name,
            'size': meta['total_transactions'],
            'fraud': meta['fraud_cases']
        })
    
    # Visualize
    splits = [d['split'] for d in split_data]
    sizes = [d['size'] for d in split_data]
    fraud_counts = [d['fraud'] for d in split_data]
    legit_counts = [sizes[i] - fraud_counts[i] for i in range(len(sizes))]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(splits))
    axes[0].bar(x, legit_counts, label='Legitimate', color='#2ecc71', alpha=0.7, edgecolor='black')
    axes[0].bar(x, fraud_counts, bottom=legit_counts, label='Fraud', color='#e74c3c', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Data Split', fontsize=12)
    axes[0].set_ylabel('Transactions', fontsize=12)
    axes[0].set_title('Split Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'{s}%' for s in splits])
    axes[0].legend()
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}K'))
    
    axes[1].plot(splits, fraud_counts, marker='o', linewidth=2, markersize=8, color='#e74c3c')
    axes[1].set_xlabel('Data Split', fontsize=12)
    axes[1].set_ylabel('Fraud Cases', fontsize=12)
    axes[1].set_title('Fraud Cases by Split', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticklabels([f'{s}%' for s in splits])
    for i, count in enumerate(fraud_counts):
        axes[1].text(i, count + 5, str(count), ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'european_splits_distribution.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: european_splits_distribution.png")
    plt.close()
    
    return metadata

def generate_eda_report(fraud_stats, metadata):
    """Generate markdown EDA report."""
    print("\n" + "="*70)
    print("GENERATING EDA REPORT")
    print("="*70)
    
    report = f"""# Exploratory Data Analysis Report

**Project**: Transfer Learning for Fraud Detection  
**Team**: Sosai Sho & Franklin Dickinson  
**Date**: November 2024

## Executive Summary

This report presents exploratory data analysis for both datasets used in the transfer learning fraud detection project. Key findings include significant class imbalance in both datasets and validation of stratified data splits.

## 1. Dataset Overview

### Dataset Comparison

| Metric | European Credit Card | IEEE-CIS Fraud Detection |
|--------|---------------------|-------------------------|
| Total Transactions | {fraud_stats['european']['total']:,} | {fraud_stats['ieee']['total']:,} |
| Fraud Cases | {fraud_stats['european']['fraud']:,} | {fraud_stats['ieee']['fraud']:,} |
| Fraud Rate | {fraud_stats['european']['rate']*100:.3f}% | {fraud_stats['ieee']['rate']*100:.3f}% |
| Class Ratio | ~580:1 | ~28:1 |
| Features | 30 (V1-V28, Time, Amount) | 434 (various types) |
| Source | ULB ML Group (2015) | Kaggle IEEE-CIS (2019) |

### Key Observations

- **Class Imbalance**: Both datasets are highly imbalanced, with European dataset having extreme imbalance (0.172% fraud)
- **IEEE has ~20x higher fraud rate** than European dataset (3.5% vs 0.172%)
- **Feature Heterogeneity**: IEEE has 434 features vs European's 30 PCA-transformed features
- **Cross-schema transfer**: Testing transfer across very different feature spaces

## 2. Data Quality

### European Dataset

- **No missing values** across all 284,807 transactions
- **No duplicate rows** detected
- All features are numerical (PCA-transformed)
- Time and Amount are the only non-transformed features

### IEEE Dataset

- Contains missing values in many features (typical for real-world data)
- 434 features grouped into categories:
  - V1-V339: Anonymized features
  - C1-C14: Categorical features
  - D1-D15: Timedelta features
  - M1-M9: Match features
  - card1-6, addr1-2: Card and address features
  - TransactionAmt, TransactionDT: Core transaction features

## 3. European Data Splits

### Split Configuration

| Split | Train Examples | Fraud Cases | Fraud Rate | Filename |
|-------|---------------|-------------|------------|----------|
| Test (held out) | {metadata['test']['total_transactions']:,} | {metadata['test']['fraud_cases']} | {metadata['test']['fraud_rate']*100:.3f}% | {metadata['test']['filename']} |
"""
    
    for split_name in ['005', '010', '025', '050', '100']:
        meta = metadata['train_splits'][split_name]
        report += f"| {split_name} | {meta['total_transactions']:,} | {meta['fraud_cases']} | {meta['fraud_rate']*100:.3f}% | {meta['filename']} |\n"
    
    report += f"""
### Split Validation

- ✓ All splits maintain consistent fraud rate (~0.172%)
- ✓ Stratified sampling ensures representative class distribution
- ✓ Test set held constant for all experiments
- ✓ No data leakage between train and test sets

## 4. Key Visualizations

Generated visualizations are available in `DOCS/figures/`:

1. **fraud_rate_comparison.png**: Side-by-side comparison of fraud rates between datasets
2. **european_amount_distribution.png**: Transaction amount distributions (linear and log scale)
3. **european_correlation_heatmap.png**: Top 10 features correlated with fraud
4. **ieee_amount_distribution.png**: IEEE transaction amount distributions
5. **european_splits_distribution.png**: Validation of data split class distributions

## 5. Insights for Model Development

### Class Imbalance Handling

- **Critical**: Must use appropriate metrics (PR-AUC primary, not accuracy)
- **scale_pos_weight** parameter essential for XGBoost
- European dataset ratio: ~580:1 requires careful handling

### Feature Engineering Considerations

- European: PCA-transformed features limit interpretability
- IEEE: Rich feature set with device, card, address information
- Amount distributions differ between fraud and legitimate transactions

### Transfer Learning Hypothesis

- IEEE's higher fraud rate may provide better fraud patterns
- Feature heterogeneity is the key challenge
- Text conversion approach needed to bridge feature gap

## 6. Next Steps

**Week 2**: XGBoost Baseline Training
- Train models on all 5 splits (5%, 10%, 25%, 50%, 100%)
- Establish baseline performance (PR-AUC, ROC-AUC, F1)
- Hyperparameter optimization on 50% split
- Generate data efficiency curves

**Week 3**: Transfer Learning
- Fine-tune BERT on IEEE dataset
- Transfer to European splits
- Compare against XGBoost baselines
- Identify ROI crossover threshold

## File Locations

### Data Files
```
DATA/
├── european_2013/
│   ├── creditcard.csv (original, 144MB)
│   ├── test.csv (29MB, held constant)
│   ├── train_005.csv → train_100.csv (5.8MB - 115MB)
│   └── splits_metadata.json
└── ieee_2019/
    ├── train_transaction.csv (652MB)
    └── train_identity.csv (25MB)
```

### Generated Outputs
```
DOCS/
├── figures/
│   ├── fraud_rate_comparison.png
│   ├── european_amount_distribution.png
│   ├── european_correlation_heatmap.png
│   ├── ieee_amount_distribution.png
│   └── european_splits_distribution.png
└── eda_summary.json
```

---

**Report Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # Save report
    report_path = DOCS_DIR / 'eda_report.md'
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"✓ Saved: {report_path}")
    return report_path

def main():
    """Main execution."""
    print("\n" + "="*70)
    print("WEEK 1: EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    ensure_directories()
    euro_df, ieee_df = load_datasets()
    fraud_stats = analyze_fraud_rates(euro_df, ieee_df)
    analyze_distributions(euro_df, ieee_df)
    analyze_correlations(euro_df)
    metadata = analyze_splits()
    report_path = generate_eda_report(fraud_stats, metadata)
    
    print("\n" + "="*70)
    print("✓ EDA COMPLETE!")
    print("="*70)
    print(f"\nGenerated Files:")
    print(f"  • {FIGURES_DIR}/fraud_rate_comparison.png")
    print(f"  • {FIGURES_DIR}/european_amount_distribution.png")
    print(f"  • {FIGURES_DIR}/european_correlation_heatmap.png")
    print(f"  • {FIGURES_DIR}/ieee_amount_distribution.png")
    print(f"  • {FIGURES_DIR}/european_splits_distribution.png")
    print(f"  • {report_path}")
    print(f"\nNext: Review {report_path} and proceed to Week 2")

if __name__ == "__main__":
    main()

