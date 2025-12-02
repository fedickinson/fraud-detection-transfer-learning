#!/usr/bin/env python3
"""
Generate EDA Visualizations for Milestone Report

Creates publication-quality plots for the Week 1 EDA analysis.
All plots saved to DOCS/figures/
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
    EUROPEAN_ORIGINAL, EUROPEAN_DIR, IEEE_TRAIN_TRANSACTION, FIGURES_DIR
)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def ensure_directories():
    """Ensure output directory exists."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Figures directory: {FIGURES_DIR}")

def generate_fraud_rate_comparison():
    """Generate fraud rate comparison visualization."""
    print("\n1. Generating fraud rate comparison...")
    
    # Load minimal data for statistics
    euro_df = pd.read_csv(EUROPEAN_ORIGINAL)
    ieee_df = pd.read_csv(IEEE_TRAIN_TRANSACTION)
    
    # Calculate statistics
    euro_fraud_rate = euro_df['Class'].mean() * 100
    euro_fraud_count = euro_df['Class'].sum()
    euro_total = len(euro_df)
    
    ieee_fraud_rate = ieee_df['isFraud'].mean() * 100
    ieee_fraud_count = ieee_df['isFraud'].sum()
    ieee_total = len(ieee_df)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Fraud rate percentage
    datasets = ['European\nCredit Card', 'IEEE-CIS\nFraud Detection']
    fraud_rates = [euro_fraud_rate, ieee_fraud_rate]
    colors = ['#e74c3c', '#3498db']
    
    bars = axes[0].bar(datasets, fraud_rates, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('Fraud Rate (%)', fontsize=13, fontweight='bold')
    axes[0].set_title('Fraud Rate Comparison', fontsize=15, fontweight='bold', pad=15)
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].set_ylim(0, max(fraud_rates) * 1.2)
    
    for i, (bar, rate) in enumerate(zip(bars, fraud_rates)):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{rate:.3f}%',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Plot 2: Stacked bar showing counts
    fraud_counts = [euro_fraud_count, ieee_fraud_count]
    legit_counts = [euro_total - euro_fraud_count, ieee_total - ieee_fraud_count]
    
    x = np.arange(len(datasets))
    width = 0.6
    
    p1 = axes[1].bar(x, legit_counts, width, label='Legitimate', color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=1.5)
    p2 = axes[1].bar(x, fraud_counts, width, bottom=legit_counts, label='Fraud', color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    axes[1].set_ylabel('Number of Transactions', fontsize=13, fontweight='bold')
    axes[1].set_title('Total Transaction Volume', fontsize=15, fontweight='bold', pad=15)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].legend(fontsize=11, loc='upper right')
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    
    # Format y-axis
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}K' if x < 1000000 else f'{x/1000000:.1f}M'))
    
    plt.tight_layout()
    output_path = FIGURES_DIR / 'fraud_rate_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   ✓ Saved: {output_path.name}")
    
    return euro_df, ieee_df

def generate_amount_distributions(euro_df, ieee_df):
    """Generate amount distribution plots."""
    print("\n2. Generating amount distributions...")
    
    # European amounts
    fraud_amounts = euro_df[euro_df['Class'] == 1]['Amount']
    legit_amounts = euro_df[euro_df['Class'] == 0]['Amount']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Linear scale
    axes[0].hist(legit_amounts, bins=50, alpha=0.6, label='Legitimate', 
                color='#2ecc71', edgecolor='black', range=(0, 1000))
    axes[0].hist(fraud_amounts, bins=50, alpha=0.7, label='Fraud', 
                color='#e74c3c', edgecolor='black', range=(0, 1000))
    axes[0].set_xlabel('Transaction Amount (€)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[0].set_title('European Dataset - Amount Distribution', fontsize=14, fontweight='bold', pad=10)
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3, linestyle='--')
    
    # Log scale
    axes[1].hist(np.log1p(legit_amounts), bins=50, alpha=0.6, label='Legitimate', 
                color='#2ecc71', edgecolor='black')
    axes[1].hist(np.log1p(fraud_amounts), bins=50, alpha=0.7, label='Fraud', 
                color='#e74c3c', edgecolor='black')
    axes[1].set_xlabel('log(Amount + 1)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[1].set_title('European Dataset - Log Scale', fontsize=14, fontweight='bold', pad=10)
    axes[1].legend(fontsize=11)
    axes[1].grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    output_path = FIGURES_DIR / 'european_amount_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   ✓ Saved: {output_path.name}")
    
    # IEEE amounts
    ieee_fraud_amt = ieee_df[ieee_df['isFraud'] == 1]['TransactionAmt']
    ieee_legit_amt = ieee_df[ieee_df['isFraud'] == 0]['TransactionAmt']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].hist(ieee_legit_amt, bins=50, alpha=0.6, label='Legitimate', 
                color='#2ecc71', edgecolor='black', range=(0, 1000))
    axes[0].hist(ieee_fraud_amt, bins=50, alpha=0.7, label='Fraud', 
                color='#e74c3c', edgecolor='black', range=(0, 1000))
    axes[0].set_xlabel('Transaction Amount ($)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[0].set_title('IEEE Dataset - Amount Distribution', fontsize=14, fontweight='bold', pad=10)
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3, linestyle='--')
    
    axes[1].hist(np.log1p(ieee_legit_amt), bins=50, alpha=0.6, label='Legitimate', 
                color='#2ecc71', edgecolor='black')
    axes[1].hist(np.log1p(ieee_fraud_amt), bins=50, alpha=0.7, label='Fraud', 
                color='#e74c3c', edgecolor='black')
    axes[1].set_xlabel('log(Amount + 1)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[1].set_title('IEEE Dataset - Log Scale', fontsize=14, fontweight='bold', pad=10)
    axes[1].legend(fontsize=11)
    axes[1].grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    output_path = FIGURES_DIR / 'ieee_amount_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   ✓ Saved: {output_path.name}")

def generate_correlation_heatmap(euro_df):
    """Generate correlation heatmap."""
    print("\n3. Generating correlation heatmap...")
    
    # Get top correlated features
    correlations = euro_df.corr()['Class'].abs().sort_values(ascending=False)
    top_features = correlations.head(11).index[1:]  # Exclude 'Class' itself
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    correlation_matrix = euro_df[top_features.tolist() + ['Class']].corr()
    
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0, 
                square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                annot_kws={'fontsize': 9, 'fontweight': 'bold'})
    
    plt.title('Feature Correlation with Fraud (European Dataset)', 
             fontsize=15, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    
    plt.tight_layout()
    output_path = FIGURES_DIR / 'european_correlation_heatmap.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   ✓ Saved: {output_path.name}")

def generate_splits_visualization():
    """Generate data splits visualization."""
    print("\n4. Generating splits visualization...")
    
    # Load splits metadata
    with open(EUROPEAN_DIR / 'splits_metadata.json', 'r') as f:
        metadata = json.load(f)
    
    # Extract data
    splits = []
    sizes = []
    fraud_counts = []
    
    for split_name in ['005', '010', '025', '050', '100']:
        meta = metadata['train_splits'][split_name]
        splits.append(split_name)
        sizes.append(meta['total_transactions'])
        fraud_counts.append(meta['fraud_cases'])
    
    legit_counts = [sizes[i] - fraud_counts[i] for i in range(len(sizes))]
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Stacked bar chart
    x = np.arange(len(splits))
    width = 0.6
    
    p1 = axes[0].bar(x, legit_counts, width, label='Legitimate', 
                     color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=1.5)
    p2 = axes[0].bar(x, fraud_counts, width, bottom=legit_counts, label='Fraud', 
                     color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    axes[0].set_xlabel('Training Data Split', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Number of Transactions', fontsize=13, fontweight='bold')
    axes[0].set_title('European Dataset - Split Distributions', fontsize=15, fontweight='bold', pad=15)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'{s}%' for s in splits], fontsize=11)
    axes[0].legend(fontsize=12, loc='upper left')
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x/1000)}K'))
    
    # Line plot showing fraud cases
    axes[1].plot(range(len(splits)), fraud_counts, marker='o', linewidth=3, 
                markersize=10, color='#e74c3c', markerfacecolor='#e74c3c', 
                markeredgecolor='darkred', markeredgewidth=2)
    axes[1].fill_between(range(len(splits)), 0, fraud_counts, alpha=0.2, color='#e74c3c')
    axes[1].set_xlabel('Training Data Split', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Number of Fraud Cases', fontsize=13, fontweight='bold')
    axes[1].set_title('Fraud Cases by Split Size', fontsize=15, fontweight='bold', pad=15)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].set_xticks(range(len(splits)))
    axes[1].set_xticklabels([f'{s}%' for s in splits], fontsize=11)
    axes[1].set_ylim(0, max(fraud_counts) * 1.15)
    
    # Add value labels
    for i, count in enumerate(fraud_counts):
        axes[1].text(i, count + 8, f'{count}', ha='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    output_path = FIGURES_DIR / 'european_splits_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   ✓ Saved: {output_path.name}")

def generate_class_imbalance_visualization():
    """Generate class imbalance comparison."""
    print("\n5. Generating class imbalance visualization...")
    
    # Load data
    euro_df = pd.read_csv(EUROPEAN_ORIGINAL)
    
    # Load metadata for splits
    with open(EUROPEAN_DIR / 'splits_metadata.json', 'r') as f:
        metadata = json.load(f)
    
    # Create figure showing the challenge
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    splits = ['5%', '10%', '25%', '50%', '100%']
    fraud_cases = [20, 39, 99, 197, 394]
    
    bars = ax.bar(splits, fraud_cases, color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_xlabel('Training Data Split', fontsize=13, fontweight='bold')
    ax.set_ylabel('Number of Fraud Examples', fontsize=13, fontweight='bold')
    ax.set_title('Low-Data Challenge: Limited Fraud Examples for Training', 
                fontsize=15, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels and highlight low-data regime
    for i, (bar, count) in enumerate(zip(bars, fraud_cases)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 5,
               f'{count} fraud\nexamples',
               ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Highlight low-data regime
        if i < 3:  # 5%, 10%, 25%
            bar.set_alpha(1.0)
            bar.set_color('#c0392b')
    
    # Add annotation box
    ax.text(0.5, 0.95, 'Transfer Learning Target: Improve performance in low-data regime (5-25%)',
           transform=ax.transAxes, fontsize=11, fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3),
           ha='center', va='top')
    
    plt.tight_layout()
    output_path = FIGURES_DIR / 'low_data_challenge.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   ✓ Saved: {output_path.name}")

def main():
    """Main execution."""
    print("\n" + "="*70)
    print("GENERATING EDA VISUALIZATIONS FOR MILESTONE REPORT")
    print("="*70)
    
    ensure_directories()
    
    print("\nLoading datasets...")
    euro_df, ieee_df = generate_fraud_rate_comparison()
    
    generate_amount_distributions(euro_df, ieee_df)
    generate_correlation_heatmap(euro_df)
    generate_splits_visualization()
    generate_class_imbalance_visualization()
    
    print("\n" + "="*70)
    print("✓ ALL VISUALIZATIONS GENERATED!")
    print("="*70)
    print(f"\nOutput directory: {FIGURES_DIR}")
    print("\nGenerated files:")
    for file in sorted(FIGURES_DIR.glob('*.png')):
        print(f"  • {file.name}")
    print("\nThese visualizations are ready for your milestone report!")

if __name__ == "__main__":
    main()

