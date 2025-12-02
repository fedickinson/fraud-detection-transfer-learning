"""
Generate publication-quality figures for final paper
ACM two-column format optimized

Generates 3 essential figures:
1. Data Efficiency Curves (PR-AUC vs Data Split %)
2. Transfer Learning Impact (% improvement vs Vanilla BERT)
3. FT-Transformer Imbalance Strategies
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

# ACM two-column format: column width ~3.33 inches
SINGLE_COL_WIDTH = 3.33
DOUBLE_COL_WIDTH = 6.9
DPI = 300

# Use higher quality fonts
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['figure.titlesize'] = 11

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "DOCS" / "figures" / "paper"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATA
# ============================================================================

# Data from experiments
splits = ['5%', '10%', '25%', '50%', '100%']
splits_numeric = [5, 10, 25, 50, 100]

# PR-AUC results
xgboost_results = [0.812, 0.836, 0.863, 0.873, 0.872]
fraud_bert_results = [0.707, 0.768, 0.715, 0.687, 0.624]
vanilla_bert_results = [0.674, 0.670, 0.694, 0.613, 0.688]

# NEW: Temporal validation results
european_bert_results = [0.634, 0.759, 0.753, 0.764, 0.756]  # Temporal splits
ft_transformer_full_results = [0.617, 0.787, 0.737, None, 0.787]  # No 50% split

# Transfer learning improvement (Cross-Domain BERT vs Vanilla BERT)
improvement_pct = [4.9, 14.7, 3.1, 12.1, -9.3]

# FT-Transformer experiments
ft_experiments = ['Baseline\n(No mitigation)', 'Small Arch\n(2L, 32D)',
                  '10:1\nUndersample', '20:1\nUndersample']
ft_results = [0.002, 0.630, 0.383, 0.693]

# ============================================================================
# FIGURE 1: Data Efficiency Curves
# ============================================================================

def create_data_efficiency_curve():
    """
    Line plot showing PR-AUC vs Data Split %
    Shows data-dependent transfer learning + temporal validation models
    """
    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    # Plot lines - original models
    ax.plot(splits_numeric, xgboost_results, 'o-', linewidth=2,
            markersize=6, label='XGBoost', color='#2E7D32', alpha=0.9)
    ax.plot(splits_numeric, fraud_bert_results, 's-', linewidth=2,
            markersize=6, label='Cross-Domain BERT', color='#1976D2', alpha=0.9)
    ax.plot(splits_numeric, vanilla_bert_results, '^-', linewidth=2,
            markersize=6, label='Vanilla BERT', color='#F57C00', alpha=0.9)

    # Add temporal validation models
    ax.plot(splits_numeric, european_bert_results, 'd-', linewidth=2,
            markersize=6, label='Same-Domain BERT', color='#7B1FA2', alpha=0.9)

    # Handle FT-Trans (skip 50% missing data point)
    ft_splits = [5, 10, 25, 100]
    ft_values = [0.617, 0.787, 0.737, 0.787]
    ax.plot(ft_splits, ft_values, 'v-', linewidth=2,
            markersize=6, label='FT-Trans', color='#C2185B', alpha=0.9)

    # Formatting
    ax.set_xlabel('Training Data Size (%)', fontweight='bold', labelpad=8)
    ax.set_ylabel('PR-AUC', fontweight='bold')
    ax.set_title('Data Efficiency Across Models',
                 fontweight='bold', pad=10)
    ax.set_xticks(splits_numeric)
    ax.set_xticklabels(splits, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.28),
              ncol=3, frameon=False, fontsize=7)
    ax.set_ylim(0.58, 0.90)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.28)  # Add extra space at bottom for legend

    # Save
    output_path = OUTPUT_DIR / "figure1_data_efficiency_curves.pdf"
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', pad_inches=0.1)
    output_path_png = OUTPUT_DIR / "figure1_data_efficiency_curves.png"
    plt.savefig(output_path_png, dpi=DPI, bbox_inches='tight', pad_inches=0.1)
    print(f"✅ Saved: {output_path}")
    print(f"✅ Saved: {output_path_png}")
    plt.close()

# ============================================================================
# FIGURE 2: Transfer Learning Impact
# ============================================================================

def create_transfer_impact():
    """
    Bar chart showing % improvement vs Vanilla BERT
    Highlights negative transfer at 100%
    """
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.8))

    # Create bar colors (green for positive, red for negative)
    colors = ['#4CAF50' if x > 0 else '#F44336' for x in improvement_pct]

    # Plot bars
    x_pos = np.arange(len(splits))
    bars = ax.bar(x_pos, improvement_pct, color=colors, alpha=0.8,
                   edgecolor='black', linewidth=0.5, width=0.7)

    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, improvement_pct)):
        height = bar.get_height()
        if value > 0:
            y_pos = height + 0.8
            va = 'bottom'
        else:
            y_pos = height - 0.8
            va = 'top'
        ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{value:+.1f}%',
                ha='center', va=va,
                fontsize=8, fontweight='bold')

    # Add zero line
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)

    # Formatting
    ax.set_xlabel('Training Data Size', fontweight='bold')
    ax.set_ylabel('Improvement vs Vanilla BERT (%)', fontweight='bold')
    ax.set_title('Transfer Learning Impact', fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_ylim(-13, 18)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(splits)
    
    plt.tight_layout()
    
    # Save
    output_path = OUTPUT_DIR / "figure2_transfer_learning_impact.pdf"
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    output_path_png = OUTPUT_DIR / "figure2_transfer_learning_impact.png"
    plt.savefig(output_path_png, dpi=DPI, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    print(f"✅ Saved: {output_path_png}")
    plt.close()

# ============================================================================
# FIGURE 3: Production-Viable Models (Temporal Validation)
# ============================================================================

def create_production_models_comparison():
    """
    Figure 3: Same-Domain BERT vs FT-Transformer - Production-Viable Neural Networks
    Both temporally validated (no data leakage)
    Shows which approach works best at different data amounts
    """
    # Data from temporal validation (5%, 10%, 25%, 100%)
    temp_splits = ['5%', '10%', '25%', '100%']
    temp_splits_numeric = [5, 10, 25, 100]
    european_bert = [0.634, 0.759, 0.753, 0.756]
    ft_transformer = [0.617, 0.787, 0.737, 0.787]

    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    # Plot lines for both models
    ax.plot(temp_splits_numeric, european_bert, 'd-', linewidth=2.5,
            markersize=8, label='Same-Domain BERT',
            color='#7B1FA2', alpha=0.9)
    ax.plot(temp_splits_numeric, ft_transformer, 'v-', linewidth=2.5,
            markersize=8, label='FT-Transformer',
            color='#C2185B', alpha=0.9)

    # Formatting
    ax.set_xlabel('Training Data Size (%)', fontweight='bold', labelpad=8)
    ax.set_ylabel('PR-AUC', fontweight='bold')
    ax.set_title('Production-Viable Neural Networks',
                 fontsize=10, fontweight='bold')
    ax.set_xticks(temp_splits_numeric)
    ax.set_xticklabels(temp_splits, rotation=45, ha='right')
    ax.tick_params(axis='x', which='major', pad=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30),
              ncol=2, frameon=False, fontsize=7)
    ax.set_ylim(0.60, 0.80)
    ax.set_xlim(-2, 108)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.28)  # Add extra space at bottom for legend

    # Save
    output_path = OUTPUT_DIR / "figure3_production_models.pdf"
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    output_path_png = OUTPUT_DIR / "figure3_production_models.png"
    plt.savefig(output_path_png, dpi=DPI, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    print(f"✅ Saved: {output_path_png}")
    plt.close()

# ============================================================================
# ============================================================================
# BONUS: Model Comparison Heatmap (Optional - if space allows)
# ============================================================================

def create_model_comparison_heatmap():
    """
    Heatmap showing all models × all splits
    Comprehensive comparison at a glance
    """
    # Create data matrix
    data = {
        'XGBoost': xgboost_results,
        'Cross-Domain BERT': fraud_bert_results,
        'Vanilla BERT': vanilla_bert_results
    }
    df = pd.DataFrame(data, index=splits)
    
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_WIDTH * 0.7, 2.5))
    
    # Create heatmap
    sns.heatmap(df.T, annot=True, fmt='.3f', cmap='RdYlGn', 
                vmin=0.6, vmax=0.9, cbar_kws={'label': 'PR-AUC'},
                linewidths=0.5, linecolor='gray', ax=ax)
    
    # Formatting
    ax.set_xlabel('Training Data Size', fontweight='bold')
    ax.set_ylabel('Model', fontweight='bold')
    ax.set_title('Model Performance Comparison Across Data Splits', 
                 fontweight='bold', pad=10)
    
    plt.tight_layout()
    
    # Save
    output_path = OUTPUT_DIR / "figure_bonus_model_comparison_heatmap.pdf"
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    output_path_png = OUTPUT_DIR / "figure_bonus_model_comparison_heatmap.png"
    plt.savefig(output_path_png, dpi=DPI, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    print(f"✅ Saved: {output_path_png}")
    plt.close()

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Generate all figures"""
    print("="*70)
    print("📊 GENERATING PAPER FIGURES")
    print("="*70)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Format: ACM two-column ({SINGLE_COL_WIDTH}\" width)")
    print(f"DPI: {DPI}")
    
    print("\n" + "="*70)
    print("Figure 1: Data Efficiency Curves")
    print("="*70)
    create_data_efficiency_curve()
    
    print("\n" + "="*70)
    print("Figure 2: Transfer Learning Impact")
    print("="*70)
    create_transfer_impact()
    
    print("\n" + "="*70)
    print("Figure 3: Production-Viable Models (Temporal Validation)")
    print("="*70)
    create_production_models_comparison()

    print("\n" + "="*70)
    print("Bonus: Model Comparison Heatmap (Optional)")
    print("="*70)
    create_model_comparison_heatmap()

    print("\n" + "="*70)
    print("✅ ALL FIGURES GENERATED!")
    print("="*70)
    print(f"\n📁 Location: {OUTPUT_DIR}")
    print("\n📄 Files created:")
    print("   - figure1_data_efficiency_curves.pdf/.png")
    print("   - figure2_transfer_learning_impact.pdf/.png")
    print("   - figure3_production_models.pdf/.png")
    print("   - figure_bonus_model_comparison_heatmap.pdf/.png (optional)")
    print("\n💡 Use PDF for LaTeX, PNG for preview")
    print("="*70)

if __name__ == "__main__":
    main()

