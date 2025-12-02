"""
Comprehensive Analysis of XGBoost Baseline vs Tuned Results

Generates comparison tables, hyperparameter evolution plots, and performance
scaling curves for all data splits.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import configurations
from scripts.data_config import (
    PROJECT_ROOT,
    FIGURES_DIR,
    PLOT_STYLE,
    COLOR_PALETTE,
    FIGURE_DPI,
)

# Results directories
RESULTS_DIR = PROJECT_ROOT / "results"
BASELINE_RESULTS = RESULTS_DIR / "xgboost_baseline"
TUNED_RESULTS = RESULTS_DIR / "xgboost_tuned"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


def load_all_metrics():
    """
    Load metrics from all splits for both baseline and tuned models.
    
    Returns:
        Tuple of (baseline_df, tuned_df)
    """
    splits = ['005', '010', '025', '050', '100']
    
    baseline_data = []
    tuned_data = []
    
    for split in splits:
        # Load baseline metrics
        baseline_path = BASELINE_RESULTS / f"metrics_{split}.json"
        if baseline_path.exists():
            with open(baseline_path, 'r') as f:
                baseline = json.load(f)
                baseline_metrics = baseline['metrics']
                baseline_metrics['split'] = split
                baseline_metrics['data_percentage'] = int(split)
                baseline_data.append(baseline_metrics)
        
        # Load tuned metrics
        tuned_path = TUNED_RESULTS / f"metrics_{split}.json"
        if tuned_path.exists():
            with open(tuned_path, 'r') as f:
                tuned = json.load(f)
                tuned_metrics = tuned['metrics']
                tuned_metrics['split'] = split
                tuned_metrics['data_percentage'] = int(split)
                tuned_data.append(tuned_metrics)
    
    baseline_df = pd.DataFrame(baseline_data)
    tuned_df = pd.DataFrame(tuned_data)
    
    return baseline_df, tuned_df


def load_hyperparameters():
    """
    Load hyperparameters from all tuned models.
    
    Returns:
        DataFrame with hyperparameters for each split
    """
    splits = ['005', '010', '025', '050', '100']
    
    params_data = []
    
    for split in splits:
        params_path = TUNED_RESULTS.parent / "models" / "xgboost_tuned" / f"xgb_tuned_{split}_params.json"
        if params_path.exists():
            with open(params_path, 'r') as f:
                params = json.load(f)
                params['split'] = split
                params['data_percentage'] = int(split)
                params_data.append(params)
    
    return pd.DataFrame(params_data)


def create_performance_comparison_table(baseline_df, tuned_df):
    """
    Create a comparison table showing baseline vs tuned performance.
    
    Args:
        baseline_df: DataFrame with baseline metrics
        tuned_df: DataFrame with tuned metrics
    
    Returns:
        DataFrame with comparison
    """
    metrics_to_compare = ['pr_auc', 'roc_auc', 'f1_score', 'precision', 'recall']
    
    comparison_data = []
    
    for split in ['005', '010', '025', '050', '100']:
        baseline = baseline_df[baseline_df['split'] == split].iloc[0]
        tuned = tuned_df[tuned_df['split'] == split].iloc[0]
        
        row = {
            'Split': split,
            'Data %': int(split),
        }
        
        for metric in metrics_to_compare:
            baseline_val = baseline[metric]
            tuned_val = tuned[metric]
            improvement = tuned_val - baseline_val
            
            row[f'{metric.upper()}_baseline'] = baseline_val
            row[f'{metric.upper()}_tuned'] = tuned_val
            row[f'{metric.upper()}_improvement'] = improvement
        
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)


def create_performance_scaling_plot(baseline_df, tuned_df):
    """
    Create performance scaling curves showing how metrics improve with data size.
    
    Args:
        baseline_df: DataFrame with baseline metrics
        tuned_df: DataFrame with tuned metrics
    """
    plt.style.use(PLOT_STYLE)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = [
        ('pr_auc', 'PR-AUC', axes[0, 0]),
        ('roc_auc', 'ROC-AUC', axes[0, 1]),
        ('f1_score', 'F1-Score', axes[1, 0]),
        ('precision', 'Precision', axes[1, 1]),
    ]
    
    for metric_key, metric_name, ax in metrics:
        # Plot baseline
        ax.plot(baseline_df['data_percentage'], baseline_df[metric_key],
               marker='o', linewidth=2, markersize=8,
               label='Baseline', color=COLOR_PALETTE['secondary'])
        
        # Plot tuned
        ax.plot(tuned_df['data_percentage'], tuned_df[metric_key],
               marker='s', linewidth=2, markersize=8,
               label='Tuned', color=COLOR_PALETTE['primary'])
        
        ax.set_xlabel('Training Data (%)', fontsize=12)
        ax.set_ylabel(metric_name, fontsize=12)
        ax.set_title(f'{metric_name} Scaling', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xticks([5, 10, 25, 50, 100])
    
    plt.suptitle('Performance Scaling: Baseline vs Tuned Models', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    output_path = ANALYSIS_DIR / "performance_scaling_curves.png"
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    
    print(f"Saved performance scaling plot to: {output_path}")


def create_hyperparameter_evolution_plot(params_df):
    """
    Create plots showing how optimal hyperparameters change with data size.
    
    Args:
        params_df: DataFrame with hyperparameters for each split
    """
    plt.style.use(PLOT_STYLE)
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Key hyperparameters to plot
    params_to_plot = [
        ('max_depth', 'Max Depth', axes[0, 0]),
        ('learning_rate', 'Learning Rate', axes[0, 1]),
        ('n_estimators', 'Number of Estimators', axes[0, 2]),
        ('subsample', 'Subsample Ratio', axes[1, 0]),
        ('colsample_bytree', 'Column Sample Ratio', axes[1, 1]),
        ('min_child_weight', 'Min Child Weight', axes[1, 2]),
    ]
    
    for param_key, param_name, ax in params_to_plot:
        if param_key in params_df.columns:
            ax.plot(params_df['data_percentage'], params_df[param_key],
                   marker='o', linewidth=2.5, markersize=10,
                   color=COLOR_PALETTE['accent'])
            
            ax.set_xlabel('Training Data (%)', fontsize=11)
            ax.set_ylabel(param_name, fontsize=11)
            ax.set_title(f'Optimal {param_name}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xticks([5, 10, 25, 50, 100])
    
    plt.suptitle('Hyperparameter Evolution Across Data Regimes', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    output_path = ANALYSIS_DIR / "hyperparameter_evolution.png"
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    
    print(f"Saved hyperparameter evolution plot to: {output_path}")


def create_improvement_heatmap(comparison_df):
    """
    Create a heatmap showing improvement percentages across metrics and splits.
    
    Args:
        comparison_df: DataFrame with comparison data
    """
    plt.style.use(PLOT_STYLE)
    
    # Extract improvement columns
    improvement_cols = [col for col in comparison_df.columns if 'improvement' in col]
    
    # Create matrix for heatmap
    metrics = [col.replace('_improvement', '').replace('_', ' ').upper() 
              for col in improvement_cols]
    
    improvement_matrix = comparison_df[improvement_cols].values.T
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Convert to percentage improvement
    # For the baseline values, we need to get them from comparison_df
    baseline_cols = [col.replace('_improvement', '_baseline') for col in improvement_cols]
    baseline_matrix = comparison_df[baseline_cols].values.T
    
    # Calculate percentage improvement
    percentage_improvement = (improvement_matrix / baseline_matrix) * 100
    
    sns.heatmap(percentage_improvement, 
                annot=True, fmt='.2f',
                xticklabels=['5%', '10%', '25%', '50%', '100%'],
                yticklabels=metrics,
                cmap='RdYlGn', center=0,
                cbar_kws={'label': 'Improvement (%)'},
                ax=ax)
    
    ax.set_xlabel('Training Data Size', fontsize=12)
    ax.set_ylabel('Metric', fontsize=12)
    ax.set_title('Tuning Improvement (%) Across Metrics and Data Sizes', 
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    output_path = ANALYSIS_DIR / "improvement_heatmap.png"
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    
    print(f"Saved improvement heatmap to: {output_path}")


def generate_summary_report(baseline_df, tuned_df, comparison_df, params_df):
    """
    Generate a text summary report with key findings.
    
    Args:
        baseline_df: DataFrame with baseline metrics
        tuned_df: DataFrame with tuned metrics
        comparison_df: DataFrame with comparison data
        params_df: DataFrame with hyperparameters
    """
    report = []
    report.append("=" * 80)
    report.append("XGBoost Baseline vs Tuned - Comprehensive Analysis Report")
    report.append("=" * 80)
    report.append("")
    
    # Overall best performance
    report.append("## Best Performance (Tuned Models)")
    report.append("")
    best_pr_auc = tuned_df.loc[tuned_df['pr_auc'].idxmax()]
    report.append(f"Best PR-AUC: {best_pr_auc['pr_auc']:.4f} (Split {best_pr_auc['split']})")
    best_roc_auc = tuned_df.loc[tuned_df['roc_auc'].idxmax()]
    report.append(f"Best ROC-AUC: {best_roc_auc['roc_auc']:.4f} (Split {best_roc_auc['split']})")
    best_f1 = tuned_df.loc[tuned_df['f1_score'].idxmax()]
    report.append(f"Best F1-Score: {best_f1['f1_score']:.4f} (Split {best_f1['split']})")
    report.append("")
    
    # Improvement summary
    report.append("## Average Improvement from Tuning")
    report.append("")
    avg_pr_auc_improvement = comparison_df['PR_AUC_improvement'].mean()
    avg_roc_auc_improvement = comparison_df['ROC_AUC_improvement'].mean()
    avg_f1_improvement = comparison_df['F1_SCORE_improvement'].mean()
    
    report.append(f"PR-AUC:  {avg_pr_auc_improvement:+.4f} ({avg_pr_auc_improvement/baseline_df['pr_auc'].mean()*100:+.2f}%)")
    report.append(f"ROC-AUC: {avg_roc_auc_improvement:+.4f} ({avg_roc_auc_improvement/baseline_df['roc_auc'].mean()*100:+.2f}%)")
    report.append(f"F1-Score: {avg_f1_improvement:+.4f} ({avg_f1_improvement/baseline_df['f1_score'].mean()*100:+.2f}%)")
    report.append("")
    
    # Most improved split
    report.append("## Most Improved Split from Tuning")
    report.append("")
    most_improved_idx = comparison_df['PR_AUC_improvement'].idxmax()
    most_improved = comparison_df.iloc[most_improved_idx]
    report.append(f"Split {most_improved['Split']}: PR-AUC improvement of {most_improved['PR_AUC_improvement']:+.4f}")
    report.append("")
    
    # Performance scaling insights
    report.append("## Performance Scaling Insights")
    report.append("")
    report.append("Baseline Performance by Data Size:")
    for _, row in baseline_df.iterrows():
        report.append(f"  {row['data_percentage']:3d}%: PR-AUC {row['pr_auc']:.4f}, ROC-AUC {row['roc_auc']:.4f}")
    report.append("")
    
    report.append("Tuned Performance by Data Size:")
    for _, row in tuned_df.iterrows():
        report.append(f"  {row['data_percentage']:3d}%: PR-AUC {row['pr_auc']:.4f}, ROC-AUC {row['roc_auc']:.4f}")
    report.append("")
    
    # Hyperparameter trends
    report.append("## Key Hyperparameter Trends")
    report.append("")
    
    if 'max_depth' in params_df.columns:
        report.append(f"Max Depth: {params_df['max_depth'].min():.0f} → {params_df['max_depth'].max():.0f}")
    if 'learning_rate' in params_df.columns:
        report.append(f"Learning Rate: {params_df['learning_rate'].min():.4f} → {params_df['learning_rate'].max():.4f}")
    if 'n_estimators' in params_df.columns:
        report.append(f"N Estimators: {params_df['n_estimators'].min():.0f} → {params_df['n_estimators'].max():.0f}")
    
    report.append("")
    report.append("=" * 80)
    
    # Save report
    report_path = ANALYSIS_DIR / "summary_report.txt"
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"\nSaved summary report to: {report_path}")
    
    # Print to console
    print("\n" + '\n'.join(report))


def main():
    print("\n" + "="*80)
    print("Generating Comprehensive Analysis")
    print("="*80 + "\n")
    
    # Load all data
    print("Loading metrics from all splits...")
    baseline_df, tuned_df = load_all_metrics()
    
    print("Loading hyperparameters from tuned models...")
    params_df = load_hyperparameters()
    
    # Create comparison table
    print("\nCreating performance comparison table...")
    comparison_df = create_performance_comparison_table(baseline_df, tuned_df)
    
    # Save comparison table
    comparison_path = ANALYSIS_DIR / "performance_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False, float_format='%.4f')
    print(f"Saved comparison table to: {comparison_path}")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    create_performance_scaling_plot(baseline_df, tuned_df)
    create_hyperparameter_evolution_plot(params_df)
    create_improvement_heatmap(comparison_df)
    
    # Generate summary report
    print("\nGenerating summary report...")
    generate_summary_report(baseline_df, tuned_df, comparison_df, params_df)
    
    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    print(f"\nAll outputs saved to: {ANALYSIS_DIR}")
    print("\nGenerated files:")
    print("  - performance_comparison.csv")
    print("  - performance_scaling_curves.png")
    print("  - hyperparameter_evolution.png")
    print("  - improvement_heatmap.png")
    print("  - summary_report.txt")
    print()


if __name__ == '__main__':
    main()

