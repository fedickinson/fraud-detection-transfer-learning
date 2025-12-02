"""
Evaluate Trained XGBoost Models

Command-line script for evaluating saved XGBoost models on test data.
Computes comprehensive metrics and generates visualizations.
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Import configurations
from scripts.data_config import (
    EUROPEAN_TEST,
    RANDOM_SEED,
    FIGURES_DIR,
    PLOT_STYLE,
    COLOR_PALETTE,
    FIGURE_DPI,
)
from scripts.xgboost_config import (
    compute_metrics,
    get_curves,
    save_metrics,
    save_predictions,
    RESULTS_DIR,
)


def load_model(model_path: Path):
    """
    Load trained XGBoost model from file.
    
    Args:
        model_path: Path to saved model file
    
    Returns:
        Loaded XGBoost model
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    return model


def load_test_data():
    """
    Load test dataset.
    
    Returns:
        Tuple of (X_test, y_test)
    """
    if not EUROPEAN_TEST.exists():
        raise FileNotFoundError(f"Test set not found: {EUROPEAN_TEST}")
    
    test_df = pd.read_csv(EUROPEAN_TEST)
    
    # Separate features and target
    feature_cols = [col for col in test_df.columns if col != 'Class']
    target_col = 'Class'
    
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    print(f"Loaded test set: {len(X_test)} samples ({y_test.sum()} fraud)")
    
    return X_test, y_test


def create_evaluation_plots(y_true, y_pred_proba, split_name: str, 
                           metrics: dict, save_dir: Path):
    """
    Create and save comprehensive evaluation plots.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        split_name: Name of the split
        metrics: Dictionary of computed metrics
        save_dir: Directory to save plots
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # Get curves
    curves = get_curves(y_true, y_pred_proba)
    threshold = metrics['threshold']
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Precision-Recall Curve
    ax1 = axes[0, 0]
    ax1.plot(curves['recall'], curves['precision'], 
             color=COLOR_PALETTE['primary'], linewidth=2, label='PR Curve')
    ax1.axhline(y=metrics['precision'], color=COLOR_PALETTE['accent'], 
                linestyle='--', alpha=0.7, label=f"Precision @ threshold")
    ax1.axvline(x=metrics['recall'], color=COLOR_PALETTE['accent'], 
                linestyle='--', alpha=0.7, label=f"Recall @ threshold")
    ax1.set_xlabel('Recall', fontsize=12)
    ax1.set_ylabel('Precision', fontsize=12)
    ax1.set_title(f'Precision-Recall Curve\nPR-AUC: {metrics["pr_auc"]:.4f}', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. ROC Curve
    ax2 = axes[0, 1]
    ax2.plot(curves['fpr'], curves['tpr'], 
             color=COLOR_PALETTE['secondary'], linewidth=2, label='ROC Curve')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    ax2.set_xlabel('False Positive Rate', fontsize=12)
    ax2.set_ylabel('True Positive Rate', fontsize=12)
    ax2.set_title(f'ROC Curve\nROC-AUC: {metrics["roc_auc"]:.4f}', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Confusion Matrix
    ax3 = axes[1, 0]
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'])
    ax3.set_xlabel('Predicted', fontsize=12)
    ax3.set_ylabel('Actual', fontsize=12)
    ax3.set_title('Confusion Matrix', fontsize=14)
    
    # 4. Prediction Distribution
    ax4 = axes[1, 1]
    ax4.hist(y_pred_proba[y_true == 0], bins=50, alpha=0.7, 
             label='Legitimate', color=COLOR_PALETTE['legitimate'], density=True)
    ax4.hist(y_pred_proba[y_true == 1], bins=50, alpha=0.7, 
             label='Fraud', color=COLOR_PALETTE['fraud'], density=True)
    ax4.axvline(x=threshold, color='red', linestyle='--', linewidth=2, 
                label=f'Threshold: {threshold:.3f}')
    ax4.set_xlabel('Predicted Probability', fontsize=12)
    ax4.set_ylabel('Density', fontsize=12)
    ax4.set_title('Prediction Probability Distribution', fontsize=14)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = save_dir / f"xgb_evaluation_{split_name}.png"
    plt.savefig(plot_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    
    print(f"Saved evaluation plots to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate trained XGBoost model on test set'
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to saved model file (.pkl)'
    )
    parser.add_argument(
        '--test',
        type=str,
        default=None,
        help='Path to test CSV file (default: uses data_config.EUROPEAN_TEST)'
    )
    parser.add_argument(
        '--split',
        type=str,
        default=None,
        help='Split name for output files (default: inferred from model filename)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=None,
        help='Classification threshold (default: optimal F1 threshold)'
    )
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Skip generating plots'
    )
    
    args = parser.parse_args()
    
    # Parse split name from model path if not provided
    if args.split is None:
        model_path = Path(args.model)
        # Try to extract from filename like "xgb_baseline_005.pkl"
        if 'xgb_baseline_' in model_path.stem:
            args.split = model_path.stem.split('xgb_baseline_')[-1]
        else:
            args.split = 'unknown'
    
    print(f"\n{'='*60}")
    print(f"Evaluating XGBoost Model - Split {args.split}")
    print(f"{'='*60}\n")
    
    # Load model
    model_path = Path(args.model)
    print(f"Loading model from: {model_path}")
    model = load_model(model_path)
    
    # Load test data
    if args.test:
        test_path = Path(args.test)
        test_df = pd.read_csv(test_path)
        feature_cols = [col for col in test_df.columns if col != 'Class']
        X_test = test_df[feature_cols].values
        y_test = test_df['Class'].values
    else:
        X_test, y_test = load_test_data()
    
    print(f"Test set: {len(X_test)} samples ({y_test.sum()} fraud)\n")
    
    # Make predictions
    print(f"{'='*60}")
    print("Making predictions...")
    print(f"{'='*60}\n")
    
    # Check if model is XGBoost Booster or sklearn wrapper
    if isinstance(model, xgb.core.Booster):
        dtest = xgb.DMatrix(X_test)
        y_pred_proba = model.predict(dtest)
    else:
        # Assume sklearn-compatible interface
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Compute metrics
    metrics = compute_metrics(y_test, y_pred_proba, threshold=args.threshold)
    
    print("Evaluation Metrics:")
    print(f"  PR-AUC:  {metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {metrics['true_negatives']}")
    print(f"  False Positives: {metrics['false_positives']}")
    print(f"  False Negatives: {metrics['false_negatives']}")
    print(f"  True Positives:  {metrics['true_positives']}")
    print(f"\n  False Positive Rate: {metrics['false_positive_rate']:.4f}")
    print(f"  False Negative Rate: {metrics['false_negative_rate']:.4f}")
    
    # Save metrics
    metadata = {
        'model_path': str(model_path),
        'test_size': len(X_test),
        'fraud_cases_test': int(y_test.sum()),
    }
    
    metrics_path = save_metrics(metrics, args.split, metadata)
    print(f"\nSaved metrics to: {metrics_path}")
    
    # Save predictions
    predictions_path = save_predictions(y_pred_proba, args.split)
    print(f"Saved predictions to: {predictions_path}")
    
    # Create and save plots
    if not args.no_plots:
        create_evaluation_plots(y_test, y_pred_proba, args.split, metrics, FIGURES_DIR)
    
    print(f"\n{'='*60}")
    print("Evaluation complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

