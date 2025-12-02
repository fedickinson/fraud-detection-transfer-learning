"""
Train XGBoost Baseline Models

Command-line script for training XGBoost models on European dataset splits.
Supports training with baseline or custom hyperparameters, saves models and metrics.
"""

import argparse
import time
import json
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Import configurations
from scripts.data_config import (
    EUROPEAN_TEST,
    EUROPEAN_SPLITS,
    RANDOM_SEED,
    FIGURES_DIR,
    PLOT_STYLE,
    COLOR_PALETTE,
    FIGURE_DPI,
)
from scripts.xgboost_config import (
    get_baseline_params,
    calculate_scale_pos_weight,
    compute_metrics,
    get_curves,
    save_model,
    save_metrics,
    save_predictions,
    MODELS_DIR,
    RESULTS_DIR,
    EARLY_STOPPING_ROUNDS,
)


def load_data(split_name: str):
    """
    Load training and test data for a specific split.
    
    Args:
        split_name: Name of the split ('005', '010', '025', '050', '100')
    
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    # Load training split
    train_path = EUROPEAN_SPLITS.get(split_name)
    if train_path is None:
        raise ValueError(f"Invalid split name: {split_name}")
    
    if not train_path.exists():
        raise FileNotFoundError(f"Training split not found: {train_path}")
    
    train_df = pd.read_csv(train_path)
    
    # Load test set
    if not EUROPEAN_TEST.exists():
        raise FileNotFoundError(f"Test set not found: {EUROPEAN_TEST}")
    
    test_df = pd.read_csv(EUROPEAN_TEST)
    
    # Separate features and target
    feature_cols = [col for col in train_df.columns if col != 'Class']
    target_col = 'Class'
    
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    print(f"Loaded split {split_name}:")
    print(f"  Training: {len(X_train)} samples ({y_train.sum()} fraud)")
    print(f"  Test: {len(X_test)} samples ({y_test.sum()} fraud)")
    
    return X_train, y_train, X_test, y_test


def train_model(X_train, y_train, X_val, y_val, hyperparameters: dict):
    """
    Train XGBoost model with early stopping.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        hyperparameters: XGBoost hyperparameters
    
    Returns:
        Trained XGBoost classifier
    """
    # Create DMatrix for XGBoost
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    # Extract eval_metric and other params
    eval_metric = hyperparameters.pop('eval_metric', ['auc', 'aucpr'])
    n_estimators = hyperparameters.pop('n_estimators', 100)
    
    # Train model
    model = xgb.train(
        params=hyperparameters,
        dtrain=dtrain,
        num_boost_round=n_estimators,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
    )
    
    # Convert to sklearn-compatible classifier for consistency
    # (XGBoost's train() returns a Booster, but we'll use it directly for predictions)
    return model


def create_evaluation_plots(y_true, y_pred_proba, split_name: str, save_dir: Path):
    """
    Create and save evaluation plots (PR curve, ROC curve, confusion matrix).
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        split_name: Name of the split
        save_dir: Directory to save plots
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # Get curves
    curves = get_curves(y_true, y_pred_proba)
    
    # Compute metrics for threshold
    metrics = compute_metrics(y_true, y_pred_proba)
    threshold = metrics['threshold']
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Precision-Recall Curve
    ax1 = axes[0]
    ax1.plot(curves['recall'], curves['precision'], 
             color=COLOR_PALETTE['primary'], linewidth=2, label='PR Curve')
    ax1.axhline(y=metrics['precision'], color=COLOR_PALETTE['accent'], 
                linestyle='--', alpha=0.7, label=f"Precision @ threshold")
    ax1.axvline(x=metrics['recall'], color=COLOR_PALETTE['accent'], 
                linestyle='--', alpha=0.7, label=f"Recall @ threshold")
    ax1.set_xlabel('Recall', fontsize=12)
    ax1.set_ylabel('Precision', fontsize=12)
    ax1.set_title(f'Precision-Recall Curve (PR-AUC: {metrics["pr_auc"]:.4f})', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. ROC Curve
    ax2 = axes[1]
    ax2.plot(curves['fpr'], curves['tpr'], 
             color=COLOR_PALETTE['secondary'], linewidth=2, label='ROC Curve')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    ax2.set_xlabel('False Positive Rate', fontsize=12)
    ax2.set_ylabel('True Positive Rate', fontsize=12)
    ax2.set_title(f'ROC Curve (ROC-AUC: {metrics["roc_auc"]:.4f})', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Confusion Matrix
    ax3 = axes[2]
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'])
    ax3.set_xlabel('Predicted', fontsize=12)
    ax3.set_ylabel('Actual', fontsize=12)
    ax3.set_title('Confusion Matrix', fontsize=14)
    
    plt.tight_layout()
    plot_path = save_dir / f"xgb_evaluation_{split_name}.png"
    plt.savefig(plot_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    
    print(f"Saved evaluation plots to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Train XGBoost baseline model on European dataset split'
    )
    parser.add_argument(
        '--split',
        type=str,
        required=True,
        choices=['005', '010', '025', '050', '100'],
        help='Data split to train on (005=5%%, 010=10%%, etc.)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output model filename (default: auto-generated)'
    )
    parser.add_argument(
        '--val-split',
        type=float,
        default=0.2,
        help='Validation split ratio (default: 0.2)'
    )
    parser.add_argument(
        '--params',
        type=str,
        default=None,
        help='Path to JSON file with custom hyperparameters'
    )
    
    args = parser.parse_args()
    
    # Load data
    print(f"\n{'='*60}")
    print(f"Training XGBoost Baseline - Split {args.split}")
    print(f"{'='*60}\n")
    
    X_train_full, y_train_full, X_test, y_test = load_data(args.split)
    
    # Create validation split from training data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=args.val_split,
        random_state=RANDOM_SEED,
        stratify=y_train_full
    )
    
    print(f"Training set: {len(X_train)} samples ({y_train.sum()} fraud)")
    print(f"Validation set: {len(X_val)} samples ({y_val.sum()} fraud)")
    print(f"Test set: {len(X_test)} samples ({y_test.sum()} fraud)\n")
    
    # Calculate class imbalance weight
    scale_pos_weight = calculate_scale_pos_weight(pd.Series(y_train))
    print(f"Class imbalance ratio: {scale_pos_weight:.2f}:1 (negative:positive)")
    
    # Get hyperparameters
    if args.params:
        with open(args.params, 'r') as f:
            hyperparameters = json.load(f)
    else:
        hyperparameters = get_baseline_params(scale_pos_weight=scale_pos_weight)
    
    print(f"\nHyperparameters:")
    for key, value in hyperparameters.items():
        print(f"  {key}: {value}")
    
    # Train model
    print(f"\n{'='*60}")
    print("Training model...")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    # Train using XGBoost's native API
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    eval_metric = hyperparameters.pop('eval_metric', ['auc', 'aucpr'])
    n_estimators = hyperparameters.pop('n_estimators', 100)
    
    model = xgb.train(
        params=hyperparameters,
        dtrain=dtrain,
        num_boost_round=n_estimators,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=10,  # Print every 10 rounds
    )
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")
    
    # Make predictions
    print(f"\n{'='*60}")
    print("Evaluating on test set...")
    print(f"{'='*60}\n")
    
    dtest = xgb.DMatrix(X_test)
    y_pred_proba = model.predict(dtest)
    
    # Compute metrics
    metrics = compute_metrics(y_test, y_pred_proba)
    
    print("Test Set Metrics:")
    print(f"  PR-AUC:  {metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    print(f"  False Positive Rate: {metrics['false_positive_rate']:.4f}")
    print(f"  False Negative Rate: {metrics['false_negative_rate']:.4f}")
    
    # Save model (convert to sklearn format for compatibility)
    # We'll save the native XGBoost booster and also create sklearn wrapper
    import joblib
    
    # Save native XGBoost model
    model_path = MODELS_DIR / f"xgb_baseline_{args.split}.pkl"
    joblib.dump(model, model_path)
    print(f"\nSaved model to: {model_path}")
    
    # Save hyperparameters
    hyperparameters['eval_metric'] = eval_metric
    hyperparameters['n_estimators'] = n_estimators
    params_path = MODELS_DIR / f"xgb_baseline_{args.split}_params.json"
    with open(params_path, 'w') as f:
        json.dump(hyperparameters, f, indent=2)
    
    # Save metrics with metadata
    metadata = {
        'hyperparameters': hyperparameters,
        'training_time_seconds': training_time,
        'train_size': len(X_train),
        'val_size': len(X_val),
        'test_size': len(X_test),
        'fraud_cases_train': int(y_train.sum()),
        'fraud_cases_val': int(y_val.sum()),
        'fraud_cases_test': int(y_test.sum()),
        'scale_pos_weight': scale_pos_weight,
    }
    
    metrics_path = save_metrics(metrics, args.split, metadata)
    print(f"Saved metrics to: {metrics_path}")
    
    # Save predictions
    predictions_path = save_predictions(y_pred_proba, args.split)
    print(f"Saved predictions to: {predictions_path}")
    
    # Create and save plots
    create_evaluation_plots(y_test, y_pred_proba, args.split, FIGURES_DIR)
    
    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

