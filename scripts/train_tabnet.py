#!/usr/bin/env python3
"""
TabNet Training Script for Fraud Detection
European Credit Card 2013 Fraud Dataset

This script trains TabNet (Attentive Interpretable Tabular Learning) on tabular
fraud detection data, using sequential attention for feature selection.

Usage:
    python scripts/train_tabnet.py --config configs/tabnet_config.yaml

Author: Franklin Dickinson
Date: November 28, 2025
"""

import argparse
import json
import logging
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve
)

# TabNet imports
try:
    from pytorch_tabnet.tab_model import TabNetClassifier
except ImportError:
    print("ERROR: pytorch-tabnet not installed!")
    print("Install with: pip install pytorch-tabnet")
    sys.exit(1)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('tabnet_training.log')
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"✅ Loaded config from {config_path}")
    return config


def load_data(config: Dict, split: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load training and test data for a specific split.

    Args:
        config: Configuration dictionary
        split: Data split (005, 010, 025, 050, 100)

    Returns:
        Tuple of (train_df, test_df)
    """
    data_dir = Path(config['data']['data_dir'])

    # Load training data
    train_file = data_dir / f"train_{split}.csv"
    logger.info(f"📂 Loading training data from {train_file}...")
    train_df = pd.read_csv(train_file)

    # Load test data
    test_file = data_dir / config['data']['test_file']
    logger.info(f"📂 Loading test data from {test_file}...")
    test_df = pd.read_csv(test_file)

    logger.info(f"✅ Loaded {len(train_df):,} training samples, {len(test_df):,} test samples")

    return train_df, test_df


def prepare_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Dict,
    split: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare data for TabNet training.

    Args:
        train_df: Training dataframe
        test_df: Test dataframe
        config: Configuration dictionary
        split: Data split name

    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    logger.info("🔄 Preparing data...")

    # Get feature and target columns
    feature_cols = config['data']['features']
    target_col = config['data']['target']

    # Extract features and target
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values

    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values

    # Split into train/validation (stratified)
    val_split = config['evaluation']['val_split']
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=val_split,
        random_state=config['training']['seed'],
        stratify=y_train
    )

    # Count fraud cases
    train_fraud = int((y_train == 1).sum())
    val_fraud = int((y_val == 1).sum())
    test_fraud = int((y_test == 1).sum())

    logger.info(f"✅ Data prepared:")
    logger.info(f"   Train: {len(X_train):,} samples ({train_fraud} fraud, {100 * train_fraud / len(X_train):.3f}%)")
    logger.info(f"   Val: {len(X_val):,} samples ({val_fraud} fraud, {100 * val_fraud / len(X_val):.3f}%)")
    logger.info(f"   Test: {len(X_test):,} samples ({test_fraud} fraud, {100 * test_fraud / len(X_test):.3f}%)")

    return X_train, y_train, X_val, y_val, X_test, y_test


def calculate_class_weight(y: np.ndarray, weight_type: str = "sqrt", special_case_005: bool = False, split: str = "100") -> List[float]:
    """
    Calculate class weights for TabNet.

    Args:
        y: Target labels
        weight_type: Type of weighting ('sqrt', 'full', or 'none')
        special_case_005: Use weight=1.0 for 005 split
        split: Data split name

    Returns:
        List of class weights [weight_class_0, weight_class_1]
    """
    if special_case_005 and split == "005":
        logger.info("⚖️  Using special case weight=1.0 for 005 split")
        return [1.0, 1.0]

    fraud_count = int((y == 1).sum())
    legit_count = int((y == 0).sum())
    ratio = legit_count / fraud_count

    if weight_type == "sqrt":
        weight_fraud = np.sqrt(ratio)
    elif weight_type == "full":
        weight_fraud = ratio
    elif weight_type == "none":
        weight_fraud = 1.0
    else:
        raise ValueError(f"Unknown weight_type: {weight_type}")

    # TabNet expects [weight_class_0, weight_class_1]
    weights = [1.0, float(weight_fraud)]

    logger.info(f"⚖️  Class weights ({weight_type}): [1.0, {weight_fraud:.2f}] (ratio: {ratio:.1f}:1)")
    return weights


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """
    Find optimal classification threshold that maximizes F1 score.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities for fraud class

    Returns:
        Tuple of (optimal_threshold, best_f1)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    # Calculate F1 scores
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    # Find best threshold
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])

    return best_threshold, best_f1


def evaluate_model(
    model: TabNetClassifier,
    X: np.ndarray,
    y: np.ndarray,
    config: Dict
) -> Dict:
    """
    Evaluate model and compute metrics.

    Args:
        model: Trained TabNet model
        X: Features
        y: True labels
        config: Configuration dictionary

    Returns:
        Dictionary of metrics
    """
    logger.info("📊 Evaluating model...")

    # Get predictions
    y_prob = model.predict_proba(X)[:, 1]  # Probability of fraud (class 1)

    # Calculate metrics
    pr_auc = float(average_precision_score(y, y_prob))
    roc_auc = float(roc_auc_score(y, y_prob))

    # Find optimal threshold
    optimal_threshold, optimal_f1 = find_optimal_threshold(y, y_prob)

    # Calculate metrics at optimal threshold
    y_pred_optimal = (y_prob >= optimal_threshold).astype(int)
    precision = float(precision_score(y, y_pred_optimal, zero_division=0))
    recall = float(recall_score(y, y_pred_optimal, zero_division=0))

    metrics = {
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'optimal_threshold': optimal_threshold,
        'f1_optimal': optimal_f1,
        'precision_optimal': precision,
        'recall_optimal': recall
    }

    logger.info(f"✅ Evaluation complete:")
    logger.info(f"   PR-AUC: {pr_auc:.4f}")
    logger.info(f"   ROC-AUC: {roc_auc:.4f}")
    logger.info(f"   Optimal threshold: {optimal_threshold:.4f}")
    logger.info(f"   F1 (optimal): {optimal_f1:.4f}")

    return metrics


def train_split(config: Dict, split: str) -> Dict:
    """
    Train TabNet on a single data split.

    Args:
        config: Configuration dictionary
        split: Data split (005, 010, 025, 050, 100)

    Returns:
        Dictionary of results
    """
    logger.info("=" * 80)
    logger.info(f"TRAINING SPLIT: {split}")
    logger.info("=" * 80)

    start_time = time.time()

    # Load data
    train_df, test_df = load_data(config, split)

    # Prepare data (split into train/val)
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data(train_df, test_df, config, split)

    # Calculate class weights
    class_weights = calculate_class_weight(
        y_train,
        weight_type=config['imbalance']['weight_type'],
        special_case_005=config['imbalance']['special_case_005'],
        split=split
    )

    # Create output directory
    output_dir = Path(config['training']['output_dir']) / split
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("🚀 Starting training...")
    logger.info(f"   Model: TabNet")
    logger.info(f"   n_d (decision width): {config['model']['n_d']}")
    logger.info(f"   n_a (attention width): {config['model']['n_a']}")
    logger.info(f"   n_steps: {config['model']['n_steps']}")
    logger.info(f"   Learning rate: {config['training']['learning_rate']}")
    logger.info(f"   Batch size: {config['training']['batch_size']}")
    logger.info(f"   Max epochs: {config['training']['max_epochs']}")
    logger.info(f"   Early stopping patience: {config['training']['patience']}")

    # Create and train model
    model = TabNetClassifier(
        n_d=config['model']['n_d'],
        n_a=config['model']['n_a'],
        n_steps=config['model']['n_steps'],
        gamma=config['model']['gamma'],
        n_independent=config['model']['n_independent'],
        n_shared=config['model']['n_shared'],
        epsilon=config['model']['epsilon'],
        momentum=config['model']['momentum'],
        lambda_sparse=config['model']['lambda_sparse'],
        clip_value=config['model']['clip_value'],
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=config['training']['learning_rate']),
        mask_type=config['training']['mask_type'],
        scheduler_fn=None,
        scheduler_params=None,
        seed=config['training']['seed'],
        verbose=1,
        device_name=config['training']['device_name']
    )

    model.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_val, y_val)],
        eval_name=['valid'],
        eval_metric=['auc'],
        max_epochs=config['training']['max_epochs'],
        patience=config['training']['patience'],
        batch_size=config['training']['batch_size'],
        virtual_batch_size=config['training']['virtual_batch_size'],
        num_workers=0,
        drop_last=False,
        weights=class_weights[1]  # Weight for fraud class
    )

    logger.info("✅ Training complete!")

    # Evaluate on validation set
    logger.info("\n📊 Validation Performance:")
    val_metrics = evaluate_model(model, X_val, y_val, config)

    # Evaluate on test set
    logger.info("\n📊 Test Performance:")
    test_metrics = evaluate_model(model, X_test, y_test, config)

    # Calculate training time
    elapsed_time = time.time() - start_time
    elapsed_min = elapsed_time / 60

    logger.info(f"\n⏱️  Training time: {elapsed_min:.2f} minutes")

    # Get feature importance
    feature_importance = model.feature_importances_
    feature_names = config['data']['features']

    # Sort by importance
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    logger.info("\n📊 Top 10 Most Important Features:")
    for idx, row in importance_df.head(10).iterrows():
        logger.info(f"   {row['feature']}: {row['importance']:.4f}")

    # Compile results
    results = {
        'split': split,
        'training_time_min': float(elapsed_min),
        'num_train_samples': int(len(X_train)),
        'num_val_samples': int(len(X_val)),
        'num_test_samples': int(len(X_test)),
        'class_weights': [float(w) for w in class_weights],
        'val_pr_auc': float(val_metrics['pr_auc']),
        'val_roc_auc': float(val_metrics['roc_auc']),
        'val_f1_optimal': float(val_metrics['f1_optimal']),
        'val_optimal_threshold': float(val_metrics['optimal_threshold']),
        'test_pr_auc': float(test_metrics['pr_auc']),
        'test_roc_auc': float(test_metrics['roc_auc']),
        'test_f1_optimal': float(test_metrics['f1_optimal']),
        'test_optimal_threshold': float(test_metrics['optimal_threshold']),
        'test_precision_optimal': float(test_metrics['precision_optimal']),
        'test_recall_optimal': float(test_metrics['recall_optimal']),
        'feature_importance': importance_df.to_dict('records')
    }

    # Save results
    results_file = output_dir / 'results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"💾 Results saved to {results_file}")

    # Save model
    model.save_model(str(output_dir / 'tabnet_model'))
    logger.info(f"💾 Model saved to {output_dir / 'tabnet_model'}")

    return results


def main():
    parser = argparse.ArgumentParser(description="TabNet Training for Fraud Detection")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tabnet_config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--splits",
        nargs='+',
        default=None,
        help="Specific splits to train (e.g., --splits 005 010). If not specified, trains all splits."
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Print header
    logger.info("=" * 80)
    logger.info("TABNET TRAINING FOR FRAUD DETECTION")
    logger.info("Phase 4: Tabular Transformer Benchmark (Track 4)")
    logger.info("=" * 80)
    logger.info(f"📊 Dataset: {config['data']['dataset_name'].upper()}")
    logger.info(f"🤖 Model: TabNet (Attentive Interpretable Tabular Learning)")
    logger.info(f"🎯 Target: Competitive with XGBoost ({config['baseline']['xgboost_pr_auc']})")
    logger.info(f"📈 Baseline comparison:")
    logger.info(f"   XGBoost: {config['baseline']['xgboost_pr_auc']}")
    logger.info(f"   Vanilla BERT: {config['baseline']['vanilla_bert_pr_auc']}")
    logger.info(f"   Fraud-BERT: {config['baseline']['fraud_bert_pr_auc']}")
    logger.info(f"   FT-Transformer (expected): {config['baseline']['ft_transformer_pr_auc']}")
    logger.info("=" * 80)

    # Check GPU availability
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"🚀 GPU detected: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        logger.warning("⚠️  No GPU detected, training will be slow!")

    # Determine splits to train
    if args.splits:
        splits_to_train = args.splits
        logger.info(f"📋 Training specific splits: {splits_to_train}")
    else:
        splits_to_train = config['data']['splits']
        logger.info(f"📋 Training all splits: {splits_to_train}")

    logger.info("=" * 80)

    # Train all splits
    all_results = []
    for split in splits_to_train:
        results = train_split(config, split)
        all_results.append(results)

    # Compute summary statistics
    logger.info("\n" + "=" * 80)
    logger.info("FINAL RESULTS - ALL SPLITS")
    logger.info("=" * 80)

    # Create comparison table
    logger.info("\n| Split | Test PR-AUC | vs XGBoost | vs BERT | vs FT-Trans | Status |")
    logger.info("|-------|-------------|------------|---------|-------------|--------|")

    xgb_baseline = config['baseline']['xgboost_pr_auc']
    bert_baseline = config['baseline']['vanilla_bert_pr_auc']
    ft_transformer_baseline = config['baseline']['ft_transformer_pr_auc']

    test_pr_aucs = []
    for result in all_results:
        test_pr_auc = result['test_pr_auc']
        test_pr_aucs.append(test_pr_auc)

        vs_xgb = 100 * (test_pr_auc - xgb_baseline) / xgb_baseline
        vs_bert = 100 * (test_pr_auc - bert_baseline) / bert_baseline
        vs_ft = 100 * (test_pr_auc - ft_transformer_baseline) / ft_transformer_baseline

        status = "✅" if test_pr_auc >= xgb_baseline * 0.95 else "⚠️"

        logger.info(f"| {result['split']} | {test_pr_auc:.3f} | {vs_xgb:+.1f}% | {vs_bert:+.1f}% | {vs_ft:+.1f}% | {status} |")

    # Calculate average
    avg_pr_auc = float(np.mean(test_pr_aucs))
    avg_vs_xgb = 100 * (avg_pr_auc - xgb_baseline) / xgb_baseline
    avg_vs_bert = 100 * (avg_pr_auc - bert_baseline) / bert_baseline
    avg_vs_ft = 100 * (avg_pr_auc - ft_transformer_baseline) / ft_transformer_baseline

    logger.info("|-------|-------------|------------|---------|-------------|--------|")
    logger.info(f"| **Avg** | **{avg_pr_auc:.3f}** | **{avg_vs_xgb:+.1f}%** | **{avg_vs_bert:+.1f}%** | **{avg_vs_ft:+.1f}%** | - |")

    # Success criteria
    logger.info("\n" + "=" * 80)
    logger.info("🎯 SUCCESS CRITERIA CHECK")
    logger.info("=" * 80)

    target_pr_auc = config['baseline']['target_pr_auc']
    logger.info(f"Target PR-AUC: {target_pr_auc}")
    logger.info(f"Achieved PR-AUC: {avg_pr_auc:.3f}")

    if avg_pr_auc >= target_pr_auc:
        logger.info("✅ SUCCESS! Target achieved!")
    elif avg_pr_auc >= xgb_baseline * 0.95:
        logger.info("✅ COMPETITIVE! Within 5% of XGBoost!")
    elif avg_pr_auc >= bert_baseline:
        logger.info("✅ BEATS BERT! TabNet outperforms text transformers!")
    else:
        logger.info("⚠️  Below baseline, but comprehensive benchmark complete.")

    logger.info("=" * 80)

    # Save summary
    summary = {
        'avg_tabnet_pr_auc': float(avg_pr_auc),
        'avg_xgboost_pr_auc': float(xgb_baseline),
        'avg_vanilla_bert_pr_auc': float(bert_baseline),
        'avg_ft_transformer_pr_auc': float(ft_transformer_baseline),
        'improvement_vs_xgboost_pct': float(avg_vs_xgb),
        'improvement_vs_bert_pct': float(avg_vs_bert),
        'improvement_vs_ft_transformer_pct': float(avg_vs_ft),
        'target_pr_auc': float(target_pr_auc),
        'target_achieved': bool(avg_pr_auc >= target_pr_auc),
        'all_results': all_results
    }

    summary_file = Path(config['training']['output_dir']) / 'summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"💾 Summary saved to {summary_file}")
    logger.info("\nTraining complete! 🎉")


if __name__ == "__main__":
    main()
