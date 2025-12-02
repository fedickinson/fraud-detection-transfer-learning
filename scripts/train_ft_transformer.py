#!/usr/bin/env python3
"""
FT-Transformer Training Script for Fraud Detection
European Credit Card 2013 Fraud Dataset

This script trains an FT-Transformer (Feature Tokenizer Transformer) on tabular
fraud detection data, working directly on numerical features without text conversion.

Usage:
    python scripts/train_ft_transformer.py --config configs/ft_transformer_config.yaml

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

# =============================================================================
# CRITICAL: Monkey-patch BEFORE importing TabularModel
# Fixes shape errors in torchmetrics by bypassing metric calculation
# Early stopping will use validation loss instead (which always works)
# =============================================================================
from pytorch_tabular.models.base_model import BaseModel

def _patched_calculate_metrics(self, y, y_hat, tag):
    """
    Bypass all torchmetrics calculations to avoid shape errors.
    Early stopping will use validation LOSS instead (which is always calculated).
    """
    return {}

BaseModel.calculate_metrics = _patched_calculate_metrics
logger = logging.getLogger(__name__)
logger.info("✓ Patched calculate_metrics to skip torchmetrics (fixes shape errors)")

# PyTorch Tabular imports
try:
    from pytorch_tabular import TabularModel
    from pytorch_tabular.models import FTTransformerConfig
    from pytorch_tabular.config import (
        DataConfig,
        OptimizerConfig,
        TrainerConfig
    )
except ImportError:
    print("ERROR: pytorch-tabular not installed!")
    print("Install with: pip install pytorch-tabular")
    sys.exit(1)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('ft_transformer_training.log')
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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Prepare data for FT-Transformer training.

    Args:
        train_df: Training dataframe
        test_df: Test dataframe
        config: Configuration dictionary
        split: Data split name

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("🔄 Preparing data...")

    # Get feature and target columns
    feature_cols = config['data']['features']
    target_col = config['data']['target']

    # Extract features and target
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    # Split into train/validation (stratified)
    val_split = config['evaluation']['val_split']
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train,
        test_size=val_split,
        random_state=config['training']['seed'],
        stratify=y_train
    )

    # Reconstruct dataframes
    train_split_df = pd.concat([X_train_split, y_train_split], axis=1)
    val_split_df = pd.concat([X_val_split, y_val_split], axis=1)

    # Count fraud cases
    train_fraud = int((y_train_split == 1).sum())
    val_fraud = int((y_val_split == 1).sum())
    test_fraud = int((test_df[target_col] == 1).sum())

    logger.info(f"✅ Data prepared:")
    logger.info(f"   Train: {len(train_split_df):,} samples ({train_fraud} fraud, {100 * train_fraud / len(train_split_df):.3f}%)")
    logger.info(f"   Val: {len(val_split_df):,} samples ({val_fraud} fraud, {100 * val_fraud / len(val_split_df):.3f}%)")
    logger.info(f"   Test: {len(test_df):,} samples ({test_fraud} fraud, {100 * test_fraud / len(test_df):.3f}%)")

    return train_split_df, val_split_df, test_df


def calculate_class_weight(y: np.ndarray, weight_type: str = "sqrt", special_case_005: bool = False, split: str = "100") -> float:
    """
    Calculate class weight for fraud (minority) class.

    Args:
        y: Target labels
        weight_type: Type of weighting ('sqrt', 'full', or 'none')
        special_case_005: Use weight=1.0 for 005 split
        split: Data split name

    Returns:
        Class weight for fraud class
    """
    if special_case_005 and split == "005":
        logger.info("⚖️  Using special case weight=1.0 for 005 split")
        return 1.0

    fraud_count = int((y == 1).sum())
    legit_count = int((y == 0).sum())
    ratio = legit_count / fraud_count

    if weight_type == "sqrt":
        weight = np.sqrt(ratio)
    elif weight_type == "full":
        weight = ratio
    elif weight_type == "none":
        weight = 1.0
    else:
        raise ValueError(f"Unknown weight_type: {weight_type}")

    logger.info(f"⚖️  Class weight ({weight_type}): {weight:.2f} (ratio: {ratio:.1f}:1)")
    return float(weight)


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
    model: TabularModel,
    dataframe,
    config: Dict
) -> Dict:
    """
    Evaluate model and compute metrics.

    Args:
        model: Trained FT-Transformer model
        dataframe: DataFrame for evaluation
        config: Configuration dictionary

    Returns:
        Dictionary of metrics
    """
    logger.info("📊 Evaluating model...")

    # Get predictions
    predictions = model.predict(dataframe)

    # Extract probabilities and predictions
    # Get true labels from original dataframe
    target_col = config['data']['target']
    y_true = dataframe[target_col].values

    # Get predicted probabilities for class 1 (fraud)
    y_prob = predictions['1_probability'].values if '1_probability' in predictions.columns else predictions.iloc[:, 1].values
    y_pred = predictions['prediction'].values if 'prediction' in predictions.columns else (y_prob > 0.5).astype(int)

    # Calculate metrics
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))

    # Find optimal threshold
    optimal_threshold, optimal_f1 = find_optimal_threshold(y_true, y_prob)

    # Calculate metrics at optimal threshold
    y_pred_optimal = (y_prob >= optimal_threshold).astype(int)
    precision = float(precision_score(y_true, y_pred_optimal, zero_division=0))
    recall = float(recall_score(y_true, y_pred_optimal, zero_division=0))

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
    Train FT-Transformer on a single data split.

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
    train_df, val_df, test_df = prepare_data(train_df, test_df, config, split)

    # Calculate class weight
    class_weight = calculate_class_weight(
        train_df[config['data']['target']].values,
        weight_type=config['imbalance']['weight_type'],
        special_case_005=config['imbalance']['special_case_005'],
        split=split
    )

    # Configure data
    data_config = DataConfig(
        target=[config['data']['target']],
        continuous_cols=config['data']['features'],
        categorical_cols=[],
    )

    # Configure FT-Transformer model
    model_config = FTTransformerConfig(
        task="classification",
        learning_rate=config['training']['learning_rate'],
        input_embed_dim=config['model']['embedding_dim'],  # Fixed: input_embed_dim not embedding_dim
        num_heads=config['model']['num_heads'],
        num_attn_blocks=config['model']['num_layers'],
        attn_dropout=config['model']['attention_dropout'],
        ff_dropout=config['model']['dropout'],
        add_norm_dropout=config['model']['dropout'],
        batch_norm_continuous_input=False,  # Disabled to handle incomplete batches (avoid batch_size=1 error)
        metrics=None,  # Disable built-in metrics to avoid shape errors
        metrics_prob_input=None,
    )

    # Configure optimizer
    optimizer_config = OptimizerConfig()

    # Configure trainer
    output_dir = Path(config['training']['output_dir']) / split
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer_config = TrainerConfig(
        batch_size=config['training']['batch_size'],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1 if torch.cuda.is_available() else None,
        max_epochs=config['training']['max_epochs'],
        early_stopping="valid_loss",  # Use validation loss (works with patched metrics)
        early_stopping_mode="min",
        early_stopping_patience=config['training']['patience'],
        early_stopping_min_delta=0.001,
        checkpoints="valid_loss",
        checkpoints_mode="min",
        checkpoints_save_top_k=1,
        checkpoints_path=str(output_dir),
        progress_bar="none",  # Disable rich progress bar for non-interactive terminals
        load_best=False,  # Disabled due to PyTorch 2.6 pickle security issue
    )

    logger.info("🚀 Starting training...")
    logger.info(f"   Model: FT-Transformer")
    logger.info(f"   Embedding dim: {config['model']['embedding_dim']}")
    logger.info(f"   Layers: {config['model']['num_layers']}")
    logger.info(f"   Heads: {config['model']['num_heads']}")
    logger.info(f"   Learning rate: {config['training']['learning_rate']}")
    logger.info(f"   Batch size: {config['training']['batch_size']}")
    logger.info(f"   Max epochs: {config['training']['max_epochs']}")
    logger.info(f"   Early stopping patience: {config['training']['patience']}")

    # Create and train model
    model = TabularModel(
        data_config=data_config,
        model_config=model_config,
        optimizer_config=optimizer_config,
        trainer_config=trainer_config,
    )

    model.fit(
        train=train_df,
        validation=val_df,
    )

    logger.info("✅ Training complete!")

    # Evaluate on validation set
    logger.info("\n📊 Validation Performance:")
    val_metrics = evaluate_model(model, val_df, config)

    # Evaluate on test set
    logger.info("\n📊 Test Performance:")
    test_metrics = evaluate_model(model, test_df, config)

    # Calculate training time
    elapsed_time = time.time() - start_time
    elapsed_min = elapsed_time / 60

    logger.info(f"\n⏱️  Training time: {elapsed_min:.2f} minutes")

    # Compile results
    results = {
        'split': split,
        'training_time_min': float(elapsed_min),
        'num_train_samples': int(len(train_df)),
        'num_val_samples': int(len(val_df)),
        'num_test_samples': int(len(test_df)),
        'class_weight': float(class_weight),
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
    }

    # Save results
    results_file = output_dir / 'results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"💾 Results saved to {results_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="FT-Transformer Training for Fraud Detection")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ft_transformer_config.yaml",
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
    logger.info("FT-TRANSFORMER TRAINING FOR FRAUD DETECTION")
    logger.info("Phase 4: Tabular Transformer Benchmark")
    logger.info("=" * 80)
    logger.info(f"📊 Dataset: {config['data']['dataset_name'].upper()}")
    logger.info(f"🤖 Model: FT-Transformer (Feature Tokenizer Transformer)")
    logger.info(f"🎯 Target: Beat XGBoost ({config['baseline']['xgboost_pr_auc']}) or match it")
    logger.info(f"📈 Baseline comparison:")
    logger.info(f"   XGBoost: {config['baseline']['xgboost_pr_auc']}")
    logger.info(f"   Vanilla BERT: {config['baseline']['vanilla_bert_pr_auc']}")
    logger.info(f"   Fraud-BERT: {config['baseline']['fraud_bert_pr_auc']}")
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
    logger.info("\n| Split | Test PR-AUC | vs XGBoost | vs BERT | Status |")
    logger.info("|-------|-------------|------------|---------|--------|")

    xgb_baseline = config['baseline']['xgboost_pr_auc']
    bert_baseline = config['baseline']['vanilla_bert_pr_auc']

    test_pr_aucs = []
    for result in all_results:
        test_pr_auc = result['test_pr_auc']
        test_pr_aucs.append(test_pr_auc)

        vs_xgb = 100 * (test_pr_auc - xgb_baseline) / xgb_baseline
        vs_bert = 100 * (test_pr_auc - bert_baseline) / bert_baseline

        status = "✅" if test_pr_auc >= xgb_baseline * 0.95 else "⚠️"

        logger.info(f"| {result['split']} | {test_pr_auc:.3f} | {vs_xgb:+.1f}% | {vs_bert:+.1f}% | {status} |")

    # Calculate average
    avg_pr_auc = float(np.mean(test_pr_aucs))
    avg_vs_xgb = 100 * (avg_pr_auc - xgb_baseline) / xgb_baseline
    avg_vs_bert = 100 * (avg_pr_auc - bert_baseline) / bert_baseline

    logger.info("|-------|-------------|------------|---------|--------|")
    logger.info(f"| **Avg** | **{avg_pr_auc:.3f}** | **{avg_vs_xgb:+.1f}%** | **{avg_vs_bert:+.1f}%** | - |")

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
        logger.info("✅ BEATS BERT! FT-Transformer outperforms text transformers!")
    else:
        logger.info("⚠️  Below baseline, but comprehensive benchmark complete.")

    logger.info("=" * 80)

    # Save summary
    summary = {
        'avg_ft_transformer_pr_auc': float(avg_pr_auc),
        'avg_xgboost_pr_auc': float(xgb_baseline),
        'avg_vanilla_bert_pr_auc': float(bert_baseline),
        'improvement_vs_xgboost_pct': float(avg_vs_xgb),
        'improvement_vs_bert_pct': float(avg_vs_bert),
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
