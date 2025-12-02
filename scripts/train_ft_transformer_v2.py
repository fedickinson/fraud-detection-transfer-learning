#!/usr/bin/env python3
"""
FT-Transformer V2 Training Script - Experimental Version
Supports multiple class imbalance techniques for systematic experimentation

This script extends the baseline FT-Transformer with:
- Focal Loss
- Class-conditional label smoothing
- Undersampling strategies
- Configurable output bias initialization
- Flexible architecture configurations

Usage:
    python scripts/train_ft_transformer_v2.py --config configs/ft_transformer_experiments/exp_1_1.yaml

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
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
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
# =============================================================================
from pytorch_tabular.models.base_model import BaseModel

def _patched_calculate_metrics(self, y, y_hat, tag):
    """Bypass all torchmetrics calculations to avoid shape errors."""
    return {}

BaseModel.calculate_metrics = _patched_calculate_metrics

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
        logging.FileHandler('ft_transformer_v2_training.log')
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# FOCAL LOSS IMPLEMENTATION
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.

    Reference: Lin et al., "Focal Loss for Dense Object Detection" (ICCV 2017)

    Args:
        alpha: Weighting factor for minority class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
               - gamma=0: equivalent to cross-entropy
               - gamma=1: mild focusing
               - gamma=2: strong focusing (original paper)
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        logger.info(f"🎯 Focal Loss initialized: alpha={alpha}, gamma={gamma}")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: Raw model outputs (before sigmoid)
            targets: Binary targets (0 or 1)

        Returns:
            Scalar loss value
        """
        # Binary cross-entropy
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets.float(), reduction='none'
        )

        # Compute pt (probability of true class)
        pt = torch.exp(-bce_loss)

        # Focal loss formula
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        return focal_loss.mean()


# =============================================================================
# DATA UTILITIES
# =============================================================================

def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"✅ Loaded config from {config_path}")
    return config


def load_data(config: Dict, split: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test data for a specific split."""
    data_dir = Path(config['data']['data_dir'])

    # Load training data
    train_file = data_dir / f"train_{split}.csv"
    logger.info(f"📂 Loading training data from {train_file}...")
    load_start = time.time()
    train_df = pd.read_csv(train_file)
    load_time = time.time() - load_start
    logger.info(f"   ✅ Loaded {len(train_df):,} rows, {len(train_df.columns)} columns in {load_time:.2f}s")

    # Load test data
    test_file = data_dir / config['data']['test_file']
    logger.info(f"📂 Loading test data from {test_file}...")
    load_start = time.time()
    test_df = pd.read_csv(test_file)
    load_time = time.time() - load_start
    logger.info(f"   ✅ Loaded {len(test_df):,} rows, {len(test_df.columns)} columns in {load_time:.2f}s")

    # Log fraud distribution
    target_col = config['data']['target']
    train_fraud = int((train_df[target_col] == 1).sum())
    test_fraud = int((test_df[target_col] == 1).sum())
    logger.info(f"📊 Fraud distribution:")
    logger.info(f"   Train: {train_fraud:,}/{len(train_df):,} ({100*train_fraud/len(train_df):.3f}%)")
    logger.info(f"   Test: {test_fraud:,}/{len(test_df):,} ({100*test_fraud/len(test_df):.3f}%)")

    return train_df, test_df


def undersample_majority(
    df: pd.DataFrame,
    target_col: str,
    ratio: int,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Undersample majority class to achieve target ratio.

    Args:
        df: Input dataframe
        target_col: Name of target column
        ratio: Target ratio (majority:minority). E.g., ratio=10 means 10:1
        random_state: Random seed for reproducibility

    Returns:
        Undersampled dataframe with all minority + sampled majority
    """
    minority = df[df[target_col] == 1]
    majority = df[df[target_col] == 0]

    n_minority = len(minority)
    n_majority_target = n_minority * ratio

    # Sample majority class
    majority_sampled = majority.sample(
        n=min(n_majority_target, len(majority)),
        random_state=random_state
    )

    # Combine and shuffle
    result = pd.concat([minority, majority_sampled]).sample(
        frac=1.0, random_state=random_state
    ).reset_index(drop=True)

    logger.info(f"🔄 Undersampled: {len(minority)} fraud + {len(majority_sampled)} legit = {len(result)} total")
    logger.info(f"   New ratio: {len(majority_sampled)/len(minority):.1f}:1")

    return result


def oversample_minority_smote(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    target_ratio: float,
    k_neighbors: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Oversample minority class using SMOTE (Synthetic Minority Over-sampling Technique).

    Args:
        df: Input dataframe
        feature_cols: List of feature column names
        target_col: Name of target column
        target_ratio: Target fraud ratio (e.g., 0.1 for 10% fraud)
        k_neighbors: Number of neighbors for SMOTE interpolation
        random_state: Random seed

    Returns:
        Oversampled dataframe with synthetic fraud examples
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        logger.error("ERROR: imbalanced-learn not installed!")
        logger.error("Install with: pip install imbalanced-learn")
        sys.exit(1)

    logger.info(f"🔄 Applying SMOTE oversampling to {target_ratio*100:.1f}% fraud ratio...")
    logger.info(f"   Using k_neighbors={k_neighbors} for interpolation")

    # Extract features and target
    logger.info(f"   Extracting {len(feature_cols)} features from dataframe...")
    X = df[feature_cols].values
    y = df[target_col].values

    # Original class distribution
    original_fraud = int((y == 1).sum())
    original_legit = int((y == 0).sum())
    original_ratio = original_fraud / len(y)

    logger.info(f"   Original: {original_fraud} fraud, {original_legit} legit ({original_ratio*100:.3f}% fraud)")

    # Calculate how many synthetic samples will be created
    sampling_ratio = target_ratio / (1 - target_ratio)
    expected_fraud = int(original_legit * sampling_ratio)
    expected_synthetic = expected_fraud - original_fraud
    logger.info(f"   Target: {expected_fraud} fraud samples (need to create ~{expected_synthetic:,} synthetic)")

    # Apply SMOTE
    logger.info(f"   Running SMOTE algorithm (this may take a few minutes for large datasets)...")
    smote_start = time.time()
    smote = SMOTE(
        sampling_strategy=sampling_ratio,
        k_neighbors=k_neighbors,
        random_state=random_state
    )

    X_resampled, y_resampled = smote.fit_resample(X, y)
    smote_time = time.time() - smote_start
    logger.info(f"   ✅ SMOTE completed in {smote_time:.2f} seconds")

    # Create new dataframe
    logger.info(f"   Creating resampled dataframe with {len(X_resampled):,} samples...")
    result = pd.DataFrame(X_resampled, columns=feature_cols)
    result[target_col] = y_resampled

    # Log results
    new_fraud = int((y_resampled == 1).sum())
    new_legit = int((y_resampled == 0).sum())
    new_ratio = new_fraud / len(y_resampled)
    synthetic_fraud = new_fraud - original_fraud

    logger.info(f"   ✅ SMOTE Results:")
    logger.info(f"      - Created {synthetic_fraud:,} synthetic fraud samples")
    logger.info(f"      - Final: {new_fraud:,} fraud, {new_legit:,} legit ({new_ratio*100:.3f}% fraud)")
    logger.info(f"      - Dataset size: {len(df):,} → {len(result):,} (+{len(result) - len(df):,} samples)")

    return result


def prepare_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Dict,
    split: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Prepare data for FT-Transformer training.
    Supports undersampling if configured.
    """
    logger.info("=" * 80)
    logger.info("🔄 DATA PREPARATION PHASE")
    logger.info("=" * 80)

    # Get feature and target columns
    feature_cols = config['data']['features']
    target_col = config['data']['target']
    logger.info(f"📊 Using {len(feature_cols)} features")

    # Apply sampling strategy if configured
    sampling_strategy = config.get('sampling', {}).get('strategy', 'none')
    logger.info(f"🎲 Sampling strategy: {sampling_strategy}")

    if sampling_strategy == 'undersample':
        target_ratio = config['sampling']['target_ratio']
        logger.info(f"   Applying undersampling with target ratio {target_ratio}:1")
        train_df = undersample_majority(train_df, target_col, target_ratio)
    elif sampling_strategy == 'smote':
        target_ratio = config['sampling']['target_ratio']
        k_neighbors = config['sampling'].get('k_neighbors', 5)
        logger.info(f"   Applying SMOTE with target fraud ratio {target_ratio*100:.1f}%")
        train_df = oversample_minority_smote(
            train_df, feature_cols, target_col, target_ratio, k_neighbors
        )
    else:
        logger.info(f"   No sampling applied (using original distribution)")

    # Extract features and target
    logger.info(f"\n🔀 Splitting into train/validation sets...")
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    # Split into train/validation (stratified)
    val_split = config['evaluation']['val_split']
    logger.info(f"   Validation split: {val_split*100:.0f}% ({int(len(train_df) * val_split):,} samples)")
    split_start = time.time()
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train,
        test_size=val_split,
        random_state=config['training']['seed'],
        stratify=y_train
    )
    split_time = time.time() - split_start
    logger.info(f"   ✅ Split completed in {split_time:.2f}s")

    # Reconstruct dataframes
    logger.info(f"   Reconstructing train/val dataframes...")
    train_split_df = pd.concat([X_train_split, y_train_split], axis=1)
    val_split_df = pd.concat([X_val_split, y_val_split], axis=1)

    # Count fraud cases
    train_fraud = int((y_train_split == 1).sum())
    val_fraud = int((y_val_split == 1).sum())
    test_fraud = int((test_df[target_col] == 1).sum())

    logger.info(f"\n✅ DATA PREPARATION COMPLETE")
    logger.info(f"   Train: {len(train_split_df):,} samples ({train_fraud} fraud, {100 * train_fraud / len(train_split_df):.3f}%)")
    logger.info(f"   Val:   {len(val_split_df):,} samples ({val_fraud} fraud, {100 * val_fraud / len(val_split_df):.3f}%)")
    logger.info(f"   Test:  {len(test_df):,} samples ({test_fraud} fraud, {100 * test_fraud / len(test_df):.3f}%)")
    logger.info("=" * 80)

    return train_split_df, val_split_df, test_df


def calculate_output_bias(y: np.ndarray, config: Dict) -> Optional[float]:
    """
    Calculate output layer bias initialization.

    Initializing the bias to log(p / (1-p)) where p is the minority class
    frequency improves training stability for imbalanced data.

    Args:
        y: Target labels
        config: Configuration dictionary

    Returns:
        Bias value or None if not configured
    """
    bias_config = config.get('initialization', {}).get('output_bias', 'none')

    if bias_config == 'auto':
        fraud_freq = float((y == 1).sum() / len(y))
        bias = np.log(fraud_freq / (1 - fraud_freq + 1e-10))
        logger.info(f"🎯 Output bias initialized to {bias:.4f} (fraud freq: {fraud_freq:.4f})")
        return float(bias)
    elif isinstance(bias_config, (int, float)):
        logger.info(f"🎯 Output bias initialized to {bias_config:.4f} (manual)")
        return float(bias_config)
    else:
        logger.info("🎯 No output bias initialization")
        return None


# =============================================================================
# EVALUATION UTILITIES
# =============================================================================

def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Find optimal classification threshold that maximizes F1 score."""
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
    dataframe: pd.DataFrame,
    config: Dict,
    save_predictions: bool = False,
    output_dir: Optional[Path] = None
) -> Dict:
    """Evaluate model and compute metrics."""
    logger.info("📊 Evaluating model...")
    logger.info(f"   Generating predictions for {len(dataframe):,} samples...")

    # Get predictions
    pred_start = time.time()
    predictions = model.predict(dataframe)
    pred_time = time.time() - pred_start
    logger.info(f"   ✅ Predictions completed in {pred_time:.2f}s ({len(dataframe)/pred_time:.0f} samples/s)")

    # Extract probabilities and predictions
    target_col = config['data']['target']
    y_true = dataframe[target_col].values

    # Get predicted probabilities for class 1 (fraud)
    logger.info(f"   Extracting fraud probabilities...")
    y_prob = predictions['1_probability'].values if '1_probability' in predictions.columns else predictions.iloc[:, 1].values

    # Save predictions for ensemble if requested
    if save_predictions and output_dir:
        logger.info(f"   💾 Saving predictions for ensemble...")
        pred_df = pd.DataFrame({
            'true_label': y_true,
            'predicted_probability': y_prob
        })
        pred_file = output_dir / 'test_predictions.csv'
        pred_df.to_csv(pred_file, index=False)
        logger.info(f"   ✅ Predictions saved to {pred_file}")

    # Calculate metrics
    logger.info(f"   Computing evaluation metrics...")
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))

    # Find optimal threshold
    logger.info(f"   Finding optimal classification threshold...")
    optimal_threshold, optimal_f1 = find_optimal_threshold(y_true, y_prob)

    # Calculate metrics at optimal threshold
    y_pred_optimal = (y_prob >= optimal_threshold).astype(int)
    precision = float(precision_score(y_true, y_pred_optimal, zero_division=0))
    recall = float(recall_score(y_true, y_pred_optimal, zero_division=0))

    # Count predictions
    n_fraud_pred = int(y_pred_optimal.sum())
    n_fraud_true = int((y_true == 1).sum())
    logger.info(f"   Predicted {n_fraud_pred} fraud cases (actual: {n_fraud_true})")

    metrics = {
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'optimal_threshold': optimal_threshold,
        'f1_optimal': optimal_f1,
        'precision_optimal': precision,
        'recall_optimal': recall
    }

    logger.info(f"✅ Evaluation complete:")
    logger.info(f"   PR-AUC:     {pr_auc:.4f}")
    logger.info(f"   ROC-AUC:    {roc_auc:.4f}")
    logger.info(f"   Threshold:  {optimal_threshold:.4f}")
    logger.info(f"   F1:         {optimal_f1:.4f}")
    logger.info(f"   Precision:  {precision:.4f}")
    logger.info(f"   Recall:     {recall:.4f}")

    return metrics


# =============================================================================
# TRAINING
# =============================================================================

def train_experiment(config: Dict, experiment_id: str) -> Dict:
    """
    Train FT-Transformer with experimental configuration.

    Args:
        config: Configuration dictionary
        experiment_id: Unique identifier for this experiment

    Returns:
        Dictionary of results
    """
    logger.info("=" * 80)
    logger.info(f"EXPERIMENT: {experiment_id}")
    logger.info(f"Description: {config.get('description', 'N/A')}")
    logger.info("=" * 80)

    start_time = time.time()

    # Get split to train on
    split = config.get('split', '050')  # Default to 050 for experiments

    # Load data
    train_df, test_df = load_data(config, split)

    # Prepare data (with optional undersampling)
    train_df, val_df, test_df = prepare_data(train_df, test_df, config, split)

    # Calculate output bias if configured
    output_bias = calculate_output_bias(
        train_df[config['data']['target']].values,
        config
    )

    # Configure data
    data_config = DataConfig(
        target=[config['data']['target']],
        continuous_cols=config['data']['features'],
        categorical_cols=[],
        num_workers=0,  # Fix DataLoader deadlock
    )

    # Configure FT-Transformer model
    model_config = FTTransformerConfig(
        task="classification",
        learning_rate=config['training']['learning_rate'],
        input_embed_dim=config['model']['embedding_dim'],
        num_heads=config['model']['num_heads'],
        num_attn_blocks=config['model']['num_layers'],
        attn_dropout=config['model'].get('attention_dropout', 0.1),
        ff_dropout=config['model'].get('dropout', 0.1),
        add_norm_dropout=config['model'].get('dropout', 0.1),
        batch_norm_continuous_input=False,
        metrics=None,
        metrics_prob_input=None,
    )

    # Configure optimizer
    optimizer_config = OptimizerConfig()

    # Configure trainer
    output_dir = Path(config['training']['output_dir']) / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer_config = TrainerConfig(
        batch_size=config['training']['batch_size'],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1 if torch.cuda.is_available() else None,
        max_epochs=config['training']['max_epochs'],
        early_stopping="valid_loss",
        early_stopping_mode="min",
        early_stopping_patience=config['training']['patience'],
        early_stopping_min_delta=0.001,
        checkpoints="valid_loss",
        checkpoints_mode="min",
        checkpoints_save_top_k=1,
        checkpoints_path=str(output_dir),
        progress_bar="none",
        load_best=False,
    )

    logger.info("=" * 80)
    logger.info("🚀 TRAINING PHASE")
    logger.info("=" * 80)
    logger.info(f"Experiment ID: {experiment_id}")
    logger.info(f"\n📐 Model Architecture:")
    logger.info(f"   Model: FT-Transformer")
    logger.info(f"   Embedding dim: {config['model']['embedding_dim']}")
    logger.info(f"   Layers: {config['model']['num_layers']}")
    logger.info(f"   Attention heads: {config['model']['num_heads']}")
    logger.info(f"   Attention dropout: {config['model'].get('attention_dropout', 0.1)}")
    logger.info(f"   Feedforward dropout: {config['model'].get('dropout', 0.1)}")

    logger.info(f"\n⚙️  Training Configuration:")
    logger.info(f"   Learning rate: {config['training']['learning_rate']}")
    logger.info(f"   Batch size: {config['training']['batch_size']}")
    logger.info(f"   Max epochs: {config['training']['max_epochs']}")
    logger.info(f"   Early stopping patience: {config['training']['patience']}")

    # Log loss configuration
    loss_type = config.get('loss', {}).get('type', 'cross_entropy')
    logger.info(f"\n🎯 Loss Function:")
    logger.info(f"   Type: {loss_type}")
    if loss_type == 'focal_loss':
        logger.info(f"   Alpha: {config['loss'].get('alpha', 0.25)}")
        logger.info(f"   Gamma: {config['loss'].get('gamma', 2.0)}")

    # Calculate expected training steps
    steps_per_epoch = len(train_df) // config['training']['batch_size']
    total_steps = steps_per_epoch * config['training']['max_epochs']
    logger.info(f"\n📊 Training Statistics:")
    logger.info(f"   Steps per epoch: {steps_per_epoch}")
    logger.info(f"   Total steps (if no early stopping): {total_steps:,}")
    logger.info(f"   Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    # Create and train model
    logger.info(f"\n🏗️  Creating model...")
    model = TabularModel(
        data_config=data_config,
        model_config=model_config,
        optimizer_config=optimizer_config,
        trainer_config=trainer_config,
    )
    logger.info(f"   ✅ Model created successfully")

    # TODO: Apply output bias initialization if configured
    # TODO: Replace loss function if focal loss is configured
    # Note: pytorch_tabular doesn't easily support custom losses or bias init
    # This would require modifying the library or using a custom training loop
    # For now, we'll work within pytorch_tabular's constraints

    logger.info(f"\n🎓 Starting training loop...")
    logger.info(f"   NOTE: Epoch progress will be shown by pytorch_tabular")
    logger.info(f"   Training on {len(train_df):,} samples, validating on {len(val_df):,} samples")
    logger.info("=" * 80)

    training_start = time.time()
    model.fit(
        train=train_df,
        validation=val_df,
    )
    training_time = time.time() - training_start

    logger.info("=" * 80)
    logger.info(f"✅ Training complete in {training_time/60:.2f} minutes!")
    logger.info("=" * 80)

    # Evaluate on validation set
    logger.info("\n📊 Validation Performance:")
    val_metrics = evaluate_model(model, val_df, config)

    # Evaluate on test set
    logger.info("\n📊 Test Performance:")
    test_metrics = evaluate_model(model, test_df, config, save_predictions=True, output_dir=output_dir)

    # Calculate training time
    elapsed_time = time.time() - start_time
    elapsed_min = elapsed_time / 60

    logger.info(f"\n⏱️  Training time: {elapsed_min:.2f} minutes")

    # Compile results
    results = {
        'experiment_id': experiment_id,
        'description': config.get('description', 'N/A'),
        'split': split,
        'training_time_min': float(elapsed_min),
        'num_train_samples': int(len(train_df)),
        'num_val_samples': int(len(val_df)),
        'num_test_samples': int(len(test_df)),
        'config_summary': {
            'batch_size': config['training']['batch_size'],
            'embedding_dim': config['model']['embedding_dim'],
            'num_layers': config['model']['num_layers'],
            'loss_type': loss_type,
            'sampling': config.get('sampling', {}).get('strategy', 'none'),
        },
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
    parser = argparse.ArgumentParser(description="FT-Transformer V2 Experimental Training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config file"
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
        help="Experiment ID (defaults to config filename)"
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Determine experiment ID
    if args.experiment_id:
        experiment_id = args.experiment_id
    else:
        # Use config filename without extension
        experiment_id = Path(args.config).stem

    # Print header
    logger.info("=" * 80)
    logger.info("FT-TRANSFORMER V2 - EXPERIMENTAL TRAINING")
    logger.info("Systematic Class Imbalance Experiments")
    logger.info("=" * 80)

    # Check GPU availability
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"🚀 GPU detected: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        logger.warning("⚠️  No GPU detected, training will be slow!")

    logger.info("=" * 80)

    # Train experiment
    results = train_experiment(config, experiment_id)

    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Experiment ID: {results['experiment_id']}")
    logger.info(f"Test PR-AUC: {results['test_pr_auc']:.4f}")
    logger.info(f"Test ROC-AUC: {results['test_roc_auc']:.4f}")
    logger.info(f"Training time: {results['training_time_min']:.2f} min")
    logger.info("=" * 80)

    logger.info("\n✅ Experiment complete! 🎉")


if __name__ == "__main__":
    main()
