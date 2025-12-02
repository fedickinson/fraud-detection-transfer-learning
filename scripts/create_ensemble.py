#!/usr/bin/env python3
"""
Ensemble: XGBoost + FT-Transformer
Combines predictions from XGBoost and best FT-Transformer model

Research shows: "Ensemble of deep models and XGBoost performs better
than XGBoost alone" (arXiv)

Usage:
    python scripts/create_ensemble.py \
        --xgboost-results results/xgboost/050/predictions.csv \
        --ft-transformer-results results/ft_transformer_v2/exp_3_X/predictions.csv \
        --output results/ensemble/predictions.csv

Author: Franklin Dickinson
Date: November 28, 2025
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Find optimal classification threshold that maximizes F1 score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])
    return best_threshold, best_f1


def evaluate_ensemble(
    y_true: np.ndarray,
    y_pred_xgb: np.ndarray,
    y_pred_ft: np.ndarray,
    weights: np.ndarray
) -> Dict:
    """
    Evaluate ensemble with different weight combinations.

    Args:
        y_true: True labels
        y_pred_xgb: XGBoost predictions (probabilities)
        y_pred_ft: FT-Transformer predictions (probabilities)
        weights: Array of XGBoost weights to try (FT weight = 1 - xgb_weight)

    Returns:
        Dictionary with best weight and metrics
    """
    best_pr_auc = 0
    best_weight = 0.5
    best_metrics = {}

    logger.info("🔍 Searching for optimal ensemble weights...")
    logger.info(f"   Trying {len(weights)} weight combinations...")

    for xgb_weight in weights:
        ft_weight = 1.0 - xgb_weight

        # Weighted ensemble
        y_ensemble = xgb_weight * y_pred_xgb + ft_weight * y_pred_ft

        # Calculate metrics
        pr_auc = average_precision_score(y_true, y_ensemble)
        roc_auc = roc_auc_score(y_true, y_ensemble)
        optimal_threshold, optimal_f1 = find_optimal_threshold(y_true, y_ensemble)

        # Update best if improved
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_weight = xgb_weight

            y_pred_optimal = (y_ensemble >= optimal_threshold).astype(int)
            precision = precision_score(y_true, y_pred_optimal, zero_division=0)
            recall = recall_score(y_true, y_pred_optimal, zero_division=0)

            best_metrics = {
                'xgb_weight': float(xgb_weight),
                'ft_weight': float(ft_weight),
                'pr_auc': float(pr_auc),
                'roc_auc': float(roc_auc),
                'optimal_threshold': float(optimal_threshold),
                'f1_optimal': float(optimal_f1),
                'precision_optimal': float(precision),
                'recall_optimal': float(recall)
            }

    logger.info(f"✅ Best ensemble weight: XGBoost={best_weight:.2f}, FT-Trans={1-best_weight:.2f}")
    logger.info(f"   Best PR-AUC: {best_pr_auc:.4f}")

    return best_metrics


def load_xgboost_results(results_dir: str, split: str = "050") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load XGBoost predictions from results directory.

    Note: You may need to run XGBoost with --save-predictions flag first
    """
    results_path = Path(results_dir) / split

    # Try to load predictions
    pred_file = results_path / "predictions.csv"
    if not pred_file.exists():
        logger.error(f"XGBoost predictions not found at {pred_file}")
        logger.error("You need to generate predictions first!")
        logger.error("Run: python scripts/train_xgboost.py --splits 050 --save-predictions")
        sys.exit(1)

    df = pd.read_csv(pred_file)
    y_true = df['true_label'].values
    y_pred = df['predicted_probability'].values

    logger.info(f"✅ Loaded XGBoost predictions from {pred_file}")
    logger.info(f"   {len(y_true)} samples")

    return y_true, y_pred


def load_ft_transformer_results(results_dir: str, experiment_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load FT-Transformer predictions from results directory.

    Note: You may need to run inference to generate predictions first
    """
    results_path = Path(results_dir) / experiment_id

    # Try to load predictions
    pred_file = results_path / "test_predictions.csv"
    if not pred_file.exists():
        logger.error(f"FT-Transformer predictions not found at {pred_file}")
        logger.error("You need to generate predictions first!")
        logger.error(f"The training script should have saved them automatically")
        sys.exit(1)

    df = pd.read_csv(pred_file)
    y_true = df['true_label'].values if 'true_label' in df.columns else df['Class'].values
    y_pred = df['predicted_probability'].values if 'predicted_probability' in df.columns else df['1_probability'].values

    logger.info(f"✅ Loaded FT-Transformer predictions from {pred_file}")
    logger.info(f"   {len(y_true)} samples")

    return y_true, y_pred


def main():
    parser = argparse.ArgumentParser(description="Create XGBoost + FT-Transformer Ensemble")
    parser.add_argument(
        "--xgboost-dir",
        type=str,
        default="results/xgboost",
        help="XGBoost results directory"
    )
    parser.add_argument(
        "--ft-transformer-dir",
        type=str,
        default="results/ft_transformer_v2",
        help="FT-Transformer results directory"
    )
    parser.add_argument(
        "--ft-experiment",
        type=str,
        required=True,
        help="FT-Transformer experiment ID (e.g., exp_3_3)"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="050",
        help="Data split to use (default: 050)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/ensemble",
        help="Output directory for ensemble results"
    )
    parser.add_argument(
        "--weight-start",
        type=float,
        default=0.5,
        help="Starting XGBoost weight (default: 0.5)"
    )
    parser.add_argument(
        "--weight-end",
        type=float,
        default=1.0,
        help="Ending XGBoost weight (default: 1.0)"
    )
    parser.add_argument(
        "--weight-step",
        type=float,
        default=0.05,
        help="Weight search step size (default: 0.05)"
    )
    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("ENSEMBLE: XGBoost + FT-Transformer")
    logger.info("=" * 80)
    logger.info(f"XGBoost results: {args.xgboost_dir}")
    logger.info(f"FT-Transformer results: {args.ft_transformer_dir}/{args.ft_experiment}")
    logger.info(f"Data split: {args.split}")
    logger.info("=" * 80)

    # Load predictions
    logger.info("\n📂 Loading predictions...")
    y_true_xgb, y_pred_xgb = load_xgboost_results(args.xgboost_dir, args.split)
    y_true_ft, y_pred_ft = load_ft_transformer_results(args.ft_transformer_dir, args.ft_experiment)

    # Verify they match
    if len(y_true_xgb) != len(y_true_ft):
        logger.error(f"ERROR: Prediction lengths don't match!")
        logger.error(f"XGBoost: {len(y_true_xgb)}, FT-Transformer: {len(y_true_ft)}")
        sys.exit(1)

    if not np.array_equal(y_true_xgb, y_true_ft):
        logger.error(f"ERROR: True labels don't match between models!")
        sys.exit(1)

    y_true = y_true_xgb

    # Individual model performance
    logger.info("\n📊 Individual Model Performance:")
    xgb_pr_auc = average_precision_score(y_true, y_pred_xgb)
    ft_pr_auc = average_precision_score(y_true, y_pred_ft)
    logger.info(f"   XGBoost PR-AUC:        {xgb_pr_auc:.4f}")
    logger.info(f"   FT-Transformer PR-AUC: {ft_pr_auc:.4f}")

    # Search for best ensemble weights
    weights = np.arange(args.weight_start, args.weight_end + args.weight_step, args.weight_step)
    best_metrics = evaluate_ensemble(y_true, y_pred_xgb, y_pred_ft, weights)

    # Display results
    logger.info("\n" + "=" * 80)
    logger.info("ENSEMBLE RESULTS")
    logger.info("=" * 80)
    logger.info(f"Optimal weights:")
    logger.info(f"   XGBoost:        {best_metrics['xgb_weight']:.2f}")
    logger.info(f"   FT-Transformer: {best_metrics['ft_weight']:.2f}")
    logger.info(f"\nEnsemble Performance:")
    logger.info(f"   PR-AUC:     {best_metrics['pr_auc']:.4f}")
    logger.info(f"   ROC-AUC:    {best_metrics['roc_auc']:.4f}")
    logger.info(f"   F1 (optimal): {best_metrics['f1_optimal']:.4f}")
    logger.info(f"   Optimal threshold: {best_metrics['optimal_threshold']:.4f}")

    # Improvement analysis
    logger.info("\n📈 Improvement Analysis:")
    improvement_vs_xgb = 100 * (best_metrics['pr_auc'] - xgb_pr_auc) / xgb_pr_auc
    improvement_vs_ft = 100 * (best_metrics['pr_auc'] - ft_pr_auc) / ft_pr_auc

    logger.info(f"   vs XGBoost alone:        {improvement_vs_xgb:+.2f}%")
    logger.info(f"   vs FT-Transformer alone: {improvement_vs_ft:+.2f}%")

    if best_metrics['pr_auc'] > xgb_pr_auc:
        logger.info(f"\n✅ SUCCESS! Ensemble beats XGBoost by {improvement_vs_xgb:.2f}%")
    elif best_metrics['pr_auc'] > xgb_pr_auc * 0.995:
        logger.info(f"\n✅ COMPETITIVE! Ensemble within 0.5% of XGBoost")
    else:
        logger.info(f"\n⚠️  XGBoost alone is still better (ensemble at {best_metrics['xgb_weight']:.0%} XGBoost)")
        logger.info(f"   This suggests FT-Transformer didn't learn complementary patterns")

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        'ensemble_metrics': best_metrics,
        'individual_metrics': {
            'xgboost_pr_auc': float(xgb_pr_auc),
            'ft_transformer_pr_auc': float(ft_pr_auc)
        },
        'improvement': {
            'vs_xgboost_pct': float(improvement_vs_xgb),
            'vs_ft_transformer_pct': float(improvement_vs_ft)
        },
        'config': {
            'xgboost_dir': args.xgboost_dir,
            'ft_transformer_experiment': args.ft_experiment,
            'split': args.split
        }
    }

    results_file = output_dir / 'ensemble_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n💾 Results saved to {results_file}")
    logger.info("=" * 80)

    # Create ensemble predictions with best weight
    logger.info("\n📝 Creating ensemble predictions with best weight...")
    y_ensemble = best_metrics['xgb_weight'] * y_pred_xgb + best_metrics['ft_weight'] * y_pred_ft

    ensemble_df = pd.DataFrame({
        'true_label': y_true,
        'xgboost_probability': y_pred_xgb,
        'ft_transformer_probability': y_pred_ft,
        'ensemble_probability': y_ensemble,
        'ensemble_prediction': (y_ensemble >= best_metrics['optimal_threshold']).astype(int)
    })

    predictions_file = output_dir / 'ensemble_predictions.csv'
    ensemble_df.to_csv(predictions_file, index=False)
    logger.info(f"💾 Predictions saved to {predictions_file}")

    logger.info("\n✅ Ensemble creation complete! 🎉")


if __name__ == "__main__":
    main()
