"""
XGBoost Configuration and Hyperparameters

This module contains all XGBoost-specific configuration, hyperparameters,
evaluation metrics, and grid search parameters for fraud detection experiments.
"""

from pathlib import Path
import json
from typing import Dict, Any, List
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
import numpy as np
import pandas as pd

# Import data configuration
from scripts.data_config import (
    PROJECT_ROOT,
    RANDOM_SEED,
    EUROPEAN_TEST,
    EUROPEAN_SPLITS,
    EXPECTED_SPLIT_SIZES,
)

# ============================================================================
# Output Directories
# ============================================================================
MODELS_DIR = PROJECT_ROOT / "models" / "xgboost"
RESULTS_DIR = PROJECT_ROOT / "results" / "xgboost_baseline"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Baseline Hyperparameters
# ============================================================================

def get_baseline_params(scale_pos_weight: float = None) -> Dict[str, Any]:
    """
    Get baseline XGBoost hyperparameters for fraud detection.
    
    Args:
        scale_pos_weight: Class imbalance weight. If None, will need to be
                         calculated from data.
    
    Returns:
        Dictionary of XGBoost hyperparameters
    """
    params = {
        'objective': 'binary:logistic',
        'eval_metric': ['auc', 'aucpr'],
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': RANDOM_SEED,
        'tree_method': 'hist',  # Fast histogram-based method
    }
    
    if scale_pos_weight is not None:
        params['scale_pos_weight'] = scale_pos_weight
    
    return params


# ============================================================================
# Hyperparameter Grid Search Configurations
# ============================================================================

def get_grid_search_rounds() -> List[Dict[str, List[Any]]]:
    """
    Get hyperparameter grid search configurations for 3-round optimization.
    
    Returns:
        List of 3 dictionaries, each containing parameter grids for one round
    """
    # Round 1: Tree Structure
    round_1 = {
        'max_depth': [3, 6, 9, 12],
        'min_child_weight': [1, 5, 10],
        'gamma': [0, 0.1, 0.2],
    }
    
    # Round 2: Learning Parameters
    round_2 = {
        'learning_rate': [0.01, 0.05, 0.1, 0.3],
        'n_estimators': [50, 100, 200, 300],
    }
    
    # Round 3: Regularization
    round_3 = {
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'reg_alpha': [0, 0.1, 1],
        'reg_lambda': [0, 0.1, 1],
    }
    
    return [round_1, round_2, round_3]


# ============================================================================
# Training Configuration
# ============================================================================

EARLY_STOPPING_ROUNDS = 10
N_CV_FOLDS = 5
CV_SCORING = 'average_precision'  # PR-AUC for cross-validation

# ============================================================================
# Evaluation Metrics Configuration
# ============================================================================

PRIMARY_METRIC = 'pr_auc'  # Primary metric for model comparison
SECONDARY_METRICS = ['roc_auc', 'f1_score', 'precision', 'recall']


def calculate_scale_pos_weight(y: pd.Series) -> float:
    """
    Calculate scale_pos_weight for class imbalance handling.
    
    Formula: scale_pos_weight = negative_samples / positive_samples
    
    Args:
        y: Target labels (0 = legitimate, 1 = fraud)
    
    Returns:
        Scale weight for positive class
    """
    negative_count = (y == 0).sum()
    positive_count = (y == 1).sum()
    
    if positive_count == 0:
        raise ValueError("No positive samples found in target")
    
    return negative_count / positive_count


def compute_metrics(y_true: np.ndarray, y_pred_proba: np.ndarray, 
                   threshold: float = None) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        y_true: True binary labels
        y_pred_proba: Predicted probabilities
        threshold: Classification threshold. If None, optimal threshold
                   is found using F1 score.
    
    Returns:
        Dictionary of metric names and values
    """
    # Find optimal threshold if not provided
    if threshold is None:
        precision_vals, recall_vals, thresholds = precision_recall_curve(
            y_true, y_pred_proba
        )
        f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        threshold = thresholds[optimal_idx]
    
    # Binary predictions
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Compute metrics
    metrics = {
        'pr_auc': average_precision_score(y_true, y_pred_proba),
        'roc_auc': roc_auc_score(y_true, y_pred_proba),
        'f1_score': f1_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'threshold': float(threshold),
    }
    
    # Confusion matrix components
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        metrics['false_positive_rate'] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        metrics['false_negative_rate'] = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    
    return metrics


def get_curves(y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute precision-recall and ROC curves.
    
    Args:
        y_true: True binary labels
        y_pred_proba: Predicted probabilities
    
    Returns:
        Dictionary with 'precision', 'recall', 'fpr', 'tpr', 'thresholds'
    """
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
    
    return {
        'precision': precision,
        'recall': recall,
        'pr_thresholds': pr_thresholds,
        'fpr': fpr,
        'tpr': tpr,
        'roc_thresholds': roc_thresholds,
    }


# ============================================================================
# Model Save/Load Utilities
# ============================================================================

def save_model(model: xgb.XGBClassifier, split_name: str, 
              hyperparameters: Dict[str, Any] = None) -> Path:
    """
    Save trained XGBoost model to disk.
    
    Args:
        model: Trained XGBoost classifier
        split_name: Name of the data split (e.g., '005', '100')
        hyperparameters: Dictionary of hyperparameters used (optional)
    
    Returns:
        Path to saved model file
    """
    model_path = MODELS_DIR / f"xgb_baseline_{split_name}.pkl"
    
    import joblib
    joblib.dump(model, model_path)
    
    # Save hyperparameters separately if provided
    if hyperparameters is not None:
        params_path = MODELS_DIR / f"xgb_baseline_{split_name}_params.json"
        with open(params_path, 'w') as f:
            json.dump(hyperparameters, f, indent=2)
    
    return model_path


def load_model(split_name: str) -> xgb.XGBClassifier:
    """
    Load trained XGBoost model from disk.
    
    Args:
        split_name: Name of the data split (e.g., '005', '100')
    
    Returns:
        Loaded XGBoost classifier
    """
    model_path = MODELS_DIR / f"xgb_baseline_{split_name}.pkl"
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    import joblib
    return joblib.load(model_path)


def save_metrics(metrics: Dict[str, Any], split_name: str, 
                metadata: Dict[str, Any] = None) -> Path:
    """
    Save evaluation metrics to JSON file.
    
    Args:
        metrics: Dictionary of metric values
        split_name: Name of the data split
        metadata: Additional metadata (hyperparameters, training time, etc.)
    
    Returns:
        Path to saved metrics file
    """
    results = {
        'split': split_name,
        'metrics': metrics,
    }
    
    if metadata:
        results['metadata'] = metadata
    
    metrics_path = RESULTS_DIR / f"metrics_{split_name}.json"
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    return metrics_path


def load_metrics(split_name: str) -> Dict[str, Any]:
    """
    Load evaluation metrics from JSON file.
    
    Args:
        split_name: Name of the data split
    
    Returns:
        Dictionary containing metrics and metadata
    """
    metrics_path = RESULTS_DIR / f"metrics_{split_name}.json"
    
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics not found: {metrics_path}")
    
    with open(metrics_path, 'r') as f:
        return json.load(f)


def save_predictions(y_pred_proba: np.ndarray, split_name: str, 
                    test_indices: np.ndarray = None) -> Path:
    """
    Save model predictions to CSV file.
    
    Args:
        y_pred_proba: Predicted probabilities
        split_name: Name of the data split
        test_indices: Optional indices for test samples
    
    Returns:
        Path to saved predictions file
    """
    predictions_path = RESULTS_DIR / f"predictions_{split_name}.csv"
    
    df = pd.DataFrame({
        'predicted_probability': y_pred_proba,
    })
    
    if test_indices is not None:
        df['index'] = test_indices
        df = df[['index', 'predicted_probability']]
    
    df.to_csv(predictions_path, index=False)
    return predictions_path


# ============================================================================
# Summary and Aggregation
# ============================================================================

def create_summary_json() -> Path:
    """
    Create a summary JSON file with metrics from all splits.
    
    Returns:
        Path to summary file
    """
    summary = {
        'splits': {},
        'best_split': None,
        'best_pr_auc': 0.0,
    }
    
    for split_name in ['005', '010', '025', '050', '100']:
        try:
            metrics_data = load_metrics(split_name)
            summary['splits'][split_name] = metrics_data
            
            pr_auc = metrics_data['metrics'].get('pr_auc', 0.0)
            if pr_auc > summary['best_pr_auc']:
                summary['best_pr_auc'] = pr_auc
                summary['best_split'] = split_name
        except FileNotFoundError:
            continue
    
    summary_path = RESULTS_DIR / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    return summary_path

