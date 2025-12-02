"""
Hyperparameter Tuning for XGBoost Models

Command-line script for hyperparameter optimization of XGBoost models on European
dataset splits. Uses RandomizedSearchCV to find optimal parameters for each data regime.
"""

import argparse
import time
import json
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, average_precision_score
import warnings
warnings.filterwarnings('ignore')

# Import configurations
from scripts.data_config import (
    EUROPEAN_TEST,
    EUROPEAN_SPLITS,
    RANDOM_SEED,
)
from scripts.xgboost_config import (
    calculate_scale_pos_weight,
    compute_metrics,
    save_predictions,
    MODELS_DIR,
    PRIMARY_METRIC,
)
from scripts.train_xgboost import (
    load_data,
    create_evaluation_plots,
)

# Tuned models and results directory
TUNED_MODELS_DIR = MODELS_DIR.parent / "xgboost_tuned"
TUNED_RESULTS_DIR = MODELS_DIR.parent.parent / "results" / "xgboost_tuned"
TUNED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
TUNED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_param_distributions(search_strategy='moderate'):
    """
    Get parameter distributions for randomized search.
    
    Args:
        search_strategy: 'quick', 'moderate', or 'deep'
    
    Returns:
        Dictionary of parameter distributions
    """
    if search_strategy == 'quick':
        # Faster search with fewer options
        param_dist = {
            'max_depth': [3, 6, 9],
            'learning_rate': [0.05, 0.1, 0.2],
            'n_estimators': [50, 100, 200],
            'min_child_weight': [1, 5],
            'gamma': [0, 0.1],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.9],
            'reg_alpha': [0, 0.1],
            'reg_lambda': [0, 0.1, 1],
        }
    elif search_strategy == 'moderate':
        # Balanced search
        param_dist = {
            'max_depth': [3, 6, 9, 12],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'n_estimators': [50, 100, 200, 300],
            'min_child_weight': [1, 5, 10],
            'gamma': [0, 0.1, 0.2, 0.3],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 0.5, 1],
            'reg_lambda': [0, 0.1, 0.5, 1, 2],
        }
    else:  # deep
        # Comprehensive search with more granularity
        param_dist = {
            'max_depth': [3, 4, 5, 6, 7, 8, 9, 10, 12],
            'learning_rate': [0.001, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3],
            'n_estimators': [50, 100, 150, 200, 300, 400, 500],
            'min_child_weight': [1, 3, 5, 7, 10, 15],
            'gamma': [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5],
            'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.01, 0.1, 0.5, 1, 2],
            'reg_lambda': [0, 0.01, 0.1, 0.5, 1, 2, 5],
        }
    
    return param_dist


def tune_hyperparameters(X_train, y_train, scale_pos_weight, 
                        search_strategy='moderate', n_iter=50, cv_folds=3):
    """
    Perform randomized search for optimal hyperparameters.
    
    Args:
        X_train: Training features
        y_train: Training labels
        scale_pos_weight: Class imbalance weight
        search_strategy: 'quick', 'moderate', or 'deep'
        n_iter: Number of random samples to try
        cv_folds: Number of cross-validation folds
    
    Returns:
        Tuple of (best_estimator, best_params, cv_results)
    """
    print(f"\n{'='*60}")
    print(f"Hyperparameter Tuning - {search_strategy.capitalize()} Strategy")
    print(f"{'='*60}\n")
    print(f"Search iterations: {n_iter}")
    print(f"Cross-validation folds: {cv_folds}")
    print(f"Optimization metric: PR-AUC (Average Precision)")
    
    # Base parameters (always fixed)
    base_params = {
        'objective': 'binary:logistic',
        'tree_method': 'hist',
        'random_state': RANDOM_SEED,
        'scale_pos_weight': scale_pos_weight,
        'eval_metric': 'aucpr',
    }
    
    # Create base model
    base_model = xgb.XGBClassifier(**base_params)
    
    # Get parameter distributions
    param_dist = get_param_distributions(search_strategy)
    
    # Create custom scorer (PR-AUC)
    pr_auc_scorer = make_scorer(average_precision_score, needs_proba=True)
    
    # Create cross-validation strategy
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    
    # Perform randomized search
    print("\nStarting randomized search...")
    print(f"Parameter space size: {np.prod([len(v) for v in param_dist.values()]):.0e} combinations")
    print(f"Sampling: {n_iter} random combinations\n")
    
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring=pr_auc_scorer,
        cv=cv,
        verbose=1,
        random_state=RANDOM_SEED,
        n_jobs=-1,  # Use all CPU cores
        return_train_score=True,
    )
    
    start_time = time.time()
    random_search.fit(X_train, y_train)
    tuning_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"Tuning completed in {tuning_time:.2f} seconds ({tuning_time/60:.2f} minutes)")
    print(f"{'='*60}\n")
    
    print("Best Parameters:")
    for key, value in random_search.best_params_.items():
        print(f"  {key}: {value}")
    
    print(f"\nBest CV Score (PR-AUC): {random_search.best_score_:.4f}")
    
    # Extract top 5 parameter sets
    cv_results = pd.DataFrame(random_search.cv_results_)
    cv_results = cv_results.sort_values('rank_test_score')
    
    print("\nTop 5 Parameter Sets:")
    for idx, row in cv_results.head(5).iterrows():
        print(f"\n  Rank {int(row['rank_test_score'])} - Score: {row['mean_test_score']:.4f} (±{row['std_test_score']:.4f})")
        params_str = ', '.join([f"{k.replace('param_', '')}: {v}" 
                               for k, v in row.items() 
                               if k.startswith('param_')])
        print(f"    {params_str}")
    
    return random_search.best_estimator_, random_search.best_params_, cv_results


def save_tuning_results(split_name, best_params, cv_results, tuning_time, 
                       test_metrics, metadata):
    """
    Save tuning results to JSON files.
    
    Args:
        split_name: Name of the data split
        best_params: Best hyperparameters found
        cv_results: Cross-validation results DataFrame
        tuning_time: Time taken for tuning
        test_metrics: Test set metrics
        metadata: Additional metadata
    """
    # Save best parameters
    params_path = TUNED_MODELS_DIR / f"xgb_tuned_{split_name}_params.json"
    with open(params_path, 'w') as f:
        json.dump(best_params, f, indent=2)
    print(f"Saved best parameters to: {params_path}")
    
    # Save tuning history (top 10 configurations)
    history = cv_results.sort_values('rank_test_score').head(10)[
        ['rank_test_score', 'mean_test_score', 'std_test_score', 
         'mean_train_score', 'std_train_score'] + 
        [col for col in cv_results.columns if col.startswith('param_')]
    ].to_dict('records')
    
    history_path = TUNED_RESULTS_DIR / f"tuning_history_{split_name}.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2, default=str)
    print(f"Saved tuning history to: {history_path}")
    
    # Save test metrics with metadata
    results = {
        'split': split_name,
        'metrics': test_metrics,
        'best_params': best_params,
        'tuning_metadata': {
            'tuning_time_seconds': tuning_time,
            'best_cv_score': float(cv_results['mean_test_score'].max()),
            'cv_std': float(cv_results.loc[cv_results['rank_test_score'] == 1, 'std_test_score'].values[0]),
            **metadata
        }
    }
    
    metrics_path = TUNED_RESULTS_DIR / f"metrics_{split_name}.json"
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved test metrics to: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Tune XGBoost hyperparameters for European dataset split'
    )
    parser.add_argument(
        '--split',
        type=str,
        required=True,
        choices=['005', '010', '025', '050', '100'],
        help='Data split to tune on (005=5%%, 010=10%%, etc.)'
    )
    parser.add_argument(
        '--strategy',
        type=str,
        default='moderate',
        choices=['quick', 'moderate', 'deep'],
        help='Search strategy: quick (~20 iter), moderate (~50 iter), deep (~100 iter)'
    )
    parser.add_argument(
        '--n-iter',
        type=int,
        default=None,
        help='Number of random samples (overrides strategy default)'
    )
    parser.add_argument(
        '--cv-folds',
        type=int,
        default=3,
        help='Number of cross-validation folds (default: 3)'
    )
    parser.add_argument(
        '--val-split',
        type=float,
        default=0.2,
        help='Validation split ratio for final evaluation (default: 0.2)'
    )
    
    args = parser.parse_args()
    
    # Determine n_iter based on strategy if not specified
    if args.n_iter is None:
        n_iter_map = {'quick': 20, 'moderate': 50, 'deep': 100}
        n_iter = n_iter_map[args.strategy]
    else:
        n_iter = args.n_iter
    
    # Load data
    print(f"\n{'='*60}")
    print(f"XGBoost Hyperparameter Tuning - Split {args.split}")
    print(f"{'='*60}\n")
    
    X_train_full, y_train_full, X_test, y_test = load_data(args.split)
    
    # Calculate class imbalance weight
    scale_pos_weight = calculate_scale_pos_weight(pd.Series(y_train_full))
    print(f"\nClass imbalance ratio: {scale_pos_weight:.2f}:1 (negative:positive)")
    
    # Perform hyperparameter tuning on full training set
    start_tuning_time = time.time()
    best_model, best_params, cv_results = tune_hyperparameters(
        X_train_full, y_train_full,
        scale_pos_weight=scale_pos_weight,
        search_strategy=args.strategy,
        n_iter=n_iter,
        cv_folds=args.cv_folds
    )
    tuning_time = time.time() - start_tuning_time
    
    # Evaluate on test set
    print(f"\n{'='*60}")
    print("Evaluating tuned model on test set...")
    print(f"{'='*60}\n")
    
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, y_pred_proba)
    
    print("Test Set Metrics (Tuned Model):")
    print(f"  PR-AUC:  {test_metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"  F1-Score: {test_metrics['f1_score']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    
    # Load baseline metrics for comparison
    baseline_metrics_path = MODELS_DIR.parent.parent / "results" / "xgboost_baseline" / f"metrics_{args.split}.json"
    if baseline_metrics_path.exists():
        with open(baseline_metrics_path, 'r') as f:
            baseline_results = json.load(f)
            baseline_metrics = baseline_results['metrics']
        
        print("\nComparison with Baseline:")
        print(f"  PR-AUC:  {baseline_metrics['pr_auc']:.4f} → {test_metrics['pr_auc']:.4f} "
              f"({test_metrics['pr_auc'] - baseline_metrics['pr_auc']:+.4f})")
        print(f"  ROC-AUC: {baseline_metrics['roc_auc']:.4f} → {test_metrics['roc_auc']:.4f} "
              f"({test_metrics['roc_auc'] - baseline_metrics['roc_auc']:+.4f})")
        print(f"  F1-Score: {baseline_metrics['f1_score']:.4f} → {test_metrics['f1_score']:.4f} "
              f"({test_metrics['f1_score'] - baseline_metrics['f1_score']:+.4f})")
    
    # Save model
    import joblib
    model_path = TUNED_MODELS_DIR / f"xgb_tuned_{args.split}.pkl"
    joblib.dump(best_model, model_path)
    print(f"\nSaved tuned model to: {model_path}")
    
    # Save results
    metadata = {
        'search_strategy': args.strategy,
        'n_iterations': n_iter,
        'cv_folds': args.cv_folds,
        'train_size': len(X_train_full),
        'test_size': len(X_test),
        'fraud_cases_train': int(y_train_full.sum()),
        'fraud_cases_test': int(y_test.sum()),
        'scale_pos_weight': scale_pos_weight,
    }
    
    save_tuning_results(
        args.split, best_params, cv_results, tuning_time,
        test_metrics, metadata
    )
    
    # Save predictions
    predictions_path = TUNED_RESULTS_DIR / f"predictions_{args.split}.csv"
    df_preds = pd.DataFrame({'predicted_probability': y_pred_proba})
    df_preds.to_csv(predictions_path, index=False)
    print(f"Saved predictions to: {predictions_path}")
    
    # Create evaluation plots
    from scripts.data_config import FIGURES_DIR
    create_evaluation_plots(y_test, y_pred_proba, f"{args.split}_tuned", FIGURES_DIR)
    
    print(f"\n{'='*60}")
    print("Tuning complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

