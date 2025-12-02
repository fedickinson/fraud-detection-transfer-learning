"""
Feature Importance Extraction and Prioritization

This module extracts feature importances from trained XGBoost models and creates
priority tiers for intelligent truncation during text conversion to BERT.
"""

import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

# Import project configurations
from scripts.data_config import PROJECT_ROOT, IEEE_TRAIN_TRANSACTION


def load_ieee_features() -> List[str]:
    """
    Load IEEE dataset feature names from the actual CSV.
    
    Returns:
        List of feature names (excluding TransactionID and isFraud)
    """
    # Read just the header to get column names
    df = pd.read_csv(IEEE_TRAIN_TRANSACTION, nrows=0)
    
    # Exclude ID and target columns
    feature_cols = [col for col in df.columns 
                   if col not in ['TransactionID', 'isFraud']]
    
    return feature_cols


def extract_xgboost_importances(model_path: Path) -> Dict[str, float]:
    """
    Extract feature importances from a trained XGBoost model.
    
    Args:
        model_path: Path to saved XGBoost model (.pkl file)
    
    Returns:
        Dictionary mapping feature names to importance scores (gain)
    """
    # Load model
    model = joblib.load(model_path)
    
    # Get feature importance scores
    # XGBoost uses f0, f1, f2... as feature names internally
    importance_dict = model.get_score(importance_type='gain')
    
    return importance_dict


def create_feature_priority_tiers(
    feature_names: List[str],
    importances: Dict[str, float] = None,
    manual_critical: List[str] = None
) -> Dict[str, List[str]]:
    """
    Create three-tier priority system for features.
    
    Args:
        feature_names: List of all feature names
        importances: Optional dict of feature importances from XGBoost
        manual_critical: Optional list of features to force into Tier 1
    
    Returns:
        Dictionary with keys 'tier1', 'tier2', 'tier3' containing feature lists
    """
    # Define manually critical features (domain knowledge)
    if manual_critical is None:
        manual_critical = [
            'TransactionAmt', 'TransactionDT',  # Core transaction info
            'card1', 'card2', 'card3', 'card4', 'card5', 'card6',  # Card info
            'addr1', 'addr2',  # Address
            'dist1', 'dist2',  # Distance
            'P_emaildomain', 'R_emaildomain',  # Email domains
            'ProductCD',  # Product code
        ]
    
    # Initialize tiers
    tier1 = []
    tier2 = []
    tier3 = []
    
    if importances is not None:
        # Map feature names to indices (f0, f1, etc.)
        feature_idx_map = {f'f{i}': feat for i, feat in enumerate(feature_names)}
        
        # Get importance for each feature
        feature_importance_pairs = []
        for feat_idx, feat_name in feature_idx_map.items():
            importance = importances.get(feat_idx, 0.0)
            feature_importance_pairs.append((feat_name, importance))
        
        # Sort by importance (descending)
        feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
        
        # Always put manual critical features in Tier 1
        tier1 = [f for f in manual_critical if f in feature_names]
        
        # Add high-importance features not already in tier1
        for feat, imp in feature_importance_pairs[:50]:  # Top 50 features
            if feat not in tier1:
                tier1.append(feat)
        
        # Medium importance: categorical features (C, D, M prefixes)
        for feat, imp in feature_importance_pairs:
            if feat not in tier1:
                if any(feat.startswith(prefix) for prefix in ['C', 'D', 'M']):
                    tier2.append(feat)
        
        # Low priority: V-features and remaining
        for feat, imp in feature_importance_pairs:
            if feat not in tier1 and feat not in tier2:
                tier3.append(feat)
    
    else:
        # Fallback: use heuristic-based prioritization
        tier1 = [f for f in manual_critical if f in feature_names]
        
        for feat in feature_names:
            if feat in tier1:
                continue
            elif any(feat.startswith(prefix) for prefix in ['C', 'D', 'M', 'id_']):
                tier2.append(feat)
            elif feat.startswith('V'):
                tier3.append(feat)
            else:
                # Device, other features → tier 2
                tier2.append(feat)
    
    return {
        'tier1': tier1,
        'tier2': tier2,
        'tier3': tier3
    }


def create_european_priority() -> Dict[str, List[str]]:
    """
    Create priority tiers for European dataset.
    
    Since European features are PCA-transformed, they're all equally important.
    We put Time and Amount in tier1 for semantic clarity, rest in tier2.
    
    Returns:
        Dictionary with priority tiers for European features
    """
    # European has 30 features: Time, V1-V28, Amount
    return {
        'tier1': ['Time', 'Amount'],  # Most interpretable
        'tier2': [f'V{i}' for i in range(1, 29)],  # PCA components
        'tier3': []  # No low-priority features
    }


def save_priority_json(
    dataset: str,
    priority_tiers: Dict[str, List[str]],
    output_path: Path = None
) -> Path:
    """
    Save priority tiers to JSON file.
    
    Args:
        dataset: 'ieee' or 'european'
        priority_tiers: Dictionary with tier1/tier2/tier3 lists
        output_path: Optional custom output path
    
    Returns:
        Path where JSON was saved
    """
    if output_path is None:
        output_path = PROJECT_ROOT / 'scripts' / f'feature_priority_{dataset}.json'
    
    # Add metadata
    output_data = {
        'dataset': dataset,
        'priority_tiers': priority_tiers,
        'tier_counts': {
            'tier1': len(priority_tiers['tier1']),
            'tier2': len(priority_tiers['tier2']),
            'tier3': len(priority_tiers['tier3']),
        },
        'description': {
            'tier1': 'Critical features - always include',
            'tier2': 'Medium importance - include if space permits',
            'tier3': 'Low priority - truncate first when exceeding token limit'
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Saved {dataset} feature priority to: {output_path}")
    return output_path


def main():
    """
    Main function to extract importances and create priority files for both datasets.
    """
    print("=" * 60)
    print("Feature Importance Extraction and Prioritization")
    print("=" * 60)
    
    # ========== IEEE Dataset ==========
    print("\n1. IEEE-CIS Dataset")
    print("-" * 60)
    
    # Load IEEE features
    try:
        ieee_features = load_ieee_features()
        print(f"Loaded {len(ieee_features)} IEEE features")
        
        # Try to load XGBoost model for importance extraction
        # Note: We don't have IEEE XGBoost model yet, so use heuristic approach
        print("\nNote: XGBoost model for IEEE not available yet.")
        print("Using heuristic-based prioritization (domain knowledge).")
        
        ieee_priority = create_feature_priority_tiers(
            feature_names=ieee_features,
            importances=None
        )
        
        print(f"\nIEEE Feature Tiers:")
        print(f"  Tier 1 (Critical): {len(ieee_priority['tier1'])} features")
        print(f"  Tier 2 (Medium):   {len(ieee_priority['tier2'])} features")
        print(f"  Tier 3 (Low):      {len(ieee_priority['tier3'])} features")
        
        # Show some examples
        print(f"\n  Tier 1 examples: {ieee_priority['tier1'][:10]}")
        print(f"  Tier 3 examples: {ieee_priority['tier3'][:10]}")
        
        # Save to JSON
        ieee_path = save_priority_json('ieee', ieee_priority)
        
    except Exception as e:
        print(f"Error processing IEEE dataset: {e}")
        import traceback
        traceback.print_exc()
    
    # ========== European Dataset ==========
    print("\n2. European Credit Card Dataset")
    print("-" * 60)
    
    try:
        european_priority = create_european_priority()
        
        print(f"\nEuropean Feature Tiers:")
        print(f"  Tier 1 (Critical): {len(european_priority['tier1'])} features")
        print(f"  Tier 2 (Medium):   {len(european_priority['tier2'])} features")
        print(f"  Tier 3 (Low):      {len(european_priority['tier3'])} features")
        
        print(f"\n  All features: {european_priority['tier1'] + european_priority['tier2']}")
        
        # Save to JSON
        european_path = save_priority_json('european', european_priority)
        
    except Exception as e:
        print(f"Error processing European dataset: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("Feature prioritization complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()

