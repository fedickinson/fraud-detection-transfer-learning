"""
Text Conversion for BERT

Converts tabular fraud detection data into natural language sequences
for BERT fine-tuning. Supports two templates (simple and natural) with
intelligent truncation based on feature importance.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm


def load_feature_priority(dataset: str, priority_file: Path = None) -> Dict[str, List[str]]:
    """
    Load feature priority tiers from JSON file.
    
    Args:
        dataset: 'ieee' or 'european'
        priority_file: Optional custom path to priority JSON
    
    Returns:
        Dictionary with 'tier1', 'tier2', 'tier3' feature lists
    """
    if priority_file is None:
        # Default location
        from scripts.data_config import PROJECT_ROOT
        priority_file = PROJECT_ROOT / 'scripts' / f'feature_priority_{dataset}.json'
    
    with open(priority_file, 'r') as f:
        data = json.load(f)
    
    return data['priority_tiers']


def format_value(value, decimal_places: int = 4) -> str:
    """
    Format a feature value for text conversion.
    
    Args:
        value: The value to format (can be numeric, string, or None)
        decimal_places: Number of decimal places for floats
    
    Returns:
        Formatted string representation
    """
    if pd.isna(value):
        return None  # Will be filtered out
    elif isinstance(value, (int, np.integer)):
        return str(int(value))
    elif isinstance(value, (float, np.floating)):
        return f"{value:.{decimal_places}f}"
    else:
        # String or other type
        return str(value)


def convert_transaction_simple(
    row: pd.Series,
    feature_names: List[str],
    feature_priority: Dict[str, List[str]] = None,
    tokenizer=None,
    max_tokens: int = 510,
    decimal_places: int = 4
) -> Tuple[str, Dict]:
    """
    Convert a transaction to simple key-value format.
    
    Format: "feature1: value1, feature2: value2, ..."
    Features are ordered by priority (tier1, tier2, tier3).
    
    Args:
        row: Pandas Series representing one transaction
        feature_names: List of feature names to include
        feature_priority: Optional dict with tier1/tier2/tier3 lists
        tokenizer: Optional BERT tokenizer for accurate token counting
        max_tokens: Maximum tokens allowed (will truncate if exceeded)
        decimal_places: Precision for float values
    
    Returns:
        Tuple of (text_string, metadata_dict)
    """
    # Order features by priority
    if feature_priority:
        ordered_features = (
            [f for f in feature_priority['tier1'] if f in feature_names] +
            [f for f in feature_priority['tier2'] if f in feature_names] +
            [f for f in feature_priority['tier3'] if f in feature_names]
        )
    else:
        ordered_features = feature_names
    
    # Build text incrementally, checking token count
    text_parts = []
    features_included = []
    features_truncated = []
    
    for feat in ordered_features:
        if feat not in row.index:
            continue
        
        value = row[feat]
        formatted = format_value(value, decimal_places)
        
        if formatted is None:
            # Skip missing values
            continue
        
        # Create feature string
        feat_str = f"{feat}: {formatted}"
        
        # Check if adding this would exceed token limit
        if tokenizer is not None:
            test_text = ", ".join(text_parts + [feat_str])
            tokens = tokenizer.tokenize(test_text)
            
            if len(tokens) > max_tokens:
                # Stop adding features
                features_truncated.append(feat)
                continue
        
        text_parts.append(feat_str)
        features_included.append(feat)
    
    # Join with commas
    text = ", ".join(text_parts)
    
    # Metadata
    metadata = {
        'features_included': features_included,
        'features_truncated': features_truncated,
        'num_features': len(features_included),
        'num_truncated': len(features_truncated),
        'token_count': len(tokenizer.tokenize(text)) if tokenizer else None
    }
    
    return text, metadata


def convert_transaction_natural(
    row: pd.Series,
    feature_names: List[str],
    feature_priority: Dict[str, List[str]] = None,
    tokenizer=None,
    max_tokens: int = 510,
    decimal_places: int = 4
) -> Tuple[str, Dict]:
    """
    Convert a transaction to natural language format.
    
    Format: "Transaction of $X at time Y with card Z and device W, 
             additional features: V1=A, V2=B, ..."
    
    Critical features get semantic context, others appended as list.
    
    Args:
        row: Pandas Series representing one transaction
        feature_names: List of feature names to include
        feature_priority: Optional dict with tier1/tier2/tier3 lists
        tokenizer: Optional BERT tokenizer for accurate token counting
        max_tokens: Maximum tokens allowed (will truncate if exceeded)
        decimal_places: Precision for float values
    
    Returns:
        Tuple of (text_string, metadata_dict)
    """
    # Identify key fields for semantic structure
    amount_key = 'TransactionAmt' if 'TransactionAmt' in feature_names else 'Amount'
    time_key = 'TransactionDT' if 'TransactionDT' in feature_names else 'Time'
    
    # Start with core transaction info
    text_parts = []
    features_included = []
    
    # Amount (if present)
    if amount_key in row.index:
        amt_val = row[amount_key]
        if not pd.isna(amt_val):
            amt_str = format_value(amt_val, 2)  # 2 decimals for amounts
            text_parts.append(f"Transaction of ${amt_str}")
            features_included.append(amount_key)
    
    # Time (if present)
    if time_key in row.index:
        time_val = row[time_key]
        if not pd.isna(time_val):
            time_str = format_value(time_val, 0)  # No decimals for time
            text_parts.append(f"at time {time_str}")
            features_included.append(time_key)
    
    # Add other tier-1 features with semantic context
    if feature_priority:
        tier1_features = [f for f in feature_priority['tier1'] 
                         if f in feature_names and f not in [amount_key, time_key]]
    else:
        tier1_features = []
    
    for feat in tier1_features[:5]:  # Limit to avoid verbosity
        if feat not in row.index:
            continue
        
        value = row[feat]
        formatted = format_value(value, decimal_places)
        
        if formatted is None:
            continue
        
        # Add with semantic connector
        if feat.startswith('card'):
            text_parts.append(f"with {feat} {formatted}")
        elif 'email' in feat.lower():
            text_parts.append(f"email {formatted}")
        elif 'device' in feat.lower():
            text_parts.append(f"device {formatted}")
        else:
            text_parts.append(f"{feat} {formatted}")
        
        features_included.append(feat)
    
    # Remaining features as comma-separated list
    remaining_features = []
    features_truncated = []
    
    if feature_priority:
        remaining = (
            [f for f in feature_priority['tier1'] if f not in features_included and f in feature_names] +
            [f for f in feature_priority['tier2'] if f in feature_names] +
            [f for f in feature_priority['tier3'] if f in feature_names]
        )
    else:
        remaining = [f for f in feature_names if f not in features_included]
    
    for feat in remaining:
        if feat not in row.index:
            continue
        
        value = row[feat]
        formatted = format_value(value, decimal_places)
        
        if formatted is None:
            continue
        
        feat_str = f"{feat}={formatted}"
        
        # Check token limit before adding
        if tokenizer is not None:
            current_text = " ".join(text_parts)
            if remaining_features:
                current_text += ", features: " + ", ".join(remaining_features + [feat_str])
            else:
                current_text += ", features: " + feat_str
            
            tokens = tokenizer.tokenize(current_text)
            
            if len(tokens) > max_tokens:
                features_truncated.append(feat)
                continue
        
        remaining_features.append(feat_str)
        features_included.append(feat)
    
    # Combine all parts
    main_text = " ".join(text_parts)
    if remaining_features:
        main_text += ", features: " + ", ".join(remaining_features)
    
    text = main_text
    
    # Metadata
    metadata = {
        'features_included': features_included,
        'features_truncated': features_truncated,
        'num_features': len(features_included),
        'num_truncated': len(features_truncated),
        'token_count': len(tokenizer.tokenize(text)) if tokenizer else None
    }
    
    return text, metadata


def convert_dataset(
    df: pd.DataFrame,
    template: str = 'simple',
    tokenizer=None,
    max_tokens: int = 510,
    decimal_places: int = None,
    feature_priority: Dict[str, List[str]] = None,
    batch_size: int = 1000,
    show_progress: bool = True
) -> Tuple[List[Dict], Dict]:
    """
    Convert entire dataset to text format.
    
    Args:
        df: DataFrame with transaction data
        template: 'simple' or 'natural'
        tokenizer: BERT tokenizer for token counting
        max_tokens: Maximum tokens per transaction
        decimal_places: Precision for floats (auto-select if None)
        feature_priority: Dict with tier1/tier2/tier3 feature lists
        batch_size: Process in batches (for progress tracking)
        show_progress: Whether to show progress bar
    
    Returns:
        Tuple of (converted_data_list, summary_stats)
    """
    # Auto-select decimal places based on dataset
    if decimal_places is None:
        # If we have V-features, likely European (PCA) → use 4 decimals
        if any(col.startswith('V') for col in df.columns):
            decimal_places = 4
        else:
            decimal_places = 2
    
    # Determine feature columns (exclude label)
    label_col = 'isFraud' if 'isFraud' in df.columns else 'Class'
    feature_cols = [col for col in df.columns if col not in [label_col, 'TransactionID']]
    
    # Choose conversion function
    if template == 'simple':
        convert_fn = convert_transaction_simple
    elif template == 'natural':
        convert_fn = convert_transaction_natural
    else:
        raise ValueError(f"Unknown template: {template}. Use 'simple' or 'natural'.")
    
    # Convert all rows
    converted_data = []
    all_metadata = []
    
    iterator = tqdm(df.iterrows(), total=len(df), desc=f"Converting ({template})") if show_progress else df.iterrows()
    
    for idx, row in iterator:
        text, metadata = convert_fn(
            row=row,
            feature_names=feature_cols,
            feature_priority=feature_priority,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            decimal_places=decimal_places
        )
        
        # Create output dict
        converted_data.append({
            'text': text,
            'label': int(row[label_col])
        })
        
        all_metadata.append(metadata)
    
    # Compute summary statistics
    token_counts = [m['token_count'] for m in all_metadata if m['token_count'] is not None]
    num_truncated_list = [m['num_truncated'] for m in all_metadata]
    
    summary = {
        'total_samples': len(df),
        'template': template,
        'decimal_places': decimal_places,
        'token_stats': {
            'mean': float(np.mean(token_counts)) if token_counts else None,
            'median': float(np.median(token_counts)) if token_counts else None,
            'max': int(np.max(token_counts)) if token_counts else None,
            'min': int(np.min(token_counts)) if token_counts else None,
            'percentile_95': float(np.percentile(token_counts, 95)) if token_counts else None,
        },
        'truncation': {
            'samples_truncated': sum(1 for n in num_truncated_list if n > 0),
            'truncation_percentage': 100 * sum(1 for n in num_truncated_list if n > 0) / len(df),
            'mean_features_truncated': float(np.mean(num_truncated_list)),
        },
        'label_distribution': {
            'positive': int(df[label_col].sum()),
            'negative': int((df[label_col] == 0).sum()),
            'fraud_rate': float(df[label_col].mean()),
        }
    }
    
    return converted_data, summary


def validate_conversion_precision(
    original_row: pd.Series,
    converted_text: str,
    template: str = 'simple',
    tolerance: float = 0.001
) -> Dict:
    """
    Validate that numerical values are preserved after conversion.
    
    Parses text back to dict and compares with original values.
    
    Args:
        original_row: Original pandas Series
        converted_text: Converted text string
        template: 'simple' or 'natural'
        tolerance: Maximum acceptable absolute error
    
    Returns:
        Dictionary with validation results
    """
    parsed_values = {}
    
    if template == 'simple':
        # Parse "feature1: value1, feature2: value2, ..."
        parts = converted_text.split(', ')
        for part in parts:
            if ': ' in part:
                feat, val_str = part.split(': ', 1)
                try:
                    parsed_values[feat] = float(val_str.replace('$', ''))
                except ValueError:
                    parsed_values[feat] = val_str
    
    elif template == 'natural':
        # Parse natural language (more complex)
        # Extract from "features: ..." section
        if ', features: ' in converted_text:
            features_part = converted_text.split(', features: ')[1]
            parts = features_part.split(', ')
            for part in parts:
                if '=' in part:
                    feat, val_str = part.split('=', 1)
                    try:
                        parsed_values[feat] = float(val_str)
                    except ValueError:
                        parsed_values[feat] = val_str
    
    # Compare with original
    errors = []
    for feat, parsed_val in parsed_values.items():
        if feat in original_row.index:
            original_val = original_row[feat]
            if isinstance(parsed_val, (int, float)) and isinstance(original_val, (int, float)):
                error = abs(parsed_val - original_val)
                if error > tolerance:
                    errors.append({
                        'feature': feat,
                        'original': original_val,
                        'parsed': parsed_val,
                        'error': error
                    })
    
    return {
        'is_valid': len(errors) == 0,
        'num_errors': len(errors),
        'errors': errors,
        'num_parsed': len(parsed_values)
    }

