"""
Text Conversion CLI Script

Command-line interface for converting fraud detection datasets to text format.
Supports streaming processing and compression for memory-efficient handling
of large datasets.
"""

import argparse
import gzip
import json
import pandas as pd
import sys
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.text_conversion import (
    load_feature_priority,
    convert_dataset,
    validate_conversion_precision
)
from scripts.data_config import (
    EUROPEAN_SPLITS,
    EUROPEAN_TEST,
    IEEE_TRAIN_TRANSACTION,
    DATA_DIR,
    PROJECT_ROOT
)


def load_tokenizer():
    """
    Load BERT tokenizer for accurate token counting.
    
    Returns:
        BertTokenizerFast instance
    """
    try:
        from transformers import BertTokenizerFast
        tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
        return tokenizer
    except ImportError:
        print("Warning: transformers not installed. Token counting disabled.")
        print("Install with: pip install transformers")
        return None
    except Exception as e:
        print(f"Warning: Could not load tokenizer: {e}")
        return None


def save_jsonl_gz(data: list, output_path: Path):
    """
    Save data to compressed JSONL format.
    
    Args:
        data: List of dictionaries to save
        output_path: Output file path (will add .gz if not present)
    """
    if not str(output_path).endswith('.gz'):
        output_path = Path(str(output_path) + '.gz')
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with gzip.open(output_path, 'wt', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    return output_path


def convert_european_split(
    split: str,
    template: str,
    tokenizer,
    max_tokens: int,
    decimal_places: int,
    output_dir: Path
):
    """
    Convert a European dataset split to text.
    
    Args:
        split: Split name ('005', '010', '025', '050', '100', 'test')
        template: 'simple' or 'natural'
        tokenizer: BERT tokenizer
        max_tokens: Maximum tokens per transaction
        decimal_places: Precision for floats
        output_dir: Output directory
    """
    print(f"\n{'='*60}")
    print(f"Converting European Split: {split} ({template} template)")
    print(f"{'='*60}")
    
    # Load data
    if split == 'test':
        csv_path = EUROPEAN_TEST
    else:
        csv_path = EUROPEAN_SPLITS[split]
    
    print(f"Loading from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} transactions ({df['Class'].sum()} fraud)")
    
    # Load feature priority
    feature_priority = load_feature_priority('european')
    
    # Convert
    converted_data, summary = convert_dataset(
        df=df,
        template=template,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        decimal_places=decimal_places,
        feature_priority=feature_priority,
        show_progress=True
    )
    
    # Save converted data
    output_path = output_dir / template / f"{split}.jsonl.gz"
    output_path = save_jsonl_gz(converted_data, output_path)
    print(f"\nSaved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # Save summary
    summary_path = output_dir / template / f"summary_{split}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")
    
    # Print key stats
    print(f"\nConversion Statistics:")
    if summary['token_stats']['mean']:
        print(f"  Token count (mean): {summary['token_stats']['mean']:.1f}")
        print(f"  Token count (median): {summary['token_stats']['median']:.0f}")
        print(f"  Token count (95th %ile): {summary['token_stats']['percentile_95']:.0f}")
        print(f"  Token count (max): {summary['token_stats']['max']}")
    print(f"  Truncation rate: {summary['truncation']['truncation_percentage']:.2f}%")
    print(f"  Samples truncated: {summary['truncation']['samples_truncated']:,}")


def convert_ieee_dataset(
    template: str,
    tokenizer,
    max_tokens: int,
    decimal_places: int,
    output_dir: Path,
    batch_size: int = 5000
):
    """
    Convert IEEE dataset to text with chunked processing.
    
    Args:
        template: 'simple' or 'natural'
        tokenizer: BERT tokenizer
        max_tokens: Maximum tokens per transaction
        decimal_places: Precision for floats
        output_dir: Output directory
        batch_size: Chunk size for reading CSV
    """
    print(f"\n{'='*60}")
    print(f"Converting IEEE-CIS Dataset ({template} template)")
    print(f"{'='*60}")
    
    csv_path = IEEE_TRAIN_TRANSACTION
    print(f"Loading from: {csv_path}")
    
    # Get total rows for progress bar
    total_rows = sum(1 for _ in open(csv_path)) - 1  # Subtract header
    print(f"Total transactions: {total_rows:,}")
    
    # Load feature priority
    feature_priority = load_feature_priority('ieee')
    
    # Process in chunks
    converted_data = []
    chunk_metadata = []
    
    chunk_iterator = pd.read_csv(csv_path, chunksize=batch_size)
    
    for chunk_num, chunk_df in enumerate(tqdm(chunk_iterator, 
                                              total=(total_rows // batch_size) + 1,
                                              desc="Processing chunks")):
        # Convert chunk
        chunk_converted, chunk_summary = convert_dataset(
            df=chunk_df,
            template=template,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            decimal_places=decimal_places,
            feature_priority=feature_priority,
            show_progress=False  # Disable inner progress bar
        )
        
        converted_data.extend(chunk_converted)
        chunk_metadata.append(chunk_summary)
    
    # Aggregate statistics
    import numpy as np

    summary = {
        'total_samples': len(converted_data),
        'template': template,
        'decimal_places': decimal_places,
        'label_distribution': {
            'positive': sum(1 for d in converted_data if d['label'] == 1),
            'negative': sum(1 for d in converted_data if d['label'] == 0),
            'fraud_rate': sum(1 for d in converted_data if d['label'] == 1) / len(converted_data),
        }
    }

    # Only include token stats and truncation if tokenizer was used
    if tokenizer is not None:
        mean_values = [c['token_stats']['mean'] for c in chunk_metadata if c['token_stats'] and c['token_stats']['mean'] is not None]
        median_values = [c['token_stats']['median'] for c in chunk_metadata if c['token_stats'] and c['token_stats']['median'] is not None]
        max_values = [c['token_stats']['max'] for c in chunk_metadata if c['token_stats'] and c['token_stats']['max'] is not None]
        min_values = [c['token_stats']['min'] for c in chunk_metadata if c['token_stats'] and c['token_stats']['min'] is not None]
        p95_values = [c['token_stats']['percentile_95'] for c in chunk_metadata if c['token_stats'] and c['token_stats']['percentile_95'] is not None]

        summary['token_stats'] = {
            'mean': np.mean(mean_values) if mean_values else None,
            'median': np.median(median_values) if median_values else None,
            'max': max(max_values) if max_values else None,
            'min': min(min_values) if min_values else None,
            'percentile_95': np.percentile(p95_values, 95) if p95_values else None,
        }
        summary['truncation'] = {
            'samples_truncated': sum(c['truncation']['samples_truncated'] for c in chunk_metadata),
            'truncation_percentage': 100 * sum(c['truncation']['samples_truncated'] for c in chunk_metadata) / len(converted_data),
        }
    else:
        summary['token_stats'] = None
        summary['truncation'] = None
    
    # Save converted data
    output_path = output_dir / template / "train.jsonl.gz"
    output_path = save_jsonl_gz(converted_data, output_path)
    print(f"\nSaved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # Save summary
    summary_path = output_dir / template / "summary_train.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")
    
    # Print key stats
    print(f"\nConversion Statistics:")
    if summary['token_stats'] is not None:
        print(f"  Token count (mean): {summary['token_stats']['mean']:.1f}")
        print(f"  Token count (median): {summary['token_stats']['median']:.0f}")
        print(f"  Token count (95th %ile): {summary['token_stats']['percentile_95']:.0f}")
        print(f"  Token count (max): {summary['token_stats']['max']}")
        print(f"  Truncation rate: {summary['truncation']['truncation_percentage']:.2f}%")
        print(f"  Samples truncated: {summary['truncation']['samples_truncated']:,}")
    else:
        print(f"  Token counting skipped (--no-tokenizer)")
    print(f"  Fraud cases: {summary['label_distribution']['positive']:,} ({summary['label_distribution']['fraud_rate']*100:.2f}%)")


def main():
    parser = argparse.ArgumentParser(
        description='Convert fraud detection datasets to text format for BERT'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['european', 'ieee'],
        help='Dataset to convert'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        default=None,
        help='European split to convert (005, 010, 025, 050, 100, test). '
             'If not specified, converts all splits.'
    )
    
    parser.add_argument(
        '--template',
        type=str,
        required=True,
        choices=['simple', 'natural'],
        help='Text conversion template'
    )
    
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Output directory (default: DATA/text_datasets/{dataset}/)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=5000,
        help='Batch size for chunked processing (IEEE only)'
    )
    
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=510,
        help='Maximum tokens per transaction (default: 510)'
    )
    
    parser.add_argument(
        '--decimal-places',
        type=int,
        default=None,
        help='Decimal places for floats (default: auto - 4 for European, 2 for IEEE)'
    )
    
    parser.add_argument(
        '--no-tokenizer',
        action='store_true',
        help='Skip loading BERT tokenizer (disables token counting)'
    )
    
    args = parser.parse_args()
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = DATA_DIR / 'text_datasets' / args.dataset
    
    # Load tokenizer
    if args.no_tokenizer:
        print("Skipping tokenizer loading (token counting disabled)")
        tokenizer = None
    else:
        print("Loading BERT tokenizer...")
        tokenizer = load_tokenizer()
        if tokenizer:
            print("Tokenizer loaded successfully")
    
    # Auto-select decimal places
    if args.decimal_places is None:
        args.decimal_places = 4 if args.dataset == 'european' else 2
    
    print(f"\nConfiguration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Template: {args.template}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Decimal places: {args.decimal_places}")
    print(f"  Output directory: {args.output_dir}")
    
    # Convert dataset
    if args.dataset == 'european':
        if args.split:
            # Convert single split
            convert_european_split(
                split=args.split,
                template=args.template,
                tokenizer=tokenizer,
                max_tokens=args.max_tokens,
                decimal_places=args.decimal_places,
                output_dir=args.output_dir
            )
        else:
            # Convert all splits
            all_splits = ['005', '010', '025', '050', '100', 'test']
            for split in all_splits:
                convert_european_split(
                    split=split,
                    template=args.template,
                    tokenizer=tokenizer,
                    max_tokens=args.max_tokens,
                    decimal_places=args.decimal_places,
                    output_dir=args.output_dir
                )
    
    elif args.dataset == 'ieee':
        convert_ieee_dataset(
            template=args.template,
            tokenizer=tokenizer,
            max_tokens=args.max_tokens,
            decimal_places=args.decimal_places,
            output_dir=args.output_dir,
            batch_size=args.batch_size
        )
    
    print(f"\n{'='*60}")
    print("Conversion complete!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

