#!/usr/bin/env python3
"""
Fraud-BERT Classification Fine-tuning Script
European Credit Card Fraud Detection Dataset

This script fine-tunes the pretrained Fraud-BERT model on European fraud
detection using the HYBRID approach validated in Phase 1.

Usage:
    python scripts/train_fraud_bert.py --config configs/fraud_bert_config.yaml

Author: Franklin Dickinson
Date: November 27, 2025
"""

import argparse
import json
import gzip
import logging
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('fraud_bert_training.log')
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"✅ Loaded config from {config_path}")
    return config


def load_european_data(
    data_path: str,
    split: str,
    test: bool = False
) -> Tuple[List[str], List[int]]:
    """
    Load European fraud transaction text data.

    Args:
        data_path: Base path to data directory
        split: Data split (005, 010, 025, 050, 100)
        test: If True, load test.jsonl.gz, else load {split}.jsonl.gz

    Returns:
        Tuple of (texts, labels)
    """
    if test:
        file_path = os.path.join(data_path, "test.jsonl.gz")
    else:
        file_path = os.path.join(data_path, f"{split}.jsonl.gz")

    logger.info(f"📂 Loading data from {file_path}...")

    texts = []
    labels = []

    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            texts.append(data['text'])
            labels.append(int(data['label']))

            if (i + 1) % 50000 == 0:
                logger.info(f"   Loaded {i + 1:,} samples...")

    logger.info(f"✅ Loaded {len(texts):,} transactions")
    logger.info(f"   Fraud cases: {sum(labels):,} ({100 * sum(labels) / len(labels):.3f}%)")

    return texts, labels


def create_stratified_split(
    texts: List[str],
    labels: List[int],
    test_size: float = 0.2,
    seed: int = 42
) -> Tuple[List[str], List[str], List[int], List[int]]:
    """
    Create stratified train/validation split.

    Args:
        texts: List of transaction texts
        labels: List of labels
        test_size: Validation set size (default 0.2)
        seed: Random seed

    Returns:
        Tuple of (train_texts, val_texts, train_labels, val_labels)
    """
    logger.info(f"✂️  Creating stratified train/val split ({int((1-test_size)*100)}/{int(test_size*100)})...")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels,
        test_size=test_size,
        stratify=labels,
        random_state=seed
    )

    logger.info(f"   Train: {len(train_texts):,} samples ({sum(train_labels)} fraud)")
    logger.info(f"   Val: {len(val_texts):,} samples ({sum(val_labels)} fraud)")

    return train_texts, val_texts, train_labels, val_labels


def create_dataset(texts: List[str], labels: List[int]) -> Dataset:
    """Create HuggingFace Dataset from texts and labels."""
    return Dataset.from_dict({
        "text": texts,
        "label": labels
    })


def compute_optimal_threshold(predictions: np.ndarray, labels: np.ndarray) -> float:
    """
    Find optimal F1 threshold on validation set.

    Args:
        predictions: Model probability predictions
        labels: True labels

    Returns:
        Optimal threshold value
    """
    precision, recall, thresholds = precision_recall_curve(labels, predictions)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

    return optimal_threshold


def compute_metrics_with_threshold(eval_pred, optimal_threshold: Optional[float] = None):
    """
    Compute metrics with optimal threshold.

    Args:
        eval_pred: Tuple of (predictions, labels)
        optimal_threshold: Pre-computed threshold, or None to compute it

    Returns:
        Dictionary of metrics
    """
    logits, labels = eval_pred
    predictions = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()

    # Compute or use optimal threshold
    if optimal_threshold is None:
        threshold = compute_optimal_threshold(predictions, labels)
    else:
        threshold = optimal_threshold

    binary_preds = (predictions >= threshold).astype(int)

    # Calculate metrics
    pr_auc = average_precision_score(labels, predictions)
    roc_auc = roc_auc_score(labels, predictions)
    f1 = f1_score(labels, binary_preds)
    precision = precision_score(labels, binary_preds, zero_division=0)
    recall = recall_score(labels, binary_preds, zero_division=0)

    return {
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'threshold': threshold
    }


class WeightedTrainer(Trainer):
    """Custom Trainer with class weights."""

    def __init__(self, *args, class_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Apply class weights
        if self.class_weight is not None:
            weights = torch.tensor(
                [1.0 if label == 0 else self.class_weight for label in labels],
                device=logits.device
            )
            loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
            loss = loss_fct(logits, labels)
            loss = (loss * weights).mean()
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss


def train_split(
    config: Dict,
    split: str,
    model_path: str,
    tokenizer,
    baseline_results: Optional[Dict] = None
) -> Dict:
    """
    Train Fraud-BERT on a single data split.

    Args:
        config: Configuration dictionary
        split: Data split name (005, 010, etc.)
        model_path: Path to pretrained Fraud-BERT
        tokenizer: Tokenizer instance
        baseline_results: Optional vanilla BERT baseline results

    Returns:
        Dictionary of results
    """
    logger.info("=" * 80)
    logger.info(f"TRAINING SPLIT: {split}")
    logger.info("=" * 80)

    # Load data
    texts, labels = load_european_data(
        config['data']['data_base_path'],
        split,
        test=False
    )

    # Stratified split
    train_texts, val_texts, train_labels, val_labels = create_stratified_split(
        texts, labels,
        test_size=config['imbalance']['val_split_ratio'],
        seed=config['training']['seed']
    )

    # Create datasets
    train_dataset = create_dataset(train_texts, train_labels)
    val_dataset = create_dataset(val_texts, val_labels)

    # Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    logger.info("🔄 Tokenizing datasets...")
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)

    # Set format
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    # Calculate class weight
    num_fraud = sum(train_labels)
    num_legit = len(train_labels) - num_fraud

    if config['imbalance']['use_class_weights']:
        if config['imbalance']['special_case_005'] and split == '005':
            class_weight = 1.0
            logger.info(f"⚖️  Class weight: {class_weight:.2f} (special case for 005)")
        else:
            if config['imbalance']['weight_type'] == 'sqrt':
                class_weight = float(np.sqrt(num_legit / num_fraud))
            else:
                class_weight = float(num_legit / num_fraud)
            logger.info(f"⚖️  Class weight: {class_weight:.2f} (sqrt scaling)")
    else:
        class_weight = None
        logger.info("⚖️  No class weighting")

    # Load model
    logger.info(f"🤖 Loading Fraud-BERT from {model_path}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=config['model']['num_labels']
    )
    logger.info("✅ Model loaded")

    # Training arguments
    output_dir = os.path.join(config['training']['output_base_dir'], split)
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config['training']['learning_rate'],
        per_device_train_batch_size=config['training']['per_device_train_batch_size'],
        per_device_eval_batch_size=config['training']['per_device_eval_batch_size'],
        num_train_epochs=config['training']['num_train_epochs'],
        weight_decay=config['training']['weight_decay'],
        load_best_model_at_end=config['training']['load_best_model_at_end'],
        metric_for_best_model=config['training']['metric_for_best_model'],
        greater_is_better=config['training']['greater_is_better'],
        save_total_limit=config['training']['save_total_limit'],
        fp16=config['training']['fp16'],
        dataloader_num_workers=config['training']['dataloader_num_workers'],
        logging_steps=config['training']['logging_steps'],
        report_to=config['training']['report_to'],
        seed=config['training']['seed'],
    )

    # Compute metrics closure
    optimal_threshold = [None]  # Mutable to update during training

    def compute_metrics(eval_pred):
        metrics = compute_metrics_with_threshold(eval_pred, optimal_threshold[0])
        optimal_threshold[0] = metrics['threshold']  # Update for next evaluation
        return metrics

    # Initialize trainer
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        class_weight=class_weight,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=config['training']['early_stopping_patience']
        )]
    )

    logger.info("✅ Trainer initialized")

    # Train
    logger.info("🚀 Starting training...")
    start_time = time.time()

    train_result = trainer.train()

    elapsed_time = time.time() - start_time
    elapsed_min = elapsed_time / 60

    logger.info("=" * 80)
    logger.info(f"✅ Training complete for split {split}!")
    logger.info(f"⏱️  Time: {elapsed_min:.1f} minutes")
    logger.info("=" * 80)

    # Final evaluation
    logger.info("📊 Running final evaluation...")
    eval_results = trainer.evaluate()

    # Load test data and evaluate
    logger.info("📊 Evaluating on test set...")
    test_texts, test_labels = load_european_data(
        config['data']['data_base_path'],
        split,
        test=True
    )
    test_dataset = create_dataset(test_texts, test_labels)
    test_dataset = test_dataset.map(tokenize_function, batched=True)
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    test_results = trainer.evaluate(test_dataset)

    # Save results (convert numpy types to Python types for JSON serialization)
    results = {
        'split': split,
        'training_time_min': float(elapsed_min),
        'num_train_samples': int(len(train_labels)),
        'num_val_samples': int(len(val_labels)),
        'num_test_samples': int(len(test_labels)),
        'fraud_train': int(sum(train_labels)),
        'fraud_val': int(sum(val_labels)),
        'fraud_test': int(sum(test_labels)),
        'class_weight': float(class_weight if class_weight is not None else 1.0),
        'optimal_threshold': float(optimal_threshold[0]),
        'val_pr_auc': float(eval_results['eval_pr_auc']),
        'val_roc_auc': float(eval_results['eval_roc_auc']),
        'val_f1': float(eval_results['eval_f1']),
        'val_precision': float(eval_results['eval_precision']),
        'val_recall': float(eval_results['eval_recall']),
        'test_pr_auc': float(test_results['eval_pr_auc']),
        'test_roc_auc': float(test_results['eval_roc_auc']),
        'test_f1': float(test_results['eval_f1']),
        'test_precision': float(test_results['eval_precision']),
        'test_recall': float(test_results['eval_recall']),
    }

    # Add baseline comparison if available
    if baseline_results and split in baseline_results:
        baseline_pr_auc = baseline_results[split]
        results['vanilla_bert_pr_auc'] = float(baseline_pr_auc)
        improvement = ((results['test_pr_auc'] - baseline_pr_auc) / baseline_pr_auc) * 100
        results['improvement_vs_vanilla'] = float(improvement)

    # Save to file
    results_path = Path(output_dir) / 'results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"✅ Results saved to {results_path}")

    # Print summary
    logger.info("=" * 80)
    logger.info(f"RESULTS SUMMARY - SPLIT {split}")
    logger.info("=" * 80)
    logger.info(f"📊 Test PR-AUC: {results['test_pr_auc']:.4f}")
    logger.info(f"📊 Test ROC-AUC: {results['test_roc_auc']:.4f}")
    logger.info(f"📊 Test F1: {results['test_f1']:.4f}")
    logger.info(f"🎯 Optimal threshold: {results['optimal_threshold']:.4f}")
    if 'improvement_vs_vanilla' in results:
        logger.info(f"📈 Improvement vs Vanilla BERT: {results['improvement_vs_vanilla']:+.2f}%")
    logger.info("=" * 80)

    return results


def main():
    parser = argparse.ArgumentParser(description="Fraud-BERT Classification Fine-tuning")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fraud_bert_config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs='+',
        default=None,
        help="Specific splits to train (e.g., --splits 005 010)"
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Set random seed
    set_seed(config['training']['seed'])
    logger.info(f"🎲 Random seed set to {config['training']['seed']}")

    # Print header
    logger.info("=" * 80)
    logger.info("FRAUD-BERT CLASSIFICATION FINE-TUNING")
    logger.info("Phase 3: Transfer Learning on European Fraud Detection")
    logger.info("=" * 80)
    logger.info(f"📊 Dataset: {config['data']['dataset_name'].upper()}")
    logger.info(f"📝 Template: {config['data']['template']}")
    logger.info(f"🤖 Model: {config['model']['model_path']}")
    logger.info(f"🎯 Approach: HYBRID (sqrt weights + optimal threshold + early stopping)")
    logger.info("=" * 80)

    # Load tokenizer
    logger.info(f"🔤 Loading tokenizer from {config['model']['model_path']}...")
    tokenizer = AutoTokenizer.from_pretrained(config['model']['model_path'])
    logger.info(f"✅ Tokenizer loaded")

    # Check GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"🚀 GPU detected: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        logger.warning("⚠️  No GPU detected! Training will be slower on CPU.")

    # Vanilla BERT baseline results (from Phase 1)
    baseline_results = {
        '005': 0.638,
        '010': 0.697,
        '025': 0.663,
        '050': 0.645,
        '100': 0.674
    }

    # Determine which splits to train
    splits_to_train = args.splits if args.splits else config['data']['splits']
    logger.info(f"📋 Training splits: {splits_to_train}")

    # Train each split
    all_results = []
    for split in splits_to_train:
        results = train_split(
            config,
            split,
            config['model']['model_path'],
            tokenizer,
            baseline_results
        )
        all_results.append(results)

    # Generate final comparison table
    logger.info("=" * 80)
    logger.info("FINAL RESULTS - ALL SPLITS")
    logger.info("=" * 80)
    logger.info("")
    logger.info("| Split | Vanilla BERT | Fraud-BERT | Improvement | Status |")
    logger.info("|-------|--------------|------------|-------------|--------|")

    for result in all_results:
        split = result['split']
        fraud_bert_pr_auc = result['test_pr_auc']
        vanilla_pr_auc = result.get('vanilla_bert_pr_auc', 0.663)
        improvement = result.get('improvement_vs_vanilla', 0.0)

        if improvement >= 10.0:
            status = "✅✅"
        elif improvement >= 5.0:
            status = "✅"
        else:
            status = "⚠️"

        logger.info(
            f"| {split} | {vanilla_pr_auc:.3f} | {fraud_bert_pr_auc:.3f} | "
            f"{improvement:+.1f}% | {status} |"
        )

    # Calculate averages
    avg_fraud_bert = np.mean([r['test_pr_auc'] for r in all_results])
    avg_vanilla = np.mean([r.get('vanilla_bert_pr_auc', 0.663) for r in all_results])
    avg_improvement = ((avg_fraud_bert - avg_vanilla) / avg_vanilla) * 100

    logger.info("|-------|--------------|------------|-------------|--------|")
    logger.info(
        f"| **Avg** | **{avg_vanilla:.3f}** | **{avg_fraud_bert:.3f}** | "
        f"**{avg_improvement:+.1f}%** | {'✅✅' if avg_improvement >= 10 else '✅' if avg_improvement >= 5 else '⚠️'} |"
    )
    logger.info("")
    logger.info("=" * 80)

    # Success criteria check
    logger.info("🎯 SUCCESS CRITERIA CHECK")
    logger.info("=" * 80)
    target_pr_auc = config['baseline']['target_pr_auc']
    logger.info(f"Target PR-AUC: {target_pr_auc:.3f}")
    logger.info(f"Achieved PR-AUC: {avg_fraud_bert:.3f}")

    if avg_fraud_bert >= target_pr_auc:
        logger.info("✅ SUCCESS! Target achieved!")
    else:
        gap = target_pr_auc - avg_fraud_bert
        logger.info(f"⚠️  Target not reached (gap: {gap:.3f})")

    logger.info("=" * 80)

    # Save summary
    summary_path = Path(config['training']['output_base_dir']) / 'summary.json'
    summary = {
        'avg_fraud_bert_pr_auc': float(avg_fraud_bert),
        'avg_vanilla_bert_pr_auc': float(avg_vanilla),
        'avg_improvement_pct': float(avg_improvement),
        'target_pr_auc': float(config['baseline']['target_pr_auc']),
        'target_achieved': bool(avg_fraud_bert >= config['baseline']['target_pr_auc']),
        'all_results': all_results
    }

    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"✅ Summary saved to {summary_path}")

    logger.info("=" * 80)
    logger.info("🎉 PHASE 3 COMPLETE!")
    logger.info("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
