#!/usr/bin/env python3
"""
ALBERT Classification Training Script
European Credit Card Fraud Detection Dataset
Phase 4C Track 3: Low-Data Techniques

This script trains ALBERT-base (12M params) on fraud detection to test
if parameter efficiency reduces overfitting compared to BERT-base (109M params).

Usage:
    python scripts/train_albert.py --config configs/albert_config.yaml

Author: Franklin Dickinson
Date: November 28, 2025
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
        logging.FileHandler('albert_training.log')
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
    """Create stratified train/validation split."""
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


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int = 512) -> Dataset:
    """Tokenize dataset."""
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length
        )

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        batch_size=100,  # Process in smaller batches to reduce memory
        num_proc=1,  # Single process to avoid memory issues
        desc="Tokenizing"
    )

    return tokenized


def compute_class_weights(labels: List[int], weight_type: str = "sqrt") -> torch.Tensor:
    """
    Compute class weights for imbalanced data.

    Args:
        labels: List of binary labels (0/1)
        weight_type: "balanced", "sqrt", or "none"

    Returns:
        Tensor of class weights [weight_for_0, weight_for_1]
    """
    num_neg = labels.count(0)
    num_pos = labels.count(1)

    if weight_type == "balanced":
        # Inverse class frequency
        weight_pos = num_neg / num_pos
        weight_neg = 1.0
    elif weight_type == "sqrt":
        # Square root of inverse frequency (less aggressive)
        weight_pos = np.sqrt(num_neg / num_pos)
        weight_neg = 1.0
    else:
        weight_pos = 1.0
        weight_neg = 1.0

    weights = torch.tensor([weight_neg, weight_pos], dtype=torch.float32)
    logger.info(f"⚖️  Class weights ({weight_type}): [0: {weight_neg:.2f}, 1: {weight_pos:.2f}]")

    return weights


class WeightedTrainer(Trainer):
    """Custom Trainer with class weights for imbalanced data."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Weighted cross-entropy loss
        if self.class_weights is not None:
            loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        else:
            loss_fct = torch.nn.CrossEntropyLoss()

        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    """Compute evaluation metrics."""
    predictions, labels = eval_pred
    probs = torch.softmax(torch.tensor(predictions), dim=-1)[:, 1].numpy()

    # PR-AUC (primary metric)
    pr_auc = average_precision_score(labels, probs)

    # ROC-AUC
    roc_auc = roc_auc_score(labels, probs)

    # Find optimal threshold using F1
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

    # Predictions at optimal threshold
    preds = (probs >= optimal_threshold).astype(int)
    f1 = f1_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "optimal_threshold": optimal_threshold
    }


def train_and_evaluate(
    model_name: str,
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    tokenizer,
    output_dir: str,
    config: Dict,
    class_weights: Optional[torch.Tensor] = None
) -> Dict:
    """Train and evaluate model."""

    # Load model (use CPU first to avoid std::bad_alloc with ALBERT + Python 3.12)
    logger.info(f"🤖 Loading {model_name}...")
    logger.info("   Loading on CPU first (workaround for ALBERT + SentencePiece crash)...")

    # Clear GPU cache
    import torch
    torch.cuda.empty_cache()

    # Load on CPU first
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=config['model']['num_labels'],
        device_map="cpu",
        low_cpu_mem_usage=True
    )
    logger.info(f"   ✅ Loaded on CPU ({sum(p.numel() for p in model.parameters()):,} parameters)")

    # Move to GPU
    logger.info("   Moving to GPU...")
    model = model.to("cuda")
    logger.info(f"✅ Model ready on GPU")

    # Training arguments
    training_config = config['training']
    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=training_config['learning_rate'],
        per_device_train_batch_size=training_config['per_device_train_batch_size'],
        per_device_eval_batch_size=training_config['per_device_eval_batch_size'],
        num_train_epochs=training_config['num_train_epochs'],
        weight_decay=training_config['weight_decay'],
        eval_strategy=training_config['eval_strategy'],
        save_strategy=training_config['save_strategy'],
        save_total_limit=training_config['save_total_limit'],
        load_best_model_at_end=training_config['load_best_model_at_end'],
        metric_for_best_model=training_config['metric_for_best_model'],
        greater_is_better=training_config['greater_is_better'],
        logging_steps=training_config['logging_steps'],
        fp16=training_config['fp16'],
        dataloader_num_workers=training_config['dataloader_num_workers'],
        seed=training_config['seed'],
        report_to=training_config.get('report_to', 'none'),
    )

    # Initialize trainer
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=training_config['early_stopping_patience'])],
        class_weights=class_weights
    )

    logger.info("✅ Trainer initialized")

    # Train
    logger.info("🚀 Starting training...")
    start_time = time.time()
    train_result = trainer.train()
    training_time = time.time() - start_time

    # Evaluate on test set
    logger.info("📊 Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)

    # Collect results
    results = {
        "training_time_sec": training_time,
        "training_time_min": training_time / 60,
        "train_loss": train_result.training_loss,
        "test_pr_auc": test_results["eval_pr_auc"],
        "test_roc_auc": test_results["eval_roc_auc"],
        "test_f1": test_results["eval_f1"],
        "test_precision": test_results["eval_precision"],
        "test_recall": test_results["eval_recall"],
        "optimal_threshold": test_results["eval_optimal_threshold"]
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="ALBERT Training for Fraud Detection")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/albert_config.yaml",
        help="Path to config file"
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Set random seed
    set_seed(config['training']['seed'])

    # Print header
    logger.info("=" * 80)
    logger.info("ALBERT FRAUD DETECTION TRAINING")
    logger.info("Phase 4C Track 3: Low-Data Parameter Efficiency")
    logger.info("=" * 80)
    logger.info(f"📊 Dataset: {config['data']['dataset_name'].upper()}")
    logger.info(f"📝 Template: {config['data']['template']}")
    logger.info(f"🤖 Model: {config['model']['model_name']}")
    logger.info(f"🎯 Experiment: Test if ALBERT (12M params) reduces overfitting vs BERT (109M params)")
    logger.info("=" * 80)

    # Load tokenizer
    logger.info(f"🔤 Loading tokenizer: {config['model']['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(config['model']['model_name'])
    logger.info(f"✅ Tokenizer loaded")

    # Results storage
    all_results = {}

    # Train on each split
    for split in config['data']['splits']:
        logger.info("=" * 80)
        logger.info(f"TRAINING SPLIT: {split}")
        logger.info("=" * 80)

        # Load train data
        train_texts, train_labels = load_european_data(
            config['data']['data_base_path'],
            split,
            test=False
        )

        # Load test data
        test_texts, test_labels = load_european_data(
            config['data']['data_base_path'],
            split="test",
            test=True
        )

        # Create train/val split
        train_texts, val_texts, train_labels, val_labels = create_stratified_split(
            train_texts,
            train_labels,
            test_size=config['imbalance']['val_split_ratio'],
            seed=config['training']['seed']
        )

        # Create datasets
        train_dataset = create_dataset(train_texts, train_labels)
        val_dataset = create_dataset(val_texts, val_labels)
        test_dataset = create_dataset(test_texts, test_labels)

        # Tokenize
        logger.info("🔄 Tokenizing datasets...")
        train_dataset = tokenize_dataset(train_dataset, tokenizer)
        val_dataset = tokenize_dataset(val_dataset, tokenizer)
        test_dataset = tokenize_dataset(test_dataset, tokenizer)

        # Compute class weights
        if config['imbalance']['use_class_weights']:
            # Special case for 005 split (very few fraud samples)
            if split == "005" and config['imbalance'].get('special_case_005', False):
                logger.info("⚠️  Using weight=1.0 for 005 split (too few fraud samples)")
                class_weights = torch.tensor([1.0, 1.0])
            else:
                class_weights = compute_class_weights(
                    train_labels,
                    weight_type=config['imbalance']['weight_type']
                )
        else:
            class_weights = None

        # Output directory for this split
        output_dir = os.path.join(
            config['training']['output_base_dir'],
            split
        )

        # Train and evaluate
        results = train_and_evaluate(
            model_name=config['model']['model_name'],
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            tokenizer=tokenizer,
            output_dir=output_dir,
            config=config,
            class_weights=class_weights
        )

        # Store results
        all_results[split] = results

        # Print results
        logger.info("=" * 80)
        logger.info(f"RESULTS - SPLIT {split}")
        logger.info("=" * 80)
        logger.info(f"⏱️  Training time: {results['training_time_min']:.1f} minutes")
        logger.info(f"📊 Test PR-AUC: {results['test_pr_auc']:.4f}")
        logger.info(f"📊 Test ROC-AUC: {results['test_roc_auc']:.4f}")
        logger.info(f"📊 Test F1: {results['test_f1']:.4f}")
        logger.info(f"📊 Test Precision: {results['test_precision']:.4f}")
        logger.info(f"📊 Test Recall: {results['test_recall']:.4f}")
        logger.info(f"🎯 Optimal threshold: {results['optimal_threshold']:.4f}")
        logger.info("=" * 80)

    # Save all results
    results_file = Path(config['training']['output_base_dir']) / 'all_results.json'
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"✅ Results saved to {results_file}")

    # Print final summary
    logger.info("=" * 80)
    logger.info("FINAL SUMMARY - ALL SPLITS")
    logger.info("=" * 80)
    logger.info(f"{'Split':<8} {'PR-AUC':<10} {'ROC-AUC':<10} {'F1':<10} {'Time (min)':<12}")
    logger.info("-" * 80)
    for split in config['data']['splits']:
        r = all_results[split]
        logger.info(
            f"{split:<8} {r['test_pr_auc']:<10.4f} {r['test_roc_auc']:<10.4f} "
            f"{r['test_f1']:<10.4f} {r['training_time_min']:<12.1f}"
        )

    avg_pr_auc = np.mean([all_results[s]['test_pr_auc'] for s in config['data']['splits']])
    logger.info("-" * 80)
    logger.info(f"{'Average':<8} {avg_pr_auc:<10.4f}")
    logger.info("=" * 80)

    # Comparison to vanilla BERT
    vanilla_bert_avg = config['baseline']['vanilla_bert_avg_pr_auc']
    improvement = ((avg_pr_auc - vanilla_bert_avg) / vanilla_bert_avg) * 100

    logger.info("COMPARISON TO VANILLA BERT")
    logger.info("=" * 80)
    logger.info(f"Vanilla BERT Avg PR-AUC: {vanilla_bert_avg:.4f}")
    logger.info(f"ALBERT Avg PR-AUC: {avg_pr_auc:.4f}")
    logger.info(f"Improvement: {improvement:+.2f}%")
    logger.info("=" * 80)

    if improvement > 2:
        logger.info("✅ ALBERT shows significant improvement over vanilla BERT!")
        logger.info("   → Parameter efficiency helps with small data!")
    elif improvement < -2:
        logger.info("❌ ALBERT underperforms vanilla BERT")
        logger.info("   → Reduced capacity hurts performance")
    else:
        logger.info("⚠️  ALBERT performance similar to vanilla BERT")
        logger.info("   → No clear advantage from parameter efficiency")

    return 0


if __name__ == "__main__":
    sys.exit(main())
