#!/usr/bin/env python3
"""
MLM Pretraining Script for Fraud-BERT
Works with IEEE-CIS 2019 or European 2013 Fraud Datasets

This script performs Masked Language Modeling (MLM) pretraining on fraud
transaction text data to create domain-specific BERT models.

Usage:
    # IEEE dataset:
    python scripts/pretrain_mlm.py --config configs/mlm_config.yaml

    # European dataset:
    python scripts/pretrain_mlm.py --config configs/mlm_config_european.yaml

Author: Franklin Dickinson
Date: November 27-28, 2025
"""

import argparse
import json
import gzip
import logging
import math
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Dict, List, Optional

import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
    set_seed
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('mlm_pretraining.log')
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"✅ Loaded config from {config_path}")
    return config


def load_transaction_data(data_path: str, max_samples: Optional[int] = None) -> List[str]:
    """
    Load fraud transaction text data from JSONL.gz file.
    Works with both IEEE and European datasets.

    Args:
        data_path: Path to JSONL.gz file
        max_samples: Optional limit on number of samples to load

    Returns:
        List of text strings
    """
    logger.info(f"📂 Loading data from {data_path}...")

    texts = []
    with gzip.open(data_path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break

            data = json.loads(line)
            texts.append(data['text'])

            if (i + 1) % 50000 == 0:
                logger.info(f"   Loaded {i + 1:,} samples...")

    logger.info(f"✅ Loaded {len(texts):,} transactions")
    return texts


def create_dataset(texts: List[str], tokenizer, max_length: int = 512) -> Dataset:
    """
    Create HuggingFace Dataset from text list.

    Args:
        texts: List of transaction text strings
        tokenizer: BERT tokenizer
        max_length: Maximum sequence length

    Returns:
        HuggingFace Dataset object
    """
    logger.info("🔄 Creating HuggingFace dataset...")

    # Create dataset
    dataset = Dataset.from_dict({"text": texts})

    # Tokenization function
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding=False,  # Will pad in collator
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True
        )

    # Tokenize dataset
    logger.info("🔄 Tokenizing dataset (this may take a few minutes)...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )

    logger.info(f"✅ Dataset created with {len(tokenized_dataset):,} samples")
    return tokenized_dataset


def calculate_training_stats(
    num_samples: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    num_epochs: int
) -> Dict[str, int]:
    """Calculate training statistics."""
    effective_batch_size = batch_size * gradient_accumulation_steps
    steps_per_epoch = math.ceil(num_samples / effective_batch_size)
    total_steps = steps_per_epoch * num_epochs

    return {
        "effective_batch_size": effective_batch_size,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps
    }


def main():
    parser = argparse.ArgumentParser(description="MLM Pretraining for Fraud-BERT")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mlm_config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="Run in test mode with only 1000 samples"
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Set random seed
    set_seed(config['training']['seed'])
    logger.info(f"🎲 Random seed set to {config['training']['seed']}")

    # Print configuration
    logger.info("=" * 80)
    logger.info("MLM PRETRAINING FOR FRAUD-BERT")
    logger.info("=" * 80)
    logger.info(f"📊 Dataset: {config['data']['dataset_name'].upper()}")
    logger.info(f"📝 Template: {config['data']['template']}")
    logger.info(f"🤖 Base model: {config['model']['model_name']}")
    logger.info(f"🎯 Output directory: {config['training']['output_dir']}")
    logger.info("=" * 80)

    # Load tokenizer
    logger.info(f"🔤 Loading tokenizer: {config['model']['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(config['model']['model_name'])
    logger.info(f"✅ Tokenizer loaded (vocab size: {len(tokenizer):,})")

    # Load data
    max_samples = 1000 if args.test_mode else None
    if args.test_mode:
        logger.info("⚠️  TEST MODE: Loading only 1000 samples")

    texts = load_transaction_data(config['data']['data_path'], max_samples=max_samples)

    # Create dataset
    tokenized_dataset = create_dataset(
        texts,
        tokenizer,
        max_length=config['mlm']['max_seq_length']
    )

    # Split into train/validation (90/10)
    logger.info("✂️  Splitting into train/validation (90/10)...")
    dataset_split = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = dataset_split['train']
    eval_dataset = dataset_split['test']
    logger.info(f"   Train: {len(train_dataset):,} samples")
    logger.info(f"   Validation: {len(eval_dataset):,} samples")

    # Calculate training statistics
    stats = calculate_training_stats(
        num_samples=len(train_dataset),
        batch_size=config['training']['per_device_train_batch_size'],
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
        num_epochs=config['training']['num_train_epochs']
    )

    logger.info("=" * 80)
    logger.info("TRAINING CONFIGURATION")
    logger.info("=" * 80)
    logger.info(f"📦 Batch size (per device): {config['training']['per_device_train_batch_size']}")
    logger.info(f"📦 Gradient accumulation steps: {config['training']['gradient_accumulation_steps']}")
    logger.info(f"📦 Effective batch size: {stats['effective_batch_size']}")
    logger.info(f"📚 Epochs: {config['training']['num_train_epochs']}")
    logger.info(f"📈 Steps per epoch: {stats['steps_per_epoch']:,}")
    logger.info(f"📈 Total training steps: {stats['total_steps']:,}")
    logger.info(f"🔥 Learning rate: {config['training']['learning_rate']}")
    logger.info(f"🌡️  Warmup steps: {config['training']['warmup_steps']}")
    logger.info(f"⚡ FP16: {config['training']['fp16']}")
    logger.info(f"🎭 MLM probability: {config['mlm']['mlm_probability']}")
    logger.info("=" * 80)

    # Estimate training time
    # Assume ~30 samples/sec on RTX A5000 with fp16
    estimated_samples_per_sec = 30
    estimated_time_sec = stats['total_steps'] * stats['effective_batch_size'] / estimated_samples_per_sec
    estimated_hours = estimated_time_sec / 3600
    logger.info(f"⏱️  Estimated training time: {estimated_hours:.1f} hours")
    logger.info("=" * 80)

    # Load model
    logger.info(f"🤖 Loading model: {config['model']['model_name']}...")
    model = AutoModelForMaskedLM.from_pretrained(config['model']['model_name'])
    logger.info(f"✅ Model loaded ({sum(p.numel() for p in model.parameters()):,} parameters)")

    # Data collator for MLM
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=config['mlm']['mlm_probability']
    )
    logger.info(f"✅ Data collator created (MLM probability: {config['mlm']['mlm_probability']})")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config['training']['output_dir'],
        overwrite_output_dir=config['training']['overwrite_output_dir'],

        # Optimization
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        adam_beta1=config['training']['adam_beta1'],
        adam_beta2=config['training']['adam_beta2'],
        adam_epsilon=config['training']['adam_epsilon'],
        max_grad_norm=config['training']['max_grad_norm'],

        # Scheduling
        num_train_epochs=config['training']['num_train_epochs'],
        warmup_steps=config['training']['warmup_steps'],
        lr_scheduler_type=config['training']['lr_scheduler_type'],

        # Batch configuration
        per_device_train_batch_size=config['training']['per_device_train_batch_size'],
        per_device_eval_batch_size=config['training']['per_device_train_batch_size'],
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],

        # Performance
        fp16=config['training']['fp16'],
        dataloader_num_workers=config['training']['dataloader_num_workers'],
        dataloader_pin_memory=config['training']['dataloader_pin_memory'],

        # Logging
        logging_dir=config['training']['logging_dir'],
        logging_steps=config['training']['logging_steps'],

        # Checkpointing
        save_strategy=config['training']['save_strategy'],
        save_steps=config['training']['save_steps'],
        save_total_limit=config['training']['save_total_limit'],

        # Evaluation
        eval_strategy=config['training']['evaluation_strategy'],
        eval_steps=config['training']['eval_steps'],
        eval_accumulation_steps=config['training']['eval_accumulation_steps'],

        # Reproducibility
        seed=config['training']['seed'],

        # Reporting
        report_to=["tensorboard"],

        # Memory optimization (uncomment if needed)
        # gradient_checkpointing=config['training'].get('gradient_checkpointing', False),
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    logger.info("✅ Trainer initialized")

    # Check GPU availability
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"🚀 GPU detected: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        logger.warning("⚠️  No GPU detected! Training will be VERY slow on CPU.")

    # Start training
    logger.info("=" * 80)
    logger.info("🚀 STARTING MLM PRETRAINING...")
    logger.info("=" * 80)

    start_time = time.time()

    try:
        train_result = trainer.train()

        # Training complete
        elapsed_time = time.time() - start_time
        elapsed_hours = elapsed_time / 3600

        logger.info("=" * 80)
        logger.info("🎉 TRAINING COMPLETE!")
        logger.info("=" * 80)
        logger.info(f"⏱️  Total time: {elapsed_hours:.2f} hours")
        logger.info(f"📉 Final loss: {train_result.training_loss:.4f}")
        logger.info(f"📊 Total steps: {train_result.global_step:,}")
        logger.info("=" * 80)

        # Save final model
        logger.info(f"💾 Saving final model to {config['training']['output_dir']}...")
        trainer.save_model()
        tokenizer.save_pretrained(config['training']['output_dir'])
        logger.info("✅ Model and tokenizer saved!")

        # Run final evaluation
        logger.info("📊 Running final evaluation...")
        eval_results = trainer.evaluate()

        logger.info("=" * 80)
        logger.info("FINAL EVALUATION RESULTS")
        logger.info("=" * 80)
        logger.info(f"📉 Eval Loss: {eval_results['eval_loss']:.4f}")
        logger.info(f"📈 Perplexity: {math.exp(eval_results['eval_loss']):.2f}")
        logger.info("=" * 80)

        # Save training stats
        stats_path = Path(config['training']['output_dir']) / 'training_stats.json'
        training_stats = {
            'training_time_hours': elapsed_hours,
            'final_train_loss': train_result.training_loss,
            'final_eval_loss': eval_results['eval_loss'],
            'perplexity': math.exp(eval_results['eval_loss']),
            'total_steps': train_result.global_step,
            'num_epochs': config['training']['num_train_epochs'],
            'num_train_samples': len(train_dataset),
            'num_eval_samples': len(eval_dataset),
            'effective_batch_size': stats['effective_batch_size'],
        }

        with open(stats_path, 'w') as f:
            json.dump(training_stats, f, indent=2)
        logger.info(f"✅ Training stats saved to {stats_path}")

        logger.info("=" * 80)
        logger.info("🎯 NEXT STEPS")
        logger.info("=" * 80)
        logger.info("1. Download the model directory:")
        logger.info(f"   {config['training']['output_dir']}/")
        logger.info("2. Use this model as base for Phase 3 (European fine-tuning)")
        logger.info("3. Compare performance: Fraud-BERT vs Vanilla BERT")
        logger.info("4. Target improvement: +10-20% on PR-AUC")
        logger.info("=" * 80)

        return 0

    except KeyboardInterrupt:
        logger.warning("⚠️  Training interrupted by user!")
        logger.info("💾 Saving checkpoint...")
        trainer.save_model()
        return 1

    except Exception as e:
        logger.error(f"❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
