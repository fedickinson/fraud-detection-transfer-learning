#!/usr/bin/env python3
"""
Debug Script for ALBERT std::bad_alloc Crash
Runs a series of tests to identify where the crash occurs

Usage:
    python scripts/debug_albert_crash.py
"""

import sys
import gzip
import json
import traceback
from pathlib import Path

print("=" * 80)
print("ALBERT CRASH DIAGNOSTIC SCRIPT")
print("=" * 80)
print()

# Store results
results = {}

def test_section(name):
    """Print test section header"""
    print()
    print("=" * 80)
    print(f"TEST: {name}")
    print("=" * 80)

def print_result(passed, message):
    """Print test result"""
    if passed:
        print(f"✅ {message}")
    else:
        print(f"❌ {message}")

# ============================================================================
# TEST 1: Basic Data Loading
# ============================================================================
test_section("Test 1: Can we load gzipped JSON data?")

try:
    print("Loading first 100 lines from 005.jsonl.gz...")
    count = 0
    with gzip.open('DATA/text_datasets/european/natural/005.jsonl.gz', 'rt') as f:
        for line in f:
            data = json.loads(line)
            count += 1
            if count >= 100:
                break
    print_result(True, f"Successfully loaded {count} lines from gzipped JSON")
    results['test1_data_loading'] = 'PASS'
except Exception as e:
    print_result(False, f"Failed to load data: {e}")
    results['test1_data_loading'] = f'FAIL: {e}'
    traceback.print_exc()

# ============================================================================
# TEST 2: ALBERT Tokenizer Loading
# ============================================================================
test_section("Test 2: Can we load ALBERT tokenizer?")

try:
    from transformers import AutoTokenizer

    print("Loading albert-base-v2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("albert-base-v2")
    vocab_size = len(tokenizer)
    print_result(True, f"Tokenizer loaded successfully (vocab size: {vocab_size:,})")
    results['test2_tokenizer'] = 'PASS'
except Exception as e:
    print_result(False, f"Failed to load tokenizer: {e}")
    results['test2_tokenizer'] = f'FAIL: {e}'
    traceback.print_exc()
    sys.exit(1)  # Can't continue without tokenizer

# ============================================================================
# TEST 3: ALBERT Model Loading
# ============================================================================
test_section("Test 3: Can we load ALBERT model?")

try:
    from transformers import AutoModelForSequenceClassification

    print("Loading albert-base-v2 model...")
    model = AutoModelForSequenceClassification.from_pretrained("albert-base-v2", num_labels=2)
    num_params = sum(p.numel() for p in model.parameters())
    print_result(True, f"Model loaded successfully ({num_params:,} parameters)")
    results['test3_model'] = 'PASS'

    # Clean up to free memory
    del model
    import gc
    gc.collect()
except Exception as e:
    print_result(False, f"Failed to load model: {e}")
    results['test3_model'] = f'FAIL: {e}'
    traceback.print_exc()

# ============================================================================
# TEST 4: HuggingFace Dataset Creation (Small)
# ============================================================================
test_section("Test 4: Can we create a small HuggingFace Dataset?")

try:
    from datasets import Dataset

    print("Creating dataset with 3 samples...")
    data = {
        "text": ["transaction 1", "transaction 2", "transaction 3"],
        "label": [0, 1, 0]
    }
    dataset = Dataset.from_dict(data)
    print_result(True, f"Small dataset created ({len(dataset)} samples)")
    results['test4_small_dataset'] = 'PASS'
except Exception as e:
    print_result(False, f"Failed to create dataset: {e}")
    results['test4_small_dataset'] = f'FAIL: {e}'
    traceback.print_exc()

# ============================================================================
# TEST 5: Tokenization (Small Dataset)
# ============================================================================
test_section("Test 5: Can we tokenize a small dataset?")

try:
    from datasets import Dataset

    print("Creating small dataset...")
    data = {"text": ["transaction 1", "transaction 2"], "label": [0, 1]}
    dataset = Dataset.from_dict(data)

    print("Tokenizing...")
    def tokenize(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

    tokenized = dataset.map(tokenize, batched=True, batch_size=2)
    print_result(True, f"Tokenization successful ({len(tokenized)} samples)")
    results['test5_small_tokenization'] = 'PASS'
except Exception as e:
    print_result(False, f"Failed to tokenize: {e}")
    results['test5_small_tokenization'] = f'FAIL: {e}'
    traceback.print_exc()

# ============================================================================
# TEST 6: Load 1000 Samples into Dataset
# ============================================================================
test_section("Test 6: Can we load 1,000 samples into HuggingFace Dataset?")

try:
    from datasets import Dataset

    print("Loading 1,000 samples from 005.jsonl.gz...")
    texts = []
    labels = []

    with gzip.open('DATA/text_datasets/european/natural/005.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            if i >= 1000:
                break
            data = json.loads(line)
            texts.append(data['text'])
            labels.append(int(data['label']))

    print(f"Loaded {len(texts)} samples from file")
    print("Creating Dataset...")
    dataset = Dataset.from_dict({"text": texts, "label": labels})
    print_result(True, f"Dataset created with {len(dataset)} samples")
    results['test6_1000_samples'] = 'PASS'
except Exception as e:
    print_result(False, f"Failed to create dataset: {e}")
    results['test6_1000_samples'] = f'FAIL: {e}'
    traceback.print_exc()

# ============================================================================
# TEST 7: Tokenize 1000 Samples
# ============================================================================
test_section("Test 7: Can we tokenize 1,000 samples?")

try:
    from datasets import Dataset

    print("Loading 1,000 samples...")
    texts = []
    labels = []

    with gzip.open('DATA/text_datasets/european/natural/005.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            if i >= 1000:
                break
            data = json.loads(line)
            texts.append(data['text'])
            labels.append(int(data['label']))

    print("Creating dataset...")
    dataset = Dataset.from_dict({"text": texts, "label": labels})

    print("Tokenizing with batch_size=100...")
    def tokenize(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

    tokenized = dataset.map(tokenize, batched=True, batch_size=100, num_proc=1)
    print_result(True, f"Tokenized {len(tokenized)} samples successfully")
    results['test7_1000_tokenization'] = 'PASS'
except Exception as e:
    print_result(False, f"Failed to tokenize: {e}")
    results['test7_1000_tokenization'] = f'FAIL: {e}'
    traceback.print_exc()

# ============================================================================
# TEST 8: Load ALL 005 Samples (11,393)
# ============================================================================
test_section("Test 8: Can we load ALL 11,393 samples into Dataset?")

try:
    from datasets import Dataset

    print("Loading ALL samples from 005.jsonl.gz...")
    texts = []
    labels = []

    with gzip.open('DATA/text_datasets/european/natural/005.jsonl.gz', 'rt') as f:
        for line in f:
            data = json.loads(line)
            texts.append(data['text'])
            labels.append(int(data['label']))

    print(f"Loaded {len(texts)} samples from file")
    print("Creating Dataset... (this is where it might crash)")
    dataset = Dataset.from_dict({"text": texts, "label": labels})
    print_result(True, f"Dataset created with {len(dataset):,} samples")
    results['test8_all_samples'] = 'PASS'
except Exception as e:
    print_result(False, f"Failed to create dataset: {e}")
    results['test8_all_samples'] = f'FAIL: {e}'
    traceback.print_exc()
    print("\n⚠️  CRASH LIKELY OCCURS AT DATASET CREATION")
    print("Skipping remaining tests...")
    # Print summary and exit
    print()
    print("=" * 80)
    print("DIAGNOSTIC SUMMARY (PARTIAL)")
    print("=" * 80)
    for test, result in results.items():
        status = "✅" if result == "PASS" else "❌"
        print(f"{status} {test}: {result}")
    sys.exit(1)

# ============================================================================
# TEST 9: Tokenize ALL 005 Samples with Different Batch Sizes
# ============================================================================
test_section("Test 9: Find maximum batch size for tokenization")

try:
    from datasets import Dataset

    print("Loading ALL samples...")
    texts = []
    labels = []

    with gzip.open('DATA/text_datasets/european/natural/005.jsonl.gz', 'rt') as f:
        for line in f:
            data = json.loads(line)
            texts.append(data['text'])
            labels.append(int(data['label']))

    print(f"Creating dataset with {len(texts):,} samples...")
    dataset = Dataset.from_dict({"text": texts, "label": labels})

    def tokenize(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

    # Try different batch sizes
    batch_sizes = [10, 50, 100, 500, 1000]
    max_working_batch = None

    for batch_size in batch_sizes:
        try:
            print(f"\n  Trying batch_size={batch_size}...")
            tokenized = dataset.map(tokenize, batched=True, batch_size=batch_size, num_proc=1)
            print(f"  ✅ batch_size={batch_size} works! ({len(tokenized):,} samples)")
            max_working_batch = batch_size
            results[f'test9_batch_{batch_size}'] = 'PASS'
        except Exception as e:
            print(f"  ❌ batch_size={batch_size} failed: {e}")
            results[f'test9_batch_{batch_size}'] = f'FAIL: {e}'
            traceback.print_exc()
            break

    if max_working_batch:
        print_result(True, f"Maximum working batch size: {max_working_batch}")
    else:
        print_result(False, "No batch size worked!")

except Exception as e:
    print_result(False, f"Failed during batch size testing: {e}")
    results['test9_batch_testing'] = f'FAIL: {e}'
    traceback.print_exc()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print()
print("=" * 80)
print("DIAGNOSTIC SUMMARY")
print("=" * 80)
print()

for test, result in results.items():
    status = "✅" if result == "PASS" else "❌"
    print(f"{status} {test}: {result}")

print()
print("=" * 80)
print("SYSTEM INFORMATION")
print("=" * 80)
print()

# Python version
print(f"Python version: {sys.version}")

# Library versions
try:
    import torch
    print(f"PyTorch: {torch.__version__}")
except:
    print("PyTorch: Not installed")

try:
    import transformers
    print(f"Transformers: {transformers.__version__}")
except:
    print("Transformers: Not installed")

try:
    import datasets
    print(f"Datasets: {datasets.__version__}")
except:
    print("Datasets: Not installed")

try:
    import pyarrow
    print(f"PyArrow: {pyarrow.__version__}")
except:
    print("PyArrow: Not installed")

print()
print("=" * 80)
print("RECOMMENDATIONS")
print("=" * 80)
print()

# Analyze results and provide recommendations
if results.get('test8_all_samples') == 'PASS':
    print("✅ All tests passed! The crash must be happening later in training.")
    print("   Next: Run the actual training script with verbose logging.")
elif 'FAIL' in str(results.get('test8_all_samples')):
    print("❌ Dataset creation with 11K samples fails!")
    print("   Recommendation: Rewrite script to avoid HuggingFace datasets library.")
    print("   Use PyTorch DataLoader directly instead.")
elif 'FAIL' in str(results.get('test9_batch_testing', '')):
    print("❌ Tokenization fails at certain batch sizes!")
    print("   Recommendation: Use smaller batch size or streaming dataset.")
else:
    print("⚠️  Unclear where the crash occurs.")
    print("   Save this output and share with research assistant.")

print()
print("=" * 80)
print("DIAGNOSTIC COMPLETE")
print("=" * 80)
print()
print("Share this entire output with your research assistant!")
print()
