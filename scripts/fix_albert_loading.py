#!/usr/bin/env python3
"""
Test ALBERT Loading Fixes for std::bad_alloc Issue

This script tests multiple solutions for the known ALBERT loading crash
with Python 3.12 and SentencePiece.

Usage:
    python scripts/fix_albert_loading.py
"""

import sys
import os

print("=" * 80)
print("ALBERT LOADING FIX TEST")
print("=" * 80)
print()

# Check environment
print("Environment Info:")
print(f"Python: {sys.version}")

try:
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except:
    print("PyTorch: Not installed")

try:
    import sentencepiece
    print(f"SentencePiece: {sentencepiece.__version__}")
except:
    print("SentencePiece: Not installed")

try:
    import transformers
    print(f"Transformers: {transformers.__version__}")
except:
    print("Transformers: Not installed")

print()

# ============================================================================
# FIX 1: Upgrade SentencePiece
# ============================================================================
print("=" * 80)
print("FIX 1: Checking SentencePiece Version")
print("=" * 80)

try:
    import sentencepiece
    version = sentencepiece.__version__
    print(f"Current SentencePiece version: {version}")

    # Check if version is >= 0.2.0
    major, minor = map(int, version.split('.')[:2])
    if major > 0 or (major == 0 and minor >= 2):
        print("✅ SentencePiece >= 0.2.0 (should work with Python 3.12)")
    else:
        print("⚠️  SentencePiece < 0.2.0 (may have issues with Python 3.12)")
        print("   Run: pip install --upgrade sentencepiece>=0.2.0")
except Exception as e:
    print(f"❌ Error checking SentencePiece: {e}")

print()

# ============================================================================
# FIX 2: Force CPU Loading
# ============================================================================
print("=" * 80)
print("FIX 2: Testing CPU Loading Strategy")
print("=" * 80)

try:
    import torch
    from transformers import AutoModelForSequenceClassification

    print("Clearing GPU cache...")
    torch.cuda.empty_cache()

    print("Loading ALBERT on CPU first...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "albert-base-v2",
        num_labels=2,
        device_map="cpu",
        low_cpu_mem_usage=True
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model loaded on CPU ({num_params:,} parameters)")

    print("Moving model to GPU...")
    model = model.to("cuda")
    print("✅ Model successfully moved to GPU!")

    print()
    print("🎉 SUCCESS! CPU loading strategy works!")
    print()
    print("Use this in your training script:")
    print("  model = AutoModelForSequenceClassification.from_pretrained(")
    print("      'albert-base-v2',")
    print("      num_labels=2,")
    print("      device_map='cpu',")
    print("      low_cpu_mem_usage=True")
    print("  )")
    print("  model = model.to('cuda')")

    # Clean up
    del model
    torch.cuda.empty_cache()

except Exception as e:
    print(f"❌ CPU loading failed: {e}")
    import traceback
    traceback.print_exc()

print()

# ============================================================================
# FIX 3: CUDA Memory Allocator Config
# ============================================================================
print("=" * 80)
print("FIX 3: Testing CUDA Memory Allocator Config")
print("=" * 80)

try:
    import os
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,garbage_collection_threshold:0.7"

    import torch
    from transformers import AutoModelForSequenceClassification

    print("Set PYTORCH_CUDA_ALLOC_CONF environment variable")
    print("Clearing GPU cache...")
    torch.cuda.empty_cache()

    print("Loading ALBERT with custom allocator config...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "albert-base-v2",
        num_labels=2,
        device_map="cpu",
        low_cpu_mem_usage=True
    )
    model = model.to("cuda")

    print("✅ Model loaded with custom allocator config!")

    # Clean up
    del model
    torch.cuda.empty_cache()

except Exception as e:
    print(f"❌ Allocator config failed: {e}")
    import traceback
    traceback.print_exc()

print()

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 80)
print("SUMMARY")
print("=" * 80)
print()
print("If CPU loading worked, update your training script to use:")
print()
print("  import torch")
print("  from transformers import AutoModelForSequenceClassification")
print()
print("  # Force CPU loading to avoid std::bad_alloc")
print("  model = AutoModelForSequenceClassification.from_pretrained(")
print("      model_name,")
print("      num_labels=config['model']['num_labels'],")
print("      device_map='cpu',")
print("      low_cpu_mem_usage=True")
print("  )")
print()
print("  # Move to GPU after loading")
print("  model = model.to('cuda')")
print()
print("=" * 80)
