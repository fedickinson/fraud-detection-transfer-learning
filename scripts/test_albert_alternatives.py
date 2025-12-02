#!/usr/bin/env python3
"""
Test Alternative ALBERT Loading Strategies
Tries multiple workarounds for std::bad_alloc crash

Usage:
    python scripts/test_albert_alternatives.py
"""

import torch
from transformers import (
    AlbertModel,
    AlbertConfig,
    AlbertForSequenceClassification,
    AutoModelForSequenceClassification
)

print("=" * 80)
print("TESTING ALBERT ALTERNATIVE LOADING STRATEGIES")
print("=" * 80)
print()

success = False

# ============================================================================
# TEST 1: Load config, base model, then add classification head manually
# ============================================================================
print("TEST 1: Manual assembly (config + base model + classification head)")
print("-" * 80)

try:
    print("Step 1: Loading config only...")
    config = AlbertConfig.from_pretrained("albert-base-v2")
    config.num_labels = 2
    print(f"✅ Config loaded: {config.num_hidden_layers} layers, {config.hidden_size} hidden size")

    print("\nStep 2: Loading base model (no classification head)...")
    base_model = AlbertModel.from_pretrained("albert-base-v2")
    num_params = sum(p.numel() for p in base_model.parameters())
    print(f"✅ Base model loaded: {num_params:,} parameters")

    print("\nStep 3: Creating classification model from config...")
    model = AlbertForSequenceClassification(config)
    print("✅ Classification model shell created")

    print("\nStep 4: Copying base model weights...")
    model.albert = base_model
    print("✅ Weights transferred")

    print("\nStep 5: Moving to GPU...")
    model = model.to("cuda")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model on GPU: {total_params:,} parameters")

    print("\n🎉 TEST 1 SUCCESS! Manual assembly works!")
    success = True

    # Clean up
    del model, base_model
    torch.cuda.empty_cache()

except Exception as e:
    print(f"\n❌ TEST 1 FAILED: {e}")
    import traceback
    traceback.print_exc()

print()

# ============================================================================
# TEST 2: Try ALBERT v1 instead of v2
# ============================================================================
if not success:
    print("TEST 2: Try albert-base-v1 instead of v2")
    print("-" * 80)

    try:
        print("Loading albert-base-v1...")
        model = AutoModelForSequenceClassification.from_pretrained(
            "albert-base-v1",
            num_labels=2,
            device_map="cpu"
        )
        print("✅ Loaded on CPU, moving to GPU...")
        model = model.to("cuda")
        num_params = sum(p.numel() for p in model.parameters())
        print(f"✅ albert-base-v1 works: {num_params:,} parameters")

        print("\n🎉 TEST 2 SUCCESS! Use albert-base-v1 instead!")
        success = True

        del model
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"\n❌ TEST 2 FAILED: {e}")

    print()

# ============================================================================
# TEST 3: Try fine-tuned ALBERT from different source
# ============================================================================
if not success:
    print("TEST 3: Try pre-fine-tuned ALBERT checkpoint")
    print("-" * 80)

    alternative_models = [
        "textattack/albert-base-v2-imdb",
        "textattack/albert-base-v2-yelp-polarity"
    ]

    for model_name in alternative_models:
        try:
            print(f"\nTrying {model_name}...")
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=2,
                device_map="cpu"
            )
            model = model.to("cuda")
            num_params = sum(p.numel() for p in model.parameters())
            print(f"✅ {model_name} works: {num_params:,} parameters")

            print(f"\n🎉 TEST 3 SUCCESS! Use {model_name}!")
            success = True

            del model
            torch.cuda.empty_cache()
            break

        except Exception as e:
            print(f"❌ {model_name} failed: {e}")

    print()

# ============================================================================
# TEST 4: Test DistilBERT as fallback
# ============================================================================
print("TEST 4: DistilBERT (fallback option)")
print("-" * 80)

try:
    print("Loading distilbert-base-uncased...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2
    )
    num_params = sum(p.numel() for p in model.parameters())
    print(f"✅ DistilBERT works: {num_params:,} parameters")
    print("   (66M params, 6 layers, 2x faster than BERT)")

    del model
    torch.cuda.empty_cache()

    if not success:
        print("\n⚠️  RECOMMENDATION: Use DistilBERT instead of ALBERT")
        print("   - Still tests parameter efficiency (66M vs 109M)")
        print("   - Different technique (distillation vs parameter sharing)")
        print("   - No loading issues")

except Exception as e:
    print(f"❌ Even DistilBERT failed: {e}")

print()

# ============================================================================
# FINAL RECOMMENDATION
# ============================================================================
print("=" * 80)
print("FINAL RECOMMENDATION")
print("=" * 80)
print()

if success:
    print("✅ An ALBERT variant works! Use the successful method above.")
    print()
    print("Next steps:")
    print("1. Update train_albert.py to use the working loading strategy")
    print("2. Run ALBERT experiment")
else:
    print("❌ No ALBERT variant works on this system")
    print()
    print("RECOMMENDATION: Switch to DistilBERT")
    print()
    print("DistilBERT still tests your hypothesis:")
    print("- Does a smaller model (66M params) help with small data?")
    print("- Different technique but same research question")
    print("- Will work immediately")
    print()
    print("Would you like to:")
    print("A) Debug ALBERT further (contact HuggingFace/PyTorch support)")
    print("B) Switch to DistilBERT (continue experiment now)")

print()
print("=" * 80)
