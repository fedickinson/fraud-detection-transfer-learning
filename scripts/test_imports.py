#!/usr/bin/env python3
"""
Test where ALBERT crashes - during import or loading
"""

print("=" * 80)
print("TESTING IMPORTS - WHERE DOES IT CRASH?")
print("=" * 80)

print("\n1. Testing basic imports...")
try:
    import torch
    print("✅ torch imported")
except Exception as e:
    print(f"❌ torch failed: {e}")
    exit(1)

try:
    from transformers import AutoModelForSequenceClassification
    print("✅ AutoModelForSequenceClassification imported")
except Exception as e:
    print(f"❌ AutoModelForSequenceClassification failed: {e}")
    exit(1)

print("\n2. Testing ALBERT-specific imports...")
try:
    from transformers import AlbertConfig
    print("✅ AlbertConfig imported")
except Exception as e:
    print(f"❌ AlbertConfig failed: {e}")
    exit(1)

try:
    from transformers import AlbertModel
    print("✅ AlbertModel imported (THIS MIGHT CRASH)")
except Exception as e:
    print(f"❌ AlbertModel failed: {e}")
    exit(1)

try:
    from transformers import AlbertForSequenceClassification
    print("✅ AlbertForSequenceClassification imported (THIS MIGHT CRASH)")
except Exception as e:
    print(f"❌ AlbertForSequenceClassification failed: {e}")
    exit(1)

print("\n3. Testing DistilBERT imports (should work)...")
try:
    from transformers import DistilBertForSequenceClassification
    print("✅ DistilBertForSequenceClassification imported")
except Exception as e:
    print(f"❌ DistilBertForSequenceClassification failed: {e}")

print("\n4. Testing actual DistilBERT loading...")
try:
    from transformers import AutoModelForSequenceClassification
    print("Loading DistilBERT...")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    print(f"✅ DistilBERT loaded successfully: {sum(p.numel() for p in model.parameters()):,} params")
    del model
except Exception as e:
    print(f"❌ DistilBERT loading failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("DIAGNOSIS COMPLETE")
print("=" * 80)
print()
print("If the crash happened during ALBERT import:")
print("  → ALBERT is fundamentally broken on this system")
print("  → Switch to DistilBERT immediately")
print()
print("If imports succeeded but loading failed:")
print("  → We can try alternative loading strategies")
print()
