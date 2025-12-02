#!/usr/bin/env python3
"""
Phase 1 Step 3: Validate Text Conversions
Validates European dataset quality before upload
"""

import json
import gzip
import os
from pathlib import Path
import pandas as pd

# Setup paths
project_root = Path(__file__).parent.parent
text_data_dir = project_root / "DATA" / "text_datasets" / "european"

print("=" * 60)
print("PHASE 1: TEXT CONVERSION VALIDATION")
print("=" * 60)
print(f"\n📁 Data directory: {text_data_dir}\n")

# Configuration
splits = ['005', '010', '025', '050', '100', 'test']
templates = ['simple', 'natural']

# Load summaries
print("Step 1: Loading conversion summaries...\n")
summaries = {}
missing_files = []

for template in templates:
    summaries[template] = {}
    for split in splits:
        summary_path = text_data_dir / template / f"summary_{split}.json"
        if summary_path.exists():
            with open(summary_path, 'r') as f:
                summaries[template][split] = json.load(f)
            print(f"  ✅ Loaded {template}/{split}")
        else:
            print(f"  ❌ Missing {template}/{split}")
            missing_files.append(f"{template}/{split}")

print(f"\nTotal summaries loaded: {sum(len(s) for s in summaries.values())}/12")

if missing_files:
    print(f"\n⚠️  WARNING: Missing {len(missing_files)} files:")
    for f in missing_files:
        print(f"     - {f}")
    print("\n")

# Token Statistics
print("\n" + "=" * 60)
print("Step 2: Token Statistics Analysis")
print("=" * 60 + "\n")

rows = []
for template in templates:
    for split in splits:
        if split in summaries[template]:
            s = summaries[template][split]
            rows.append({
                'Template': template.capitalize(),
                'Split': split,
                'Samples': f"{s['total_samples']:,}",
                'Mean': f"{s['token_stats']['mean']:.1f}",
                'Median': s['token_stats']['median'],
                'Max': s['token_stats']['max'],
                '95th': s['token_stats']['percentile_95'],
                'Trunc': s['truncation']['samples_truncated'],
                'Trunc%': f"{s['truncation']['truncation_percentage']:.2f}%"
            })

df_stats = pd.DataFrame(rows)
print(df_stats.to_string(index=False))

# Quality checks
print("\n" + "=" * 60)
print("Step 3: Quality Checks")
print("=" * 60 + "\n")

max_tokens = max(int(row['Max']) for row in rows)
total_truncated = sum(int(row['Trunc']) for row in rows)
avg_mean = sum(float(row['Mean']) for row in rows) / len(rows)

checks = [
    ("All 12 files present", len(missing_files) == 0),
    ("Max tokens < 510", max_tokens <= 510),
    ("No truncation", total_truncated == 0),
    ("Reasonable mean tokens (240-260)", 240 <= avg_mean <= 260),
]

for check_name, passed in checks:
    status = "✅" if passed else "❌"
    print(f"  {status} {check_name}")

# Template comparison
print("\n" + "=" * 60)
print("Step 4: Template Comparison")
print("=" * 60 + "\n")

comparison_rows = []
for split in splits:
    if split in summaries['simple'] and split in summaries['natural']:
        simple_mean = summaries['simple'][split]['token_stats']['mean']
        natural_mean = summaries['natural'][split]['token_stats']['mean']
        diff = natural_mean - simple_mean
        
        comparison_rows.append({
            'Split': split,
            'Simple': f"{simple_mean:.1f}",
            'Natural': f"{natural_mean:.1f}",
            'Diff': f"{diff:.1f}",
            '% Longer': f"{(diff/simple_mean)*100:.2f}%"
        })

df_comparison = pd.DataFrame(comparison_rows)
print(df_comparison.to_string(index=False))

# File sizes
print("\n" + "=" * 60)
print("Step 5: File Sizes & Upload Estimate")
print("=" * 60 + "\n")

total_size_mb = 0
for template in templates:
    template_size = 0
    print(f"{template.upper()} Template:")
    
    for split in splits:
        data_path = text_data_dir / template / f"{split}.jsonl.gz"
        if data_path.exists():
            size_mb = os.path.getsize(data_path) / (1024 * 1024)
            template_size += size_mb
            print(f"  {split}.jsonl.gz: {size_mb:.2f} MB")
    
    print(f"  Subtotal: {template_size:.2f} MB\n")
    total_size_mb += template_size

print(f"📊 TOTAL SIZE: {total_size_mb:.2f} MB")
print(f"⏱️  Estimated upload time: {int(total_size_mb / 10)}-{int(total_size_mb / 5)} minutes")
print(f"   (assuming 5-10 MB/s upload speed)\n")

# Sample preview
print("=" * 60)
print("Step 6: Sample Preview")
print("=" * 60 + "\n")

for template in templates:
    data_path = text_data_dir / template / "005.jsonl.gz"
    
    if data_path.exists():
        with gzip.open(data_path, 'rt') as f:
            sample = json.loads(f.readline())
        
        print(f"{template.upper()} TEMPLATE:")
        print(f"  Label: {sample['label']}")
        print(f"  Text preview: {sample['text'][:200]}...")
        print(f"  Text length: {len(sample['text'])} chars\n")

# Final summary
print("=" * 60)
print("FINAL VALIDATION SUMMARY")
print("=" * 60 + "\n")

all_checks_passed = all(passed for _, passed in checks)

if all_checks_passed:
    print("🎉 ALL QUALITY CHECKS PASSED!")
    print("\n✅ European dataset is READY for upload to Google Drive")
    print("\n📋 Next Steps:")
    print("   1. Create Google Drive folder:")
    print("      MyDrive/fraud_detection/text_datasets/european/")
    print("   2. Upload both simple/ and natural/ folders")
    print("   3. Run validation in Google Colab (see phase1_next_steps.md)")
    print("   4. Wait for partner to complete IEEE conversion")
    print("\n💡 Recommendation:")
    print("   Both templates have excellent quality - upload both for")
    print("   comparison in Phase 3 experiments")
else:
    print("⚠️  SOME QUALITY CHECKS FAILED")
    print("\nPlease review the issues above before uploading.")
    print("Check DOCS/phase1_next_steps.md for troubleshooting.")

print("\n" + "=" * 60)
print("Validation complete!")
print("=" * 60)

