#!/bin/bash
# Run ALBERT on individual splits sequentially
# Avoids memory issues by running one at a time

set -e  # Exit on error

cd /workspace/dl_final_proj

echo "================================================================================"
echo "ALBERT TRAINING - SEQUENTIAL EXECUTION"
echo "================================================================================"
echo ""
echo "Running 5 splits sequentially to avoid memory issues"
echo ""

# Split 005 (15 min)
echo "================================================================================"
echo "SPLIT 005 - Starting..."
echo "================================================================================"
python scripts/train_albert.py --config configs/albert_config_005.yaml
echo "✅ Split 005 complete!"
echo ""
sleep 5  # Brief pause to clear memory

# Split 010 (25 min)
echo "================================================================================"
echo "SPLIT 010 - Starting..."
echo "================================================================================"
python scripts/train_albert.py --config configs/albert_config_010.yaml
echo "✅ Split 010 complete!"
echo ""
sleep 5

# Split 025 (45 min)
echo "================================================================================"
echo "SPLIT 025 - Starting..."
echo "================================================================================"
python scripts/train_albert.py --config configs/albert_config_025.yaml
echo "✅ Split 025 complete!"
echo ""
sleep 5

# Split 050 (1.5 hr)
echo "================================================================================"
echo "SPLIT 050 - Starting..."
echo "================================================================================"
python scripts/train_albert.py --config configs/albert_config_050.yaml
echo "✅ Split 050 complete!"
echo ""
sleep 5

# Split 100 (2.5 hr)
echo "================================================================================"
echo "SPLIT 100 - Starting..."
echo "================================================================================"
python scripts/train_albert.py --config configs/albert_config_100.yaml
echo "✅ Split 100 complete!"
echo ""

echo "================================================================================"
echo "ALL SPLITS COMPLETE!"
echo "================================================================================"
echo ""
echo "Results saved to: results/albert/natural/"
echo ""
echo "Individual result files:"
ls -lh results/albert/natural/*/all_results.json
echo ""
echo "Combine results with:"
echo "  python -c \"import json, glob; results = {f.split('/')[3]: json.load(open(f)) for f in glob.glob('results/albert/natural/*/all_results.json')}; print(json.dumps(results, indent=2))\""
echo ""
