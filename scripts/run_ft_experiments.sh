#!/bin/bash
# FT-Transformer V2 Experimental Training Runner
# Runs priority experiments sequentially
# Date: November 28, 2025

set -e  # Exit on error

echo "========================================================================"
echo "FT-TRANSFORMER V2 - EXPERIMENTAL TRAINING"
echo "Class Imbalance Experiments"
echo "========================================================================"

# Check if we're in the right directory
if [ ! -d "scripts" ] || [ ! -d "configs" ]; then
    echo "ERROR: Must run from project root directory"
    exit 1
fi

# Create results directory
mkdir -p results/ft_transformer_v2

echo ""
echo "========================================================================"
echo "PHASE 1: QUICK DIAGNOSTICS (1-2 hours)"
echo "========================================================================"

# Experiment 1.1: Batch reduction + no weighting
echo ""
echo "------------------------------------------------------------------------"
echo "Running Experiment 1.1: Batch Size Reduction + No Weighting"
echo "Expected runtime: ~15-20 min"
echo "------------------------------------------------------------------------"
python3 scripts/train_ft_transformer_v2.py \
    --config configs/ft_transformer_experiments/exp_1_1_batch_reduction.yaml \
    --experiment-id exp_1_1

# Experiment 1.2: Architecture reduction
echo ""
echo "------------------------------------------------------------------------"
echo "Running Experiment 1.2: Architecture Reduction"
echo "Expected runtime: ~10-15 min (smaller model)"
echo "------------------------------------------------------------------------"
python3 scripts/train_ft_transformer_v2.py \
    --config configs/ft_transformer_experiments/exp_1_2_architecture_reduction.yaml \
    --experiment-id exp_1_2

echo ""
echo "========================================================================"
echo "PHASE 2: SAMPLING EXPERIMENTS (1-2 hours)"
echo "========================================================================"

# Experiment 3.1: Undersampling 20:1
echo ""
echo "------------------------------------------------------------------------"
echo "Running Experiment 3.1: Undersampling (20:1)"
echo "Expected runtime: ~8-10 min (less data)"
echo "------------------------------------------------------------------------"
python3 scripts/train_ft_transformer_v2.py \
    --config configs/ft_transformer_experiments/exp_3_1_undersampling_20to1.yaml \
    --experiment-id exp_3_1

# Experiment 3.2: Undersampling 10:1
echo ""
echo "------------------------------------------------------------------------"
echo "Running Experiment 3.2: Undersampling (10:1)"
echo "Expected runtime: ~5-8 min (even less data)"
echo "------------------------------------------------------------------------"
python3 scripts/train_ft_transformer_v2.py \
    --config configs/ft_transformer_experiments/exp_3_2_undersampling_10to1.yaml \
    --experiment-id exp_3_2

echo ""
echo "========================================================================"
echo "ALL EXPERIMENTS COMPLETE!"
echo "========================================================================"

# Generate summary report
echo ""
echo "Generating summary report..."
python3 - <<'PYTHON'
import json
from pathlib import Path

# Collect all results
results_dir = Path("results/ft_transformer_v2")
experiments = ["exp_1_1", "exp_1_2", "exp_3_1", "exp_3_2"]

print("\n" + "="*80)
print("EXPERIMENTAL RESULTS SUMMARY")
print("="*80)
print("\n| Exp ID | Description | Test PR-AUC | Test ROC-AUC | Time (min) |")
print("|--------|-------------|-------------|--------------|------------|")

all_results = []
for exp_id in experiments:
    results_file = results_dir / exp_id / "results.json"
    if results_file.exists():
        with open(results_file) as f:
            result = json.load(f)
            all_results.append(result)

            desc = result['description'][:30] + "..." if len(result['description']) > 30 else result['description']
            pr_auc = result['test_pr_auc']
            roc_auc = result['test_roc_auc']
            time_min = result['training_time_min']

            print(f"| {exp_id} | {desc:30} | {pr_auc:.4f} | {roc_auc:.4f} | {time_min:5.1f} |")
    else:
        print(f"| {exp_id} | NOT FOUND | - | - | - |")

# Find best experiment
if all_results:
    best = max(all_results, key=lambda x: x['test_pr_auc'])
    print("\n" + "="*80)
    print(f"BEST EXPERIMENT: {best['experiment_id']}")
    print(f"Test PR-AUC: {best['test_pr_auc']:.4f}")
    print(f"Description: {best['description']}")
    print("="*80)

    # Compare to baselines
    xgb_baseline = 0.851
    bert_baseline = 0.663

    print("\nComparison to baselines:")
    print(f"  vs XGBoost (0.851):     {100*(best['test_pr_auc']-xgb_baseline)/xgb_baseline:+.1f}%")
    print(f"  vs BERT (0.663):        {100*(best['test_pr_auc']-bert_baseline)/bert_baseline:+.1f}%")

    if best['test_pr_auc'] >= 0.3:
        print("\n✅ SUCCESS: Functional model achieved!")
    if best['test_pr_auc'] >= 0.5:
        print("✅ GOOD: Strong performance!")
    if best['test_pr_auc'] >= bert_baseline:
        print("✅ EXCELLENT: Beats BERT!")
    if best['test_pr_auc'] >= xgb_baseline * 0.95:
        print("✅ OUTSTANDING: Competitive with XGBoost!")

PYTHON

echo ""
echo "Results saved to: results/ft_transformer_v2/"
echo ""
echo "Next steps:"
echo "1. Review results in results/ft_transformer_v2/*/results.json"
echo "2. If best PR-AUC > 0.5, validate on 100 split"
echo "3. Update experimental plan document with findings"
echo ""
echo "Training complete! 🎉"
