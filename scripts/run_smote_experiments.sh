#!/bin/bash
# SMOTE Oversampling Experiments for FT-Transformer
# Run after initial experiments to compare oversampling vs undersampling
# Date: November 28, 2025

set -e  # Exit on error

echo "========================================================================"
echo "FT-TRANSFORMER - SMOTE OVERSAMPLING EXPERIMENTS"
echo "========================================================================"

# Check if we're in the right directory
if [ ! -d "scripts" ] || [ ! -d "configs" ]; then
    echo "ERROR: Must run from project root directory"
    exit 1
fi

# Check if imbalanced-learn is installed
python3 -c "import imblearn" 2>/dev/null || {
    echo "ERROR: imbalanced-learn not installed!"
    echo "Installing now..."
    pip install imbalanced-learn
}

echo ""
echo "📊 Checking previous results for context..."
echo ""

# Show undersampling results if available
if [ -f "results/ft_transformer_v2/exp_3_1/results.json" ]; then
    echo "Exp 3.1 (Undersample 20:1):"
    cat results/ft_transformer_v2/exp_3_1/results.json | grep "test_pr_auc" || true
fi

if [ -f "results/ft_transformer_v2/exp_3_2/results.json" ]; then
    echo "Exp 3.2 (Undersample 10:1):"
    cat results/ft_transformer_v2/exp_3_2/results.json | grep "test_pr_auc" || true
fi

echo ""
echo "========================================================================"
echo "SMOTE EXPERIMENTS"
echo "========================================================================"

# Experiment 3.3: SMOTE 10% fraud ratio
echo ""
echo "------------------------------------------------------------------------"
echo "Running Experiment 3.3: SMOTE Oversampling (10% fraud)"
echo "Expected runtime: ~10-15 min (more training data)"
echo "------------------------------------------------------------------------"
python3 scripts/train_ft_transformer_v2.py \
    --config configs/ft_transformer_experiments/exp_3_3_smote_10pct.yaml \
    --experiment-id exp_3_3

# Experiment 3.4: SMOTE 5% fraud ratio
echo ""
echo "------------------------------------------------------------------------"
echo "Running Experiment 3.4: SMOTE Oversampling (5% fraud, conservative)"
echo "Expected runtime: ~8-12 min"
echo "------------------------------------------------------------------------"
python3 scripts/train_ft_transformer_v2.py \
    --config configs/ft_transformer_experiments/exp_3_4_smote_5pct.yaml \
    --experiment-id exp_3_4

echo ""
echo "========================================================================"
echo "SMOTE EXPERIMENTS COMPLETE!"
echo "========================================================================"

# Generate comparison report
echo ""
echo "Generating comparison report..."
python3 - <<'PYTHON'
import json
from pathlib import Path

results_dir = Path("results/ft_transformer_v2")

print("\n" + "="*90)
print("SAMPLING STRATEGIES COMPARISON")
print("="*90)
print("\n| Exp ID | Strategy | Target Ratio | Test PR-AUC | Test ROC-AUC | Time (min) |")
print("|--------|----------|--------------|-------------|--------------|------------|")

experiments = [
    ("exp_3_1", "Undersample"),
    ("exp_3_2", "Undersample"),
    ("exp_3_3", "SMOTE"),
    ("exp_3_4", "SMOTE"),
]

all_results = []
for exp_id, strategy in experiments:
    results_file = results_dir / exp_id / "results.json"
    if results_file.exists():
        with open(results_file) as f:
            result = json.load(f)
            all_results.append(result)

            # Extract target ratio from config
            sampling_config = result.get('config_summary', {}).get('sampling', 'none')
            pr_auc = result['test_pr_auc']
            roc_auc = result['test_roc_auc']
            time_min = result['training_time_min']

            # Format ratio display
            if exp_id == "exp_3_1":
                ratio_str = "20:1"
            elif exp_id == "exp_3_2":
                ratio_str = "10:1"
            elif exp_id == "exp_3_3":
                ratio_str = "10% fraud"
            elif exp_id == "exp_3_4":
                ratio_str = "5% fraud"
            else:
                ratio_str = "-"

            print(f"| {exp_id} | {strategy:12} | {ratio_str:12} | {pr_auc:.4f} | {roc_auc:.4f} | {time_min:5.1f} |")

if all_results:
    # Find best sampling strategy
    best = max(all_results, key=lambda x: x['test_pr_auc'])
    print("\n" + "="*90)
    print(f"BEST SAMPLING STRATEGY: {best['experiment_id']}")
    print(f"Test PR-AUC: {best['test_pr_auc']:.4f}")
    print("="*90)

    # Compare to baselines
    xgb_baseline = 0.851
    bert_baseline = 0.663

    print("\n📊 Performance Summary:")
    print(f"  Best FT-Transformer:  {best['test_pr_auc']:.4f}")
    print(f"  XGBoost baseline:     {xgb_baseline:.4f}")
    print(f"  BERT baseline:        {bert_baseline:.4f}")
    print(f"\n  Gap to XGBoost:       {100*(best['test_pr_auc']-xgb_baseline)/xgb_baseline:+.1f}%")
    print(f"  Gap to BERT:          {100*(best['test_pr_auc']-bert_baseline)/bert_baseline:+.1f}%")

    print("\n💡 Key Insights:")
    if best['test_pr_auc'] >= bert_baseline:
        print("  ✅ FT-Transformer beats BERT with proper sampling!")
    if best['test_pr_auc'] >= 0.5:
        print("  ✅ Sampling strategies significantly improve performance")
    if best['test_pr_auc'] < xgb_baseline:
        print("  ⚠️  XGBoost still outperforms - tree-based methods better for extreme imbalance")

    # Undersampling vs Oversampling
    undersample_results = [r for r in all_results if r['experiment_id'] in ['exp_3_1', 'exp_3_2']]
    oversample_results = [r for r in all_results if r['experiment_id'] in ['exp_3_3', 'exp_3_4']]

    if undersample_results and oversample_results:
        best_under = max(undersample_results, key=lambda x: x['test_pr_auc'])
        best_over = max(oversample_results, key=lambda x: x['test_pr_auc'])

        print(f"\n  Best Undersampling:   {best_under['test_pr_auc']:.4f} ({best_under['experiment_id']})")
        print(f"  Best Oversampling:    {best_over['test_pr_auc']:.4f} ({best_over['experiment_id']})")

        if best_over['test_pr_auc'] > best_under['test_pr_auc']:
            diff = 100 * (best_over['test_pr_auc'] - best_under['test_pr_auc']) / best_under['test_pr_auc']
            print(f"  → SMOTE wins by {diff:.1f}%!")
        else:
            diff = 100 * (best_under['test_pr_auc'] - best_over['test_pr_auc']) / best_over['test_pr_auc']
            print(f"  → Undersampling wins by {diff:.1f}%!")

PYTHON

echo ""
echo "✅ All experiments complete!"
echo ""
echo "Results saved to: results/ft_transformer_v2/"
echo ""
echo "Next steps:"
echo "1. Review detailed results in results/ft_transformer_v2/*/results.json"
echo "2. Use findings for project report discussion section"
echo "3. Compare to XGBoost (0.851) and BERT (0.663) baselines"
echo ""
