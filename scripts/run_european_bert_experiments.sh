#!/bin/bash
# Run European-BERT Fine-tuning on All Splits
# Date: November 28, 2025
#
# This script fine-tunes the European-pretrained BERT model
# on all 5 European dataset splits and compares to baselines.

set -e  # Exit on error

# Configuration
CONFIG_FILE="configs/european_bert_config.yaml"
SCRIPT="scripts/train_fraud_bert.py"
LOG_DIR="logs/european_bert"
RESULTS_DIR="results/european_bert/natural"

# Create directories
mkdir -p "$LOG_DIR"
mkdir -p "$RESULTS_DIR"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "================================================================================"
echo -e "${BLUE}🚀 European-BERT Fine-Tuning Experiments${NC}"
echo "================================================================================"
echo ""
echo "📁 Model:        models/european_bert (Same-domain MLM pretraining)"
echo "📊 Dataset:      European Credit Card (NATURAL template)"
echo "📈 Splits:       005, 010, 025, 050, 100"
echo "🎯 Target:       PR-AUC > 0.68 (5% improvement over vanilla BERT)"
echo "⏱️  Estimated:    4-6 hours total (45-60 min per split)"
echo ""
echo "================================================================================"
echo ""

# Check dependencies
echo -e "${BLUE}🔍 Checking dependencies...${NC}"

if [ ! -f "$CONFIG_FILE" ]; then
    echo -e "${RED}❌ Config file not found: $CONFIG_FILE${NC}"
    exit 1
fi

if [ ! -f "$SCRIPT" ]; then
    echo -e "${RED}❌ Training script not found: $SCRIPT${NC}"
    exit 1
fi

if [ ! -d "models/european_bert" ]; then
    echo -e "${RED}❌ European-BERT model not found: models/european_bert${NC}"
    exit 1
fi

echo -e "${GREEN}✅ All dependencies found${NC}"
echo ""

# Record start time
START_TIME=$(date +%s)
echo "⏰ Started at: $(date)"
echo ""

# Data splits to process
SPLITS=("005" "010" "025" "050" "100")

# Track results
declare -a PR_AUCS
declare -a FAILURES

# Process each split
for SPLIT in "${SPLITS[@]}"; do
    echo "================================================================================"
    echo -e "${BLUE}📊 Processing Split: $SPLIT${NC}"
    echo "================================================================================"
    echo ""

    # Check if data file exists
    DATA_FILE="DATA/text_datasets/european/natural/${SPLIT}.jsonl.gz"
    if [ ! -f "$DATA_FILE" ]; then
        echo -e "${RED}❌ Data file not found: $DATA_FILE${NC}"
        FAILURES+=("$SPLIT")
        continue
    fi

    # Set split-specific output directory
    SPLIT_OUTPUT_DIR="${RESULTS_DIR}/${SPLIT}"
    SPLIT_LOG_FILE="${LOG_DIR}/european_bert_${SPLIT}.log"

    echo "📂 Data:    $DATA_FILE"
    echo "📁 Output:  $SPLIT_OUTPUT_DIR"
    echo "📝 Log:     $SPLIT_LOG_FILE"
    echo ""

    # Run training
    echo -e "${YELLOW}🔄 Training European-BERT on $SPLIT split...${NC}"
    echo ""

    SPLIT_START=$(date +%s)

    if python3 "$SCRIPT" \
        --config "$CONFIG_FILE" \
        --splits "$SPLIT" \
        2>&1 | tee "$SPLIT_LOG_FILE"; then

        SPLIT_END=$(date +%s)
        SPLIT_DURATION=$((SPLIT_END - SPLIT_START))
        SPLIT_MINUTES=$((SPLIT_DURATION / 60))

        echo ""
        echo -e "${GREEN}✅ Split $SPLIT completed in ${SPLIT_MINUTES} minutes${NC}"

        # Extract PR-AUC from results if available
        if [ -f "${SPLIT_OUTPUT_DIR}/results.json" ]; then
            PR_AUC=$(python3 -c "import json; print(json.load(open('${SPLIT_OUTPUT_DIR}/results.json'))['test_pr_auc'])" 2>/dev/null || echo "N/A")
            PR_AUCS+=("$SPLIT:$PR_AUC")
            echo -e "${GREEN}📈 PR-AUC: $PR_AUC${NC}"
        fi

    else
        echo ""
        echo -e "${RED}❌ Split $SPLIT failed${NC}"
        FAILURES+=("$SPLIT")
    fi

    echo ""
done

# Calculate total time
END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))
TOTAL_HOURS=$((TOTAL_DURATION / 3600))
TOTAL_MINUTES=$(((TOTAL_DURATION % 3600) / 60))

echo "================================================================================"
echo -e "${BLUE}📊 EXPERIMENT SUMMARY${NC}"
echo "================================================================================"
echo ""
echo "⏱️  Total Time: ${TOTAL_HOURS}h ${TOTAL_MINUTES}m"
echo "⏰ Completed at: $(date)"
echo ""

# Print results table
echo "Results by Split:"
echo "----------------------------"
for RESULT in "${PR_AUCS[@]}"; do
    SPLIT=$(echo "$RESULT" | cut -d: -f1)
    PR_AUC=$(echo "$RESULT" | cut -d: -f2)
    echo "  $SPLIT: PR-AUC = $PR_AUC"
done
echo ""

# Print failures if any
if [ ${#FAILURES[@]} -gt 0 ]; then
    echo -e "${YELLOW}⚠️  Failed Splits: ${FAILURES[*]}${NC}"
    echo ""
fi

# Compare to baselines
echo "================================================================================"
echo -e "${BLUE}📊 COMPARISON TO BASELINES${NC}"
echo "================================================================================"
echo ""
echo "Model                  | Avg PR-AUC | Notes"
echo "---------------------- | ---------- | -------------------------"
echo "XGBoost                | 0.872      | ✅ Best (tree-based)"
echo "Vanilla BERT           | 0.663      | ✅ Baseline (no pretraining)"
echo "IEEE-BERT              | 0.639      | ❌ Negative transfer"
echo "European-BERT          | [TBD]      | 🔄 Results above"
echo ""

# Calculate average if we have results
if [ ${#PR_AUCS[@]} -gt 0 ]; then
    AVG_PR_AUC=$(python3 -c "
results = ['${PR_AUCS[@]}']
aucs = [float(r.split(':')[1]) for r in results if r.split(':')[1] != 'N/A']
print(f'{sum(aucs)/len(aucs):.3f}' if aucs else 'N/A')
" 2>/dev/null || echo "N/A")

    echo -e "${GREEN}Average European-BERT PR-AUC: $AVG_PR_AUC${NC}"
    echo ""

    # Comparison
    if [ "$AVG_PR_AUC" != "N/A" ]; then
        VANILLA_DIFF=$(python3 -c "print(f'{($AVG_PR_AUC - 0.663) / 0.663 * 100:+.1f}%')" 2>/dev/null || echo "N/A")
        IEEE_DIFF=$(python3 -c "print(f'{($AVG_PR_AUC - 0.639) / 0.639 * 100:+.1f}%')" 2>/dev/null || echo "N/A")

        echo "Improvement over Vanilla BERT: $VANILLA_DIFF"
        echo "Improvement over IEEE-BERT:    $IEEE_DIFF"
        echo ""
    fi
fi

echo "================================================================================"
echo -e "${BLUE}📁 OUTPUT LOCATIONS${NC}"
echo "================================================================================"
echo ""
echo "Results:       $RESULTS_DIR"
echo "Logs:          $LOG_DIR"
echo "Models:        $RESULTS_DIR/{005,010,025,050,100}/"
echo ""

echo "================================================================================"
echo -e "${BLUE}🎯 NEXT STEPS${NC}"
echo "================================================================================"
echo ""
echo "1. Review results in: $RESULTS_DIR"
echo "2. Compare to vanilla BERT and IEEE-BERT"
echo "3. Document findings in report"
echo "4. Analyze why European-BERT performed as it did"
echo ""

# Exit status
if [ ${#FAILURES[@]} -gt 0 ]; then
    echo -e "${YELLOW}⚠️  Some experiments failed. Check logs for details.${NC}"
    exit 1
else
    echo -e "${GREEN}✅ All experiments completed successfully!${NC}"
    exit 0
fi
