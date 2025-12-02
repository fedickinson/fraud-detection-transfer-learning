# Results Directory

This directory will contain model training results when you run the experiments.

## Expected Structure

After running experiments, you'll see:

```
results/
├── xgboost_baseline/        # Baseline XGBoost results
│   └── split_XXX/           # Results for each data split (005, 010, 025, 050, 100)
│       ├── metrics.json     # Performance metrics
│       └── model.pkl        # Saved model
│
├── xgboost_tuned/          # Tuned XGBoost results
│   └── split_XXX/
│       ├── metrics.json
│       ├── model.pkl
│       └── best_params.json
│
└── bert/                   # BERT fine-tuning results
    └── split_XXX/
        ├── metrics.json
        └── checkpoints/
```

## Metrics Format

The `metrics.json` files will contain:
- PR-AUC (primary metric)
- ROC-AUC
- F1 Score
- Precision
- Recall
- Confusion Matrix
