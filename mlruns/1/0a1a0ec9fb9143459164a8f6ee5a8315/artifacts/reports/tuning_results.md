# Temporal Hyperparameter Tuning

Parameters were selected using two rolling time validation folds. The Q4 test cohort was not used for tuning.

| Model family | Parameters | Mean validation PR-AUC | Mean validation ROC-AUC | Best epoch(s) |
|:--|:--|--:|--:|:--|
| PyTorch MLP | `{"dropout": 0.2, "epochs": 40, "hidden_sizes": [64, 32], "patience": 7}` | 0.3175 | 0.7157 | 4, 6 |
| PyTorch MLP | `{"dropout": 0.2, "epochs": 40, "hidden_sizes": [32, 16], "patience": 7}` | 0.3143 | 0.7137 | 6, 7 |
| LR Full Oversampled | `{"c": 0.1, "class_weight": null, "oversample": true}` | 0.3129 | 0.7123 | - |
| LR Full Weighted | `{"c": 0.1, "class_weight": "balanced"}` | 0.3129 | 0.7133 | - |
| LR Full Oversampled | `{"c": 1.0, "class_weight": null, "oversample": true}` | 0.3124 | 0.7123 | - |
| LR Full Weighted | `{"c": 1.0, "class_weight": "balanced"}` | 0.3120 | 0.7132 | - |
| LR Full Weighted | `{"c": 10.0, "class_weight": "balanced"}` | 0.3119 | 0.7132 | - |
| XGBoost | `{"max_depth": 3, "n_estimators": 250}` | 0.3088 | 0.7118 | - |
| LightGBM | `{"n_estimators": 300, "num_leaves": 15}` | 0.2988 | 0.7009 | - |
| XGBoost | `{"max_depth": 5, "n_estimators": 250}` | 0.2981 | 0.7028 | - |
| LightGBM | `{"n_estimators": 300, "num_leaves": 31}` | 0.2935 | 0.6949 | - |
| LR Baseline RFM | `{"c": 0.1, "class_weight": "balanced"}` | 0.2537 | 0.6234 | - |
| LR Baseline RFM | `{"c": 1.0, "class_weight": "balanced"}` | 0.2536 | 0.6234 | - |
