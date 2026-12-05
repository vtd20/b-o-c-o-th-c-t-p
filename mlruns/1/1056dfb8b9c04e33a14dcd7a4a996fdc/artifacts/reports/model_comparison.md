# Model Comparison on the Q4 Test Cohort

Model and parameter selection used only the two earlier temporal validation folds. The Q4 test cohort was evaluated after choices were locked.
The test set keeps its natural class prevalence; oversampling is applied only to training folds and final training data.

| Model | Validation PR-AUC | Test ROC-AUC | Test PR-AUC | F1 | Precision | Recall | Lift@10% | Threshold | Final MLP epochs |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| LR Baseline RFM | 0.2537 | 0.6788 | 0.3112 | 0.3534 | 0.2876 | 0.4582 | 3.0193 | 0.59 | - |
| LR Full Weighted | 0.3129 | 0.7307 | 0.3379 | 0.3704 | 0.3129 | 0.4537 | 3.1065 | 0.58 | - |
| LR Full Oversampled | 0.3129 | 0.7305 | 0.3378 | 0.3700 | 0.3264 | 0.4269 | 3.0987 | 0.60 | - |
| LightGBM | 0.2988 | 0.7190 | 0.3312 | 0.3644 | 0.2875 | 0.4974 | 3.0582 | 0.56 | - |
| XGBoost | 0.3088 | 0.7265 | 0.3366 | 0.3725 | 0.3239 | 0.4384 | 3.1345 | 0.61 | - |
| PyTorch MLP | 0.3175 | 0.7305 | 0.3385 | 0.3735 | 0.3105 | 0.4688 | 3.1283 | 0.57 | 5 |

Selected production model by temporal validation PR-AUC: **PyTorch MLP**.
Validation-selected classification threshold: **0.57**.
