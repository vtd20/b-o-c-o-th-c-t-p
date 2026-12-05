"""Tạo notebook cho tuần 6 và tuần 7-8 theo quy trình 5 bước rõ ràng."""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = BASE_DIR / "notebooks"


def markdown(source: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def save_notebook(filename: str, cells: list[dict]) -> Path:
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = NOTEBOOK_DIR / filename
    path.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return path


SETUP = """import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

BASE_DIR = Path.cwd().resolve()
if BASE_DIR.name == "notebooks":
    BASE_DIR = BASE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
DATA_DIR = BASE_DIR / "data"
print("Thư mục dự án:", BASE_DIR)
"""


def create_notebook_02() -> Path:
    cells = [
        markdown(
            """# Tuần 6: Mô hình cơ sở dự đoán khách hàng mua lại trong 90 ngày

Đề tài A: Dự đoán liệu khách hàng đủ điều kiện có phát sinh giao dịch mua hợp lệ trong cửa sổ nhãn 90 ngày tiếp theo hay không.

Quy trình 5 bước chuẩn:
1. **Bước 1**: Đọc dữ liệu từ các tệp Parquet đã tạo bởi `src.features`.
2. **Bước 2**: Trực quan hóa phân phối dữ liệu trên tập huấn luyện để kiểm tra độ lệch (skewness) và mất cân bằng lớp, làm căn cứ chọn biến đổi `log1p` và đánh trọng số.
3. **Bước 3**: Tiền xử lý (One-Hot Encoding nếu có biến phân loại và chuẩn hóa `StandardScaler`).
4. **Bước 4**: Huấn luyện mô hình Hồi quy Logistic RFM và chọn ngưỡng F1 trên 2 lát cắt xác thực theo thời gian.
5. **Bước 5**: Đánh giá trên tập kiểm tra giữ lại, vẽ biểu đồ ROC-AUC / PR-AUC, Confusion Matrix và lưu báo cáo.
"""
        ),
        markdown("## Bước 1. Đọc dữ liệu đầu vào"),
        code(
            SETUP
            + """from src.train import FEATURES, load_baseline_datasets

cv_folds, train_df, test_df = load_baseline_datasets()
print(f"Đặc trưng baseline ({len(FEATURES)}):", FEATURES)
for fold_id, f_train, f_val in cv_folds:
    print(f"CV Fold {fold_id}: train={f_train.shape}, val={f_val.shape}")
print(f"Final Train: {train_df.shape} | Tỷ lệ mua lại: {train_df['target'].mean():.2%}")
print(f"Final Test : {test_df.shape} | Tỷ lệ mua lại: {test_df['target'].mean():.2%}")
print("Số giá trị thiếu trên Train:", train_df[FEATURES + ['target']].isna().sum().to_dict())
display(train_df.head())
"""
        ),
        markdown(
            """## Bước 2. Trực quan hóa dữ liệu để kiểm tra độ lệch và mất cân bằng lớp

Chỉ thống kê và vẽ biểu đồ trên **tập huấn luyện (`train_df`)** để tránh rò rỉ dữ liệu từ tập kiểm tra:
- Kiểm tra mức độ mất cân bằng nhãn (`target = 0` vs `target = 1`) để quyết định dùng `class_weight="balanced"`.
- Kiểm tra độ lệch phân phối (`skewness`) của 3 đặc trưng RFM trước và sau biến đổi `log1p`."""
        ),
        code(
            """from src.evaluate import plot_data_diagnostics

skew_df, _, _ = plot_data_diagnostics(
    train_df,
    FEATURES,
    target_col="target",
    skewed_features=FEATURES,
    title_prefix="Tuần 6 Baseline Train (RFM)",
)
display(skew_df)
"""
        ),
        markdown(
            """## Bước 3. One-Hot Encoding (nếu có) và chuẩn hóa dữ liệu

Với 3 đặc trưng RFM (`recency`, `frequency`, `monetary`), không có biến phân loại nên nhánh One-Hot không kích hoạt; bộ tiền xử lý `build_preprocessor` sẽ áp dụng `log1p` rồi `StandardScaler` để đưa các biến về cùng thang đo (trung bình ~ 0, độ lệch chuẩn ~ 1). Bộ tiền xử lý này được đóng gói trong `Pipeline` và chỉ `fit` trên phần huấn luyện của từng lát cắt."""
        ),
        code(
            """from src.models import build_preprocessor

preprocessor = build_preprocessor(
    FEATURES,
    onehot_categorical=True,
    use_log1p=True,
    scale_numeric=True,
)
X_train_scaled = preprocessor.fit_transform(train_df[FEATURES])
transformed_cols = list(preprocessor.get_feature_names_out())
X_train_preview = pd.DataFrame(X_train_scaled, columns=transformed_cols)
print("Số chiều trước tiền xử lý:", len(FEATURES), "-> sau tiền xử lý:", X_train_preview.shape[1])
display(X_train_preview.describe().loc[["mean", "std", "min", "max"]].round(4))
"""
        ),
        markdown("## Bước 4. Huấn luyện mô hình cơ sở"),
        code(
            """from src.train import train_baseline_model

model, threshold, train_metrics = train_baseline_model(
    cv_folds,
    train_df,
    c=1.0,
    class_weight="balanced",
)
print(f"Ngưỡng F1 chọn từ 2 fold CV theo thời gian: {threshold:.2f}")
display(pd.DataFrame([{"cohort": "train", **train_metrics}]).set_index("cohort").round(4))
"""
        ),
        markdown("## Bước 5. Đánh giá trên tập kiểm tra & Vẽ biểu đồ AUC"),
        code(
            """from src.evaluate import plot_auc_curves, plot_confusion_and_comparison
from src.train import evaluate_and_save_baseline

test_metrics, test_probability, model_path, report_path = evaluate_and_save_baseline(
    model, train_df, test_df, threshold, train_metrics
)
print(f"Đã lưu mô hình: {model_path}")
print(f"Đã lưu báo cáo: {report_path}")
summary_df = pd.DataFrame([
    {"cohort": "train", **train_metrics},
    {"cohort": "test", **test_metrics},
]).set_index("cohort")
display(summary_df.round(4))

plot_auc_curves(
    test_df["target"].astype(int),
    {"LR Baseline RFM": test_probability},
    title_suffix="trên tập kiểm tra quý 4 (Baseline RFM)",
)
plot_confusion_and_comparison(
    test_df["target"].astype(int),
    test_probability,
    threshold,
    model_name="LR Baseline RFM",
)
"""
        ),
        markdown("## Báo cáo chính thức đã lưu"),
        code(
            """report = (BASE_DIR / "reports" / "baseline_results.md").read_text(encoding="utf-8")
display(Markdown(report))
"""
        ),
    ]
    return save_notebook("02_baseline_model.ipynb", cells)


def create_notebook_03() -> Path:
    cells = [
        markdown(
            """# Tuần 7-8: Tinh chỉnh theo thời gian và so sánh mô hình

Quy trình 5 bước chuẩn cho bộ 13 đặc trưng mở rộng:
1. **Bước 1**: Đọc dữ liệu từ các lát cắt thời gian (`cv1`, `cv2`) và tập `train_full` / `test_full`.
2. **Bước 2**: Trực quan hóa dữ liệu trên `train_full` để kiểm tra độ lệch phân phối (`skewness`) và mất cân bằng nhãn, làm cơ sở áp dụng `log1p` và đánh trọng số / oversampling.
3. **Bước 3**: Tiền xử lý — **One-Hot Encoding** cho biến phân loại `member_level_encoded`, `log1p + StandardScaler` cho các biến liên tục lệch phải, `StandardScaler` cho các biến tỷ lệ/nhị phân (dành cho Logistic Regression & PyTorch MLP; riêng cây quyết định LightGBM/XGBoost giữ nguyên thang đo gốc).
4. **Bước 4**: Tinh chỉnh siêu tham số trên 2 fold CV theo thời gian, vẽ đường cong mất mát của PyTorch MLP và huấn luyện lại các cấu hình tốt nhất trên `train_full`.
5. **Bước 5**: Đánh giá trên tập kiểm tra quý 4 (`test_full`), vẽ biểu đồ ROC-AUC / PR-AUC so sánh toàn bộ mô hình, Confusion Matrix và phân tích lỗi / độ quan trọng đặc trưng.
"""
        ),
        markdown("## Bước 1. Đọc dữ liệu đầu vào"),
        code(
            SETUP
            + """from src.compare_models import load_comparison_datasets
from src.features import FULL_FEATURES

folds, final_train, final_test = load_comparison_datasets()
print(f"Bộ đặc trưng đầy đủ ({len(FULL_FEATURES)}):", FULL_FEATURES)
for fold_id, f_train, f_val in folds:
    print(f"CV Fold {fold_id}: train={f_train.shape} (pos={f_train['target'].mean():.2%}), val={f_val.shape} (pos={f_val['target'].mean():.2%})")
print(f"Final Train: {final_train.shape} | Tỷ lệ mua lại: {final_train['target'].mean():.2%}")
print(f"Final Test : {final_test.shape} | Tỷ lệ mua lại: {final_test['target'].mean():.2%}")
print("Số giá trị thiếu trên Train:", final_train[FULL_FEATURES + ['target']].isna().sum().sum())
display(final_train.head())
"""
        ),
        markdown(
            """## Bước 2. Trực quan hóa dữ liệu để kiểm tra độ lệch và mất cân bằng lớp

Chỉ kiểm tra trên **tập huấn luyện (`final_train`)** để tránh rò rỉ dữ liệu:
- Nhãn `target` mất cân bằng (~11,7% mua lại) → sử dụng `class_weight="balanced"` hoặc `RandomOverSampler` (chỉ trên tập huấn luyện), `scale_pos_weight` (LightGBM/XGBoost) và `pos_weight` trong `BCEWithLogitsLoss` (PyTorch MLP).
- Các biến liên tục/đếm có độ lệch phải lớn (`monetary`, `monetary_max`, `monetary_std`, `frequency`, `aov`, `recency`, `tenure`, `avg_units_per_invoice`, `n_distinct_categories`) sẽ được áp dụng `log1p`."""
        ),
        code(
            """from src.evaluate import plot_data_diagnostics
from src.models import SKEWED_LOG1P_FEATURES

skew_df, _, _ = plot_data_diagnostics(
    final_train,
    FULL_FEATURES,
    target_col="target",
    skewed_features=SKEWED_LOG1P_FEATURES,
    title_prefix="Tuần 7-8 Train Full (13 đặc trưng)",
)
display(skew_df)
"""
        ),
        markdown(
            """## Bước 3. One-Hot Encoding và chuẩn hóa dữ liệu

- `member_level_encoded` (giá trị `0..5`) được **One-Hot Encoding** thành 6 cột nhị phân để tránh áp đặt thứ tự tuyến tính giữa hạng `0 (Không rõ)` và các hạng thành viên `1..5`.
- Nhóm biến lệch phải (`SKEWED_LOG1P_FEATURES`) đi qua `log1p` → `StandardScaler`.
- Nhóm biến tỷ lệ/nhị phân (`discount_ratio`, `pct_online`, `has_return`) đi qua `StandardScaler`.
- Trong lúc CV và huấn luyện cuối, `ColumnTransformer` này được gắn trực tiếp trong `Pipeline` / `TorchMLPClassifier` và chỉ `fit` trên tập Train của từng lát cắt."""
        ),
        code(
            """from src.models import build_preprocessor

preprocessor = build_preprocessor(
    FULL_FEATURES,
    onehot_categorical=True,
    use_log1p=True,
    scale_numeric=True,
)
X_transformed = preprocessor.fit_transform(final_train[FULL_FEATURES])
transformed_cols = list(preprocessor.get_feature_names_out())
X_transformed_df = pd.DataFrame(X_transformed, columns=transformed_cols)
print(f"Số chiều đặc trưng: {len(FULL_FEATURES)} cột gốc -> {X_transformed_df.shape[1]} cột sau One-Hot + log1p + StandardScaler")
print("Các cột sau biến đổi:", transformed_cols)
display(X_transformed_df.head())
"""
        ),
        markdown("## Bước 4. Tinh chỉnh trên CV thời gian & Huấn luyện mô hình"),
        code(
            """from src.compare_models import (
    candidate_specs,
    select_best_by_family,
    train_and_evaluate_final_models,
    tune_candidates,
    write_tuning_report,
)

specs = candidate_specs()
tuned = tune_candidates(specs, folds)
write_tuning_report(tuned)
best_by_family = select_best_by_family(tuned)

# Vẽ đường cong train_loss vs val_loss cho cấu hình PyTorch MLP tốt nhất trên 2 fold CV
best_mlp = best_by_family.get("PyTorch MLP")
if best_mlp and best_mlp.get("histories"):
    fig, axes = plt.subplots(1, len(best_mlp["histories"]), figsize=(12, 4), sharey=True)
    if len(best_mlp["histories"]) == 1:
        axes = [axes]
    for ax, (fold_id, hist) in zip(axes, sorted(best_mlp["histories"].items())):
        hist_df = pd.DataFrame(hist)
        ax.plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss", color="#4f5f7a")
        ax.plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss", color="#016a61")
        best_ep = best_mlp["best_epochs"][fold_id - 1]
        ax.axvline(best_ep, linestyle="--", color="#ba1a1a", label=f"Best epoch={best_ep}")
        ax.set(title=f"PyTorch MLP Fold {fold_id}", xlabel="Epoch", ylabel="BCE Loss")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.suptitle("Quá trình huấn luyện PyTorch MLP (Early Stopping theo Validation Loss)")
    fig.tight_layout()
    plt.show()

test_rows, final_models, test_probabilities = train_and_evaluate_final_models(
    best_by_family, final_train, final_test
)
"""
        ),
        markdown("## Bước 5. Kết quả tập kiểm tra, Biểu đồ AUC & Báo cáo"),
        code(
            """from src.compare_models import finalize_selection
from src.evaluate import plot_auc_curves, plot_confusion_and_comparison

(
    selected_row,
    selected_model,
    selected_threshold,
    selected_probability,
    model_path,
    comparison_path,
) = finalize_selection(test_rows, final_models, final_test)

results_df = pd.DataFrame(test_rows).sort_values("validation_pr_auc", ascending=False).reset_index(drop=True)
print(f"Mô hình được chọn: {selected_row['family']} (PR-AUC val={selected_row['validation_pr_auc']:.4f}, ngưỡng={selected_threshold:.2f})")
print(f"Đã lưu mô hình: {model_path}")
print(f"Đã lưu báo cáo so sánh: {comparison_path}")
display(results_df.round(4))

plot_auc_curves(
    final_test["target"].astype(int),
    test_probabilities,
    title_suffix="so sánh các mô hình trên tập kiểm tra quý 4",
)
plot_confusion_and_comparison(
    final_test["target"].astype(int),
    selected_probability,
    selected_threshold,
    model_name=selected_row["family"],
    comparison_df=results_df,
)
"""
        ),
        markdown("## Xem các báo cáo phân tích đã lưu"),
        code(
            """for report_name in [
    "tuning_results.md",
    "model_comparison.md",
    "error_analysis.md",
    "feature_importance.md",
]:
    report_path = BASE_DIR / "reports" / report_name
    display(Markdown(report_path.read_text(encoding="utf-8")))
"""
        ),
        markdown(
            """## 6. Triển khai chấm điểm hàng loạt & Web API

Mô hình được chọn nằm tại `models/repurchase_model.joblib` (đã tích hợp sẵn bộ tiền xử lý `ColumnTransformer` bên trong artifact nên nhận trực tiếp 13 đặc trưng gốc từ API). Có thể tạo snapshot CSV bằng `python -m src.predict_batch`, hoặc khởi chạy backend/web bằng `uvicorn web.api.main:app --reload`."""
        ),
    ]
    return save_notebook("03_model_comparison.ipynb", cells)


if __name__ == "__main__":
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    print(create_notebook_02())
    print(create_notebook_03())
