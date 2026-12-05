"""Huấn luyện mô hình RFM cơ sở tuần 6 với xác thực theo thời gian và tập kiểm tra giữ lại."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

try:
    import mlflow
except ImportError:
    mlflow = None

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.evaluate import evaluate_probabilities, find_best_threshold
from src.features import BASELINE_FEATURES
from src.models import make_logistic

FEATURES = list(BASELINE_FEATURES)


def load_baseline_datasets():
    """Bước 1: Đọc dữ liệu CV theo thời gian và cặp train/test baseline từ Parquet."""
    required = [
        "cv1_train_full.parquet",
        "cv1_validation_full.parquet",
        "cv2_train_full.parquet",
        "cv2_validation_full.parquet",
        "train_baseline.parquet",
        "test_baseline.parquet",
    ]
    missing = [name for name in required if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Thiếu tệp đặc trưng Parquet. Hãy chạy `python -m src.features` trước: "
            + ", ".join(missing)
        )

    cv_folds = []
    for fold in (1, 2):
        cv_train = pd.read_parquet(DATA_DIR / f"cv{fold}_train_full.parquet")
        cv_val = pd.read_parquet(DATA_DIR / f"cv{fold}_validation_full.parquet")
        cv_folds.append((fold, cv_train, cv_val))

    train_df = pd.read_parquet(DATA_DIR / "train_baseline.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test_baseline.parquet")
    return cv_folds, train_df, test_df


def _temporal_validation_predictions(
    cv_folds: list[tuple[int, pd.DataFrame, pd.DataFrame]],
    c: float = 1.0,
    class_weight="balanced",
) -> tuple[np.ndarray, np.ndarray]:
    actual, predicted = [], []
    for _, training, validation in cv_folds:
        model = make_logistic(FEATURES, c=c, class_weight=class_weight)
        model.fit(training[FEATURES], training["target"].astype(int))
        actual.append(validation["target"].to_numpy(dtype=int))
        predicted.append(model.predict_proba(validation[FEATURES])[:, 1])
    return np.concatenate(actual), np.concatenate(predicted)


def train_baseline_model(
    cv_folds: list[tuple[int, pd.DataFrame, pd.DataFrame]],
    train_df: pd.DataFrame,
    c: float = 1.0,
    class_weight="balanced",
):
    """Bước 4: Chọn ngưỡng F1 từ 2 fold CV theo thời gian và huấn luyện mô hình cơ sở."""
    val_y, val_probability = _temporal_validation_predictions(
        cv_folds, c=c, class_weight=class_weight
    )
    threshold = find_best_threshold(val_y, val_probability)

    model = make_logistic(FEATURES, c=c, class_weight=class_weight)
    model.fit(train_df[FEATURES], train_df["target"].astype(int))
    train_probability = model.predict_proba(train_df[FEATURES])[:, 1]
    train_metrics = evaluate_probabilities(
        train_df["target"].astype(int), train_probability, threshold
    )
    return model, threshold, train_metrics


def save_markdown_report(
    train_metrics: dict,
    test_metrics: dict,
    threshold: float,
    n_train: int,
    n_test: int,
):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    md = f"""# Kết quả mô hình cơ sở: Hồi quy Logistic với RFM

Đề tài A: Dự đoán khách hàng mua lại trong 90 ngày.

## Thiết kế dữ liệu và đánh giá

Đặc trưng được tạo từ dữ liệu Parquet đã làm sạch ở tuần 4-5. Hai cửa sổ xác thực theo thời gian trước đó được dùng để chọn ngưỡng F1; tập huấn luyện cuối cùng kết thúc ngày 30-06-2025, còn tập kiểm tra chưa sử dụng kết thúc ngày 30-09-2025. Ngưỡng không được tinh chỉnh bằng nhãn của tập kiểm tra.

### Các tệp dữ liệu sử dụng

- Nguồn đã làm sạch: `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`.
- Huấn luyện/kiểm tra cuối: `data/train_baseline.parquet` và `data/test_baseline.parquet`. Mỗi tệp có một dòng cho mỗi khách hàng đủ điều kiện, gồm ba đặc trưng `recency`, `frequency`, `monetary` và nhãn `target`.
- Chọn ngưỡng: `data/cv1_train_full.parquet`, `data/cv1_validation_full.parquet`, `data/cv2_train_full.parquet` và `data/cv2_validation_full.parquet`. Dù đây là các tệp đặc trưng mở rộng, mô hình cơ sở chỉ lấy ba cột RFM từ chúng.

Ý nghĩa của `recency`, `frequency`, `monetary` và các trường khác được giải thích trong [Từ điển đặc trưng](feature_dictionary.md).

| Tập dữ liệu | Khách hàng | Tỷ lệ mua lại |
|:--|--:|--:|
| Huấn luyện cuối | {n_train:,} | {train_metrics['positive_rate']:.2%} |
| Kiểm tra quý 4 | {n_test:,} | {test_metrics['positive_rate']:.2%} |

## Mô hình

- Hồi quy Logistic với `class_weight="balanced"`
- Đặc trưng: `recency`, `frequency`, `monetary`
- Tiền xử lý: `ColumnTransformer` áp dụng `log1p`, sau đó `StandardScaler`
- Ngưỡng F1 được chọn từ dự đoán gộp trên các tập xác thực theo thời gian: **{threshold:.2f}**

## Kết quả

| Chỉ số | Huấn luyện | Kiểm tra |
|:--|--:|--:|
| ROC-AUC | {train_metrics['roc_auc']:.4f} | {test_metrics['roc_auc']:.4f} |
| PR-AUC | {train_metrics['pr_auc']:.4f} | {test_metrics['pr_auc']:.4f} |
| F1 | {train_metrics['f1']:.4f} | {test_metrics['f1']:.4f} |
| Độ chính xác | {train_metrics['precision']:.4f} | {test_metrics['precision']:.4f} |
| Độ bao phủ | {train_metrics['recall']:.4f} | {test_metrics['recall']:.4f} |
| Lift@10% | {train_metrics['lift_top10']:.4f} | {test_metrics['lift_top10']:.4f} |
| Lift@20% | {train_metrics['lift_top20']:.4f} | {test_metrics['lift_top20']:.4f} |

Tập kiểm tra giữ nguyên tỷ lệ lớp tự nhiên. Không lấy mẫu lại dữ liệu kiểm tra.
"""
    path = REPORT_DIR / "baseline_results.md"
    path.write_text(md, encoding="utf-8")
    return path


def evaluate_and_save_baseline(
    model,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float,
    train_metrics: dict,
):
    """Bước 5: Đánh giá trên tập kiểm tra giữ lại, lưu artifact, log MLflow và ghi báo cáo."""
    test_probability = model.predict_proba(test_df[FEATURES])[:, 1]
    test_metrics = evaluate_probabilities(
        test_df["target"].astype(int), test_probability, threshold
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "features": FEATURES,
        "threshold": threshold,
        "model_name": "LogisticRegression_RFM",
        "cutoff": "2025-06-30",
    }
    model_path = MODEL_DIR / "baseline_rfm.joblib"
    joblib.dump(artifact, model_path)

    if mlflow is not None:
        mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR / 'mlflow.db'}")
        mlflow.set_experiment("repurchase_prediction")
        with mlflow.start_run(run_name="baseline_logistic_regression_temporal_threshold"):
            mlflow.log_params(
                {
                    "model": "LogisticRegression",
                    "features": ",".join(FEATURES),
                    "threshold_source": "two temporal validation folds",
                    "threshold": threshold,
                    "class_weight": "balanced",
                    "seed": 42,
                }
            )
            for name, metrics in (("train", train_metrics), ("test", test_metrics)):
                for key, value in metrics.items():
                    mlflow.log_metric(f"{name}_{key}", value)
            mlflow.log_artifact(str(model_path), artifact_path="model")

    report_path = save_markdown_report(
        train_metrics, test_metrics, threshold, len(train_df), len(test_df)
    )
    return test_metrics, test_probability, model_path, report_path


def run_baseline():
    cv_folds, train, test = load_baseline_datasets()
    model, threshold, train_metrics = train_baseline_model(cv_folds, train)
    test_metrics, _, model_path, report_path = evaluate_and_save_baseline(
        model, train, test, threshold, train_metrics
    )
    print(f"Ngưỡng xác thực theo thời gian: {threshold:.2f}")
    print(f"Huấn luyện: {len(train):,} dòng | tỷ lệ dương tính {train_metrics['positive_rate']:.2%}")
    print(f"Kiểm tra: {len(test):,} dòng | tỷ lệ dương tính {test_metrics['positive_rate']:.2%}")
    print("Các chỉ số trên tập kiểm tra:", {key: round(value, 4) for key, value in test_metrics.items()})
    print(f"Đã lưu mô hình: {model_path}")
    print(f"Đã lưu báo cáo: {report_path}")
    return model, train_metrics, test_metrics, threshold


def main():
    run_baseline()


if __name__ == "__main__":
    main()
