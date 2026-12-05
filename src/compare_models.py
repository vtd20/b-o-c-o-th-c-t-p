"""Tinh chỉnh theo thời gian, so sánh, giải thích và đóng gói mô hình mua lại."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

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

from src.evaluate import evaluate_probabilities, find_best_threshold, write_error_analysis
from src.features import BASELINE_FEATURES, FULL_FEATURES
from src.models import TorchMLPClassifier, make_logistic, random_oversample, raw_feature_name


def candidate_specs() -> list[dict]:
    """Các lưới tham số gọn, có thể tái lập, được đánh giá trên các lát cắt thời gian."""
    specs = []
    for c in (0.1, 1.0):
        specs.append(
            {
                "family": "LR Baseline RFM",
                "kind": "logistic",
                "features": BASELINE_FEATURES,
                "c": c,
                "class_weight": "balanced",
            }
        )
    for c in (0.1, 1.0, 10.0):
        specs.append(
            {
                "family": "LR Full Weighted",
                "kind": "logistic",
                "features": FULL_FEATURES,
                "c": c,
                "class_weight": "balanced",
            }
        )
    for c in (0.1, 1.0):
        specs.append(
            {
                "family": "LR Full Oversampled",
                "kind": "logistic",
                "features": FULL_FEATURES,
                "c": c,
                "class_weight": None,
                "oversample": True,
            }
        )
    for leaves in (15, 31):
        specs.append(
            {
                "family": "LightGBM",
                "kind": "lightgbm",
                "features": FULL_FEATURES,
                "num_leaves": leaves,
                "n_estimators": 300,
            }
        )
    for depth in (3, 5):
        specs.append(
            {
                "family": "XGBoost",
                "kind": "xgboost",
                "features": FULL_FEATURES,
                "max_depth": depth,
                "n_estimators": 250,
            }
        )
    for hidden in ((32, 16), (64, 32)):
        specs.append(
            {
                "family": "PyTorch MLP",
                "kind": "mlp",
                "features": FULL_FEATURES,
                "hidden_sizes": hidden,
                "dropout": 0.2,
                "epochs": 40,
                "patience": 7,
            }
        )
    return specs


def make_model(spec: dict, y_train):
    kind = spec["kind"]
    if kind == "logistic":
        return make_logistic(
            spec["features"], c=spec["c"], class_weight=spec["class_weight"]
        )
    if kind == "lightgbm":
        positives = max(int(np.sum(np.asarray(y_train) == 1)), 1)
        negatives = int(np.sum(np.asarray(y_train) == 0))
        return LGBMClassifier(
            n_estimators=spec["n_estimators"],
            learning_rate=0.03,
            num_leaves=spec["num_leaves"],
            max_depth=-1,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negatives / positives,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
    if kind == "xgboost":
        positives = max(int(np.sum(np.asarray(y_train) == 1)), 1)
        negatives = int(np.sum(np.asarray(y_train) == 0))
        return XGBClassifier(
            n_estimators=spec["n_estimators"],
            learning_rate=0.03,
            max_depth=spec["max_depth"],
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negatives / positives,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
    if kind == "mlp":
        return TorchMLPClassifier(
            hidden_sizes=tuple(spec["hidden_sizes"]),
            dropout=spec["dropout"],
            epochs=spec["epochs"],
            patience=spec["patience"],
            random_state=42,
            features=spec["features"],
            use_log1p=True,
            onehot_categorical=True,
        )
    raise ValueError(f"Unknown model kind: {kind}")


def fit_model(model, spec: dict, X, y, X_val=None, y_val=None):
    if spec.get("oversample"):
        X_fit, y_fit = random_oversample(X, y, sampling_strategy=1.0, random_state=42)
    else:
        X_fit, y_fit = X, y
    if spec["kind"] == "mlp":
        model.fit(X_fit, y_fit, X_val=X_val, y_val=y_val)
    else:
        model.fit(X_fit, y_fit)
    return model


def load_temporal_folds():
    folds = []
    for fold_id in (1, 2):
        train = pd.read_parquet(DATA_DIR / f"cv{fold_id}_train_full.parquet")
        validation = pd.read_parquet(DATA_DIR / f"cv{fold_id}_validation_full.parquet")
        folds.append((fold_id, train, validation))
    return folds


def load_comparison_datasets():
    """Bước 1: Đọc dữ liệu 2 fold CV theo thời gian và cặp train_full/test_full."""
    required = [
        "cv1_train_full.parquet",
        "cv1_validation_full.parquet",
        "cv2_train_full.parquet",
        "cv2_validation_full.parquet",
        "train_full.parquet",
        "test_full.parquet",
    ]
    missing = [name for name in required if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Thiếu tệp đặc trưng Parquet. Hãy chạy `python -m src.features` trước: "
            + ", ".join(missing)
        )
    folds = load_temporal_folds()
    final_train = pd.read_parquet(DATA_DIR / "train_full.parquet")
    final_test = pd.read_parquet(DATA_DIR / "test_full.parquet")
    return folds, final_train, final_test


def tune_candidates(specs: list[dict], folds: list[tuple]) -> list[dict]:
    """Bước 4a: Tinh chỉnh các cấu hình trên 2 lát cắt xác thực cuốn chiếu theo thời gian."""
    results = []
    for spec_index, spec in enumerate(specs, start=1):
        print(f"Đang tinh chỉnh {spec['family']} {spec_index}/{len(specs)}: {spec}")
        fold_metrics, ys, probabilities = [], [], []
        epochs, histories = [], {}
        for fold_id, train, validation in folds:
            features = spec["features"]
            X_train, y_train = train[features], train["target"].astype(int)
            X_val, y_val = validation[features], validation["target"].astype(int)
            model = make_model(spec, y_train)
            fit_model(model, spec, X_train, y_train, X_val, y_val)
            proba = model.predict_proba(X_val)[:, 1]
            fold_metrics.append(
                {
                    "fold": fold_id,
                    "pr_auc": float(average_precision_score(y_val, proba)),
                    "roc_auc": float(roc_auc_score(y_val, proba)),
                }
            )
            ys.append(y_val.to_numpy())
            probabilities.append(proba)
            if spec["kind"] == "mlp":
                epochs.append(model.best_epoch_)
                histories[fold_id] = list(model.history_)
        results.append(
            {
                "spec": spec,
                "fold_metrics": fold_metrics,
                "mean_pr_auc": float(np.mean([m["pr_auc"] for m in fold_metrics])),
                "mean_roc_auc": float(np.mean([m["roc_auc"] for m in fold_metrics])),
                "validation_y": np.concatenate(ys),
                "validation_probability": np.concatenate(probabilities),
                "best_epochs": epochs,
                "histories": histories,
            }
        )
    return results


def select_best_by_family(tuned: list[dict]) -> dict[str, dict]:
    """Chọn cấu hình tốt nhất của từng nhóm mô hình theo PR-AUC xác thực."""
    best_by_family: dict[str, dict] = {}
    for result in tuned:
        family = result["spec"]["family"]
        if (
            family not in best_by_family
            or result["mean_pr_auc"] > best_by_family[family]["mean_pr_auc"]
        ):
            best_by_family[family] = result
    return best_by_family


def train_and_evaluate_final_models(
    best_by_family: dict[str, dict],
    final_train: pd.DataFrame,
    final_test: pd.DataFrame,
):
    """Bước 4b & 5a: Huấn luyện lại trên train_full và đánh giá 1 lần trên test_full."""
    if mlflow is not None:
        mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR / 'mlflow.db'}")
        mlflow.set_experiment("repurchase_prediction")

    test_rows = []
    final_models = {}
    test_probabilities: dict[str, np.ndarray] = {}
    for family, result in best_by_family.items():
        spec = result["spec"]
        final_spec = dict(spec)
        if spec["kind"] == "mlp" and result["best_epochs"]:
            final_spec["epochs"] = max(
                1, int(round(float(np.median(result["best_epochs"]))))
            )
        threshold = find_best_threshold(
            result["validation_y"], result["validation_probability"]
        )
        features = final_spec["features"]
        X_train, y_train = final_train[features], final_train["target"].astype(int)
        X_test, y_test = final_test[features], final_test["target"].astype(int)
        model = make_model(final_spec, y_train)
        fit_model(model, final_spec, X_train, y_train)
        test_probability = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_probabilities(y_test, test_probability, threshold)
        row = {
            "family": family,
            "validation_pr_auc": result["mean_pr_auc"],
            "validation_roc_auc": result["mean_roc_auc"],
            "final_training_epochs": final_spec.get("epochs", np.nan),
            **metrics,
        }
        test_rows.append(row)
        final_models[family] = (model, final_spec, threshold, test_probability, result)
        test_probabilities[family] = test_probability
        if mlflow is not None:
            with mlflow.start_run(run_name=family.replace(" ", "_").lower()):
                mlflow.log_params(
                    {
                        key: json.dumps(value) if isinstance(value, (tuple, list)) else value
                        for key, value in final_spec.items()
                        if key not in ("features",)
                    }
                )
                mlflow.log_param("features", ",".join(features))
                mlflow.log_param(
                    "threshold_source", "pooled temporal validation predictions"
                )
                mlflow.log_param("threshold", threshold)
                mlflow.log_metric("validation_mean_pr_auc", result["mean_pr_auc"])
                mlflow.log_metric("validation_mean_roc_auc", result["mean_roc_auc"])
                for key, value in metrics.items():
                    mlflow.log_metric(f"test_{key}", value)
    return test_rows, final_models, test_probabilities


def write_tuning_report(results: list[dict]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Tinh chỉnh siêu tham số theo thời gian",
        "",
        "Tham số được chọn bằng hai lát cắt xác thực cuốn chiếu theo thời gian. Tập kiểm tra quý 4 không được dùng để tinh chỉnh.",
        "",
        "## Các tệp dữ liệu sử dụng",
        "",
        "Quá trình tìm tham số đọc `data/cv1_train_full.parquet` cùng `data/cv1_validation_full.parquet`, và `data/cv2_train_full.parquet` cùng `data/cv2_validation_full.parquet`. Các mô hình đầy đủ dùng 13 đặc trưng; dòng mô hình RFM cơ sở chỉ dùng `recency`, `frequency`, `monetary`. Các tệp này được tạo từ `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`. Tập kiểm tra cuối không tham gia tìm kiếm.",
        "",
        "Xem định nghĩa và cách diễn giải từng đặc trưng trong [Từ điển đặc trưng](feature_dictionary.md).",
        "",
        "| Nhóm mô hình | Tham số | PR-AUC xác thực trung bình | ROC-AUC xác thực trung bình | Epoch tốt nhất |",
        "|:--|:--|--:|--:|:--|",
    ]
    for result in sorted(results, key=lambda x: x["mean_pr_auc"], reverse=True):
        params = {
            k: v
            for k, v in result["spec"].items()
            if k not in ("features", "kind", "family")
        }
        lines.append(
            f"| {result['spec']['family']} | `{json.dumps(params, sort_keys=True)}` | "
            f"{result['mean_pr_auc']:.4f} | {result['mean_roc_auc']:.4f} | "
            f"{', '.join(map(str, result['best_epochs'])) if result['best_epochs'] else '-'} |"
        )
    path = REPORT_DIR / "tuning_results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _aggregate_transformed_importance(
    transformed_names: list[str],
    values: np.ndarray,
    raw_features: list[str],
) -> list[tuple[str, float]]:
    grouped: dict[str, list[float]] = {feature: [] for feature in raw_features}
    for name, val in zip(transformed_names, values):
        raw_name = raw_feature_name(name, raw_features)
        grouped.setdefault(raw_name, []).append(float(val))
    averaged = [
        (feature, float(np.mean(scores)) if scores else 0.0)
        for feature, scores in grouped.items()
    ]
    return sorted(averaged, key=lambda item: item[1], reverse=True)


def write_feature_importance(
    model, features: list[str], model_family: str = "PyTorch MLP"
) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    estimator = model
    transformed_names: list[str] | None = None
    if hasattr(model, "named_steps"):
        if "preprocessor" in model.named_steps:
            transformed_names = list(
                model.named_steps["preprocessor"].get_feature_names_out()
            )
        estimator = model.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        method = "Độ quan trọng đặc trưng có sẵn của cây"
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_).reshape(-1))
        method = "Trị tuyệt đối của hệ số hồi quy logistic đã chuẩn hóa"
    elif hasattr(estimator, "network_"):
        first_layer = next(
            layer for layer in estimator.network_ if hasattr(layer, "weight")
        )
        values = first_layer.weight.detach().cpu().numpy()
        values = np.abs(values).mean(axis=0)
        transformed_names = getattr(estimator, "feature_names_out_", None)
        method = "Trung bình trị tuyệt đối trọng số lớp đầu vào (ước lượng độ quan trọng của MLP, gộp trung bình theo đặc trưng gốc sau One-Hot)"
    else:
        values = np.zeros(len(features), dtype=float)
        method = "Không khả dụng với mô hình này"

    if transformed_names is not None and len(transformed_names) == len(values):
        ranking = _aggregate_transformed_importance(transformed_names, values, features)
    else:
        ranking = sorted(zip(features, values), key=lambda item: item[1], reverse=True)

    lines = [
        "# Độ quan trọng của đặc trưng",
        "",
        f"Phương pháp: {method}.",
        "",
        "Đây là thứ hạng mô tả đối với mô hình được chọn, không thể hiện quan hệ nhân quả.",
        "",
        "## Tệp dữ liệu sử dụng",
        "",
        f"Mô hình {model_family} được chọn đã huấn luyện trên {len(features)} đặc trưng trong `data/train_full.parquet`; báo cáo xếp hạng các đặc trưng trên tập huấn luyện. `data/train_full.parquet` được tạo từ các bảng đã làm sạch `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`. Bảng xếp hạng không dùng nhãn của tập kiểm tra.",
        "",
        "Ý nghĩa và cách tính từng đặc trưng được mô tả trong [Từ điển đặc trưng](feature_dictionary.md).",
        "",
        "| Thứ hạng | Đặc trưng | Độ quan trọng |",
        "|--:|:--|--:|",
    ]
    lines.extend(
        f"| {i} | `{name}` | {value:.6g} |"
        for i, (name, value) in enumerate(ranking, 1)
    )
    path = REPORT_DIR / "feature_importance.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_comparison_report(rows: list[dict], selected: dict, threshold: float) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# So sánh mô hình trên tập kiểm tra quý 4",
        "",
        "Mô hình và tham số chỉ được chọn bằng hai lát cắt xác thực theo thời gian trước đó. Tập kiểm tra quý 4 được đánh giá sau khi đã cố định các lựa chọn.",
        "Tập kiểm tra giữ nguyên tỷ lệ lớp tự nhiên; chỉ tăng mẫu ở các tập huấn luyện và dữ liệu huấn luyện cuối cùng.",
        "",
        "## Các tệp dữ liệu sử dụng",
        "",
        "- Dữ liệu nguồn đã làm sạch: `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`.",
        "- Tinh chỉnh và chọn mô hình: `data/cv1_train_full.parquet`, `data/cv1_validation_full.parquet`, `data/cv2_train_full.parquet` và `data/cv2_validation_full.parquet`. Các mô hình đầy đủ dùng 13 đặc trưng; mô hình RFM cơ sở chỉ dùng ba đặc trưng RFM từ cùng các tệp này.",
        "- Đánh giá cuối: `data/train_full.parquet` để huấn luyện lại và `data/test_full.parquet` để đánh giá một lần. Mỗi dòng là một khách hàng tại mốc thời gian tương ứng, gồm 13 đặc trưng và nhãn `target`.",
        "- Các biến thể tăng mẫu chỉ tăng mẫu ở phần huấn luyện. `test_full.parquet` giữ nguyên phân bố lớp tự nhiên.",
        "",
        "Giải thích ý nghĩa và cách tính 13 đặc trưng được trình bày trong [Từ điển đặc trưng](feature_dictionary.md).",
        "",
        "| Mô hình | PR-AUC xác thực | ROC-AUC kiểm tra | PR-AUC kiểm tra | F1 | Độ chính xác | Độ bao phủ | Lift@10% | Ngưỡng | Epoch MLP cuối cùng |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['family']} | {row['validation_pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['pr_auc']:.4f} | {row['f1']:.4f} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['lift_top10']:.4f} | {row['threshold']:.2f} | "
            f"{int(row['final_training_epochs']) if pd.notna(row['final_training_epochs']) else '-'} |"
        )
    lines += [
        "",
        f"Mô hình được chọn theo PR-AUC xác thực theo thời gian: **{selected['family']}**.  ",
        f"Ngưỡng phân loại được chọn từ tập xác thực: **{threshold:.2f}**.",
    ]
    path = REPORT_DIR / "model_comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def finalize_selection(
    test_rows: list[dict],
    final_models: dict,
    final_test: pd.DataFrame,
):
    """Bước 5b: Chọn mô hình tốt nhất theo PR-AUC xác thực, lưu artifact và ghi báo cáo."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    selected_row = max(test_rows, key=lambda row: row["validation_pr_auc"])
    (
        selected_model,
        selected_spec,
        selected_threshold,
        selected_probability,
        selected_result,
    ) = final_models[selected_row["family"]]
    artifact = {
        "model": selected_model,
        "features": selected_spec["features"],
        "threshold": selected_threshold,
        "model_name": selected_row["family"],
        "model_kind": selected_spec["kind"],
        "cutoff": "2025-06-30",
        "validation_pr_auc": selected_result["mean_pr_auc"],
    }
    model_path = MODEL_DIR / "repurchase_model.joblib"
    joblib.dump(artifact, model_path)

    write_error_analysis(final_test, selected_probability, selected_threshold)
    write_feature_importance(
        selected_model, selected_spec["features"], model_family=selected_row["family"]
    )
    comparison_path = save_comparison_report(
        test_rows, selected_row, selected_threshold
    )
    return (
        selected_row,
        selected_model,
        selected_threshold,
        selected_probability,
        model_path,
        comparison_path,
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    folds, final_train, final_test = load_comparison_datasets()
    specs = candidate_specs()
    tuned = tune_candidates(specs, folds)
    write_tuning_report(tuned)

    best_by_family = select_best_by_family(tuned)
    test_rows, final_models, test_probabilities = train_and_evaluate_final_models(
        best_by_family, final_train, final_test
    )
    (
        selected_row,
        _,
        selected_threshold,
        selected_probability,
        model_path,
        comparison_path,
    ) = finalize_selection(test_rows, final_models, final_test)

    print("Tóm tắt tinh chỉnh theo thời gian:")
    print(
        pd.DataFrame(test_rows)
        .sort_values("validation_pr_auc", ascending=False)
        .to_string(index=False)
    )
    print(
        f"Mô hình được chọn: {selected_row['family']} "
        f"(PR-AUC xác thực {selected_row['validation_pr_auc']:.4f}, ngưỡng {selected_threshold:.2f})"
    )
    print(f"Đã lưu mô hình: {model_path}")
    print(f"Đã lưu báo cáo so sánh: {comparison_path}")
    if mlflow is None:
        print("Không có MLflow trong môi trường Python này; các chỉ số chưa được ghi nhận.")
    return {
        "tuned": tuned,
        "best_by_family": best_by_family,
        "test_rows": test_rows,
        "test_probabilities": test_probabilities,
        "selected_row": selected_row,
        "selected_threshold": selected_threshold,
        "selected_probability": selected_probability,
    }


if __name__ == "__main__":
    main()
