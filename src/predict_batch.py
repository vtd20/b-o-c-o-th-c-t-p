"""Tính điểm cho tất cả khách hàng đủ điều kiện tại ngày chốt cuối cùng năm 2025."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "models" / "repurchase_model.joblib"
CUTOFF = "2025-12-31 23:59:59"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import extract_prediction_features


def predict_batch(cutoff: str = CUTOFF) -> Path:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}. Run `python -m src.compare_models` first."
        )
    artifact = joblib.load(MODEL_PATH)
    feature_frame = extract_prediction_features(cutoff)
    features = artifact["features"]
    missing = sorted(set(features) - set(feature_frame.columns))
    if missing:
        raise ValueError(f"Prediction snapshot is missing model features: {missing}")

    probability = artifact["model"].predict_proba(feature_frame[features])[:, 1]
    threshold = float(artifact["threshold"])
    predictions = feature_frame[["customer_id"]].copy()
    predictions["probability_repurchase_90d"] = probability
    predictions["predicted_repurchase"] = (probability >= threshold).astype(int)
    predictions["campaign_top_10_percent"] = False
    n_top = max(1, int(len(predictions) * 0.10))
    top_indices = predictions["probability_repurchase_90d"].nlargest(n_top).index
    predictions.loc[top_indices, "campaign_top_10_percent"] = True
    predictions["cutoff_date"] = pd.Timestamp(cutoff).date().isoformat()
    predictions["model_name"] = artifact["model_name"]
    predictions = predictions.sort_values(
        "probability_repurchase_90d", ascending=False
    ).reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "predictions_2025-12-31.csv"
    predictions.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Số khách hàng đã chấm điểm: {len(predictions):,}")
    print(f"Mô hình được chọn: {artifact['model_name']}")
    print(f"Ngưỡng xác suất: {threshold:.2f}")
    print(f"Đã lưu dự đoán: {path}")
    return path


if __name__ == "__main__":
    predict_batch()
