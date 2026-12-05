from __future__ import annotations

import csv
import io
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from src.features import FULL_FEATURES

BASE_DIR = Path(__file__).resolve().parents[2]
WEB_DIR = BASE_DIR / "web"
DATA_DIR = BASE_DIR / "data"
PREDICTIONS_PATH = DATA_DIR / "predictions_2025-12-31.csv"
MODEL_PATH = BASE_DIR / "models" / "repurchase_model.joblib"
DATABASE_PATH = WEB_DIR / "data" / "sales_insight.sqlite3"
UI_DIR = WEB_DIR / "giaodien"

PAGE_FILES = {
    "overview": next(path for path in UI_DIR.glob("*.html") if path.name.startswith("\u0054\u1ed5ng quan")),
    "single": next(path for path in UI_DIR.glob("*.html") if path.name.startswith("\u0044\u1ef1 \u0111o\u00e1n m\u1ed9t")),
    "batch": next(path for path in UI_DIR.glob("*.html") if path.name.startswith("\u0044\u1ef1 \u0111o\u00e1n theo")),
    "batch_results": next(path for path in UI_DIR.glob("*.html") if path.name.startswith("\u004b\u1ebft qu\u1ea3")),
    "models": next(path for path in UI_DIR.glob("*.html") if path.name.startswith("So s\u00e1nh")),
    "features": next(path for path in UI_DIR.glob("*.html") if path.name.startswith("\u0044\u1eef li\u1ec7u")),
}

app = FastAPI(
    title="Sales Insight API",
    description="Dashboard and live customer repurchase scoring API.",
    version="2.0.0",
)

MAX_BATCH_ROWS = 100_000
def _connect_database() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _initialize_database() -> None:
    connection = _connect_database()
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS prediction_runs (
                run_id TEXT PRIMARY KEY,
                run_type TEXT NOT NULL CHECK (run_type IN ('single', 'batch')),
                created_at TEXT NOT NULL,
                source_filename TEXT,
                model_name TEXT NOT NULL,
                threshold REAL NOT NULL,
                total_records INTEGER NOT NULL,
                predicted_repurchase_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prediction_records (
                record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES prediction_runs(run_id) ON DELETE CASCADE,
                input_row_number INTEGER,
                rank INTEGER,
                customer_id TEXT,
                feature_values_json TEXT NOT NULL,
                probability_repurchase_90d REAL NOT NULL,
                predicted_repurchase INTEGER NOT NULL,
                campaign_top_10_percent INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_prediction_records_run_rank
                ON prediction_records(run_id, rank);
            CREATE INDEX IF NOT EXISTS idx_prediction_runs_created_at
                ON prediction_runs(created_at DESC);
            """
        )
    finally:
        connection.close()


def _persist_prediction_run(
    *,
    run_id: str,
    run_type: str,
    source_filename: str | None,
    model_name: str,
    threshold: float,
    records: list[dict],
) -> str:
    created_at = datetime.now(timezone.utc).isoformat()
    predicted_count = sum(int(record["predicted_repurchase"]) for record in records)
    connection = _connect_database()
    try:
        with connection:
            connection.execute(
                """INSERT INTO prediction_runs
                   (run_id, run_type, created_at, source_filename, model_name, threshold,
                    total_records, predicted_repurchase_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, run_type, created_at, source_filename, model_name, threshold,
                 len(records), predicted_count),
            )
            connection.executemany(
                """INSERT INTO prediction_records
                   (run_id, input_row_number, rank, customer_id, feature_values_json,
                    probability_repurchase_90d, predicted_repurchase, campaign_top_10_percent)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        run_id,
                        record.get("input_row_number"),
                        record.get("rank"),
                        record.get("customer_id"),
                        json.dumps(
                            record["feature_values"],
                            ensure_ascii=False,
                            default=lambda value: value.item() if hasattr(value, "item") else str(value),
                        ),
                        float(record["probability_repurchase_90d"]),
                        int(record["predicted_repurchase"]),
                        int(bool(record.get("campaign_top_10_percent", False))),
                    )
                    for record in records
                ],
            )
    finally:
        connection.close()
    return created_at


def _stored_run(run_id: str) -> tuple[dict, list[dict]] | None:
    connection = _connect_database()
    try:
        run = connection.execute(
            "SELECT * FROM prediction_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if run is None:
            return None
        rows = connection.execute(
            """SELECT input_row_number, rank, customer_id, feature_values_json,
                      probability_repurchase_90d, predicted_repurchase,
                      campaign_top_10_percent
               FROM prediction_records WHERE run_id = ?
               ORDER BY COALESCE(rank, input_row_number), record_id""",
            (run_id,),
        ).fetchall()
        items = [
            {
                "input_row_number": row["input_row_number"],
                "rank": row["rank"],
                "customer_id": row["customer_id"],
                "feature_values": json.loads(row["feature_values_json"]),
                "probability_repurchase_90d": row["probability_repurchase_90d"],
                "predicted_repurchase": row["predicted_repurchase"],
                "campaign_top_10_percent": bool(row["campaign_top_10_percent"]),
                "threshold": run["threshold"],
                "model_name": run["model_name"],
            }
            for row in rows
        ]
        return dict(run), items
    finally:
        connection.close()


_initialize_database()


class CustomerFeatures(BaseModel):
    customer_id: str | None = Field(default=None, max_length=200)
    recency: float = Field(ge=0)
    tenure: float = Field(ge=0)
    frequency: int = Field(ge=1)
    monetary: float = Field(ge=0)
    aov: float = Field(ge=0)
    monetary_max: float = Field(ge=0)
    monetary_std: float = Field(ge=0)
    discount_ratio: float = Field(ge=0, le=1)
    pct_online: float = Field(ge=0, le=1)
    n_distinct_categories: int = Field(ge=0)
    has_return: int = Field(ge=0, le=1)
    member_level_encoded: int = Field(ge=0, le=5)
    avg_units_per_invoice: float = Field(ge=0)

    def model_features(self) -> dict:
        values = self.model_dump()
        values.pop("customer_id", None)
        return values


class PredictRequest(BaseModel):
    customer_id: str = Field(min_length=1, description="An anonymized customer ID")


@lru_cache(maxsize=1)
def _model_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact is missing: {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)
    missing = {"model", "features", "threshold", "model_name"} - set(artifact)
    if missing:
        raise RuntimeError(f"Model artifact is missing keys: {', '.join(sorted(missing))}")
    if list(artifact["features"]) != FULL_FEATURES:
        raise RuntimeError("Saved model features do not match src.features.FULL_FEATURES.")
    return artifact


def _model_or_503() -> dict:
    try:
        return _model_artifact()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Không tải được mô hình. Hãy dùng Python đã cài đúng PyTorch và scikit-learn. Chi tiết: {exc}",
        ) from exc


def _score_frame(features: pd.DataFrame, artifact: dict) -> np.ndarray:
    try:
        ordered = features.loc[:, artifact["features"]]
        probabilities = np.asarray(artifact["model"].predict_proba(ordered))[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Mô hình không thể chấm điểm: {exc}") from exc
    if len(probabilities) != len(features) or not np.isfinite(probabilities).all():
        raise HTTPException(status_code=500, detail="Mô hình trả về xác suất không hợp lệ.")
    return np.clip(probabilities, 0.0, 1.0)


def _validate_feature_consistency(features: dict) -> None:
    if features["recency"] > features["tenure"]:
        raise HTTPException(status_code=422, detail="recency không thể lớn hơn tenure.")
    if features["monetary_max"] > features["monetary"]:
        raise HTTPException(status_code=422, detail="monetary_max không thể lớn hơn monetary.")


def _validate_batch_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str | None]]:
    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if frame.columns.duplicated().any():
        raise HTTPException(status_code=422, detail="CSV có tên cột bị lặp sau khi chuẩn hóa.")
    missing = [column for column in FULL_FEATURES if column not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"CSV thiếu cột bắt buộc: {', '.join(missing)}")
    allowed = set(FULL_FEATURES) | {"customer_id", "target"}
    extras = [column for column in frame.columns if column not in allowed]
    if extras:
        raise HTTPException(status_code=422, detail=f"CSV có cột không hỗ trợ: {', '.join(extras)}")
    if len(frame) == 0:
        raise HTTPException(status_code=422, detail="CSV không có dòng dữ liệu.")
    if len(frame) > MAX_BATCH_ROWS:
        raise HTTPException(status_code=413, detail=f"Tối đa {MAX_BATCH_ROWS:,} dòng mỗi lần chấm điểm.")

    customer_ids = (
        frame["customer_id"].fillna("").astype(str).str.strip().map(lambda value: value or None).tolist()
        if "customer_id" in frame
        else [None] * len(frame)
    )
    numeric = frame[FULL_FEATURES].apply(pd.to_numeric, errors="coerce")
    errors: list[dict] = []
    row_numbers = {idx: position + 2 for position, idx in enumerate(numeric.index)}
    for column in FULL_FEATURES:
        bad = numeric[column].isna() | ~np.isfinite(numeric[column].fillna(0))
        for idx in numeric.index[bad][:5]:
            errors.append({"row": row_numbers[idx], "column": column, "message": "Cần là số hữu hạn."})
    ranges = {
        "recency": (0, None), "tenure": (0, None), "frequency": (1, None),
        "monetary": (0, None), "aov": (0, None), "monetary_max": (0, None),
        "monetary_std": (0, None), "discount_ratio": (0, 1), "pct_online": (0, 1),
        "n_distinct_categories": (0, None), "has_return": (0, 1),
        "member_level_encoded": (0, 5), "avg_units_per_invoice": (0, None),
    }
    for column, (low, high) in ranges.items():
        bad = numeric[column].lt(low)
        if high is not None:
            bad |= numeric[column].gt(high)
        for idx in numeric.index[bad][:5]:
            errors.append({"row": row_numbers[idx], "column": column, "message": "Giá trị nằm ngoài miền cho phép."})
    for column in ("frequency", "n_distinct_categories", "has_return", "member_level_encoded"):
        bad = numeric[column].notna() & (numeric[column] % 1 != 0)
        for idx in numeric.index[bad][:5]:
            errors.append({"row": row_numbers[idx], "column": column, "message": "Cột này cần là số nguyên."})
    if not errors:
        inconsistent = (numeric["recency"] > numeric["tenure"]) | (numeric["monetary_max"] > numeric["monetary"])
        for idx in numeric.index[inconsistent][:10]:
            errors.append({"row": row_numbers[idx], "column": "features", "message": "Kiểm tra recency ≤ tenure và monetary_max ≤ monetary."})
    if errors:
        raise HTTPException(status_code=422, detail={"message": "CSV có dữ liệu không hợp lệ.", "errors": errors[:50]})
    return numeric.reset_index(drop=True), customer_ids


def _require_predictions_file() -> None:
    if not PREDICTIONS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Prediction CSV is missing. Run `python -m src.predict_batch` first.",
        )


@lru_cache(maxsize=1)
def _prediction_frame() -> pd.DataFrame:
    _require_predictions_file()
    frame = pd.read_csv(PREDICTIONS_PATH, dtype={"customer_id": "string"})
    required = {
        "customer_id",
        "probability_repurchase_90d",
        "predicted_repurchase",
        "campaign_top_10_percent",
        "cutoff_date",
        "model_name",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction CSV is missing columns: {', '.join(missing)}",
        )
    frame = frame.copy()
    frame["customer_id"] = frame["customer_id"].astype("string")
    frame["probability_repurchase_90d"] = pd.to_numeric(
        frame["probability_repurchase_90d"], errors="coerce"
    )
    frame["predicted_repurchase"] = pd.to_numeric(
        frame["predicted_repurchase"], errors="coerce"
    ).fillna(0).astype(int)
    frame["campaign_top_10_percent"] = frame["campaign_top_10_percent"].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )
    frame = frame.dropna(subset=["customer_id", "probability_repurchase_90d"])
    return frame.sort_values(
        "probability_repurchase_90d", ascending=False, kind="stable"
    ).reset_index(drop=True)


def _record(row: pd.Series) -> dict:
    return {
        "customer_id": str(row["customer_id"]),
        "probability_repurchase_90d": float(row["probability_repurchase_90d"]),
        "predicted_repurchase": int(row["predicted_repurchase"]),
        "campaign_top_10_percent": bool(row["campaign_top_10_percent"]),
        "cutoff_date": str(row["cutoff_date"]),
        "model_name": str(row["model_name"]),
    }


@app.get("/", response_class=FileResponse, include_in_schema=False)
def overview_page():
    return FileResponse(PAGE_FILES["overview"])


@app.get("/lookup", response_class=FileResponse, include_in_schema=False)
def lookup_page():
    return FileResponse(PAGE_FILES["single"])


@app.get("/campaign", response_class=FileResponse, include_in_schema=False)
def campaign_page():
    return FileResponse(PAGE_FILES["batch_results"])


@app.get("/predict-single", response_class=FileResponse, include_in_schema=False)
def single_prediction_page():
    return FileResponse(PAGE_FILES["single"])


@app.get("/predict-batch", response_class=FileResponse, include_in_schema=False)
def batch_prediction_page():
    return FileResponse(PAGE_FILES["batch"])


@app.get("/batch-results", response_class=FileResponse, include_in_schema=False)
def batch_results_page():
    return FileResponse(PAGE_FILES["batch_results"])


@app.get("/models", response_class=FileResponse, include_in_schema=False)
def models_page():
    return FileResponse(PAGE_FILES["models"])


@app.get("/features", response_class=FileResponse, include_in_schema=False)
def features_page():
    return FileResponse(PAGE_FILES["features"])


@app.get("/health")
def health():
    try:
        artifact = _model_artifact()
        model_status = {"available": True, "model_name": artifact["model_name"], "threshold": float(artifact["threshold"])}
    except Exception as exc:
        model_status = {"available": False, "error": str(exc)}
    return {
        "status": "ok",
        "predictions_available": PREDICTIONS_PATH.exists(),
        "storage_available": DATABASE_PATH.exists(),
        "storage_engine": "SQLite",
        "model": model_status,
    }


@app.get("/api/model-info")
def model_info():
    artifact = _model_or_503()
    return {
        "model_name": artifact["model_name"],
        "threshold": float(artifact["threshold"]),
        "features": artifact["features"],
        "cutoff": artifact.get("cutoff"),
        "validation_pr_auc": artifact.get("validation_pr_auc"),
    }


@app.post("/api/predict-single")
def predict_single(request: CustomerFeatures):
    values = request.model_features()
    _validate_feature_consistency(values)
    artifact = _model_or_503()
    features = pd.DataFrame([{column: values[column] for column in artifact["features"]}])
    probability = float(_score_frame(features, artifact)[0])
    threshold = float(artifact["threshold"])
    run_id = uuid.uuid4().hex
    created_at = _persist_prediction_run(
        run_id=run_id,
        run_type="single",
        source_filename=None,
        model_name=artifact["model_name"],
        threshold=threshold,
        records=[{
            "input_row_number": 1,
            "rank": None,
            "customer_id": request.customer_id,
            "feature_values": values,
            "probability_repurchase_90d": probability,
            "predicted_repurchase": int(probability >= threshold),
        }],
    )
    return {
        "run_id": run_id,
        "created_at": created_at,
        "customer_id": request.customer_id,
        "probability_repurchase_90d": probability,
        "predicted_repurchase": int(probability >= threshold),
        "threshold": threshold,
        "model_name": artifact["model_name"],
        "feature_values": values,
    }


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Chỉ chấp nhận tệp CSV.")
    content = await file.read(50 * 1024 * 1024 + 1)
    await file.close()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Tệp CSV vượt quá giới hạn 50 MB.")
    try:
        source = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Không đọc được CSV UTF-8: {exc}") from exc
    features, customer_ids = _validate_batch_frame(source)
    artifact = _model_or_503()
    probabilities = _score_frame(features, artifact)
    threshold = float(artifact["threshold"])
    order = np.argsort(-probabilities, kind="stable")
    top_count = max(1, int(np.ceil(len(probabilities) * 0.10)))
    top_positions = set(order[:top_count].tolist())
    rows = []
    for rank, position in enumerate(order, start=1):
        probability = float(probabilities[position])
        rows.append({
            "rank": rank,
            "input_row_number": int(position) + 2,
            "customer_id": customer_ids[position],
            "probability_repurchase_90d": probability,
            "predicted_repurchase": int(probability >= threshold),
            "campaign_top_10_percent": position in top_positions,
            "threshold": threshold,
            "model_name": artifact["model_name"],
        })
    job_id = uuid.uuid4().hex
    records = []
    for item in rows:
        position = item["input_row_number"] - 2
        feature_values = features.iloc[position].to_dict()
        records.append({**item, "feature_values": feature_values})
    created_at = _persist_prediction_run(
        run_id=job_id,
        run_type="batch",
        source_filename=Path(filename).name,
        model_name=artifact["model_name"],
        threshold=threshold,
        records=records,
    )
    result = {
        "total": len(rows),
        "predicted_repurchase_count": int(sum(row["predicted_repurchase"] for row in rows)),
        "predicted_repurchase_rate": float(np.mean(probabilities >= threshold)),
        "campaign_top_10_count": top_count,
        "threshold": threshold,
        "model_name": artifact["model_name"],
        "filename": Path(filename).name,
        "created_at": created_at,
        "items": rows,
    }
    return {"job_id": job_id, **{key: value for key, value in result.items() if key != "items"}}


@app.get("/api/predict-batch/{job_id}")
def get_batch_result(job_id: str):
    stored = _stored_run(job_id)
    if stored is None or stored[0]["run_type"] != "batch":
        raise HTTPException(status_code=404, detail="Không tìm thấy kết quả chấm theo lô.")
    run, items = stored
    total = len(items)
    predicted_count = int(run["predicted_repurchase_count"])
    return {
        "job_id": run["run_id"],
        "total": total,
        "predicted_repurchase_count": predicted_count,
        "predicted_repurchase_rate": predicted_count / total if total else 0.0,
        "campaign_top_10_count": sum(item["campaign_top_10_percent"] for item in items),
        "threshold": run["threshold"],
        "model_name": run["model_name"],
        "filename": run["source_filename"],
        "created_at": run["created_at"],
        "items": items,
    }


@app.get("/api/runs")
def list_prediction_runs(limit: int = Query(default=25, ge=1, le=100)):
    connection = _connect_database()
    try:
        rows = connection.execute(
            """SELECT run_id, run_type, created_at, source_filename, model_name,
                      threshold, total_records, predicted_repurchase_count
               FROM prediction_runs ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return {"items": [dict(row) for row in rows], "limit": limit}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}")
def get_prediction_run(run_id: str):
    stored = _stored_run(run_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy lịch sử dự đoán.")
    run, items = stored
    return {**run, "items": items}


@app.get("/api/summary")
def summary():
    frame = _prediction_frame()
    total = int(len(frame))
    predicted = int(frame["predicted_repurchase"].sum())
    campaign_total = int(frame["campaign_top_10_percent"].sum())
    first = frame.iloc[0] if total else None
    return {
        "total_customers": total,
        "predicted_repurchase_count": predicted,
        "predicted_repurchase_rate": predicted / total if total else 0.0,
        "campaign_top_10_count": campaign_total,
        "cutoff_date": str(first["cutoff_date"]) if first is not None else None,
        "model_name": str(first["model_name"]) if first is not None else None,
    }


@app.get("/api/customers")
def customers(
    campaign_only: bool = False,
    search: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
):
    frame = _prediction_frame()
    if campaign_only:
        frame = frame[frame["campaign_top_10_percent"]]
    if search:
        term = search.strip().casefold()
        if term:
            frame = frame[
                frame["customer_id"].str.casefold().str.contains(term, regex=False)
            ]
    total = int(len(frame))
    page = frame.iloc[offset : offset + limit]
    return {
        "items": [_record(row) for _, row in page.iterrows()],
        "total": total,
        "offset": offset,
        "limit": limit,
    }


@app.get("/api/customers/export")
def export_customers(campaign_only: bool = True):
    frame = _prediction_frame()
    if campaign_only:
        frame = frame[frame["campaign_top_10_percent"]]
    columns = [
        "customer_id",
        "probability_repurchase_90d",
        "predicted_repurchase",
        "campaign_top_10_percent",
        "cutoff_date",
        "model_name",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(columns)
    for row in frame[columns].itertuples(index=False, name=None):
        writer.writerow(row)
    filename = "priority_customers.csv" if campaign_only else "customer_predictions.csv"
    return Response(
        content="\ufeff" + buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/customers/{customer_id}")
def customer(customer_id: str):
    frame = _prediction_frame()
    match = frame[frame["customer_id"].str.casefold() == customer_id.strip().casefold()]
    if match.empty:
        raise HTTPException(status_code=404, detail="Customer ID was not found in this snapshot.")
    return _record(match.iloc[0])


@app.post("/predict")
def predict(request: PredictRequest):
    return customer(request.customer_id)
