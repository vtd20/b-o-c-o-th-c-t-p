"""Tạo đặc trưng dự đoán khách hàng mua lại trong 90 ngày từ Parquet đã làm sạch.

Mô-đun sử dụng các đầu ra đã làm sạch của tuần 4-5 trong ``data/`` và không
truy vấn PostgreSQL. Đặc trưng chỉ dùng giao dịch đến ngày chốt; nhãn dùng
các giao dịch bán hợp lệ trong cửa sổ 90 ngày tiếp theo.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

BASELINE_FEATURES = ["recency", "frequency", "monetary"]
FULL_FEATURES = [
    "recency",
    "tenure",
    "frequency",
    "monetary",
    "aov",
    "monetary_max",
    "monetary_std",
    "discount_ratio",
    "pct_online",
    "n_distinct_categories",
    "has_return",
    "member_level_encoded",
    "avg_units_per_invoice",
]
SALE_TYPES = {"550", "551", "552"}
RETURN_TYPE = "553"


def _bool_series(values: pd.Series, default: bool = False) -> pd.Series:
    """Chuẩn hóa cột logic được lưu dưới dạng bool hoặc văn bản."""
    text = values.astype("string").str.strip().str.lower()
    normalized = text.map(
        {"true": True, "t": True, "1": True, "false": False, "f": False, "0": False}
    )
    return normalized.fillna(default).astype(bool)


def _load_clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    invoice_path = DATA_DIR / "invoice_clean.parquet"
    lines_path = DATA_DIR / "product_lines_clean.parquet"
    missing = [str(path) for path in (invoice_path, lines_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing cleaned Week 4-5 Parquet input(s): " + ", ".join(missing)
        )

    invoices = pd.read_parquet(invoice_path)
    lines = pd.read_parquet(lines_path)

    required_invoice = {"invoice_id", "invoice_date_dt", "invoice_type"}
    missing_columns = required_invoice - set(invoices.columns)
    if missing_columns:
        raise ValueError(f"invoice_clean.parquet is missing columns: {sorted(missing_columns)}")
    if "customer_id_clean" not in invoices.columns and "customer_id" not in invoices.columns:
        raise ValueError("invoice_clean.parquet needs customer_id_clean or customer_id")
    if "actual_amount_num" in invoices.columns:
        invoices["actual_amount_num"] = pd.to_numeric(
            invoices["actual_amount_num"], errors="coerce"
        )
    elif "actual_amount" in invoices.columns:
        invoices["actual_amount_num"] = pd.to_numeric(
            invoices["actual_amount"], errors="coerce"
        )
    else:
        raise ValueError("invoice_clean.parquet needs actual_amount or actual_amount_num")

    invoices["invoice_date_dt"] = pd.to_datetime(invoices["invoice_date_dt"], errors="coerce")
    invoices["invoice_type_clean"] = invoices["invoice_type"].astype("string").str.strip()
    customer_col = "customer_id_clean" if "customer_id_clean" in invoices else "customer_id"
    invoices["customer_id_model"] = (
        invoices[customer_col].astype("string").str.strip().replace("", pd.NA)
    )

    valid_col = "is_revenue_valid_bool" if "is_revenue_valid_bool" in invoices else "is_revenue_valid"
    cancelled_col = "is_cancelled_bool" if "is_cancelled_bool" in invoices else "is_cancelled"
    failed_col = "is_failed_bool" if "is_failed_bool" in invoices else "is_failed"
    for col in (valid_col, cancelled_col, failed_col):
        if col not in invoices.columns:
            raise ValueError(f"invoice_clean.parquet is missing status column: {col}")

    invoices["_status_ok"] = (
        _bool_series(invoices[valid_col], default=False)
        & ~_bool_series(invoices[cancelled_col], default=True)
        & ~_bool_series(invoices[failed_col], default=True)
    )
    invoices["_valid_sale"] = (
        invoices["_status_ok"]
        & invoices["invoice_type_clean"].isin(SALE_TYPES)
        & invoices["actual_amount_num"].gt(0)
        & invoices["customer_id_model"].notna()
        & invoices["invoice_date_dt"].notna()
    )
    invoices["_valid_return"] = (
        invoices["_status_ok"]
        & invoices["invoice_type_clean"].eq(RETURN_TYPE)
        & invoices["customer_id_model"].notna()
        & invoices["invoice_date_dt"].notna()
    )

    if "discount_amount_num" in invoices.columns:
        invoices["discount_amount_num"] = pd.to_numeric(
            invoices["discount_amount_num"], errors="coerce"
        )
    else:
        invoices["discount_amount_num"] = pd.to_numeric(
            invoices.get("discount_amount", 0), errors="coerce"
        )
    if "total_amount_num" in invoices.columns:
        invoices["total_amount_num"] = pd.to_numeric(
            invoices["total_amount_num"], errors="coerce"
        )
    else:
        invoices["total_amount_num"] = pd.to_numeric(
            invoices.get("total_amount", 0), errors="coerce"
        )

    if "invoice_id" in lines.columns:
        lines["invoice_id"] = lines["invoice_id"].astype("string").str.strip()
    invoices["invoice_id"] = invoices["invoice_id"].astype("string").str.strip()
    return invoices, lines


def _member_level_code(value) -> int:
    text = str(value).strip().lower()
    if "kim cương" in text or "diamond" in text:
        return 5
    if "bạch kim" in text or "platinum" in text:
        return 4
    if "vàng" in text or "gold" in text:
        return 3
    if "bạc" in text or "silver" in text:
        return 2
    if "nhí" in text or "basic" in text:
        return 1
    return 0


def _customer_features(
    invoices: pd.DataFrame,
    lines: pd.DataFrame,
    cutoff_date: str,
    target_end_date: str | None,
) -> pd.DataFrame:
    cutoff = pd.Timestamp(cutoff_date)
    target_end = pd.Timestamp(target_end_date) if target_end_date is not None else None
    if target_end is not None and target_end <= cutoff:
        raise ValueError("target_end_date must be after cutoff_date")

    valid_sales = invoices.loc[invoices["_valid_sale"]].copy()
    history = valid_sales.loc[valid_sales["invoice_date_dt"] <= cutoff].copy()
    label_window = (
        valid_sales.loc[
            valid_sales["invoice_date_dt"].gt(cutoff)
            & valid_sales["invoice_date_dt"].le(target_end)
        ]
        if target_end is not None
        else valid_sales.iloc[0:0]
    )
    if history.empty:
        raise ValueError(f"No eligible sales before cutoff {cutoff_date}")

    history = history.sort_values(["invoice_date_dt", "invoice_id"])
    grouped = history.groupby("customer_id_model", sort=False)
    features = grouped.agg(
        last_purchase=("invoice_date_dt", "max"),
        first_purchase=("invoice_date_dt", "min"),
        frequency=("invoice_id", "nunique"),
        monetary=("actual_amount_num", "sum"),
        aov=("actual_amount_num", "mean"),
        monetary_max=("actual_amount_num", "max"),
        monetary_std=("actual_amount_num", "std"),
        discount_total=("discount_amount_num", "sum"),
        gross_total=("total_amount_num", "sum"),
    )
    features["recency"] = (cutoff - features.pop("last_purchase")).dt.total_seconds() / 86400
    features["tenure"] = (cutoff - features.pop("first_purchase")).dt.total_seconds() / 86400
    features["monetary_std"] = features["monetary_std"].fillna(0)
    features["discount_ratio"] = (
        features["discount_total"] / features["gross_total"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0).clip(0, 1)

    channel_col = "sale_channel_clean" if "sale_channel_clean" in history else "sale_channel"
    if channel_col in history.columns:
        channels = history[channel_col].astype("string").str.strip()
        known = channels.notna() & ~channels.str.lower().isin(["", "unknown", "none", "null"])
        is_store = channels.str.lower().str.contains("cửa hàng|store|in-store", regex=True, na=False)
        channel_rates = ( ~is_store[known] ).groupby(history.loc[known, "customer_id_model"]).mean()
        features["pct_online"] = channel_rates
    else:
        features["pct_online"] = 0.0
    features["pct_online"] = features["pct_online"].fillna(0).clip(0, 1)

    level_col = "member_level_clean" if "member_level_clean" in history else "member_level"
    if level_col in history.columns:
        latest_level = grouped[level_col].last()
        features["member_level_encoded"] = latest_level.map(_member_level_code).astype(int)
    else:
        features["member_level_encoded"] = 0

# Chỉ ghép thuộc tính mặt hàng với giao dịch bán hợp lệ trước ngày chốt.
    if not lines.empty and {"invoice_id", "quantity_num"}.issubset(lines.columns):
        eligible_ids = history[["invoice_id", "customer_id_model"]].drop_duplicates("invoice_id")
        item_lines = lines.merge(eligible_ids, on="invoice_id", how="inner", validate="many_to_one")
        if "is_sales_item" in item_lines.columns:
            item_lines = item_lines.loc[_bool_series(item_lines["is_sales_item"], default=False)]
        item_lines["quantity_num"] = pd.to_numeric(item_lines["quantity_num"], errors="coerce").fillna(0)
        unit_sum = item_lines.groupby("customer_id_model")["quantity_num"].sum()
        features["avg_units_per_invoice"] = unit_sum.div(features["frequency"])
        category_col = "category_clean" if "category_clean" in item_lines else "group_cat_clean"
        if category_col in item_lines.columns:
            categories = item_lines[category_col].astype("string").str.strip()
            item_lines = item_lines.loc[
                categories.notna() & ~categories.str.lower().isin(["", "unknown", "none", "null"])
            ].copy()
            features["n_distinct_categories"] = (
                item_lines.groupby("customer_id_model")[category_col].nunique()
            )
        else:
            features["n_distinct_categories"] = 0
    else:
        features["avg_units_per_invoice"] = 0.0
        features["n_distinct_categories"] = 0
    features["avg_units_per_invoice"] = features["avg_units_per_invoice"].fillna(0)
    features["n_distinct_categories"] = features["n_distinct_categories"].fillna(0).astype(int)

    prior_returns = invoices.loc[
        invoices["_valid_return"] & invoices["invoice_date_dt"].le(cutoff),
        "customer_id_model",
    ].drop_duplicates()
    features["has_return"] = features.index.isin(prior_returns).astype(int)

    if target_end is not None:
        label_customers = set(label_window["customer_id_model"].dropna())
        features["target"] = features.index.isin(label_customers).astype(int)
    features.index.name = "customer_id"
    features = features.reset_index()

    numeric_features = [column for column in FULL_FEATURES if column in features.columns]
    features[numeric_features] = features[numeric_features].apply(pd.to_numeric, errors="coerce")
    features[numeric_features] = features[numeric_features].replace([np.inf, -np.inf], np.nan).fillna(0)
    return features


def extract_rfm_dataset(cutoff_date: str, target_end_date: str) -> pd.DataFrame:
    """Tạo bộ dữ liệu RFM theo khách hàng và nhãn mua lại trong 90 ngày."""
    invoices, lines = _load_clean_data()
    dataset = _customer_features(invoices, lines, cutoff_date, target_end_date)
    return dataset[["customer_id", *BASELINE_FEATURES, "target"]].copy()


def extract_full_dataset(cutoff_date: str, target_end_date: str) -> pd.DataFrame:
    """Tạo bộ dữ liệu khách hàng mở rộng chỉ từ các tệp Parquet đã làm sạch."""
    invoices, lines = _load_clean_data()
    dataset = _customer_features(invoices, lines, cutoff_date, target_end_date)
    return dataset[["customer_id", *FULL_FEATURES, "target"]].copy()


def extract_prediction_features(cutoff_date: str) -> pd.DataFrame:
    """Tạo ảnh chụp khách hàng chưa có nhãn từ giao dịch hợp lệ đến ngày chốt."""
    invoices, lines = _load_clean_data()
    dataset = _customer_features(invoices, lines, cutoff_date, None)
    return dataset[["customer_id", *FULL_FEATURES]].copy()


def generate_all_datasets() -> dict[str, pd.DataFrame]:
    """Tạo các tệp Parquet đặc trưng theo thời gian cho tập huấn luyện và kiểm tra."""
    specifications = {
        "cv1_train_full.parquet": ("2025-01-31 23:59:59", "2025-04-30 23:59:59", "full"),
        "cv1_validation_full.parquet": ("2025-04-30 23:59:59", "2025-07-31 23:59:59", "full"),
        "cv2_train_full.parquet": ("2025-02-28 23:59:59", "2025-05-31 23:59:59", "full"),
        "cv2_validation_full.parquet": ("2025-05-31 23:59:59", "2025-08-31 23:59:59", "full"),
        "train_baseline.parquet": ("2025-06-30 23:59:59", "2025-09-30 23:59:59", "baseline"),
        "test_baseline.parquet": ("2025-09-30 23:59:59", "2025-12-31 23:59:59", "baseline"),
        "train_full.parquet": ("2025-06-30 23:59:59", "2025-09-30 23:59:59", "full"),
        "test_full.parquet": ("2025-09-30 23:59:59", "2025-12-31 23:59:59", "full"),
    }
    generated: dict[str, pd.DataFrame] = {}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    invoices, lines = _load_clean_data()
    for filename, (cutoff, target_end, feature_set) in specifications.items():
        frame = _customer_features(invoices, lines, cutoff, target_end)
        selected = BASELINE_FEATURES if feature_set == "baseline" else FULL_FEATURES
        frame = frame[["customer_id", *selected, "target"]].copy()
        frame.to_parquet(DATA_DIR / filename, index=False)
        generated[filename] = frame
        print(
            f"{filename}: rows={len(frame):,}; positives={int(frame['target'].sum()):,}; "
            f"rate={frame['target'].mean():.2%}; features={frame.shape[1] - 2}"
        )
    print(f"Đã lưu {len(generated)} bộ dữ liệu đặc trưng vào {DATA_DIR}")
    return generated


if __name__ == "__main__":
    generate_all_datasets()
