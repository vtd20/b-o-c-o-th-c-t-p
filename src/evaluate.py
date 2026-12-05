"""Các hàm đánh giá và trực quan hóa dùng chung cho quy trình huấn luyện và so sánh mô hình."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"


def find_best_threshold(y_true, y_proba) -> float:
    """Chọn ngưỡng F1 chỉ từ dự đoán trên tập xác thực."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    best_f1, best_threshold = -1.0, 0.5
    for threshold in np.arange(0.05, 0.951, 0.01):
        score = f1_score(y_true, y_proba >= threshold, zero_division=0)
        if score > best_f1:
            best_f1, best_threshold = score, threshold
    return round(float(best_threshold), 2)


def lift_at_top_k(y_true, y_proba, fraction: float = 0.10) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    if len(y_true) == 0 or y_true.mean() == 0:
        return 0.0
    n_top = max(1, int(np.ceil(len(y_true) * fraction)))
    top = np.argsort(y_proba)[::-1][:n_top]
    return float(y_true[top].mean() / y_true.mean())


def evaluate_probabilities(y_true, y_proba, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "lift_top10": lift_at_top_k(y_true, y_proba, 0.10),
        "lift_top20": lift_at_top_k(y_true, y_proba, 0.20),
        "positive_rate": float(y_true.mean()),
    }


def summarize_data_skewness(
    frame: pd.DataFrame,
    features: list[str],
    skewed_candidates: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Thống kê phân phối và độ lệch (skewness) các đặc trưng trên tập huấn luyện."""
    candidates = set(skewed_candidates or [])
    rows = []
    for col in features:
        series = pd.to_numeric(frame[col], errors="coerce").dropna()
        skew_val = float(series.skew()) if len(series) > 2 else 0.0
        log_skew = float(np.log1p(np.clip(series, a_min=0.0, a_max=None)).skew()) if len(series) > 2 else 0.0
        rows.append(
            {
                "feature": col,
                "min": float(series.min()),
                "median": float(series.median()),
                "mean": float(series.mean()),
                "p99": float(series.quantile(0.99)),
                "max": float(series.max()),
                "skewness": round(skew_val, 3),
                "log1p_skewness": round(log_skew, 3),
                "apply_log1p": col in candidates if candidates else abs(skew_val) > 1.0,
            }
        )
    return pd.DataFrame(rows).sort_values("skewness", ascending=False).reset_index(drop=True)


def plot_data_diagnostics(
    frame: pd.DataFrame,
    features: list[str],
    target_col: str = "target",
    skewed_features: tuple[str, ...] | list[str] | None = None,
    title_prefix: str = "Tập huấn luyện",
    show: bool = True,
):
    """Vẽ biểu đồ kiểm tra mất cân bằng lớp và độ lệch phân phối trước/sau log1p."""
    import matplotlib.pyplot as plt

    y = frame[target_col].astype(int)
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    pos_ratio = float(y.mean())
    imbalance_ratio = counts[0] / max(int(counts[1]), 1)

    skew_df = summarize_data_skewness(frame, features, skewed_candidates=skewed_features)

    fig1, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    bars = axes[0].bar(
        ["Không mua lại (0)", "Mua lại (1)"],
        [int(counts[0]), int(counts[1])],
        color=["#64748b", "#016a61"],
        width=0.55,
    )
    for bar, val in zip(bars, [int(counts[0]), int(counts[1])]):
        pct = val / max(len(y), 1)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}\n({pct:.2%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_title(
        f"{title_prefix}: Tỷ lệ nhãn (1:0 = 1:{imbalance_ratio:.1f}, pos={pos_ratio:.2%})"
    )
    axes[0].set_ylabel("Số khách hàng")
    axes[0].set_ylim(0, max(int(counts[0]), 1) * 1.18)
    axes[0].grid(axis="y", alpha=0.25)

    ordered = skew_df.sort_values("skewness", ascending=True)
    colors = ["#d97706" if flag else "#4f5f7a" for flag in ordered["apply_log1p"]]
    axes[1].barh(ordered["feature"], ordered["skewness"], color=colors)
    axes[1].axvline(1.0, color="#ba1a1a", linestyle="--", linewidth=1.2, label="Ngưỡng lệch |skew|=1.0")
    axes[1].set_title(f"{title_prefix}: Độ lệch phân phối (Skewness)")
    axes[1].set_xlabel("Skewness")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", alpha=0.25)
    fig1.tight_layout()

    selected_skewed = [
        col for col in skew_df.loc[skew_df["apply_log1p"], "feature"].tolist() if col in frame.columns
    ]
    fig2 = None
    if selected_skewed:
        cols_to_plot = selected_skewed[:6]
        n_rows = len(cols_to_plot)
        fig2, grid = plt.subplots(n_rows, 2, figsize=(12, 2.7 * n_rows))
        if n_rows == 1:
            grid = np.array([grid])
        for row_idx, col in enumerate(cols_to_plot):
            raw_vals = pd.to_numeric(frame[col], errors="coerce").dropna()
            clipped_upper = float(raw_vals.quantile(0.995)) if len(raw_vals) else 0.0
            trimmed = raw_vals[raw_vals <= clipped_upper] if clipped_upper > 0 else raw_vals
            log_vals = np.log1p(np.clip(raw_vals, a_min=0.0, a_max=None))

            grid[row_idx, 0].hist(trimmed, bins=40, color="#4f5f7a", alpha=0.85, edgecolor="white")
            grid[row_idx, 0].set_title(f"{col} (gốc <= p99.5, skew={raw_vals.skew():.2f})")
            grid[row_idx, 0].grid(axis="y", alpha=0.2)

            grid[row_idx, 1].hist(log_vals, bins=40, color="#016a61", alpha=0.85, edgecolor="white")
            grid[row_idx, 1].set_title(f"log1p({col}) (skew={log_vals.skew():.2f})")
            grid[row_idx, 1].grid(axis="y", alpha=0.2)
        fig2.suptitle(f"{title_prefix}: So sánh phân phối trước và sau log1p", y=1.01, fontsize=12)
        fig2.tight_layout()

    if show:
        plt.show()
    return skew_df, fig1, fig2


def plot_auc_curves(
    y_true,
    probabilities_by_model: dict[str, np.ndarray],
    title_suffix: str = "trên tập kiểm tra theo thời gian",
    show: bool = True,
):
    """Vẽ đường ROC-AUC và PR-AUC cho một hoặc nhiều mô hình trên cùng đồ thị."""
    import matplotlib.pyplot as plt

    y = np.asarray(y_true, dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for name, proba in probabilities_by_model.items():
        scores = np.asarray(proba, dtype=float)
        fpr, tpr, _ = roc_curve(y, scores)
        roc_val = roc_auc_score(y, scores)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{name} (ROC-AUC={roc_val:.4f})")

        precision, recall, _ = precision_recall_curve(y, scores)
        pr_val = average_precision_score(y, scores)
        axes[1].plot(recall, precision, linewidth=1.8, label=f"{name} (PR-AUC={pr_val:.4f})")

    axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1.1, label="Ngẫu nhiên (0.5000)")
    axes[0].set(
        title=f"Đường ROC {title_suffix}",
        xlabel="Tỷ lệ dương tính giả (FPR)",
        ylabel="Tỷ lệ dương tính đúng (TPR)",
    )
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].axhline(
        float(y.mean()),
        linestyle="--",
        color="gray",
        linewidth=1.1,
        label=f"Baseline dương tính ({y.mean():.2%})",
    )
    axes[1].set(
        title=f"Đường Precision-Recall {title_suffix}",
        xlabel="Độ bao phủ (Recall)",
        ylabel="Độ chính xác (Precision)",
    )
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_confusion_and_comparison(
    y_true,
    y_proba,
    threshold: float,
    model_name: str,
    comparison_df: pd.DataFrame | None = None,
    show: bool = True,
):
    """Vẽ Confusion Matrix cho mô hình được chọn và biểu đồ so sánh chỉ số nếu có nhiều mô hình."""
    import matplotlib.pyplot as plt

    y = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_proba, dtype=float) >= threshold).astype(int)
    cm = confusion_matrix(y, y_pred, labels=[0, 1])

    if comparison_df is not None and not comparison_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0 (Không mua)", "1 (Mua lại)"])
        disp.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format=",d")
        axes[0].set_title(f"Confusion Matrix — {model_name} (ngưỡng {threshold:.2f})")

        ordered = comparison_df.sort_values("pr_auc", ascending=True)
        y_pos = np.arange(len(ordered))
        height = 0.25
        axes[1].barh(y_pos - height, ordered["pr_auc"], height=height, label="PR-AUC (Test)", color="#016a61")
        axes[1].barh(y_pos, ordered["f1"], height=height, label="F1 (Test)", color="#4f5f7a")
        axes[1].barh(y_pos + height, ordered["roc_auc"], height=height, label="ROC-AUC (Test)", color="#0a1c34")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(ordered["family"])
        axes[1].set_xlim(0, 1.0)
        axes[1].set_title("So sánh chỉ số trên tập kiểm tra")
        axes[1].legend(loc="lower right", fontsize=8.5)
        axes[1].grid(axis="x", alpha=0.25)
    else:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0 (Không mua)", "1 (Mua lại)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format=",d")
        ax.set_title(f"Confusion Matrix — {model_name} (ngưỡng {threshold:.2f})")

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def write_error_analysis(frame: pd.DataFrame, y_proba, threshold: float) -> Path:
    """Ghi số lượng lỗi trên tập kiểm tra và phân tích theo độ gần/lần mua."""
    y_true = frame["target"].astype(int).to_numpy()
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    analysis = frame[[c for c in ["recency", "frequency", "target"] if c in frame]].copy()
    analysis["prediction"] = y_pred
    analysis["error"] = np.select(
        [
            (analysis["target"].eq(1) & analysis["prediction"].eq(1)),
            (analysis["target"].eq(0) & analysis["prediction"].eq(0)),
            (analysis["target"].eq(0) & analysis["prediction"].eq(1)),
        ],
        ["Dương tính đúng", "Âm tính đúng", "Dương tính giả"],
        default="Âm tính giả",
    )

    counts = analysis["error"].value_counts().reindex(
        ["Dương tính đúng", "Dương tính giả", "Âm tính đúng", "Âm tính giả"],
        fill_value=0,
    )
    lines = [
        "# Phân tích lỗi trên tập kiểm tra",
        "",
        "Báo cáo này đánh giá tập kiểm tra quý 4 đúng một lần. Ngưỡng phân loại được chọn từ các tập xác thực theo thời gian trước đó.",
        "",
        "## Tệp dữ liệu sử dụng",
        "",
        "Báo cáo dùng `data/test_full.parquet` (tập khách hàng với 13 đặc trưng và nhãn `target`) cùng xác suất dự đoán của mô hình được chọn. Bảng đối chiếu nhãn thực tế với dự đoán tại ngưỡng đã chọn; các nhóm lỗi được chia theo đặc trưng `recency`. Tệp kiểm tra giữ nguyên tỷ lệ lớp tự nhiên.",
        "",
        "Định nghĩa `recency` và các đặc trưng khác có trong [Từ điển đặc trưng](feature_dictionary.md).",
        "",
        f"- Số khách hàng kiểm tra: {len(analysis):,}",
        f"- Tỷ lệ mua lại: {y_true.mean():.2%}",
        f"- Ngưỡng phân loại: {threshold:.2f}",
        "",
        "| Kết quả phân loại | Số lượng |",
        "|:--|--:|",
    ]
    lines.extend(f"| {name} | {count:,} |" for name, count in counts.items())

    if "recency" in analysis:
        analysis["recency_group"] = pd.cut(
            analysis["recency"],
            bins=[-np.inf, 30, 60, 90, 180, 365, np.inf],
            labels=["0-30", "31-60", "61-90", "91-180", "181-365", "365+"],
        )
        recency = analysis.groupby("recency_group", observed=False).agg(
            customers=("target", "size"),
            actual_repurchase_rate=("target", "mean"),
            predicted_positive_rate=("prediction", "mean"),
        )
        lines += [
            "",
            "## Hồ sơ lỗi theo số ngày kể từ lần mua gần nhất tại ngày chốt",
            "",
            "| Số ngày từ lần mua gần nhất | Khách hàng | Tỷ lệ mua lại thực tế | Tỷ lệ dự đoán dương tính |",
            "|:--|--:|--:|--:|",
        ]
        for group, row in recency.iterrows():
            if int(row["customers"]) == 0:
                lines.append(f"| {group} | 0 | không có dữ liệu | không có dữ liệu |")
            else:
                lines.append(
                    f"| {group} | {int(row['customers']):,} | "
                    f"{row['actual_repurchase_rate']:.2%} | {row['predicted_positive_rate']:.2%} |"
                )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "error_analysis.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
