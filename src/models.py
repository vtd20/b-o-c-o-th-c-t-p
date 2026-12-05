"""Các hàm tiền xử lý và mô hình dự đoán khách hàng mua lại từ dữ liệu đã làm sạch."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SKEWED_LOG1P_FEATURES = (
    "recency",
    "tenure",
    "frequency",
    "monetary",
    "aov",
    "monetary_max",
    "monetary_std",
    "n_distinct_categories",
    "avg_units_per_invoice",
)
NUMERIC_PASS_FEATURES = ("discount_ratio", "pct_online", "has_return")
CATEGORICAL_FEATURES = ("member_level_encoded",)
MEMBER_LEVEL_CATEGORIES = [0, 1, 2, 3, 4, 5]


def safe_log1p(values):
    """Áp dụng log1p an toàn sau khi chặn dưới về 0 cho các biến lệch phải."""
    arr = np.asarray(values, dtype=np.float64)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


def build_preprocessor(
    features: list[str],
    onehot_categorical: bool = True,
    use_log1p: bool = True,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Tạo bộ tiền xử lý: log1p cho biến lệch phải, One-Hot cho biến phân loại và chuẩn hóa."""
    log_cols = [col for col in features if col in SKEWED_LOG1P_FEATURES]
    cat_cols = [col for col in features if col in CATEGORICAL_FEATURES]
    num_cols = [
        col
        for col in features
        if col not in log_cols and col not in cat_cols
    ]

    transformers = []
    if log_cols:
        steps = []
        if use_log1p:
            steps.append(
                (
                    "log1p",
                    FunctionTransformer(
                        safe_log1p,
                        validate=False,
                        feature_names_out="one-to-one",
                    ),
                )
            )
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        log_transformer = Pipeline(steps) if len(steps) > 1 else (steps[0][1] if steps else "passthrough")
        transformers.append(("log", log_transformer, log_cols))

    if num_cols:
        num_transformer = StandardScaler() if scale_numeric else "passthrough"
        transformers.append(("num", num_transformer, num_cols))

    if cat_cols:
        if onehot_categorical:
            cat_transformer = OneHotEncoder(
                categories=[MEMBER_LEVEL_CATEGORIES for _ in cat_cols],
                handle_unknown="ignore",
                sparse_output=False,
            )
        elif scale_numeric:
            cat_transformer = StandardScaler()
        else:
            cat_transformer = "passthrough"
        transformers.append(("cat", cat_transformer, cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def raw_feature_name(transformed_name: str, raw_features: list[str]) -> str:
    """Ánh xạ tên cột sau ColumnTransformer (gồm One-Hot) về tên đặc trưng gốc."""
    stripped = transformed_name.split("__", 1)[-1]
    if stripped in raw_features:
        return stripped
    for feature in raw_features:
        if stripped.startswith(f"{feature}_"):
            return feature
    return stripped


def make_logistic(features: list[str], c: float = 1.0, class_weight="balanced"):
    """Tạo Pipeline Hồi quy Logistic kèm log1p, One-Hot (nếu có) và StandardScaler."""
    return Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    features,
                    onehot_categorical=True,
                    use_log1p=True,
                    scale_numeric=True,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=c,
                    class_weight=class_weight,
                    max_iter=1500,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def random_oversample(X, y, sampling_strategy: float = 1.0, random_state: int = 42):
    """Lấy mẫu tăng cường ngẫu nhiên lớp thiểu số trong phần dữ liệu huấn luyện."""
    y_array = np.asarray(y, dtype=int)
    positive = np.flatnonzero(y_array == 1)
    negative = np.flatnonzero(y_array == 0)
    if not len(positive) or not len(negative):
        raise ValueError("Oversampling requires both target classes in the training data")
    desired_positive = min(len(negative), int(np.ceil(len(negative) * sampling_strategy)))
    if desired_positive <= len(positive):
        return X.copy(), y_array.copy()
    rng = np.random.default_rng(random_state)
    extra = rng.choice(positive, size=desired_positive - len(positive), replace=True)
    indices = np.concatenate([np.arange(len(y_array)), extra])
    if hasattr(X, "iloc"):
        X_resampled = X.iloc[indices].reset_index(drop=True)
    else:
        X_resampled = np.asarray(X)[indices]
    return X_resampled, y_array[indices]


class TorchMLPClassifier:
    """Mạng MLP cho dữ liệu dạng bảng, tích hợp tiền xử lý log1p/One-Hot/Scaler, BCE có trọng số và dừng sớm."""

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (64, 32),
        dropout: float = 0.20,
        learning_rate: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 1024,
        patience: int = 7,
        random_state: int = 42,
        features: list[str] | None = None,
        use_log1p: bool = True,
        onehot_categorical: bool = True,
    ):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state
        self.features = list(features) if features is not None else None
        self.use_log1p = use_log1p
        self.onehot_categorical = onehot_categorical

    def _as_frame(self, X):
        if isinstance(X, pd.DataFrame):
            if self.features is not None:
                return X.loc[:, self.features]
            return X
        if self.features is not None:
            return pd.DataFrame(X, columns=self.features)
        return None

    def _build_network(self, input_dim: int):
        import torch
        from torch import nn

        layers = []
        previous = input_dim
        for width in self.hidden_sizes:
            layers.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(self.dropout)])
            previous = width
        layers.append(nn.Linear(previous, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y, X_val=None, y_val=None):
        import copy
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_frame = self._as_frame(X)
        if X_frame is not None:
            feature_names = list(X_frame.columns)
            self.features_ = feature_names
            self.preprocessor_ = build_preprocessor(
                feature_names,
                onehot_categorical=self.onehot_categorical,
                use_log1p=self.use_log1p,
                scale_numeric=True,
            )
            x_train = self.preprocessor_.fit_transform(X_frame).astype(np.float32)
            self.feature_names_out_ = list(self.preprocessor_.get_feature_names_out())
        else:
            self.features_ = None
            self.preprocessor_ = StandardScaler()
            x_train = self.preprocessor_.fit_transform(np.asarray(X, dtype=np.float32)).astype(np.float32)
            self.feature_names_out_ = [f"f{i}" for i in range(x_train.shape[1])]

        y_train = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        if np.unique(y_train).size != 2:
            raise ValueError("MLP training data must contain both target classes")

        x_val_array = None
        y_val_tensor = None
        if X_val is not None and y_val is not None:
            X_val_frame = self._as_frame(X_val)
            if X_val_frame is not None:
                x_val_array = self.preprocessor_.transform(X_val_frame).astype(np.float32)
            else:
                x_val_array = self.preprocessor_.transform(np.asarray(X_val, dtype=np.float32)).astype(np.float32)
            y_val_tensor = torch.tensor(np.asarray(y_val, dtype=np.float32).reshape(-1, 1))

        dataset = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(self.random_state),
        )
        self.network_ = self._build_network(x_train.shape[1])
        positives = max(float(y_train.sum()), 1.0)
        negatives = max(float(len(y_train) - y_train.sum()), 1.0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives]))
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate)

        best_loss = float("inf")
        best_state = copy.deepcopy(self.network_.state_dict())
        stale_epochs = 0
        self.history_ = []
        self.best_epoch_ = 0
        for epoch in range(self.epochs):
            self.network_.train()
            batch_losses = []
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.network_(xb), yb)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.item()))

            self.network_.eval()
            with torch.no_grad():
                train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
                if x_val_array is not None:
                    val_logits = self.network_(torch.tensor(x_val_array))
                    val_loss = float(criterion(val_logits, y_val_tensor).item())
                    monitored_loss = val_loss
                else:
                    val_loss = None
                    train_logits = self.network_(torch.tensor(x_train))
                    monitored_loss = float(criterion(train_logits, torch.tensor(y_train)).item())
            self.history_.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "monitor_loss": monitored_loss,
                }
            )
            if monitored_loss < best_loss - 1e-5:
                best_loss = monitored_loss
                best_state = copy.deepcopy(self.network_.state_dict())
                self.best_epoch_ = epoch + 1
                stale_epochs = 0
            else:
                stale_epochs += 1
                if x_val_array is not None and stale_epochs >= self.patience:
                    break
        self.network_.load_state_dict(best_state)
        self.n_features_in_ = x_train.shape[1]
        return self

    def predict_proba(self, X):
        import torch

        X_frame = self._as_frame(X)
        if X_frame is not None:
            values = self.preprocessor_.transform(X_frame).astype(np.float32)
        else:
            values = self.preprocessor_.transform(np.asarray(X, dtype=np.float32)).astype(np.float32)
        self.network_.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(values), self.batch_size):
                logits = self.network_(torch.tensor(values[start : start + self.batch_size]))
                outputs.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
        positive = np.concatenate(outputs) if outputs else np.array([], dtype=float)
        return np.column_stack([1 - positive, positive])
