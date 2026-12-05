# Tinh chỉnh siêu tham số theo thời gian

Tham số được chọn bằng hai lát cắt xác thực cuốn chiếu theo thời gian. Tập kiểm tra quý 4 không được dùng để tinh chỉnh.

## Các tệp dữ liệu sử dụng

Quá trình tìm tham số đọc `data/cv1_train_full.parquet` cùng `data/cv1_validation_full.parquet`, và `data/cv2_train_full.parquet` cùng `data/cv2_validation_full.parquet`. Các mô hình đầy đủ dùng 13 đặc trưng; dòng mô hình RFM cơ sở chỉ dùng `recency`, `frequency`, `monetary`. Các tệp này được tạo từ `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`. Tập kiểm tra cuối không tham gia tìm kiếm.

Xem định nghĩa và cách diễn giải từng đặc trưng trong [Từ điển đặc trưng](feature_dictionary.md).

| Nhóm mô hình | Tham số | PR-AUC xác thực trung bình | ROC-AUC xác thực trung bình | Epoch tốt nhất |
|:--|:--|--:|--:|:--|
| PyTorch MLP | `{"dropout": 0.2, "epochs": 40, "hidden_sizes": [64, 32], "patience": 7}` | 0.3144 | 0.7170 | 16, 12 |
| PyTorch MLP | `{"dropout": 0.2, "epochs": 40, "hidden_sizes": [32, 16], "patience": 7}` | 0.3135 | 0.7127 | 21, 20 |
| LR Full Weighted | `{"c": 0.1, "class_weight": "balanced"}` | 0.3130 | 0.7134 | - |
| LR Full Oversampled | `{"c": 0.1, "class_weight": null, "oversample": true}` | 0.3128 | 0.7125 | - |
| LR Full Oversampled | `{"c": 1.0, "class_weight": null, "oversample": true}` | 0.3124 | 0.7123 | - |
| LR Full Weighted | `{"c": 1.0, "class_weight": "balanced"}` | 0.3122 | 0.7133 | - |
| LR Full Weighted | `{"c": 10.0, "class_weight": "balanced"}` | 0.3121 | 0.7133 | - |
| XGBoost | `{"max_depth": 3, "n_estimators": 250}` | 0.3088 | 0.7118 | - |
| LightGBM | `{"n_estimators": 300, "num_leaves": 15}` | 0.2988 | 0.7009 | - |
| XGBoost | `{"max_depth": 5, "n_estimators": 250}` | 0.2981 | 0.7028 | - |
| LightGBM | `{"n_estimators": 300, "num_leaves": 31}` | 0.2935 | 0.6949 | - |
| LR Baseline RFM | `{"c": 0.1, "class_weight": "balanced"}` | 0.2537 | 0.6234 | - |
| LR Baseline RFM | `{"c": 1.0, "class_weight": "balanced"}` | 0.2536 | 0.6234 | - |
