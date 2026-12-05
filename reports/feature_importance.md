# Độ quan trọng của đặc trưng

Phương pháp: Trung bình trị tuyệt đối trọng số lớp đầu vào (ước lượng độ quan trọng của MLP, gộp trung bình theo đặc trưng gốc sau One-Hot).

Đây là thứ hạng mô tả đối với mô hình được chọn, không thể hiện quan hệ nhân quả.

## Tệp dữ liệu sử dụng

Mô hình PyTorch MLP được chọn đã huấn luyện trên 13 đặc trưng trong `data/train_full.parquet`; báo cáo xếp hạng các đặc trưng trên tập huấn luyện. `data/train_full.parquet` được tạo từ các bảng đã làm sạch `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`. Bảng xếp hạng không dùng nhãn của tập kiểm tra.

Ý nghĩa và cách tính từng đặc trưng được mô tả trong [Từ điển đặc trưng](feature_dictionary.md).

| Thứ hạng | Đặc trưng | Độ quan trọng |
|--:|:--|--:|
| 1 | `member_level_encoded` | 0.157098 |
| 2 | `frequency` | 0.140443 |
| 3 | `has_return` | 0.129083 |
| 4 | `tenure` | 0.127868 |
| 5 | `n_distinct_categories` | 0.122899 |
| 6 | `aov` | 0.120609 |
| 7 | `monetary` | 0.115312 |
| 8 | `pct_online` | 0.110751 |
| 9 | `recency` | 0.108143 |
| 10 | `monetary_max` | 0.107294 |
| 11 | `discount_ratio` | 0.105679 |
| 12 | `monetary_std` | 0.104499 |
| 13 | `avg_units_per_invoice` | 0.102513 |
