# Kết quả mô hình cơ sở: Hồi quy Logistic với RFM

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
| Huấn luyện cuối | 36,806 | 11.74% |
| Kiểm tra quý 4 | 51,088 | 12.58% |

## Mô hình

- Hồi quy Logistic với `class_weight="balanced"`
- Đặc trưng: `recency`, `frequency`, `monetary`
- Tiền xử lý: `ColumnTransformer` áp dụng `log1p`, sau đó `StandardScaler`
- Ngưỡng F1 được chọn từ dự đoán gộp trên các tập xác thực theo thời gian: **0.59**

## Kết quả

| Chỉ số | Huấn luyện | Kiểm tra |
|:--|--:|--:|
| ROC-AUC | 0.6560 | 0.6788 |
| PR-AUC | 0.2772 | 0.3111 |
| F1 | 0.3203 | 0.3533 |
| Độ chính xác | 0.2646 | 0.2875 |
| Độ bao phủ | 0.4056 | 0.4582 |
| Lift@10% | 2.8145 | 3.0193 |
| Lift@20% | 2.1363 | 2.2902 |

Tập kiểm tra giữ nguyên tỷ lệ lớp tự nhiên. Không lấy mẫu lại dữ liệu kiểm tra.
