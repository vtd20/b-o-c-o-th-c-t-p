# Phân tích lỗi trên tập kiểm tra

Báo cáo này đánh giá tập kiểm tra quý 4 đúng một lần. Ngưỡng phân loại được chọn từ các tập xác thực theo thời gian trước đó.

## Tệp dữ liệu sử dụng

Báo cáo dùng `data/test_full.parquet` (tập khách hàng với 13 đặc trưng và nhãn `target`) cùng xác suất dự đoán của mô hình được chọn. Bảng đối chiếu nhãn thực tế với dự đoán tại ngưỡng đã chọn; các nhóm lỗi được chia theo đặc trưng `recency`. Tệp kiểm tra giữ nguyên tỷ lệ lớp tự nhiên.

Định nghĩa `recency` và các đặc trưng khác có trong [Từ điển đặc trưng](feature_dictionary.md).

- Số khách hàng kiểm tra: 51,088
- Tỷ lệ mua lại: 12.58%
- Ngưỡng phân loại: 0.62

| Kết quả phân loại | Số lượng |
|:--|--:|
| Dương tính đúng | 2,727 |
| Dương tính giả | 5,459 |
| Âm tính đúng | 39,204 |
| Âm tính giả | 3,698 |

## Hồ sơ lỗi theo số ngày kể từ lần mua gần nhất tại ngày chốt

| Số ngày từ lần mua gần nhất | Khách hàng | Tỷ lệ mua lại thực tế | Tỷ lệ dự đoán dương tính |
|:--|--:|--:|--:|
| 0-30 | 6,537 | 19.35% | 30.40% |
| 31-60 | 7,330 | 16.13% | 24.08% |
| 61-90 | 4,454 | 14.98% | 22.09% |
| 91-180 | 17,324 | 11.62% | 14.44% |
| 181-365 | 15,443 | 8.41% | 6.15% |
| 365+ | 0 | không có dữ liệu | không có dữ liệu |
