# Đề tài A: Dự đoán khách hàng mua lại trong 90 ngày

## Mục tiêu kinh doanh

Dự đoán liệu khách hàng đã định danh và có ít nhất một lần mua hợp lệ trước ngày chốt có tiếp tục mua hợp lệ trong 90 ngày tiếp theo hay không. Điểm số có thể hỗ trợ ưu tiên các hoạt động giữ chân khách hàng.

## Đơn vị phân tích, nhãn và giao dịch hợp lệ

Mỗi dòng dữ liệu tương ứng với một khách hàng tại một ngày chốt. Giao dịch mua hợp lệ phải có mã khách hàng, loại giao dịch bán (550, 551 hoặc 552), `actual_amount` dương, `is_revenue_valid = true`, đồng thời không bị hủy hoặc thất bại. Nhãn bằng 1 nếu khách hàng có ít nhất một giao dịch mua hợp lệ sau ngày chốt và trước hoặc đúng ngày kết thúc cửa sổ nhãn; nếu không thì bằng 0.

## Nguồn dữ liệu đã làm sạch

Quy trình tuần 6-9 đọc các đầu ra tuần 4-5 `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`. Quy trình ghép chi tiết mặt hàng với hóa đơn theo `invoice_id` để tạo đặc trưng danh mục và số lượng. Quy trình không truy vấn PostgreSQL. `data/sales_clean.parquet` là tập con các dòng bán hàng và không được dùng làm nguồn duy nhất cho đặc trưng cấp hóa đơn vì thiếu một số thuộc tính hóa đơn.

Từ hai đầu vào này, quy trình tạo các tệp xác thực cuốn chiếu `cv1_train_full.parquet`, `cv1_validation_full.parquet`, `cv2_train_full.parquet`, `cv2_validation_full.parquet`, cùng các tệp cuối `train_baseline.parquet`, `test_baseline.parquet`, `train_full.parquet` và `test_full.parquet`. Tệp baseline chứa ba đặc trưng RFM; tệp full chứa 13 đặc trưng mở rộng. Mỗi dòng là một khách hàng đủ điều kiện tại ngày chốt, kèm nhãn mua lại trong cửa sổ 90 ngày tiếp theo.

Có thể tạo lại các tập đặc trưng bằng lệnh:

```powershell
python -m src.features
```

## Chia dữ liệu theo thời gian và kiểm soát rò rỉ

Hai cửa sổ cuốn chiếu được dùng để chọn mô hình/ngưỡng trước khi đánh giá trên tập kiểm tra cuối:

| Lát cắt | Ngày chốt đặc trưng huấn luyện | Kết thúc nhãn huấn luyện | Ngày chốt đặc trưng xác thực | Kết thúc nhãn xác thực |
|:--|:--|:--|:--|:--|
| 1 | 31-01-2025 | 30-04-2025 | 30-04-2025 | 31-07-2025 |
| 2 | 28-02-2025 | 31-05-2025 | 31-05-2025 | 31-08-2025 |

| Tập dữ liệu | Ngày chốt đặc trưng | Cửa sổ nhãn | Khách hàng | Mua lại | Tỷ lệ dương tính |
|:--|:--|:--|--:|--:|--:|
| Huấn luyện | 30-06-2025 23:59:59 | Sau ngày chốt đến 30-09-2025 23:59:59 | 36.806 | 4.320 | 11,74% |
| Kiểm tra | 30-09-2025 23:59:59 | Sau ngày chốt đến 31-12-2025 23:59:59 | 51.088 | 6.425 | 12,58% |

Dữ liệu được chia theo trình tự thời gian, không chia ngẫu nhiên. RFM và các đặc trưng mở rộng chỉ được tính từ giao dịch mua hợp lệ đến ngày chốt. Nhãn được tính từ cửa sổ tiếp theo. Khách hàng không có giao dịch bán hợp lệ trước đó hoặc không có mã khách hàng sử dụng được sẽ không đủ điều kiện. Khi tạo đặc trưng mặt hàng, bảng chi tiết đã làm sạch chỉ được ghép với mã hóa đơn bán hợp lệ trước ngày chốt. Ngưỡng F1 được chọn từ dự đoán gộp trên các tập xác thực theo thời gian; không dùng nhãn quý 4 để chọn ngưỡng hay mô hình. Lấy mẫu tăng cường ngẫu nhiên, nếu có, chỉ áp dụng trong các tập huấn luyện.

Cửa sổ nhãn kiểm tra kết thúc ngày 31-12-2025, trong khi bản ghi nguồn hiện có kết thúc ngày 30-12-2025. Vì vậy không có dữ liệu nguồn quan sát được cho ngày cuối cùng của lịch.

## Đặc trưng và mô hình cơ sở

Mô hình cơ sở tuần 6 dùng `recency`, `frequency` và `monetary`. Bộ dữ liệu mở rộng hiện có 13 đặc trưng: RFM, thâm niên, giá trị đơn hàng trung bình, giá trị hóa đơn lớn nhất và độ lệch chuẩn giá trị hóa đơn, tỷ lệ chiết khấu, tỷ trọng kênh trực tuyến, số danh mục đã mua khác nhau, lịch sử trả hàng, mã cấp độ thành viên và số lượng trung bình trên mỗi hóa đơn. Tuổi theo ngày sinh/trẻ em và khu vực địa lý không được đưa vào vì các trường này không có trong đầu ra Parquet tuần 4-5 đang sử dụng.

Mô hình cơ sở là Hồi quy Logistic với `log1p`, `StandardScaler` và `class_weight="balanced"`. Các chỉ số đánh giá gồm ROC-AUC, PR-AUC, F1, độ chính xác, độ bao phủ và Lift@Top 10%. PR-AUC và Lift được chú trọng vì lớp dương chiếm tỷ lệ nhỏ.

Định nghĩa và cách tính các biến RFM cùng 13 đặc trưng mở rộng được trình bày trong [Từ điển đặc trưng](feature_dictionary.md).

## Khả năng tái lập

Dùng seed 42 khi huấn luyện mô hình. Tạo lại các tệp đặc trưng trước khi huấn luyện nếu đầu ra Parquet tuần 4-5 thay đổi. Không dùng giao dịch sau ngày chốt hoặc ảnh chụp khách hàng toàn kỳ làm đặc trưng mô hình.
