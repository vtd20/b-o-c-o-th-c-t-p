# EDA Sales 2025 - Dự đoán khách hàng mua lại

Kho mã triển khai Đề tài A: dự đoán khách hàng đã định danh có phát sinh giao dịch mua hợp lệ trong 90 ngày tiếp theo hay không.

## Luồng dữ liệu

Notebook phân tích tuần 1-5 đọc cơ sở dữ liệu nguồn và xuất các bảng đã làm sạch của tuần 4-5 thành `data/invoice_clean.parquet`, `data/product_lines_clean.parquet` và `data/sales_clean.parquet`. Quy trình mô hình hóa tuần 6-9 không truy vấn PostgreSQL. Quy trình sử dụng dữ liệu hóa đơn và dòng sản phẩm dạng Parquet, ghép theo `invoice_id` để tạo đặc trưng khách hàng tại từng mốc thời gian.

Các tập dữ liệu theo thời gian gồm hai lát cắt xác thực cuốn chiếu và một cặp huấn luyện/kiểm tra cuối cùng:

- Lát cắt 1: ngày chốt huấn luyện 31-01-2025; ngày chốt xác thực 30-04-2025.
- Lát cắt 2: ngày chốt huấn luyện 28-02-2025; ngày chốt xác thực 31-05-2025.
- Huấn luyện cuối: ngày chốt 30-06-2025; tập kiểm tra giữ lại đến ngày chốt 30-09-2025 (cửa sổ mục tiêu quý 4).

Đặc trưng chỉ dùng giao dịch hợp lệ đến ngày chốt. Nhãn sử dụng các giao dịch trong cửa sổ tiếp theo. Tập kiểm tra giữ nguyên tỷ lệ lớp tự nhiên. Khi được đánh giá, lấy mẫu tăng cường ngẫu nhiên chỉ áp dụng cho các phần dữ liệu huấn luyện.

## Cài đặt

Dùng Python 3.13 hoặc phiên bản tương thích với các gói PyTorch, LightGBM và XGBoost đã cài đặt:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m pip install -r requirements.txt
```

Trước khi mô hình hóa, hãy chạy notebook làm sạch tuần 1-5 hoặc bảo đảm ba tệp Parquet đã làm sạch có trong thư mục `data/`.

## Tạo đặc trưng và huấn luyện

Chạy từ thư mục gốc của kho mã:

```powershell
python -m src.features
python -m src.train
python -m src.compare_models
```

`src.compare_models` chạy hai lát cắt xác thực theo thời gian, tìm kiếm các lưới tham số đã cấu hình, đánh giá cấu hình được chọn một lần trên tập kiểm tra cuối, huấn luyện MLP PyTorch có dừng sớm, ghi các báo cáo tinh chỉnh/phân tích lỗi/độ quan trọng đặc trưng, ghi thí nghiệm vào MLflow nếu đã cài và lưu `models/repurchase_model.joblib`.

Ngưỡng F1 được chọn từ dự đoán gộp trên các tập xác thực theo thời gian; không sử dụng nhãn kiểm tra để chọn ngưỡng.

## Dự đoán hàng loạt và API

Mô hình được lưu tại `models/repurchase_model.joblib`. Chạy backend bằng Python 3.13 đã cài các gói trong `requirements.txt`:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m uvicorn web.api.main:app --reload
```

Các API chấm điểm trực tiếp:

- `POST /api/predict-single`: JSON có mã khách hàng tùy chọn và 13 đặc trưng mô hình.
- `POST /api/predict-batch`: tải tệp CSV và nhận `job_id` cùng tóm tắt kết quả.
- `GET /api/predict-batch/{job_id}`: danh sách đã xếp hạng, nhãn dự đoán và cờ top 10% của chính tệp đã tải.
- `GET /api/model-info` và `GET /health`: thông tin mô hình và trạng thái backend.

CSV cần có `customer_id` (tùy chọn) và 13 cột đặc trưng theo `src/features.py`; cột `target` nếu có sẽ bị bỏ qua. Hai tỉ lệ `discount_ratio` và `pct_online` trong CSV dùng giá trị 0-1. Form đơn nhập theo phần trăm và backend tự chuẩn hóa.

Lệnh `python -m src.predict_batch` vẫn tạo snapshot `data/predictions_2025-12-31.csv` cho các API tra cứu cũ. Hai màn hình dự đoán mới chấm trực tiếp bằng artifact, không tra snapshot.

## Đầu ra

- `reports/problem-statement.md`: thiết kế tập dữ liệu và kiểm soát rò rỉ dữ liệu.
- `reports/baseline_results.md`: kết quả mô hình RFM cơ sở.
- `reports/tuning_results.md`: kết quả tìm kiếm tham số theo thời gian.
- `reports/model_comparison.md`: so sánh cuối cùng trên tập kiểm tra quý 4.
- `reports/error_analysis.md`: phân tích lỗi theo nhóm độ gần lần mua.
- `reports/feature_importance.md`: tóm tắt độ quan trọng đặc trưng của mô hình được chọn.
- `reports/feature_dictionary.md`: giải thích ý nghĩa và cách tính các đặc trưng RFM và bộ đặc trưng mở rộng.
- `mlflow.db` và `mlruns/`: dữ liệu theo dõi thí nghiệm.

Notebook 02 và 03 là điểm chạy quy trình trong các mô-đun mã nguồn để bảo đảm khả năng tái lập. Notebook 01 vẫn là quy trình phân tích và làm sạch dữ liệu đầu vào.


## Chạy giao diện demo

Dùng Python 3.13 và môi trường có cài PyTorch và scikit-learn phù hợp với artifact. Từ thư mục gốc, chạy:

PowerShell:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m uvicorn web.api.main:app --reload
```

Git Bash:

```bash
/c/Users/admin/AppData/Local/Programs/Python/Python313/python.exe -m uvicorn web.api.main:app --reload
```

Mở `http://127.0.0.1:8000`. Các trang frontend:

- `/`: tổng quan.
- `/predict-single`: nhập 13 đặc trưng và dự đoán một khách hàng bằng mô hình đã lưu.
- `/predict-batch`: tải CSV, kiểm tra schema/miền giá trị và chấm điểm từng dòng.
- /batch-results?job_id=...: xem lại kết quả của lô đã chấm; dữ liệu được lưu trong SQLite và vẫn còn sau khi khởi động lại backend.
- `/models`: so sánh mô hình.
- `/features`: từ điển đặc trưng.

Backend tự tạo cơ sở dữ liệu web/data/sales_insight.sqlite3 khi khởi chạy. Mỗi lần dự đoán lưu mã khách hàng, 13 đặc trưng đầu vào, xác suất, nhãn dự đoán và thông tin mô hình. Xem danh sách qua GET /api/runs; xem đầu vào và kết quả qua GET /api/runs/{run_id}.

API suy luận dùng `models/repurchase_model.joblib` và ngưỡng phân loại trong artifact. Tỉ lệ `discount_ratio` và `pct_online` trên form đơn nhập theo phần trăm; backend chuẩn hóa về khoảng 0-1. CSV nhận giá trị 0-1 như bộ đặc trưng huấn luyện. Cột `target` nếu có sẽ bị bỏ qua, không đưa vào mô hình.

Kiểm tra trạng thái API và model tại `/health`; tài liệu API tại `/docs`. Các endpoint snapshot cũ vẫn phục vụ tra cứu `predictions_2025-12-31.csv`; các trang chấm điểm không tra cứu snapshot đó.
