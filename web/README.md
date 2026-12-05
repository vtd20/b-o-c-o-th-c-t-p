# Sales Insight Web Demo

Thư mục này chứa backend FastAPI, các trang giao diện và cơ sở dữ liệu riêng của demo.

## Chạy ứng dụng

Chạy lệnh từ thư mục gốc `EDA_Sales_2025` để Python tìm thấy gói `web.api` và các mô-đun `src`:

PowerShell:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m uvicorn web.api.main:app --reload
```

Git Bash:

```bash
/c/Users/admin/AppData/Local/Programs/Python/Python313/python.exe -m uvicorn web.api.main:app --reload
```

Mở `http://127.0.0.1:8000`. FastAPI docs ở `/docs`.

## Thành phần

- `api/main.py`: backend, API dự đoán và lưu lịch sử.
- `giaodien/`: các trang HTML, ảnh thiết kế và mô tả giao diện.
- `data/sales_insight.sqlite3`: database SQLite tự tạo khi backend khởi chạy.

Backend dùng artifact mô hình chung tại `../models/repurchase_model.joblib` và dữ liệu snapshot chung tại `../data/predictions_2025-12-31.csv`.
