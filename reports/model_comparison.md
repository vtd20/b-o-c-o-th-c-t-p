# So sánh mô hình trên tập kiểm tra quý 4

Mô hình và tham số chỉ được chọn bằng hai lát cắt xác thực theo thời gian trước đó. Tập kiểm tra quý 4 được đánh giá sau khi đã cố định các lựa chọn.
Tập kiểm tra giữ nguyên tỷ lệ lớp tự nhiên; chỉ tăng mẫu ở các tập huấn luyện và dữ liệu huấn luyện cuối cùng.

## Các tệp dữ liệu sử dụng

- Dữ liệu nguồn đã làm sạch: `data/invoice_clean.parquet` và `data/product_lines_clean.parquet`.
- Tinh chỉnh và chọn mô hình: `data/cv1_train_full.parquet`, `data/cv1_validation_full.parquet`, `data/cv2_train_full.parquet` và `data/cv2_validation_full.parquet`. Các mô hình đầy đủ dùng 13 đặc trưng; mô hình RFM cơ sở chỉ dùng ba đặc trưng RFM từ cùng các tệp này.
- Đánh giá cuối: `data/train_full.parquet` để huấn luyện lại và `data/test_full.parquet` để đánh giá một lần. Mỗi dòng là một khách hàng tại mốc thời gian tương ứng, gồm 13 đặc trưng và nhãn `target`.
- Các biến thể tăng mẫu chỉ tăng mẫu ở phần huấn luyện. `test_full.parquet` giữ nguyên phân bố lớp tự nhiên.

Giải thích ý nghĩa và cách tính 13 đặc trưng được trình bày trong [Từ điển đặc trưng](feature_dictionary.md).

| Mô hình | PR-AUC xác thực | ROC-AUC kiểm tra | PR-AUC kiểm tra | F1 | Độ chính xác | Độ bao phủ | Lift@10% | Ngưỡng | Epoch MLP cuối cùng |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| LR Baseline RFM | 0.2537 | 0.6788 | 0.3112 | 0.3534 | 0.2876 | 0.4582 | 3.0193 | 0.59 | - |
| LR Full Weighted | 0.3130 | 0.7303 | 0.3380 | 0.3710 | 0.3270 | 0.4286 | 3.1158 | 0.60 | - |
| LR Full Oversampled | 0.3128 | 0.7302 | 0.3380 | 0.3703 | 0.3318 | 0.4190 | 3.1189 | 0.61 | - |
| LightGBM | 0.2988 | 0.7190 | 0.3312 | 0.3644 | 0.2875 | 0.4974 | 3.0582 | 0.56 | - |
| XGBoost | 0.3088 | 0.7265 | 0.3366 | 0.3725 | 0.3239 | 0.4384 | 3.1345 | 0.61 | - |
| PyTorch MLP | 0.3144 | 0.7318 | 0.3400 | 0.3733 | 0.3331 | 0.4244 | 3.1579 | 0.62 | 14 |

Mô hình được chọn theo PR-AUC xác thực theo thời gian: **PyTorch MLP**.  
Ngưỡng phân loại được chọn từ tập xác thực: **0.62**.
