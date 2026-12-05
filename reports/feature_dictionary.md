# Từ điển đặc trưng

Các đặc trưng dưới đây được tính riêng cho từng khách hàng, chỉ từ giao dịch bán hợp lệ có ngày hóa đơn không muộn hơn ngày chốt của tập dữ liệu. Nhãn `target` không phải là đặc trưng: nhãn bằng 1 nếu khách hàng mua hợp lệ ít nhất một lần trong cửa sổ 90 ngày sau ngày chốt.

## Ba đặc trưng RFM của mô hình cơ sở tuần 6

| Tên trong dữ liệu | Ý nghĩa | Cách hiểu |
|:--|:--|:--|
| `recency` | Số ngày từ lần mua hợp lệ gần nhất đến ngày chốt. | Số càng nhỏ nghĩa là khách mua càng gần đây. |
| `frequency` | Số hóa đơn bán hợp lệ khác nhau của khách trước hoặc tại ngày chốt. | Đo tần suất mua trong toàn bộ lịch sử quan sát được. |
| `monetary` | Tổng `actual_amount` của các hóa đơn bán hợp lệ trước hoặc tại ngày chốt. | Đại diện tổng giá trị mua hàng được ghi nhận cho khách. |

## 13 đặc trưng của mô hình mở rộng tuần 7-8

| Tên trong dữ liệu | Ý nghĩa và cách tính | Cách hiểu |
|:--|:--|:--|
| `recency` | Số ngày từ lần mua hợp lệ gần nhất đến ngày chốt. | Giá trị thấp biểu thị lần mua gần đây hơn. |
| `tenure` | Số ngày từ lần mua hợp lệ đầu tiên đến ngày chốt. | Thời gian khách đã xuất hiện trong lịch sử mua hàng quan sát được; không đồng nghĩa với thời gian kể từ ngày đăng ký thành viên. |
| `frequency` | Số `invoice_id` bán hợp lệ khác nhau trước hoặc tại ngày chốt. | Số lần mua được ghi nhận. |
| `monetary` | Tổng `actual_amount` của các hóa đơn bán hợp lệ. | Tổng giá trị mua theo trường tiền thực tế của hóa đơn. |
| `aov` | Trung bình `actual_amount` trên các hóa đơn bán hợp lệ. | Giá trị trung bình mỗi hóa đơn. |
| `monetary_max` | Giá trị `actual_amount` lớn nhất trong các hóa đơn bán hợp lệ. | Quy mô hóa đơn mua lớn nhất. |
| `monetary_std` | Độ lệch chuẩn mẫu của `actual_amount` giữa các hóa đơn bán hợp lệ; bằng 0 nếu chỉ có một hóa đơn hoặc không tính được. | Giá trị cao hơn biểu thị quy mô các hóa đơn biến động nhiều hơn. |
| `discount_ratio` | Tổng `discount_amount_num` chia cho tổng `total_amount_num`; nếu mẫu số bằng 0/không hợp lệ thì thay bằng 0, sau đó giới hạn trong khoảng 0–1. | Tỷ lệ giảm giá được tính theo đúng hai cột tiền này; cần diễn giải theo định nghĩa của dữ liệu nguồn. |
| `pct_online` | Tỷ lệ giao dịch có kênh bán đã biết mà giá trị kênh không khớp các chuỗi nhận diện cửa hàng (`cửa hàng`, `store`, `in-store`). Kênh trống/không rõ bị loại khỏi mẫu số. | Trong mã hiện tại đây là đại diện cho tỷ lệ trực tuyến; mọi kênh đã biết không nhận diện là cửa hàng được tính vào tỷ lệ này. |
| `n_distinct_categories` | Số danh mục khác nhau (`category_clean`, hoặc `group_cat_clean` nếu thiếu cột trên) trong các dòng sản phẩm bán hợp lệ. Giá trị thiếu/Unknown không được tính. | Đo mức đa dạng danh mục khách đã mua. |
| `has_return` | Bằng 1 nếu có ít nhất một hóa đơn trả hàng hợp lệ loại 553 trước hoặc tại ngày chốt; ngược lại bằng 0. | Chỉ thể hiện có/không có lịch sử trả hàng, không đo số lần hay giá trị trả hàng. |
| `member_level_encoded` | Cấp thành viên gần nhất đã ghi nhận: 0 = không rõ/khác, 1 = Basic/Nhí, 2 = Silver/Bạc, 3 = Gold/Vàng, 4 = Platinum/Bạch kim, 5 = Diamond/Kim cương. | Là mã số thứ bậc được gán theo quy tắc trong code, không phải khoảng cách đo lường giữa các hạng. |
| `avg_units_per_invoice` | Tổng `quantity_num` của các dòng được đánh dấu `is_sales_item` chia cho số hóa đơn bán hợp lệ (`frequency`). | Số lượng sản phẩm trung bình trên mỗi hóa đơn theo dữ liệu dòng hàng. |

## Lưu ý khi đọc các tệp

- `train_baseline.parquet` và `test_baseline.parquet` chứa `customer_id`, ba đặc trưng RFM và `target`.
- Các tệp có hậu tố `_full.parquet` chứa `customer_id`, 13 đặc trưng mở rộng và `target` (riêng ảnh chụp dự đoán không có nhãn).
- Mỗi dòng là một khách hàng tại một ngày chốt. Các đặc trưng dùng lịch sử đến ngày chốt; `target` dùng cửa sổ 90 ngày tiếp theo.
- `customer_id` là khóa định danh để ghép/tra cứu, không được đưa vào danh sách đặc trưng của mô hình.
