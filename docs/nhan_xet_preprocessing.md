# Nhận xét tiền xử lý dữ liệu khách hàng bán buôn

Mã tính toán, bảng kết quả và biểu đồ nằm trong [src/preprocessing.py](../src/preprocessing.py) và notebook trình bày [notebooks/preprocessing.ipynb](../notebooks/preprocessing.ipynb). Notebook chạy độc lập từ CSV gốc, không phụ thuộc trạng thái của notebook EDA. Cell đầu dành cho import và khai báo; các nhận xét được tập hợp trong tài liệu này.

## 1. Dữ liệu và mục tiêu xử lý

Đầu vào gồm 440 khách hàng với sáu khoản chi tiêu Fresh, Milk, Grocery, Frozen, Detergents_Paper và Delicassen. Sáu biến có cùng đơn vị tiền tệ nhưng khác nhau về độ phân tán. EDA cho thấy cả sáu phân phối đều lệch phải, với một số khoản chi rất lớn.

Thực hiện chuỗi **chi tiêu gốc → log1p → StandardScaler** theo yêu cầu đề tài. Giữ toàn bộ 440 khách hàng; các cờ IQR được dùng để khảo sát, không dùng làm điều kiện loại bỏ. Channel và Region được tách riêng để mô tả các cụm.

Nguồn: [Wholesale Customers — UCI](https://archive.ics.uci.edu/dataset/292/wholesale+customers), Cardoso, M. (2013), DOI [10.24432/C5030X](https://doi.org/10.24432/C5030X), CC BY 4.0.

## 2. Biến đổi log1p

Công thức là `y = ln(1 + x)`, áp dụng riêng cho mỗi giá trị của sáu cột chi tiêu. Phép biến đổi giữ thứ tự lớn–nhỏ trong từng cột và nén các chênh lệch ở mức chi lớn. Phần cộng 1 giúp phép biến đổi xác định cả khi x bằng 0.

Mục đích là giảm sự chi phối của các mức chi rất lớn lên khoảng cách. Khi các mức chi đủ lớn so với 1, chênh lệch trên thang log phản ánh gần đúng tỷ lệ giữa hai mức chi. Vì vậy, lựa chọn này chuyển trọng tâm từ chênh lệch tiền tuyệt đối sang khác biệt tương đối; không nên diễn giải khoảng cách sau log như chênh lệch tiền gốc.

![Histogram trước và sau log1p](images/preprocessing/histograms_before_after.png)

*Hình 1. Mỗi hàng là một khoản chi; bên trái là dữ liệu gốc, bên phải là log1p. Hai bên dùng đơn vị trục khác nhau.*

## 3. Kết quả phân phối trước và sau log1p

| Biến | Skewness gốc | Skewness sau log1p |
| --- | ---: | ---: |
| Fresh | 2.561 | -1.575 |
| Milk | 4.054 | -0.224 |
| Grocery | 3.587 | -0.675 |
| Frozen | 5.908 | -0.353 |
| Detergents_Paper | 3.632 | -0.236 |
| Delicassen | 11.152 | -1.092 |

![Skewness trước và sau log1p](images/preprocessing/skewness_before_after.png)

*Hình 2. So sánh độ lệch của từng biến trước và sau biến đổi.*

Cả sáu biến có trị tuyệt đối của skewness giảm. Delicassen giảm từ khoảng 11,152 xuống −1,092; Frozen giảm từ 5,908 xuống −0,353. Milk, Grocery và Detergents_Paper có độ lệch sau log gần 0 hơn so với ban đầu. Fresh chuyển từ lệch phải sang lệch trái khá rõ, với skewness khoảng −1,575. Histogram tương ứng cho thấy phần đuôi phía các mức chi thấp trên thang log.

Như vậy, log1p giảm độ lệch phải ban đầu nhưng có thể tạo phân phối lệch trái. Không thể kết luận dữ liệu trở thành phân phối chuẩn chỉ vì skewness giảm hoặc gần 0. Các mức chi lớn vẫn được giữ lại và các điểm ngoài râu boxplot vẫn có thể xuất hiện.

## 4. Chuẩn hóa bằng StandardScaler

Với từng cột sau log1p, tính `z = (y − mean(y)) / std(y)`; độ lệch chuẩn dùng `ddof=0`. Mỗi biến được đưa về trung bình gần 0 và độ lệch chuẩn bằng 1, giúp khác biệt về độ phân tán của các cột không tự quyết định trọng số trong khoảng cách Euclid.

StandardScaler là phép dịch chuyển và đổi tỷ lệ tuyến tính với hệ số dương. Do đó, skewness trước và sau chuẩn hóa là như nhau, trong giới hạn sai số số thực. Việc giảm độ lệch trong chuỗi xử lý này đến từ log1p. Chuẩn hóa cũng không loại bỏ ngoại lệ và không bảo đảm các cụm sẽ tách biệt tốt.

![Boxplot sau log1p và StandardScaler](images/preprocessing/boxplot_scaled.png)

*Hình 3. Sáu biến cùng nằm trên thang chuẩn hóa. Giá trị âm biểu thị mức thấp hơn trung bình trên thang log, không phải chi tiêu âm.*

Bộ chuẩn hóa được fit trên toàn bộ 440 quan sát vì mục tiêu là phân cụm mô tả mẫu hiện có. Với khách hàng mới, cần dùng đúng sáu cột theo thứ tự đã lưu, áp dụng log1p rồi dùng lại mean và scale đã fit; không fit lại riêng cho từng khách. Nếu thiết kế đánh giá trên tập giữ lại, chỉ fit các tham số trên tập huấn luyện.

## 5. Cấu trúc dữ liệu và file kết quả

| Đối tượng | Kích thước | Vai trò |
| --- | --- | --- |
| `df` | 440 × 8 | Bảng dữ liệu gốc |
| `X_raw` | 440 × 6 | Bản sao sáu cột chi tiêu |
| `metadata` | 440 × 2 | Channel và Region |
| `X_log` | 440 × 6 | Sáu cột sau log1p |
| `X_scaled` | 440 × 6 | Sáu cột sau log1p và StandardScaler |
| `scaler` | 6 mean và 6 scale | Tham số chuẩn hóa theo đúng thứ tự cột |

Các file được ghi vào `data/processed/` khi chạy mục 7 của notebook; chạy lại sẽ cập nhật các file này:

- `spending_log1p_scaled.csv`: ma trận dùng cho bước K-Means.
- `customer_context.csv`: Channel và Region theo cùng thứ tự dòng.
- `preprocessing_metadata.json`: nguồn dữ liệu, thứ tự đặc trưng, tham số chuẩn hóa và phiên bản thư viện.

CSV có thêm `row_id` làm chỉ số để ghép lại thông tin khách hàng. Đây là vị trí dòng gốc bắt đầu từ 0, không phải mã khách hàng thực và không phải đặc trưng phân cụm. Khi nạp dữ liệu cho mô hình:

```python
X = pd.read_csv(OUT_DIR / "spending_log1p_scaled.csv", index_col="row_id")[SPENDING]
```

Thứ tự sáu cột: Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen. Giá trị trong file kết quả là số thực không có đơn vị tiền tệ; khi mô tả cụm cần quay lại các khoản chi gốc. Đảo phép biến đổi của tâm cụm không cho ra trung bình số tiền gốc của cụm.

## 6. Kiểm tra tính nhất quán

Notebook kiểm tra đủ 440 dòng và sáu đặc trưng, không có giá trị thiếu hoặc vô hạn trong kết quả; chỉ số dòng đồng nhất với Channel/Region; trung bình sau chuẩn hóa gần 0 và độ lệch chuẩn bằng 1 theo ddof=0. Phép đảo chuẩn hóa rồi `expm1` khôi phục các giá trị chi tiêu gốc trong giới hạn sai số số thực.

Các file CSV kết quả được đọc lại để đối chiếu với dữ liệu trong bộ nhớ nhằm xác nhận tính nhất quán của dữ liệu xuất.
