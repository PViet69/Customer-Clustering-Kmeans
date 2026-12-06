# Cơ sở lý thuyết K-Means và ví dụ minh họa Centroid Update

Tài liệu này trình bày phần cơ sở lý thuyết và ví dụ tính tay bằng tiếng Việt phục vụ Chương 2 của báo cáo đề tài *Phân khúc khách hàng bán buôn theo mức chi tiêu bằng thuật toán K-Means*. Các thuật ngữ chuyên ngành tiếng Anh được giữ nguyên và sử dụng nhất quán xuyên suốt tài liệu.

## 1. Tổng quan thuật toán K-Means

**K-Means** là một thuật toán học không giám sát (unsupervised learning) thuộc nhóm phân cụm phân hoạch (partitional clustering). Cho tập dữ liệu gồm $n$ quan sát $x_1, x_2, \dots, x_n \in \mathbb{R}^p$ (trong đề tài này $n = 440$ khách hàng và $p = 6$ biến chi tiêu) và một số cụm $k$ xác định trước ($1 \le k \le n$), K-Means chia tập dữ liệu thành $k$ cụm rời nhau $C_1, C_2, \dots, C_k$.

Mỗi cụm $C_j$ được đại diện bởi một tâm cụm (**Centroid**) $\mu_j \in \mathbb{R}^p$, là vector trung bình cộng của tất cả các điểm dữ liệu thuộc cụm đó:

$$\mu_j = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i$$

Mục tiêu của K-Means là tìm cách phân hoạch $\{C_1, \dots, C_k\}$ và các Centroid $\{\mu_1, \dots, \mu_k\}$ sao cho các điểm trong cùng một cụm có khoảng cách gần nhau nhất có thể, thể hiện qua việc cực tiểu hóa hàm mục tiêu **SSE**.

## 2. Euclidean Distance và hàm mục tiêu SSE

### 2.1 Euclidean Distance

Trong K-Means chuẩn, độ tương đồng giữa hai điểm dữ liệu $x = (x_1, \dots, x_p)$ và $y = (y_1, \dots, y_p)$ trong không gian $p$ chiều được đo bằng **Euclidean Distance** (khoảng cách Euclid):

$$d(x, y) = \sqrt{\sum_{m=1}^{p} (x_m - y_m)^2} = \|x - y\|_2$$

Khoảng cách càng nhỏ nghĩa là hai hồ sơ chi tiêu càng gần nhau trong không gian đặc trưng đang xét. Vì công thức lấy bình phương hiệu trên từng chiều rồi cộng lại, mọi chiều đặc trưng đều đóng góp trực tiếp vào tổng khoảng cách theo đúng thang độ lớn của chiều đó.

### 2.2 Sum of Squared Errors (SSE)

Hàm mục tiêu mà K-Means tối ưu là **SSE (Sum of Squared Errors)** — trong scikit-learn gọi là *inertia* — được định nghĩa là tổng bình phương Euclidean Distance từ mỗi điểm dữ liệu đến Centroid của cụm chứa nó:

$$\text{SSE} = \sum_{j=1}^{k} \sum_{x_i \in C_j} \|x_i - \mu_j\|_2^2$$

Một số tính chất quan trọng của SSE:

- SSE luôn không âm; giá trị nhỏ hơn cho thấy các điểm nằm gọn hơn quanh Centroid trong **cùng một không gian đặc trưng** và tại **cùng một giá trị $k$**.
- Khi tăng số cụm $k$, SSE giảm đơn điệu (về lý thuyết $\text{SSE} = 0$ khi $k = n$, mỗi điểm là một cụm riêng). Do đó không thể chọn $k$ chỉ bằng cách tìm giá trị SSE nhỏ nhất.
- Không được so sánh trực tiếp trị số SSE giữa hai không gian tiền xử lý khác nhau (ví dụ `StandardScaler` trên dữ liệu gốc so với `log1p → StandardScaler`), vì thang đo và hình học không gian của hai tập đầu vào khác nhau.

## 3. Centroid Initialization và quy trình lặp của K-Means

### 3.1 Centroid Initialization

Thuật toán Lloyd cho K-Means là phương pháp tối ưu lặp cục bộ, nên kết quả cuối cùng phụ thuộc vào vị trí các Centroid khởi tạo ban đầu (**Centroid Initialization**):

- **Khởi tạo ngẫu nhiên (Random Initialization):** chọn ngẫu nhiên $k$ điểm trong tập dữ liệu làm Centroid ban đầu. Cách này đơn giản nhưng dễ rơi vào cực tiểu cục bộ kém nếu các Centroid khởi tạo nằm quá gần nhau.
- **Khởi tạo `k-means++`:** chọn Centroid đầu tiên ngẫu nhiên, sau đó chọn dần các Centroid tiếp theo với xác suất tỷ lệ thuận với bình phương khoảng cách đến Centroid gần nhất đã chọn. Cách này giúp các Centroid ban đầu trải đều hơn, cải thiện chất lượng nghiệm và rút ngắn số vòng lặp hội tụ.
- **Lặp nhiều lần khởi tạo (`n_init`) và cố định hạt giống (`random_state`):** để giảm rủi ro phụ thuộc vào một lần khởi tạo duy nhất, thuật toán thường chạy độc lập `n_init` lần với các hạt giống khác nhau và giữ lại nghiệm có SSE nhỏ nhất. Cố định `random_state` bảo đảm kết quả có thể tái lập chính xác khi chạy lại mã nguồn.

### 3.2 Quy trình lặp (Cluster Assignment và Centroid Update)

Sau khi có $k$ Centroid khởi tạo $\mu_1^{(0)}, \dots, \mu_k^{(0)}$, K-Means lặp lại hai bước luân phiên ở mỗi vòng $t = 0, 1, 2, \dots$:

1. **Cluster Assignment (Gán cụm):** với mỗi điểm dữ liệu $x_i$, tính Euclidean Distance từ $x_i$ đến tất cả $k$ Centroid hiện tại và gán $x_i$ vào cụm có Centroid gần nhất:
   $$c(i) = \arg\min_{j \in \{1, \dots, k\}} \|x_i - \mu_j^{(t)}\|_2^2$$
2. **Centroid Update (Cập nhật tâm cụm):** với mỗi cụm $C_j$, tính lại tọa độ Centroid mới bằng trung bình cộng theo từng feature của các điểm đang thuộc cụm $C_j$:
   $$\mu_j^{(t+1)} = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i$$

Mỗi bước Cluster Assignment và Centroid Update đều làm SSE không tăng (giảm hoặc giữ nguyên). Thuật toán dừng khi cách gán cụm không thay đổi, độ dịch chuyển của các Centroid nhỏ hơn ngưỡng dung sai `tol`, hoặc đạt số vòng lặp tối đa `max_iter`.

## 4. Ví dụ minh họa một vòng Cluster Assignment và Centroid Update

Để minh họa trực quan cơ chế hoạt động của K-Means, xét một tập dữ liệu nhỏ gồm 4 khách hàng với hai feature là `Fresh` và `Milk`, cần phân thành $k = 2$ cụm:

- $A = (1, 1)$
- $B = (3, 1)$
- $C = (8, 8)$
- $D = (10, 8)$

**Bước 0 — Centroid Initialization:**
Chọn hai Centroid khởi tạo tại $A$ và $C$:

$$c_1^{(0)} = (1, 1), \qquad c_2^{(0)} = (8, 8)$$

**Bước 1 — Cluster Assignment:**
Tính Euclidean Distance từ từng điểm đến hai Centroid khởi tạo $c_1^{(0)}$ và $c_2^{(0)}$:

- Điểm $A = (1, 1)$:
  - $d(A, c_1^{(0)}) = \sqrt{(1 - 1)^2 + (1 - 1)^2} = 0$
  - $d(A, c_2^{(0)}) = \sqrt{(1 - 8)^2 + (1 - 8)^2} = \sqrt{49 + 49} = \sqrt{98} \approx 9{,}90$
  - Vì $0 < 9{,}90$, gán $A$ vào **Cụm 1**.
- Điểm $B = (3, 1)$:
  - $d(B, c_1^{(0)}) = \sqrt{(3 - 1)^2 + (1 - 1)^2} = \sqrt{4 + 0} = 2$
  - $d(B, c_2^{(0)}) = \sqrt{(3 - 8)^2 + (1 - 8)^2} = \sqrt{25 + 49} = \sqrt{74} \approx 8{,}60$
  - Vì $2 < 8{,}60$, gán $B$ vào **Cụm 1**.
- Điểm $C = (8, 8)$:
  - $d(C, c_1^{(0)}) = \sqrt{(8 - 1)^2 + (8 - 1)^2} = \sqrt{98} \approx 9{,}90$
  - $d(C, c_2^{(0)}) = \sqrt{(8 - 8)^2 + (8 - 8)^2} = 0$
  - Vì $0 < 9{,}90$, gán $C$ vào **Cụm 2**.
- Điểm $D = (10, 8)$:
  - $d(D, c_1^{(0)}) = \sqrt{(10 - 1)^2 + (8 - 1)^2} = \sqrt{81 + 49} = \sqrt{130} \approx 11{,}40$
  - $d(D, c_2^{(0)}) = \sqrt{(10 - 8)^2 + (8 - 8)^2} = \sqrt{4 + 0} = 2$
  - Vì $2 < 11{,}40$, gán $D$ vào **Cụm 2**.

Bảng tổng hợp kết quả gán cụm sau Bước 1:

| Điểm | Tọa độ `(Fresh, Milk)` | $d(\cdot, c_1^{(0)})$ | $d(\cdot, c_2^{(0)})$ | Cụm được gán |
| --- | :---: | :---: | :---: | :---: |
| $A$ | $(1, 1)$ | $0{,}00$ | $\sqrt{98} \approx 9{,}90$ | Cụm 1 |
| $B$ | $(3, 1)$ | $2{,}00$ | $\sqrt{74} \approx 8{,}60$ | Cụm 1 |
| $C$ | $(8, 8)$ | $\sqrt{98} \approx 9{,}90$ | $0{,}00$ | Cụm 2 |
| $D$ | $(10, 8)$ | $\sqrt{130} \approx 11{,}40$ | $2{,}00$ | Cụm 2 |

Hai cụm thu được là $C_1 = \{A, B\}$ và $C_2 = \{C, D\}$. Trước khi cập nhật tâm, tổng bình phương khoảng cách đến các Centroid cũ là:

$$\text{SSE}^{(0)} = d(A, c_1^{(0)})^2 + d(B, c_1^{(0)})^2 + d(C, c_2^{(0)})^2 + d(D, c_2^{(0)})^2 = 0^2 + 2^2 + 0^2 + 2^2 = 8$$

**Bước 2 — Centroid Update:**
Cập nhật mỗi Centroid bằng trung bình cộng theo từng feature của các điểm thuộc cụm tương ứng:

- Cụm 1 ($C_1 = \{A(1,1), B(3,1)\}$):
  $$c_1^{(1)} = \left(\frac{1 + 3}{2}, \frac{1 + 1}{2}\right) = (2, 1)$$
- Cụm 2 ($C_2 = \{C(8,8), D(10,8)\}$):
  $$c_2^{(1)} = \left(\frac{8 + 10}{2}, \frac{8 + 8}{2}\right) = (9, 8)$$

Tính lại SSE sau khi cập nhật Centroid:

- $d(A, c_1^{(1)})^2 = (1 - 2)^2 + (1 - 1)^2 = 1$
- $d(B, c_1^{(1)})^2 = (3 - 2)^2 + (1 - 1)^2 = 1$
- $d(C, c_2^{(1)})^2 = (8 - 9)^2 + (8 - 8)^2 = 1$
- $d(D, c_2^{(1)})^2 = (10 - 9)^2 + (8 - 8)^2 = 1$

$$\text{SSE}^{(1)} = 1 + 1 + 1 + 1 = 4$$

SSE giảm từ $8$ xuống $4$ sau một bước Centroid Update. Nếu tiếp tục sang vòng lặp kế tiếp, khoảng cách từ $A, B$ đến $c_1^{(1)}$ đều bằng $1$ (nhỏ hơn nhiều so với khoảng cách đến $c_2^{(1)}$, lần lượt là $\sqrt{113} \approx 10{,}63$ và $\sqrt{85} \approx 9{,}22$), còn $C, D$ đều cách $c_2^{(1)}$ bằng $1$ (nhỏ hơn nhiều so với khoảng cách đến $c_1^{(1)}$, lần lượt là $\sqrt{85} \approx 9{,}22$ và $\sqrt{113} \approx 10{,}63$). Vì cách gán cụm không thay đổi nên thuật toán hội tụ.

![Minh họa một vòng Cluster Assignment và Centroid Update](images/theory/centroid_update_example.png)

*Hình 2.1. Minh họa trực quan bước Cluster Assignment (trái) và Centroid Update (phải) trên tập dữ liệu 4 điểm với hai feature `Fresh` và `Milk`.*
