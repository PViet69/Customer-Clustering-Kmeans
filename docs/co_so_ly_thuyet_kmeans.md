# Cơ sở lý thuyết K-Means và ví dụ minh họa Centroid Update


## 1. Tổng quan thuật toán K-Means

**K-Means** là một thuật toán học không giám sát (unsupervised learning) thuộc nhóm phân cụm phân hoạch. Cho tập dữ liệu gồm $n$ quan sát $x_1, x_2, \dots, x_n \in \mathbb{R}^p$ (với $p$ đặc trưng số) và một số cụm $k$ xác định trước ($1 \le k \le n$), K-Means chia tập dữ liệu thành $k$ cụm rời nhau $C_1, C_2, \dots, C_k$.

Mỗi cụm $C_j$ được đại diện bởi một tâm cụm (**Centroid**) $\mu_j \in \mathbb{R}^p$, là vector trung bình cộng của tất cả các điểm dữ liệu thuộc cụm đó:

$$\mu_j = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i$$

Mục tiêu của K-Means là tìm cách phân hoạch $\{C_1, \dots, C_k\}$ và các Centroid $\{\mu_1, \dots, \mu_k\}$ sao cho các điểm trong cùng một cụm có khoảng cách gần nhau nhất có thể, thể hiện qua việc cực tiểu hóa hàm mục tiêu **SSE**.

## 2. Euclidean Distance và hàm mục tiêu SSE

### 2.1 Euclidean Distance

Trong K-Means chuẩn, độ tương đồng giữa hai điểm dữ liệu $x = (x_1, \dots, x_p)$ và $y = (y_1, \dots, y_p)$ trong không gian $p$ chiều được đo bằng **Euclidean Distance** (khoảng cách Euclid):

$$d(x, y) = \sqrt{\sum_{m=1}^{p} (x_m - y_m)^2} = \|x - y\|_2$$

Khoảng cách càng nhỏ nghĩa là hai điểm dữ liệu càng tương đồng nhau trong không gian đặc trưng đang xét. Vì công thức lấy bình phương hiệu trên từng chiều rồi cộng lại, mọi chiều đặc trưng đều đóng góp trực tiếp vào tổng khoảng cách theo đúng thang độ lớn của chiều đó.

### 2.2 Sum of Squared Errors (SSE)

Hàm mục tiêu mà K-Means tối ưu là **SSE (Sum of Squared Errors)** — trong scikit-learn gọi là *inertia* — được định nghĩa là tổng bình phương Euclidean Distance từ mỗi điểm dữ liệu đến Centroid của cụm chứa nó:

$$\text{SSE} = \sum_{j=1}^{k} \sum_{x_i \in C_j} \|x_i - \mu_j\|_2^2$$

Một số tính chất quan trọng của SSE:

- SSE luôn không âm; giá trị nhỏ hơn cho thấy các điểm nằm gọn hơn quanh Centroid trong **cùng một không gian đặc trưng** và tại **cùng một giá trị $k$**.
- Khi tăng số cụm $k$, SSE giảm đơn điệu (về lý thuyết $\text{SSE} = 0$ khi $k = n$, mỗi điểm là một cụm riêng). Do đó không thể chọn $k$ chỉ bằng cách tìm giá trị SSE nhỏ nhất.
- Không được so sánh trực tiếp trị số SSE giữa hai không gian đặc trưng khác nhau (ví dụ trước và sau các phép biến đổi phi tuyến hoặc đổi thang đo), vì thang đo và hình học không gian của hai tập đầu vào khác nhau.

## 3. Cách hoạt động của thuật toán K-Means

### 3.1 Quy trình hoạt động của K-Means

Với tập dữ liệu đầu vào và số cụm $k$ cho trước, thuật toán K-Means (thuật toán Lloyd) hoạt động qua một vòng lặp gồm các bước sau:

1. **Khởi tạo (Centroid Initialization):** chọn $k$ điểm làm tọa độ tâm cụm ban đầu $\mu_1^{(0)}, \dots, \mu_k^{(0)}$.
2. **Cluster Assignment (Gán cụm):** ở vòng lặp $t$, tính Euclidean Distance từ mỗi điểm dữ liệu $x_i$ đến tất cả $k$ Centroid hiện tại và gán $x_i$ vào cụm có Centroid gần nhất:
   $$c(i) = \arg\min_{j \in \{1, \dots, k\}} \|x_i - \mu_j^{(t)}\|_2^2$$
3. **Centroid Update (Cập nhật tâm cụm):** với mỗi cụm $C_j$, tính lại tọa độ Centroid mới bằng trung bình cộng theo từng feature của các điểm đang thuộc cụm $C_j$:
   $$\mu_j^{(t+1)} = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i$$
4. **Kiểm tra hội tụ:** lặp lại Bước 2 và Bước 3 cho đến khi cách gán cụm không còn thay đổi, độ dịch chuyển của các Centroid nhỏ hơn ngưỡng dung sai `tol`, hoặc đạt số vòng lặp tối đa `max_iter`.

Mỗi bước Cluster Assignment và Centroid Update đều làm SSE không tăng (giảm hoặc giữ nguyên), nên thuật toán chắc chắn dừng sau một số hữu hạn vòng lặp.

### 3.2 Ảnh hưởng của Centroid Initialization

Vì quy trình trên hoạt động theo cơ chế **local iterative optimization** (chỉ giảm dần SSE từng bước và dừng ngay khi không giảm thêm được nữa), K-Means chỉ bảo đảm hội tụ về một **local minimum** chứ không chắc đạt **global minimum**. Do đó, vị trí đặt các Centroid ban đầu ở Bước 1 (**Centroid Initialization**) ảnh hưởng trực tiếp đến cả chất lượng phân cụm lẫn tốc độ hội tụ:

- Nếu hai hoặc nhiều Centroid khởi tạo nằm quá gần nhau trong cùng một vùng dữ liệu, chúng có xu hướng "chia nhỏ" một nhóm tự nhiên trong khi gộp nhầm các nhóm tách biệt khác vào chung một cụm.
- Nếu Centroid khởi tạo rơi vào điểm xa trung tâm hoặc vùng thưa, thuật toán dễ hội tụ về nghiệm có SSE cao hơn hoặc tạo ra cụm chứa rất ít điểm.

Để kiểm soát vấn đề này, các chiến lược khởi tạo phổ biến gồm:

1. **Khởi tạo ngẫu nhiên (Random Initialization):** chọn ngẫu nhiên đều $k$ điểm trong tập dữ liệu làm Centroid ban đầu. Cách này đơn giản và tính toán nhanh, nhưng kết quả biến động mạnh giữa các lần chạy và dễ rơi vào **local minimum** kém.
2. **Khởi tạo `k-means++`:** chọn các Centroid ban đầu tách xa nhau hơn theo quy trình xác suất [4]:
   - Chọn ngẫu nhiên đều một điểm dữ liệu làm Centroid đầu tiên $\mu_1^{(0)}$.
   - Với mỗi điểm $x_i$, tính khoảng cách ngắn nhất $D(x_i)$ từ $x_i$ đến tập các Centroid đã chọn.
   - Chọn Centroid tiếp theo trong tập dữ liệu với xác suất tỷ lệ thuận với bình phương khoảng cách $D(x_i)^2$:
     $$P(x_i) = \frac{D(x_i)^2}{\sum_{m=1}^{n} D(x_m)^2}$$
   - Lặp lại hai bước trên cho đến khi chọn đủ $k$ Centroid.

   Nhờ trọng số $D(x_i)^2$, các điểm nằm càng xa những Centroid đã có thì càng có xác suất cao được chọn làm tâm mới. Cách khởi tạo này giúp các Centroid ban đầu phủ đều không gian dữ liệu hơn, giảm nguy cơ kẹt ở **local minimum** kém và thường rút ngắn số vòng lặp hội tụ.
3. **Chạy nhiều lần khởi tạo (`n_init`) và cố định hạt giống (`random_state`):** ngay cả khi dùng `k-means++`, bước chọn tâm vẫn có yếu tố ngẫu nhiên. Vì vậy, thuật toán thường được chạy độc lập `n_init` lần với các tập Centroid khởi tạo khác nhau, rồi chọn nghiệm cho **SSE nhỏ nhất**. Song song đó, cố định `random_state` giúp chuỗi số ngẫu nhiên ở bước khởi tạo giống nhau giữa các lần chạy, bảo đảm tính tái lập (**reproducibility**).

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

## 5. Standardization và vai trò trong K-Means

Vì K-Means sử dụng Euclidean Distance, một feature có khoảng giá trị hoặc độ lệch chuẩn lớn hơn nhiều so với các feature khác sẽ đóng góp phần lớn vào bình phương khoảng cách, làm lu mờ thông tin từ các feature có độ biến thiên nhỏ hơn.

**Standardization** (thực hiện bằng `StandardScaler` trong scikit-learn) đưa từng feature $x_m$ về trung bình bằng $0$ và độ lệch chuẩn bằng $1$:

$$z_{im} = \frac{x_{im} - \bar{x}_m}{s_m}$$

trong đó $\bar{x}_m$ là trung bình mẫu và $s_m = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_{im} - \bar{x}_m)^2}$ là độ lệch chuẩn (`ddof=0`). Sau Standardization, các feature có đóng góp thang đo cân bằng hơn khi tính Euclidean Distance. Tuy nhiên, phép biến đổi tuyến tính này **không làm thay đổi hình dạng phân phối hay skewness** của dữ liệu.

## 6. Ảnh hưởng của dữ liệu lệch (Skewed Data) và Outliers đến K-Means

K-Means nhạy cảm đáng kể với phân phối lệch mạnh (right-skewed distribution) và các giá trị ngoại lệ (outliers) vì hai lý do:

1. **Tác động lên Centroid:** Centroid là trung bình cộng, nên chỉ một vài quan sát có giá trị rất lớn ở phần đuôi phân phối có thể kéo mạnh vị trí Centroid lệch xa phần đông dữ liệu.
2. **Tác động lên Euclidean Distance và cấu trúc cụm:** Vì SSE dùng bình phương khoảng cách, các điểm nằm rất xa vùng trung tâm tạo ra sai số bình phương cực lớn. Để giảm nhanh SSE, K-Means thường tách riêng một vài điểm ngoại lệ thành các cụm rất nhỏ, trong khi gộp phần lớn các điểm còn lại vào một hoặc vài cụm lớn.

Với dữ liệu không âm và lệch phải mạnh, phép biến đổi **`log1p`** ($y = \ln(1 + x)$) thường được áp dụng trước Standardization để nén phần đuôi giá trị lớn, giảm độ lệch phải và chuyển trọng tâm của khoảng cách từ chênh lệch tuyệt đối sang khác biệt theo tỷ lệ tương đối.

## 7. Các tiêu chí đánh giá và lựa chọn số cụm $k$

Do phân cụm là học không giám sát và không có nhãn chuẩn để đo độ chính xác, việc lựa chọn $k$ cần kết hợp nhiều chỉ số định lượng cùng khả năng diễn giải của các cụm.

### 7.1 Elbow Method

**Elbow Method** (phương pháp khuỷu tay) vẽ đồ thị SSE theo số cụm $k$. Khi $k$ tăng, SSE luôn giảm; điểm "khuỷu tay" là giá trị $k$ mà từ đó trở đi tốc độ giảm của SSE chậm lại rõ rệt, cho thấy việc thêm cụm mới mang lại ít cải thiện về độ gọn nội cụm.

Hạn chế của Elbow Method là tính chủ quan: trên nhiều bộ dữ liệu thực tế, đường cong SSE giảm mượt mà không có điểm gãy thật sự rõ nét. Vì vậy Elbow Method cần được sử dụng kết hợp với **Silhouette Score** và kiểm tra kích thước cụm.

### 7.2 Silhouette Score

Với mỗi điểm dữ liệu $x_i$ thuộc cụm $C_I$, **Silhouette Coefficient** $s(i)$ đo đồng thời độ gắn kết trong cùng cụm và độ tách biệt so với cụm lân cận gần nhất:

- Độ gần nội cụm $a(i)$: khoảng cách trung bình từ $x_i$ đến tất cả các điểm khác trong cùng cụm $C_I$:
  $$a(i) = \frac{1}{|C_I| - 1} \sum_{x_j \in C_I,\, j \ne i} d(x_i, x_j)$$
- Độ tách biệt ngoại cụm $b(i)$: khoảng cách trung bình nhỏ nhất từ $x_i$ đến tất cả các điểm thuộc một cụm khác $C_J$ ($J \ne I$):
  $$b(i) = \min_{J \ne I} \frac{1}{|C_J|} \sum_{x_j \in C_J} d(x_i, x_j)$$
- Hệ số Silhouette của điểm $x_i$:
  $$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1]$$

**Silhouette Score** của toàn bộ phân hoạch là trung bình cộng của $s(i)$ trên toàn bộ $n$ điểm dữ liệu:

- Gần $+1$: các điểm nằm gọn trong cụm của mình và tách xa các cụm khác.
- Gần $0$: các điểm nằm gần ranh giới giữa hai cụm (các cụm chồng lấn).
- Nhỏ hơn $0$: điểm có xu hướng gần tâm của cụm khác hơn cụm hiện tại (khả năng gán nhầm cụm).

## Tài liệu tham khảo

- [1] Scikit-learn. *Clustering — K-Means and clustering performance evaluation*. https://scikit-learn.org/stable/modules/clustering.html
- [2] Scikit-learn. *StandardScaler*. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- [3] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
- [4] Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 1027–1035.
