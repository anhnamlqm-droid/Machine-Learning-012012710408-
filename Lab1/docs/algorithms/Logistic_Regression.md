# Logistic Regression From Scratch — Spam Email Classification

Xây dựng Logistic Regression cho bài toán phân loại thư rác (Spam = 1) và thư bình thường (Ham = 0). Hàm sigmoid, hàm mất mát, đạo hàm, Gradient Descent, TF-IDF, chia dữ liệu và đánh giá đều được cài đặt thủ công.

> **Phiên bản nghiên cứu (phương án C):** NumPy chỉ dùng để tính toán mảng; Matplotlib chỉ dùng để vẽ biểu đồ. Logistic Regression, TF-IDF, chia dữ liệu, grid search, cross-validation và đánh giá đều tự cài đặt. Không sử dụng Scikit-learn, SciPy, TensorFlow hoặc PyTorch.

## 1. Purpose — Mục đích

Logistic Regression là thuật toán học có giám sát dùng để ước lượng xác suất của lớp dương trong bài toán phân loại nhị phân.

- **Input:** tiêu đề và nội dung email, chuyển thành vector TF-IDF $x$.
- **Output:** giá trị $p$ ước lượng xác suất Spam và nhãn dự đoán.
- **Quy tắc:** $p\ge t$ thì Spam; ngược lại Ham. Ngưỡng mặc định $t=0.5$, phiên bản C chọn ngưỡng từ validation.
- **Model parameters:** vector trọng số $w$ và bias $b$.
- **Hyperparameters:** learning rate, số epoch, hệ số regularization L2, ngưỡng phân loại.

Mặc dù có tên Regression, mô hình giải quyết bài toán Classification vì giá trị dự đoán liên tục được đưa qua ngưỡng để quyết định nhãn.

## 2. Training phase — Input và Output

| Input | Output |
|---|---|
| Corpus email có nhãn $y \in \{0,1\}$ (Ham=0, Spam=1) | Từ điển, IDF đã học trên train |
| Ma trận TF-IDF $X_{\mathrm{train}}\in\mathbb{R}^{m\times d}$ và vector nhãn $y\in\{0,1\}^m$ | Trọng số $w\in\mathbb{R}^d$ và bias $b\in\mathbb{R}$ |
| Learning rate, L2, epochs, số fold, seed | Siêu tham số và ngưỡng $t$ đã chọn từ validation; lịch sử loss |

**Nhiệm vụ:** tìm $w,b$ để tối thiểu hóa Binary Cross-Entropy kết hợp L2. Các dự đoán xác suất trong training được sử dụng để tính sai số và cập nhật tham số.

### Chuẩn bị dữ liệu

Sử dụng **Apache SpamAssassin Public Mail Corpus** (5 archive phiên bản 2003–2005):

1. Đọc Subject và body từ email MIME, không sử dụng tệp đính kèm.
2. Xóa thẻ HTML khi cần, chuẩn hóa chữ thường, khoảng trắng, thay URL và địa chỉ email thành token.
3. Loại các email có nội dung chuẩn hóa giống nhau và bỏ nhóm có nhãn mâu thuẫn.
4. Chia **80% train, 20% test**, phân tầng theo nhãn, seed = 42.
5. Trong mỗi fold, xây dựng từ điển và IDF **chỉ trên phần train của fold**, rồi transform phần validation. Sau khi chọn tham số, fit lại trên toàn bộ tập train và transform test đúng một lần.

Không giải nén toàn bộ email và không truy cập liên kết trong email. Không đóng gói lại nội dung thư gốc vào GitHub.

## 3. Inference phase — Input và Output

| Input | Output |
|---|---|
| Email mới chưa biết nhãn hoặc ma trận TF-IDF $X_{\mathrm{new}}$ | Xác suất mô hình $p=\sigma(w^T x+b)$ |
| Từ điển/IDF, $w,b$ và ngưỡng $t$ đã cố định từ training | Nhãn $\widehat y=1$ (Spam) nếu $p\ge t$; ngược lại $\widehat y=0$ (Ham) |

**Nhiệm vụ:** suy luận bằng tham số đã học; không huấn luyện lại.

Sử dụng từ điển và IDF đã học để chuyển email mới thành vector. Không fit thêm từ điển hoặc cập nhật $w,b$ trong quá trình dự đoán.

```mermaid
flowchart LR
    A["Email mới"] --> B["Tiền xử lý + TF-IDF"]
    B --> C["z = wᵀx + b"]
    C --> D["p = sigmoid(z)"]
    D --> E{"p ≥ ngưỡng t?"}
    E -->|"Có"| F["Spam (1)"]
    E -->|"Không"| G["Ham (0)"]
```

Nếu email không có đặc trưng khớp từ điển (OOV hoàn toàn), chức năng dự đoán email tự nhập báo **không đủ đặc trưng** thay vì khẳng định một nhãn. Giá trị sigmoid là đầu ra xác suất của mô hình, chưa hiệu chỉnh trên tập validation.

## 4. Success criteria — Tiêu chí đánh giá

Lớp dương là Spam (1).

| Ký hiệu | Ý nghĩa |
|---|---|
| TP | Spam dự đoán đúng Spam |
| TN | Ham dự đoán đúng Ham |
| FP | Ham bị đánh dấu Spam |
| FN | Spam bị bỏ lọt |

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

$$
Precision=\frac{TP}{TP+FP}
$$

$$
Recall=\frac{TP}{TP+FN}
$$

$$
F1=\frac{2TP}{2TP+FP+FN}
$$

Tiêu chí thành công: loss giảm, đạo hàm đúng khi kiểm thử, mô hình hoạt động trên tập test độc lập, F1 Spam vượt baseline luôn dự đoán Ham và độ dao động F1 giữa các fold được báo cáo. Chọn cấu hình dựa trên F1 trung bình của validation, không chọn theo test. Không chỉ nhìn Accuracy, vì có thể bỏ lọt toàn bộ Spam khi dữ liệu mất cân bằng.


## 5. Implementation — Cài đặt và thực nghiệm

### 5.1. Trích xuất TF-IDF tự cài đặt

Với từ $t$ trong tài liệu $d$:

$$
\operatorname{idf}(t)=\ln\left(\frac{1+N}{1+df(t)}\right)+1
$$

$$
\operatorname{tfidf}(t,d)=\operatorname{tf}(t,d)\times\operatorname{idf}(t)
$$

Trong đó:

- $N$: số tài liệu train.
- $df(t)$: số tài liệu train có từ $t$.
- $tf(t,d)$: số lần từ $t$ xuất hiện trong tài liệu $d$.

Chuẩn hóa L2 mỗi vector: $x \leftarrow x / \lVert x \rVert_2$ khi vector khác 0.

Code dùng unigram + bigram, danh sách stop words tiếng Anh tự khai báo, min_df = 2, tối đa 30.000 đặc trưng. Ma trận thưa COO chỉ lưu vị trí và giá trị khác 0 để tránh cấp phát ma trận dày cỡ vài GB.

### 5.2. Forward pass — Tính đầu ra

Với email thứ $i$:

$$
z_i=w^T x_i+b
$$

$$
p_i=\sigma(z_i)=\frac{1}{1+e^{-z_i}}
$$

Sigmoid đưa điểm tuyến tính thành giá trị giữa 0 và 1.

### 5.3. Loss function — Binary Cross-Entropy

$$
J(w,b)=-\frac{1}{m}\sum_{i=1}^{m}
\left[y_i\ln(p_i)+(1-y_i)\ln(1-p_i)\right]
+\frac{\lambda}{2}\sum_{j=1}^{d}w_j^2
$$

- $m$: số mẫu train.
- $d$: số đặc trưng.
- $y_i\in\{0,1\}$: nhãn thực tế.
- $\lambda$: hệ số L2, giúp hạn chế trọng số quá lớn.
- Không regularize bias.

Để tránh lỗi số học khi $p$ rất gần 0 hoặc 1, code tính BCE từng mẫu bằng biểu thức tương đương $\log(1+e^z)-yz$ qua NumPy `logaddexp(0,z)`.

### 5.4. Gradient — Tính đạo hàm

$$
\frac{\partial J}{\partial w}
=\frac{1}{m}X^T(p-y)+\lambda w
$$

$$
\frac{\partial J}{\partial b}=\frac{1}{m}\sum_{i=1}^{m}(p_i-y_i)
$$

Gradient chỉ hướng tăng của loss. Vì cần giảm loss nên cập nhật ngược chiều gradient:

$$
w\leftarrow w-\eta_w\frac{\partial J}{\partial w}
$$

$$
b\leftarrow b-\eta_b\frac{\partial J}{\partial b}
$$

Trong code, đặt learning rate cho $w$ và $b$ riêng vì mức độ thay đổi của bias khác trọng số trong dữ liệu TF-IDF thưa. Nếu loss tăng, giảm cả hai bước bằng hệ số backtracking 0,5 cho đến khi loss không tăng. Đây là **full-batch gradient descent**, không dùng bộ tối ưu có sẵn.

### 5.5. Performance steps — Các bước thực hiện

```mermaid
flowchart TD
    A["Email đã gán nhãn"] --> B["Tiền xử lý và loại trùng"]
    B --> C{"Chia train/test"}
    C -->|"Train"| V["Cross-validation + chọn tham số/ngưỡng"]
    V --> D["Fit lại TF-IDF toàn train; khởi tạo w, b = 0"]
    D --> E["Forward: z = Xw + b; p = sigmoid(z)"]
    E --> F["Tính BCE + L2"]
    F --> G["Tính dw, db và cập nhật"]
    G --> H{"Dừng theo epochs hoặc tolerance?"}
    H -->|"Chưa"| E
    H -->|"Rồi"| I["Mô hình đã học w, b"]
    C -->|"Test giữ riêng"| J["Transform sau khi chọn xong tham số"]
    I --> J
    I --> K["Predict và đánh giá"]
    J --> K
```

Pseudocode:

```text
w = zeros(d)
b = 0
repeat:
    z = Xw + b
    p = sigmoid(z)
    error = p - y
    dw = transpose(X) * error / m + lambda * w
    db = mean(error)
    w = w - learning_rate_w * dw
    b = b - learning_rate_b * db
until đạt số epoch hoặc loss gần như không giảm
```

### 5.6. Ví dụ tính tay một vòng Gradient Descent

Giả sử một mẫu $x=[1,2]$, nhãn $y=1$, ban đầu $w=[0,0]$, $b=0$. Chọn learning rate chung $0.1$ để minh họa; bỏ L2 trong ví dụ.

| Bước | Phép tính | Kết quả |
|---|---|---:|
| Điểm tuyến tính | $z=0\times1+0\times2+0$ | 0 |
| Sigmoid | $p=1/(1+e^0)$ | 0,5 |
| Sai số | $p-y=0.5-1$ | -0,5 |
| Gradient w | $(-0.5)[1,2]$ | [-0,5; -1] |
| Gradient b | $p-y$ | -0,5 |
| Cập nhật w | $[0,0]-0.1[-0.5,-1]$ | [0,05; 0,10] |
| Cập nhật b | $0-0.1(-0.5)$ | 0,05 |
| Điểm mới | $0.05+0.10\times2+0.05$ | 0,30 |
| Xác suất mới | $\sigma(0.30)$ | 0,5744 |

Loss BCE giảm từ $-\ln(0.5)=0.6931$ xuống khoảng $-\ln(0.5744)=0.5544$. Đây là minh họa cho **một mẫu**, không phải số liệu của corpus.

### 5.7. Stratified 5-fold cross-validation

Tập train 80% được chia thành 5 phần với tỷ lệ Ham/Spam gần giống nhau. Với mỗi fold, 4 phần được dùng để huấn luyện và 1 phần để kiểm chứng. Mỗi mẫu train giữ vai trò validation đúng một lần.

| Lần chạy | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| 1 | **Val** | Train | Train | Train | Train |
| 2 | Train | **Val** | Train | Train | Train |
| 3 | Train | Train | **Val** | Train | Train |
| 4 | Train | Train | Train | **Val** | Train |
| 5 | Train | Train | Train | Train | **Val** |

Test 20% không tham gia các fold. TF-IDF phải fit lại trong mỗi fold để ngăn rò rỉ dữ liệu (data leakage). Từ điển của fold này có thể khác fold khác.

### 5.8. Grid search và chọn siêu tham số

| Siêu tham số | Các giá trị thử |
|---|---|
| Learning rate của $w$ | 20, 40 |
| Learning rate của $b$ | 1,0 (cố định) |
| L2 $\lambda$ | 0,00001; 0,0001; 0,001 |
| Giới hạn epoch | 300 cho mỗi lần fit |
| Số fold | 5 |
| Seed | 42 |
| Ngưỡng trong grid search | 0,5 |

6 cấu hình × 5 fold = 30 lần fit Logistic Regression, cộng 1 lần fit cuối trên toàn bộ train. F1 trung bình và độ lệch chuẩn tổng thể giữa các fold:

$$
\overline{F1}=\frac{1}{K}\sum_{k=1}^K F1_k,\qquad
s=\sqrt{\frac{1}{K}\sum_{k=1}^K(F1_k-\overline{F1})^2}
$$

Chọn F1 trung bình cao nhất; nếu bằng nhau ưu tiên độ lệch chuẩn nhỏ hơn, L2 lớn hơn rồi learning rate nhỏ hơn. Độ lệch chuẩn mô tả mức biến động, không phải khoảng tin cậy. Learning rate của $w$ có mức khá lớn vì đặc trưng TF-IDF thưa đã chuẩn hóa; backtracking sẽ giảm bước nếu loss tăng. Các giá trị này không phải mặc định phù hợp mọi bài toán.

### 5.9. Chọn ngưỡng phân loại bằng out-of-fold (OOF)

Sau khi chọn cấu hình tốt nhất, lấy dự đoán xác suất trên phần validation của cả 5 fold để tạo một dự đoán OOF cho từng mẫu train. Thử 13 ngưỡng từ 0,20 đến 0,80, bước 0,05; chọn F1 Spam cao nhất. Nếu bằng nhau, lấy ngưỡng gần 0,5 hơn, rồi ngưỡng nhỏ hơn.

$$
\widehat y=\begin{cases}1& p\ge t\\0& p<t\end{cases},
\qquad z_{\mathrm{boundary}}=\ln\left(\frac{t}{1-t}\right)
$$

- Hạ ngưỡng thường giúp tăng recall (ít bỏ lọt Spam), nhưng có thể giảm precision (chặn nhầm Ham).
- Tăng ngưỡng thường làm điều ngược lại.
- F1 OOF sau chọn ngưỡng có thể hơi lạc quan vì cùng dữ liệu validation được dùng để lựa chọn; kết quả chính là F1 trên tập test riêng.
- Không chọn lại siêu tham số hay ngưỡng theo bất kỳ kết quả test nào trong lần thực nghiệm này.

```mermaid
flowchart TD
    D["Corpus đã tiền xử lý"] --> S{"80/20 phân tầng"}
    S -->|80%| T["Train: 5-fold CV"]
    S -->|20%| H["Hold-out test"]
    T --> M["Grid search: F1 tại 0.5"]
    M --> O["Chọn ngưỡng từ xác suất OOF"]
    O --> R["Fit TF-IDF và mô hình trên toàn train"]
    R --> E["Predict với cấu hình và ngưỡng cố định"]
    H --> E
    E --> F["Accuracy, Precision, Recall, F1, Confusion Matrix"]
```

### 5.10. Kết quả thực nghiệm thực tế

Kết quả bên dưới lấy từ lần chạy đầy đủ trên 5 archive SpamAssassin, seed 42. Không nhập số liệu minh họa để thay thế kết quả thật. Sau khi đọc 6.046 email, loại trùng còn 5.894 email; không có email bỏ qua hoặc nhóm nhãn xung đột trong lần chạy này.

| Tập dữ liệu | Ham | Spam | Tổng |
|---|---:|---:|---:|
| Sau tiền xử lý | 4.107 | 1.787 | 5.894 |
| Train (80%) | 3.285 | 1.430 | 4.715 |
| Test (20%) | 822 | 357 | 1.179 |

Mỗi fold dùng 3.772 mẫu để fit và 943 mẫu để validation. TF-IDF của tập train cuối có 30.000 đặc trưng và 730.717 phần tử khác 0.

**Kết quả 6 cấu hình (F1 của lớp Spam; ngưỡng 0,5):**

| Learning rate | L2 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | F1 TB | Độ lệch chuẩn |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1e-05 | 95.53% | 94.39% | 98.05% | 96.47% | 96.03% | 96.09% | 1.20 điểm % |
| 20 | 0.0001 | 94.20% | 93.19% | 96.95% | 95.91% | 96.01% | 95.25% | 1.36 điểm % |
| 20 | 0.001 | 88.42% | 86.17% | 90.25% | 90.29% | 90.25% | 89.07% | 1.62 điểm % |
| **40** | **1e-05** | **96.45%** | **95.51%** | **98.41%** | **97.55%** | **96.22%** | **96.83%** | **1.03 điểm %** |
| 40 | 0.0001 | 95.34% | 93.97% | 97.68% | 96.28% | 96.20% | 95.90% | 1.22 điểm % |
| 40 | 0.001 | 88.42% | 86.17% | 90.25% | 90.29% | 90.25% | 89.07% | 1.62 điểm % |

Cấu hình được chọn: learning rate = **40**, L2 = **0,00001**, bias rate = 1, 300 epoch. F1 trung bình 5 fold là **96.83%**, độ lệch chuẩn 1.03 điểm %. Trong lưới khảo sát, L2 = 0,001 cho F1 thấp hơn rõ rệt; điều này cho thấy mức regularization này có thể quá mạnh đối với cấu hình TF-IDF và ngân sách epoch đã xét. Không kết luận rằng L2 nhỏ hơn luôn tốt hơn trên mọi dữ liệu.

**Chọn ngưỡng từ OOF (không dùng test):**

| Ngưỡng | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.20 | 93.19% | 99.51% | 96.25% |
| 0.25 | 95.23% | 99.09% | 97.12% |
| **0.30** | **96.37%** | **98.46%** | **97.41%** |
| 0.35 | 96.95% | 97.83% | 97.39% |
| 0.40 | 97.68% | 97.13% | 97.41% |
| 0.45 | 98.35% | 96.15% | 97.24% |
| 0.50 | 98.48% | 95.24% | 96.84% |
| 0.55 | 98.67% | 93.71% | 96.13% |
| 0.60 | 98.80% | 92.24% | 95.41% |
| 0.65 | 98.78% | 90.91% | 94.68% |
| 0.70 | 98.99% | 89.30% | 93.90% |
| 0.75 | 99.52% | 87.76% | 93.27% |
| 0.80 | 99.59% | 85.52% | 92.02% |

Ngưỡng **0.30** cho F1 OOF cao nhất (97.41%). Đây là ngưỡng cố định được dùng trên tập test. Boundary tương ứng $z=\ln(0.3/0.7)\approx -0.8473$.

**Đánh giá test độc lập (1.179 email):**

| Phương pháp | Accuracy | Precision (Spam) | Recall (Spam) | F1 (Spam) |
|---|---:|---:|---:|---:|
| Baseline luôn dự đoán Ham | 69.72% | 0.00% | 0.00% | 0.00% |
| Logistic Regression, ngưỡng 0,50 (tham chiếu) | 97.96% | 97.17% | 96.08% | 96.62% |
| Logistic Regression, ngưỡng 0,30 (được chọn từ OOF) | **98.13%** | **95.89%** | **98.04%** | **96.95%** |

**Confusion Matrix — ngưỡng 0,30:**

| Thực tế / Dự đoán | Ham (0) | Spam (1) |
|---|---:|---:|
| Ham (0) | 807 (TN) | 15 (FP) |
| Spam (1) | 7 (FN) | 350 (TP) |

- 350/357 Spam được phát hiện; 7 Spam bị bỏ lọt.
- 807/822 Ham được nhận diện đúng; 15 Ham bị chặn nhầm.
- So với ngưỡng 0,50, ngưỡng đã chọn giảm số Spam bỏ lọt từ 14 xuống 7 nhưng tăng Ham chặn nhầm từ 10 lên 15. Đây là đánh đổi thực tế giữa recall và precision, không phải hai mô hình khác nhau.
- So với baseline, mô hình nhận diện được lớp Spam thay vì chỉ dự đoán lớp chiếm đa số.

**Quá trình hội tụ:** hàm mục tiêu BCE + L2 giảm từ 0.693147 xuống 0.061835 sau 300 epoch. Kết quả này xác nhận quy trình tối ưu hoạt động; không tự chứng minh khả năng tổng quát hóa. Thời gian fit cuối trên môi trường kiểm thử khoảng 5.1 giây; toàn bộ thí nghiệm trước khi xuất báo cáo khoảng 189 giây. Máy khác có thể nhanh hoặc chậm hơn.

| Epoch | Training objective |
|---:|---:|
| 0 | 0.693147 |
| 1 | 0.589739 |
| 50 | 0.149546 |
| 100 | 0.102704 |
| 150 | 0.083599 |
| 200 | 0.073053 |
| 250 | 0.066388 |
| 300 | 0.061835 |

**Ví dụ email tự viết** (không thuộc tập test):

| Nội dung | Nhãn dự kiến | Kết quả mô hình |
|---|---|---|
| Congratulations! Claim your free prize today. | Spam | SPAM ; P(Spam) mô hình = 0.8627 ; ngưỡng=0.30 |
| Hi team, the project meeting is at 9 tomorrow. Please bring the report. | Ham | SPAM ; P(Spam) mô hình = 0.5849 ; ngưỡng=0.30 |
| Free software workshop for students. Register for the class. | Ham | SPAM ; P(Spam) mô hình = 0.7496 ; ngưỡng=0.30 |

Hai ví dụ Ham bị phân loại nhầm. Điều đó cho thấy mô hình vẫn nhạy với từ khóa như “free” và cách diễn đạt ngắn; không nên xem tỷ lệ đúng trên corpus là bảo đảm đối với mọi email mới.

### 5.11. Cấu trúc mã nguồn và cách chạy

Chỉ có 2 file nguồn cần tải lên GitHub:

```text
Logistic_Regression.md
Logistic_Regression.py
```

| Thành phần trong file .py | Chức năng |
|---|---|
| `load_emails`, `normalize` | Đọc corpus, kiểm SHA-256, tiền xử lý và loại trùng |
| `stratified_split`, `stratified_kfold` | Chia 80/20 và 5 fold phân tầng thủ công |
| `SparseCOO`, `TfidfFromScratch` | Ma trận thưa và TF-IDF tự xây dựng |
| `sigmoid`, `LogisticRegression.fit` | Huấn luyện bằng BCE + L2 và Gradient Descent |
| `cross_validate`, `tune_threshold` | Thử tham số, chọn F1 tốt nhất, chọn ngưỡng OOF |
| `predict_proba`, `predict`, `classify_text` | Inference và dự đoán thư mới |
| `evaluate`, `save_plots`, `save_results` | Đánh giá và lưu biểu đồ, kết quả |
| `self_test`, `research_self_test` | Kiểm thử toán học, chia tập và ngưỡng |

**Bước 1. Cài thư viện** (Python 3.9+; sử dụng phiên bản NumPy/Matplotlib tương thích với phiên bản Python):

```bash
python -m pip install numpy matplotlib
```

**Bước 2. Kiểm thử, không cần dữ liệu:**

```bash
python Logistic_Regression.py --self-test
python Logistic_Regression.py --demo
```

Trong lần kiểm thử thực tế, **8/8 kiểm thử đạt**: gradient bằng sai phân hữu hạn, sigmoid ổn định, IDF đúng, loss giảm, train/test không giao, metrics/tiền xử lý, K-fold bao phủ đúng một lần và lựa chọn ngưỡng theo F1.

**Bước 3. Chạy đầy đủ dữ liệu thật** (tự tải 5 archive nếu chưa có; nếu đã tải, chỉ định `--data-dir`):

```bash
python Logistic_Regression.py
python Logistic_Regression.py --data-dir data/raw
```

Hai lệnh trên là hai cách thay thế nhau, không cần chạy cả hai. Để thử nhanh quy trình trên máy yếu, có thể rút gọn lưới và epoch; kết quả nhanh không so sánh trực tiếp với cấu hình đầy đủ:

```bash
python Logistic_Regression.py --folds 3 --epochs 60 --learning-rates 20 40 --l2-grid 0.0001
```

**Bước 4. Dự đoán email mới:**

```bash
python Logistic_Regression.py --predict "You have received a free prize"
```

Chức năng này huấn luyện lại trước khi dự đoán. Chưa có chức năng lưu/nạp mô hình giữa các lần chạy.

### 5.12. Trực quan hóa tự động

File Python tự tạo thư mục `logistic_results/` sau khi chạy; không cần nộp thêm file source. Nếu muốn hiển thị ảnh trực tiếp trên GitHub, có thể tải các PNG đã sinh lên repository sau. Có thể dùng `--no-plots` để chỉ xuất dữ liệu JSON/CSV.

| File sinh tự động | Ý nghĩa |
|---|---|
| `sigmoid.png` | Đường sigmoid và ngưỡng đã chọn |
| `loss_curve.png` | Hội tụ của hàm mục tiêu qua epoch |
| `cross_validation.png` | F1 trung bình và độ lệch chuẩn qua 5 fold của từng cấu hình |
| `threshold.png` | Precision, Recall, F1 theo ngưỡng từ OOF |
| `confusion_matrix.png` | Kết quả phân loại trên test độc lập |
| `results.json` | Toàn bộ kết quả, loss và cấu hình |
| `cross_validation.csv` | Kết quả từng fold và tổng hợp |

### 5.13. Kết luận và giới hạn

Logistic Regression tự cài đặt đạt Accuracy **98,13%** và F1 Spam **96,95%** trên tập test của lần chạy này. Cần lưu ý: đây là corpus lịch sử chủ yếu tiếng Anh; tuy đã loại bản sao chuẩn hóa giống nhau, email gần trùng hoặc thư cùng chủ đề vẫn có thể tồn tại giữa các tập. Chưa kiểm chứng trên email tiếng Việt hoặc email hiện đại; xác suất chưa được hiệu chỉnh. Cấu hình chọn dựa vào F1, trong ứng dụng thật có thể ưu tiên giảm FP để tránh chặn nhầm thư quan trọng. Không dùng email corpus để thử trên hệ thống gửi thư thật.

### 5.14. Nguồn tham khảo

1. Apache SpamAssassin, [Public Mail Corpus — mô tả và lưu ý sử dụng](https://spamassassin.apache.org/old/publiccorpus/readme.html), [kho dữ liệu](https://spamassassin.apache.org/old/publiccorpus/).
2. Google Machine Learning Crash Course, [Logistic Regression](https://developers.google.com/machine-learning/crash-course/logistic-regression?hl=vi), [Loss and Regularization](https://developers.google.com/machine-learning/crash-course/logistic-regression/loss-regularization?hl=en).
3. Pennsylvania State University, STAT 501, [Cross-validation](https://online.stat.psu.edu/stat501/Lesson10).
4. Số liệu thực nghiệm: chạy trực tiếp `Logistic_Regression.py` trên corpus đã xác minh SHA-256; không lấy kết quả của mô hình thư viện khác.
