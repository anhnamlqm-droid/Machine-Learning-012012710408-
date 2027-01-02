# Multinomial Naive Bayes – Phân loại tin nhắn spam

[Cài đặt bằng NumPy](../../code/naive_bayes.py) · [Kiểm thử](../../tests/test_naive_bayes.py)

## 1. Purpose – Mục đích

Dự đoán một tin nhắn là spam (1) hay bình thường (0) dựa trên các từ trong tin.
Theo Chương 2, Multinomial Naive Bayes dùng số đếm từ. Trong bài này,
mỗi từ đóng góp theo trọng số TF-IDF không âm do `SpamPreprocessor` tạo ra.
Đây là cách áp dụng công thức đếm với trọng số phân số. Các xác suất đầu ra
là ước lượng của mô hình, có thể quá tự tin khi nhiều từ thường đi cùng nhau.

Giả định “naive” là khi đã biết lớp, các lần chọn từ độc lập với nhau.
Nhờ vậy, chỉ cần học phân bố từ của từng lớp để chấm điểm một tin mới.

## 2. Input / Output – Dữ liệu và tham số

Gọi N là số tin huấn luyện, M là số tin cần dự đoán, D là số từ trong từ điển và K là số lớp.

| Phương thức | Đầu vào | Đầu ra |
| --- | --- | --- |
| `MultinomialNaiveBayes(alpha=1.0)` | Hệ số làm trơn hữu hạn, lớn hơn 0 | Mô hình chưa huấn luyện |
| `fit(X, y)` | Ma trận N × D hữu hạn, không âm và N nhãn dạng vector một chiều | Trả về chính mô hình đã học |
| `predict(X)` | Ma trận M × D cùng từ điển, thứ tự cột và IDF với tập huấn luyện | M nhãn dự đoán |
| `predict_proba(X)` | Cùng đầu vào với `predict` | Ma trận M × K, mỗi hàng có tổng bằng 1, cột theo `classes_` |

Sau `fit`, `classes_` chứa các nhãn đã sắp xếp, `class_log_prior_` chứa K log xác suất tiên nghiệm
và `feature_log_prob_` chứa K × D log xác suất từ theo lớp. Gọi lại `fit` sẽ học lại từ đầu.

## 3. Success Criteria – Tiêu chí đánh giá

Kiểm tra công thức bằng ví dụ tính tay ở mục 4. Trên dữ liệu nhóm, chỉ học từ
800 tin huấn luyện và đánh giá trên 200 tin kiểm tra. Mốc so sánh là luôn đoán
tin bình thường, đạt 50% accuracy và bỏ sót toàn bộ spam. Mục tiêu là vượt mốc
này và phát hiện spam với ít báo nhầm. Nhóm chưa quy định ngưỡng điểm cụ thể.

| Chỉ số | Công thức | Ý nghĩa |
| --- | --- | --- |
| Accuracy | (TP + TN) / M | Tỷ lệ dự đoán đúng |
| Precision | TP / (TP + FP) | Trong số tin bị chặn, bao nhiêu là spam? |
| Recall | TP / (TP + FN) | Trong số spam thực tế, phát hiện được bao nhiêu? |
| F1 | 2TP / (2TP + FP + FN) | Trung bình điều hòa của precision và recall |

Kết quả chạy với `alpha=1.0` trên [spam_processed.npz](../../data/processed/spam_processed.npz) tại commit `9708c09`:

| Tập đánh giá | TP (đúng spam) | FP (chặn nhầm) | FN (bỏ sót) | TN (đúng tin thường) | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ 200 tin | 100 | 0 | 0 | 100 | 100% | 100% | 100% | 100% |
| 109 tin có vector khác tập huấn luyện | 9 | 0 | 0 | 100 | 100% | 100% | 100% | 100% |

**Giới hạn.** 91 tin kiểm tra có vector TF-IDF trùng hoàn toàn với một dòng huấn luyện.
Hàng thứ hai loại các dòng trùng khi tính điểm, giữ nguyên mô hình. Chỉ còn 9 tin spam
nên chưa đủ cơ sở kết luận mô hình sẽ đạt 100% với tin mới ngoài thực tế.

## 4. Performance Steps – Các bước thực hiện

1. **Tính xác suất lớp.** Với $N_c$ tin thuộc lớp $c$, `fit` tính $P(c)=N_c/N$.
2. **Cộng trọng số theo lớp.** Với từ $j$, tính $T_{cj}=\sum_{i:y_i=c} X_{ij}$.
   Cộng $\alpha$ vào từng ô rồi chuẩn hóa theo hàng để thu được
   $\theta_{cj}=(T_{cj}+\alpha)/(\sum_k T_{ck}+D\alpha)$.
   Khi $\alpha=1$ ta có làm trơn Laplace. Từ chưa gặp trong một lớp vẫn có xác suất dương.
   Tăng $\alpha$ kéo phân bố từ về gần phân bố đều.
3. **Chấm điểm.** Theo Bayes, $P(c\mid x)$ tỉ lệ với $P(c)P(x\mid c)$ vì mẫu số
   $P(x)$ chung cho mọi lớp. Hàm `_log_scores` tính
   $s_c=\log P(c)+\sum_j x_j\log\theta_{cj}$.
   Cộng log giúp tránh nhân nhiều số rất nhỏ. Tin có vector toàn 0 chỉ dùng xác suất lớp.
4. **Ra quyết định.** `predict` chọn lớp có điểm lớn nhất. Nếu hòa, lấy lớp đầu tiên
   trong `classes_`. Hàm `predict_proba` trừ điểm lớn nhất của mỗi hàng trước khi
   lấy hàm mũ, rồi chia cho tổng hàng để chuẩn hóa mà vẫn giữ thứ tự điểm.

### Ví dụ tính tay

Với từ điển theo thứ tự `[free, meeting]`, một tin spam có vector `[2, 0]` và một tin
thường có vector `[0, 1]`. Hai lớp có cùng xác suất 1/2. Sau khi cộng 1 vào mỗi ô,
xác suất từ `free` trong spam là 3/4 và trong tin thường là 1/3.
Với tin mới `[1, 0]`, xác suất spam là $(3/8)/(3/8+1/6)=9/13$.
Mô hình trả về nhãn 1. Đây là phép tính được kiểm tra trong `test_hand_calculation`.

### Chạy từ thư mục gốc với Python và NumPy

```bash
python code/naive_bayes.py
python -m unittest discover -s tests -v
```

Để dùng trong `code/training.py` sau khi nạp dữ liệu, nhóm có thể gọi trực tiếp

```python
from naive_bayes import MultinomialNaiveBayes

model = MultinomialNaiveBayes(alpha=1.0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```
