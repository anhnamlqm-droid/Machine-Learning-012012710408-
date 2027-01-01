SVM (Classification)
 1. PURPOSE (Mục đích)
    ─ Siêu phẳng tối ưu (Optimal Hyperplane: wᵀx + b = 0)
    ─ Lề rộng nhất (Maximum Margin: 2 / ||w||)
    ─ Dựa vào điểm biên (Support Vectors)
    ─ Mở rộng phi tuyến (Kernel Trick: nâng chiều ngầm)

 2. INPUT / OUTPUT
    ─ Training Phase (fit)
    ─ Input: Ma trận đặc trưng X (N×d) • Nhãn y {-1, +1} • Siêu tham số (C, learning_rate,      n_iters, kernel)
    ─ Output: Vector trọng số w (1D) • Bias b (scalar) • [Hoặc Support Vectors + hệ số α_i nếu dùng Kernel]
    ─ Inference Phase (predict)
    ─ Input: Điểm mới x_new (đã chuẩn hóa cùng thang đo(w/b) lúc train)
    ─ Output: Nhãn dự đoán ŷ = sign(wᵀx_new + b) . từ tham số w và b tối ưu ở hàm fit để tính ra mẫu mới (wᵀx_new + b) và lấy phần âm hoặc dương để phân loại
 3. PERFORMANCE STEPS (Luồng thuật toán)
    ─ 1. Chuẩn bị & Chuẩn hóa (label_endcoder chuyển nhãn y về dạng{-1, +1})
    ─ 2. Khởi tạo tham số (w = 0 và b = 0)
    ─ 3. Vòng lặp tối ưu (n_iters lượt × N mẫu)
    ─ Đo lề: margin_i = y_i * (wᵀx_i + b)
    ─ Nếu margin_i ≥ 1 (An toàn) → Co nhẹ w để nới lề
    ─ Nếu margin_i < 1 (Vi phạm) → Co w + Kéo biên theo C * y_i * x_i và b
        Dự đoán (Chấm điểm x_new → Lấy dấu ra nhãn)
 4.success criterial(tiêu chí đánh giá mức độ thành công):
   accuracy_score(tỷ lệ chính xác của việc dự đoán): 
   precision_score():
   
 
 
 *. KEYWORDS CỐT LÕI (Dùng khi đọc/viết code)
    ─ w (pháp tuyến, độ nghiêng, |w_j| = tầm quan trọng)
    ─ b (độ lệch nền, tịnh tiến song song)
    ─ C (phạt lỗi: lớn = chặt/dễ nhiễu, nhỏ = lề rộng)
    ─ learning_rate (bước nhảy mỗi lần cập nhật)

workflow trong class SVM_classifier
nhận ma trận đặc trưng và vector nhãn -> từ đặc trưng và số lượng các mẫu để tối ưu đường thẳng phù hợp với các đặc trưng và mẫu của tập train -> 
-label encoder: xử lí nhãn đầu vào về dạng [-1;1].
-label decoder: xử lí [-1,1] trả về dữ liệu nhãn gốc.
-fit: hàm này nhận vào tham số các đặc trưng và n mẫu, lặp để tìm ra tham số tối ưu trong công thức đường thẳng hyperplane (wᵀx + b = 0). 
    +kiểm tra hyperplane có phù hợp chưa thông qua công thức: 
-predict: nhận đặc trưng vào để quyết định dữ liệu tính ra từ tham số w và b sau hàm fit là âm hay dương để phân loại nhãn.