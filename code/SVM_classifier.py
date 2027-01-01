import numpy as np


class LinearSVM:
    def __init__(self, lr=0.001, c_reg=1.0, n_iters=1000):
        self.lr = lr              # Bước nhảy mỗi lần cập nhật
        self.c_reg = c_reg        # Hệ số phạt lỗi (độ chặt/lỏng của lề margin)
        self.n_iters = n_iters    # Số vòng lặp huấn luyện
        self.w = None             # Vector trọng số (học được)
        self.b = 0.0              # Bias (học được)
        self.classes = None       # Lưu 2 nhãn gốc để đổi ngược lại

# xử lí tham số nhãn đầu vào để phù hợp với SVM nhị phân
    def _encode_labels(self, y):
        # Đưa nhãn bất kỳ (vd: 0, 1) về -1 và +1
        self.classes = np.unique(y)
        return np.where(y == self.classes[0], -1.0, 1.0)
# trả về tham số nhãn đã được mã hóa 
    def _decode_labels(self, scores):
        return np.where(scores <= 0, self.classes[0], self.classes[1])
# nhận vào dữ liệu để huấn luyện là số lượng mẫu và nhãn của tập dữ liệu thông qua X.shape
# đưa tham số W và b để tính trong quá trình huấn luyện và cập nhật trọng số dựa trên gradient của hàm mất mát

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y_signed = self._encode_labels(y)

        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0
# output của vòng lặp là tham số w và b tối ưu để phân loại dữ liệu đầu vào X dựa trên nhãn y
        for _ in range(self.n_iters):
            for x_i, y_i in zip(X, y_signed):
                margin = y_i * (x_i @ self.w + self.b)
                
                # An toàn: chỉ co nhẹ w để mở lề
                if margin >= 1.0:
                    self.w -= self.lr * self.w
                else:
                    # Vi phạm lề: co w + kéo w, b về đúng phía
                    self.w -= self.lr * (self.w - self.c_reg * y_i * x_i)
                    self.b += self.lr * (self.c_reg * y_i)

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        scores = X @ self.w + self.b
        return self._decode_labels(scores)