"""Multinomial Naive Bayes cho văn bản, cài đặt bằng NumPy."""

from pathlib import Path

import numpy as np


class MultinomialNaiveBayes:
    """Học từ số đếm từ hoặc trọng số TF-IDF không âm."""

    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha phải hữu hạn và lớn hơn 0.")
        self.classes_ = None

    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("X phải là ma trận 2 chiều có ít nhất một cột.")
        if not np.isfinite(X).all() or np.any(X < 0):
            raise ValueError("X chỉ được chứa giá trị hữu hạn, không âm.")
        return X

    def fit(self, X, y):
        """Ước lượng xác suất lớp và phân bố từ trong từng lớp."""
        X = self._check_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or len(y) == 0:
            raise ValueError("Cần ít nhất một mẫu và đúng một nhãn cho mỗi dòng X.")
        if y.dtype.kind in "fc" and not np.isfinite(y).all():
            raise ValueError("Nhãn số phải hữu hạn.")

        classes, counts = np.unique(y, return_counts=True)
        # Prior dựa trên số văn bản, còn likelihood dựa trên tổng trọng số từ.
        totals = np.array([X[y == label].sum(axis=0) for label in classes])
        smoothed = totals + self.alpha
        self.class_log_prior_ = np.log(counts / len(y))
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        self.classes_ = classes
        return self

    def _log_scores(self, X):
        if self.classes_ is None:
            raise RuntimeError("Cần gọi fit trước khi dự đoán.")
        X = self._check_X(X)
        if X.shape[1] != self.feature_log_prob_.shape[1]:
            raise ValueError("Số đặc trưng phải khớp với tập huấn luyện.")
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict(self, X):
        """Trả về nhãn gốc có điểm cao nhất cho từng mẫu."""
        return self.classes_[self._log_scores(X).argmax(axis=1)]

    def predict_proba(self, X):
        """Trả về xác suất theo thứ tự cột classes_."""
        scores = self._log_scores(X)
        # Trừ điểm lớn nhất để tránh mọi số mũ cùng bị làm tròn về 0.
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)


def main():
    """Đánh giá riêng trên tập kiểm tra có sẵn của nhóm."""
    path = Path(__file__).resolve().parents[1] / "data/processed/spam_processed.npz"
    with np.load(path) as data:
        model = MultinomialNaiveBayes().fit(data["X_train"], data["y_train"])
        X_test = data["X_test"]
        pred = model.predict(X_test)
        # Kiểm tra trùng vector mà không thay đổi cách chia dữ liệu của nhóm.
        train_rows = {row.tobytes() for row in data["X_train"]}
        unseen = np.array([row.tobytes() not in train_rows for row in X_test])
        actual = data["y_test"]

    print("Toàn bộ tập kiểm tra")
    report(actual, pred)
    if unseen.any():
        print("Các mẫu có vector TF-IDF chưa xuất hiện trong tập huấn luyện")
        report(actual[unseen], pred[unseen])


def report(actual, pred):
    """Tính các chỉ số nhị phân với spam là lớp dương."""
    tp = np.sum((actual == 1) & (pred == 1))
    fp = np.sum((actual == 0) & (pred == 1))
    fn = np.sum((actual == 1) & (pred == 0))
    tn = np.sum((actual == 0) & (pred == 0))
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Accuracy:  {np.mean(pred == actual):.2%}")
    print(f"Precision: {tp / max(tp + fp, 1):.2%}")
    print(f"Recall:    {tp / max(tp + fn, 1):.2%}")
    print(f"F1:        {2 * tp / max(2 * tp + fp + fn, 1):.2%}")


if __name__ == "__main__":
    main()
