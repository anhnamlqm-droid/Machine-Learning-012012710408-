import numpy as np


class LinearSVM:
    

    def __init__(
        self,
        learning_rate: float = 0.001,
        c_reg: float = 1.0,
        n_iters: int = 1000,
        batch_size: int | None = None,
        random_state: int | None = 42,
    ) -> None:
        self.learning_rate = learning_rate
        self.c_reg = c_reg
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.random_state = random_state

        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.classes_: np.ndarray | None = None
        self.loss_history_: list[float] = []

    def _encode_labels(self, y: np.ndarray) -> np.ndarray:
        classes = np.unique(y)
        if classes.size != 2:
            raise ValueError("LinearSVM bản cơ bản chỉ hỗ trợ phân lớp nhị phân (2 lớp).")
        self.classes_ = classes
        return np.where(y == classes[0], -1.0, 1.0)

    def _decode_labels(self, signed_preds: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        return np.where(signed_preds <= 0, self.classes_[0], self.classes_[1])

    def _hinge_loss(self, X: np.ndarray, y_signed: np.ndarray) -> float:
        assert self.w is not None
        margins = y_signed * (X @ self.w + self.b)
        hinge = np.maximum(0.0, 1.0 - margins)
        reg_term = 0.5 * np.dot(self.w, self.w)
        return float(reg_term + self.c_reg * np.mean(hinge))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVM":
        X = np.asarray(X, dtype=np.float64)
        y_signed = self._encode_labels(np.asarray(y))

        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.loss_history_.clear()

        for _ in range(self.n_iters):
            if self.batch_size is None or self.batch_size >= n_samples:
                X_batch, y_batch = X, y_signed
            else:
                idx = rng.choice(n_samples, size=self.batch_size, replace=False)
                X_batch, y_batch = X[idx], y_signed[idx]

            margins = y_batch * (X_batch @ self.w + self.b)
            violated = margins < 1.0  # Các điểm nằm trong lề hoặc sai phía

            # Gradient của 0.5 * ||w||^2 là w; phần vi phạm đóng góp -c_reg * y_i * x_i
            grad_w = self.w.copy()
            if np.any(violated):
                grad_w -= self.c_reg * (X_batch[violated].T @ y_batch[violated]) / len(y_batch)
                grad_b = -self.c_reg * np.mean(y_batch[violated])
            else:
                grad_b = 0.0

            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b

            self.loss_history_.append(self._hinge_loss(X, y_signed))

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Cần gọi fit() trước khi suy luận.")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return self._decode_labels(scores)