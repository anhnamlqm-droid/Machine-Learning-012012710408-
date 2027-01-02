import numpy as np


class LinearSVM:
    def __init__(self, lr=0.001, c_reg=1.0, n_iters=1000, class_weight=None, random_state=42):
        self.lr = lr
        self.c_reg = c_reg
        self.n_iters = n_iters
        self.class_weight = class_weight  # None | "balanced" | dict {label: weight}
        self.random_state = random_state
        self.w = None
        self.b = 0.0
        self.classes = None

    def _encode_labels(self, y):
        y_arr = np.asarray(y)
        self.classes = np.unique(y_arr)
        if len(self.classes) != 2:
            raise ValueError(f"LinearSVM requires binary labels, got {self.classes}")
        return np.where(y_arr == self.classes[0], -1.0, 1.0)

    def _decode_labels(self, scores):
        return np.where(scores <= 0.0, self.classes[0], self.classes[1])

    def _compute_sample_weights(self, y_orig):
        n_samples = len(y_orig)
        weights = np.ones(n_samples, dtype=np.float64)
        if self.class_weight == "balanced":
            n_classes = len(self.classes)
            for cls in self.classes:
                cnt = np.sum(y_orig == cls)
                if cnt > 0:
                    weights[y_orig == cls] = n_samples / (n_classes * cnt)
        elif isinstance(self.class_weight, dict):
            for cls, w_val in self.class_weight.items():
                weights[y_orig == cls] = float(w_val)
        return weights

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y_orig = np.asarray(y)
        y_signed = self._encode_labels(y_orig)
        sample_weights = self._compute_sample_weights(y_orig)

        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        if len(y_orig) != n_samples:
            raise ValueError("X and y must have the same number of samples.")

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0

        for _ in range(self.n_iters):
            order = rng.permutation(n_samples)
            for idx in order:
                x_i = X[idx]
                y_i = y_signed[idx]
                c_i = self.c_reg * sample_weights[idx]
                margin = y_i * (x_i @ self.w + self.b)

                if margin >= 1.0:
                    self.w -= self.lr * self.w
                else:
                    self.w -= self.lr * (self.w - c_i * y_i * x_i)
                    self.b += self.lr * (c_i * y_i)

        return self

    def predict(self, X):
        if self.w is None or self.classes is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X = np.asarray(X, dtype=np.float64)
        scores = X @ self.w + self.b
        return self._decode_labels(scores)