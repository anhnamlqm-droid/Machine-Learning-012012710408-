import numpy as np


def _as_matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D feature matrix.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")
    return X


def _as_labels(y, n_samples=None):
    y = np.asarray(y, dtype=float)
    if y.ndim not in (1, 2) or (y.ndim == 2 and y.shape[1] != 1):
        raise ValueError("y must be a vector or a single-column matrix.")
    y = y.reshape(-1, 1)
    if y.size == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain binary labels (0 or 1).")
    if n_samples is not None and len(y) != n_samples:
        raise ValueError("X and y must contain the same number of samples.")
    return y


class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = _as_matrix(X)
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_ = np.where(self.scale_ == 0, 1.0, self.scale_)
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise ValueError("The scaler must be fitted first.")
        X = _as_matrix(X)
        if X.shape[1] != self.mean_.size:
            raise ValueError("The number of features does not match.")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.05, n_iters=1000, tol=1e-4):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")
        if not isinstance(n_iters, (int, np.integer)) or n_iters < 1:
            raise ValueError("n_iters must be a positive integer.")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be non-negative and finite.")
        self.learning_rate = learning_rate
        self.num_iterations = n_iters
        self.tol = tol
        self.weights = None
        self.bias = None
        self.losses = []
        self.n_iter_ = 0

    @staticmethod
    def sigmoid(z):
        z = np.asarray(z, dtype=float)
        return np.exp(-np.logaddexp(0, -z))

    @staticmethod
    def compute_loss(y_true, y_pred):
        y_true = _as_labels(y_true)
        y_pred = np.asarray(y_pred, dtype=float).reshape(-1, 1)
        if (y_true.shape != y_pred.shape
                or not np.isfinite(y_pred).all()
                or np.any((y_pred < 0) | (y_pred > 1))):
            raise ValueError("Predicted probabilities must match the labels.")
        p = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return float(-np.mean(y_true * np.log(p)
                              + (1 - y_true) * np.log1p(-p)))

    @staticmethod
    def _loss_from_logits(y, z):
        return float(np.mean(np.logaddexp(0, np.where(y == 1, -z, z))))

    def _compute_gradients(self, X, y, z):
        error = self.sigmoid(z) - y
        dw = (X.T @ error) / X.shape[0]
        db = float(np.mean(error))
        return dw, db

    def fit(self, X, y):
        X = _as_matrix(X)
        y = _as_labels(y, X.shape[0])
        self.weights = np.zeros((X.shape[1], 1))
        self.bias = 0.0
        self.n_iter_ = 0

        z = X @ self.weights + self.bias
        self.losses = [self._loss_from_logits(y, z)]

        for _ in range(self.num_iterations):
            dw, db = self._compute_gradients(X, y, z)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            z = X @ self.weights + self.bias
            if not np.isfinite(z).all():
                self.weights = None
                self.bias = None
                raise FloatingPointError("Training diverged. Try scaling X or reducing learning_rate.")

            loss = self._loss_from_logits(y, z)
            self.losses.append(loss)
            self.n_iter_ += 1

            if abs(self.losses[-2] - loss) < self.tol:
                break

        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise ValueError("The model must be fitted first.")
        X = _as_matrix(X)
        if X.shape[1] != self.weights.shape[0]:
            raise ValueError("The number of features does not match.")
        return self.sigmoid(X @ self.weights + self.bias)

    def predict_classes(self, X, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1].")
        return (self.predict_proba(X) >= threshold).astype(int)

    def predict(self, X, threshold=0.5):
        return self.predict_classes(X, threshold)


def gradient_checking(model, X, y, eps=1e-7):
    X = _as_matrix(X)
    y = _as_labels(y, X.shape[0])
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite.")
    n = X.shape[1]
    rng = np.random.default_rng(42)
    params = np.concatenate([rng.normal(0, 0.1, n), [0.05]])

    def loss(theta):
        w = theta[:-1].reshape(-1, 1)
        b = theta[-1]
        return model._loss_from_logits(y, X @ w + b)

    z = X @ params[:-1].reshape(-1, 1) + params[-1]
    dw, db = model._compute_gradients(X, y, z)
    analytic = np.concatenate([dw.ravel(), [db]])
    numeric = np.zeros_like(params)

    for j in range(n + 1):
        plus = params.copy()
        minus = params.copy()
        plus[j] += eps
        minus[j] -= eps
        numeric[j] = (loss(plus) - loss(minus)) / (2 * eps)

    denominator = np.linalg.norm(analytic) + np.linalg.norm(numeric)
    return float(np.linalg.norm(analytic - numeric)
                 / max(denominator, np.finfo(float).eps))


def evaluate_metrics_scratch(y_true, y_pred):
    y_true = _as_labels(y_true).ravel()
    y_pred = _as_labels(y_pred, len(y_true)).ravel()

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1_score = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

    return accuracy, precision, recall, f1_score
