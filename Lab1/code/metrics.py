import numpy as np


class classifier_metrics:
    """Bộ phương thức đánh giá phân loại nhị phân có thể gọi độc lập từng metric."""

    def __init__(self, pos_label: int = 1) -> None:
        self.pos_label = pos_label

    def _validate_inputs(self, y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
        y_true_arr = np.asarray(y_true).ravel()
        y_pred_arr = np.asarray(y_pred).ravel()
        if y_true_arr.shape != y_pred_arr.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true_arr.shape} != y_pred {y_pred_arr.shape}"
            )
        return y_true_arr, y_pred_arr

    def confusion_counts(self, y_true, y_pred) -> tuple[int, int, int, int]:
        y_true_arr, y_pred_arr = self._validate_inputs(y_true, y_pred)

        tp = int(np.sum((y_true_arr == self.pos_label) & (y_pred_arr == self.pos_label)))
        tn = int(np.sum((y_true_arr != self.pos_label) & (y_pred_arr != self.pos_label)))
        fp = int(np.sum((y_true_arr != self.pos_label) & (y_pred_arr == self.pos_label)))
        fn = int(np.sum((y_true_arr == self.pos_label) & (y_pred_arr != self.pos_label)))
        return tp, tn, fp, fn

    def accuracy_score(self, y_true, y_pred) -> float:
        tp, tn, fp, fn = self.confusion_counts(y_true, y_pred)
        total = tp + tn + fp + fn
        return float((tp + tn) / total) if total > 0 else 0.0

    def precision_score(self, y_true, y_pred) -> float:
        tp, _, fp, _ = self.confusion_counts(y_true, y_pred)
        denom = tp + fp
        return float(tp / denom) if denom > 0 else 0.0

    def recall_score(self, y_true, y_pred) -> float:
        tp, _, _, fn = self.confusion_counts(y_true, y_pred)
        denom = tp + fn
        return float(tp / denom) if denom > 0 else 0.0

    def f1_score(self, y_true, y_pred) -> float:
        tp, _, fp, fn = self.confusion_counts(y_true, y_pred)
        denom = 2 * tp + fp + fn
        return float((2 * tp) / denom) if denom > 0 else 0.0

    def evaluate(self, y_true, y_pred) -> dict[str, float | int]:
        tp, tn, fp, fn = self.confusion_counts(y_true, y_pred)
        return {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": self.accuracy_score(y_true, y_pred),
            "precision": self.precision_score(y_true, y_pred),
            "recall": self.recall_score(y_true, y_pred),
            "f1_score": self.f1_score(y_true, y_pred),
        }