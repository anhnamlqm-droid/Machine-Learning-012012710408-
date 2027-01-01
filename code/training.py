from pathlib import Path
import sys
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from SVM_classifier import LinearSVM
from preprocessing import SpamPreprocessor


def main() -> None:
    npz_path = REPO_ROOT / "data" / "processed" / "spam_processed.npz"
    if not npz_path.exists():
        prep = SpamPreprocessor(max_features=500)
        prep.run(REPO_ROOT / "data" / "spam_dataset.csv", npz_path)

    dataset = np.load(npz_path, allow_pickle=True)
    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_test, y_test = dataset["X_test"], dataset["y_test"]

    # 1. Khởi tạo đối tượng LinearSVM với các siêu tham số học tập (learning rate, regularization, số vòng lặp)
    model = LinearSVM(lr=0.01, c_reg=1.0, n_iters=200)

    # 2. Huấn luyện (nội bộ tự gọi _encode_labels rồi tối ưu w, b)
    model.fit(X_train, y_train)

    # 3. Dự đoán (nội bộ tính điểm X @ w + b rồi gọi _decode_labels)
    y_pred = model.predict(X_test)

    accuracy = float(np.mean(y_pred == y_test))
    print(f"Test Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()