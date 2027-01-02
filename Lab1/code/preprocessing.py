from pathlib import Path
import re 
import numpy as np
import pandas as pd

DEFAULT_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "you", "your", "our", "us", "this", "they", "we", "can",
}


class SpamPreprocessor:
    """Tiền xử lý dữ liệu spam: EDA -> clean -> split -> TF-IDF -> xuất .npz."""

# các tham số : tên cột văn bản, tên cột nhãn, số lượng đặc trưng tối đa, tỷ lệ dữ liệu kiểm tra, hạt giống ngẫu nhiên, tập stop words
# 
# 
# 
# 
# 
# 
    def __init__(
        self,
        text_col: str = "message_content",
        label_col: str = "is_spam",
        max_features: int = 500,
        test_size: float = 0.2,
        random_state: int = 42,
        stop_words: set[str] | None = None,
    ) -> None:
        self.text_col = text_col
        self.label_col = label_col
        self.max_features = max_features
        self.test_size = test_size
        self.random_state = random_state
        self.stop_words = stop_words if stop_words is not None else DEFAULT_STOP_WORDS
        self.vocab: list[str] = []
        self.vocab_index: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def load_and_eda(self, csv_path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(Path(csv_path))

        print("=== EDA SUMMARY ===")
        print(f"Rows, Cols : {df.shape}")
        print(f"Columns    : {list(df.columns)}")
        print("Dtypes:\n", df.dtypes)
        print("Missing:\n", df.isna().sum())
        print("Duplicates (full row):", int(df.duplicated().sum()))
        if self.label_col in df.columns:
            print("Labels (before dedup):\n", df[self.label_col].value_counts())

        df = df.dropna(subset=[self.text_col, self.label_col]).copy()
        df[self.text_col] = df[self.text_col].astype(str)
        df[self.label_col] = df[self.label_col].astype(int)

        # Lọc trùng lặp: chỉ giữ lại 1 bản đầu tiên
        before_len = len(df)
        df = df.drop_duplicates(subset=[self.text_col], keep="first").reset_index(drop=True)
        print(f"Dropped duplicates: {before_len - len(df)} | Remaining rows: {len(df)}")

        if self.label_col in df.columns:
            print("Labels (after dedup):\n", df[self.label_col].value_counts())
        return df
    
    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"<[^>]+>", " ", text)        # 1. Xóa HTML tags
        text = re.sub(r"[^a-z0-9\s]", " ", text)     # 2. Xóa dấu câu / ký tự đặc biệt
        tokens = [
            tok for tok in text.split()
            if tok not in self.stop_words and len(tok) > 1
        ]                                            # 3. Xóa stop words
        return " ".join(tokens)

    def stratified_split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(self.random_state)
        train_idx, test_idx = [], []

        for cls in sorted(df[self.label_col].unique()):
            cls_idx = df.index[df[self.label_col] == cls].to_numpy()
            perm = rng.permutation(cls_idx)
            n_test = int(len(perm) * self.test_size)
            test_idx.extend(perm[:n_test])
            train_idx.extend(perm[n_test:])
        train_df = df.loc[train_idx].reset_index(drop=True)
        test_df = df.loc[test_idx].reset_index(drop=True)
        return train_df, test_df


    def _fit_tfidf(self, texts: list[str]) -> np.ndarray:
        doc_freq: dict[str, int] = {}
        for txt in texts:
            for tok in set(txt.split()):
                doc_freq[tok] = doc_freq.get(tok, 0) + 1


        ranked = sorted(doc_freq.items(), key=lambda x: x[1], reverse=True)
        self.vocab = [term for term, _ in ranked[: self.max_features]]
        self.vocab_index = {term: i for i, term in enumerate(self.vocab)}

        n_docs = len(texts)
        df_vec = np.array([doc_freq[t] for t in self.vocab], dtype=np.float64)
        self.idf = np.log((1.0 + n_docs) / (1.0 + df_vec)) + 1.0
        return self._transform_tfidf(texts)

    def _transform_tfidf(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for i, txt in enumerate(texts):
            toks = txt.split()
            if not toks:
                continue
            for tok in toks:
                j = self.vocab_index.get(tok)
                if j is not None:
                    mat[i, j] += 1.0
            mat[i] /= len(toks)
        assert self.idf is not None
        return mat * self.idf

    def run(
        self,
        csv_path: str | Path,
        output_npz: str | Path = "data/processed/spam_processed.npz",
    ) -> Path:
        df = self.load_and_eda(csv_path)
        df["cleaned_text"] = df[self.text_col].map(self.clean_text)

        train_df, test_df = self.stratified_split(df)

        X_train = self._fit_tfidf(train_df["cleaned_text"].tolist())
        X_test = self._transform_tfidf(test_df["cleaned_text"].tolist())
        y_train = train_df[self.label_col].to_numpy(dtype=np.int64)
        y_test = test_df[self.label_col].to_numpy(dtype=np.int64)

        out_path = Path(output_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            vocab=np.array(self.vocab),
        )
        print(f"Saved: {out_path} | X_train={X_train.shape}, X_test={X_test.shape}")
        return out_path




if __name__ == "__main__":
    code_dir = Path(__file__).resolve().parent
    lab1_root = code_dir.parent

    csv_path = lab1_root / "data" / "spam_dataset.csv"
    out_npz = lab1_root / "data" / "processed" / "spam_processed.npz"

    prep = SpamPreprocessor(max_features=500)
    prep.run(csv_path, out_npz)
