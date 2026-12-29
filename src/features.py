import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


def get_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    s = df["text"]
    return pd.DataFrame({
        "char_len": s.str.len(),
        "log_char_len": np.log1p(s.str.len()),
        "word_count": s.str.split().str.len(),
        "newline_count": s.str.count("\n"),
        "bullet_count": s.str.count(r"(?m)^\s*[-*•]\s"),
        "header_count": s.str.count(r"(?m)^#{1,4}\s"),
        "bold_count": s.str.count(r"\*\*"),
        "emdash_count": s.str.count("—"),
    })


def build_fold_tfidf_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
):
    scaler = StandardScaler()
    X_tr_meta = csr_matrix(scaler.fit_transform(train_meta.iloc[tr_idx]))
    X_va_meta = csr_matrix(scaler.transform(train_meta.iloc[va_idx]))
    X_te_meta = csr_matrix(scaler.transform(test_meta))

    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=35000,
        lowercase=False,
        stop_words=None,
        token_pattern=r"(?u)\b\w+\b|[^\w\s]",
        sublinear_tf=True,
    )
    X_tr_word = word_vec.fit_transform(train_texts.iloc[tr_idx])
    X_va_word = word_vec.transform(train_texts.iloc[va_idx])
    X_te_word = word_vec.transform(test_texts)

    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        lowercase=False,
        sublinear_tf=True,
    )
    X_tr_char = char_vec.fit_transform(train_texts.iloc[tr_idx])
    X_va_char = char_vec.transform(train_texts.iloc[va_idx])
    X_te_char = char_vec.transform(test_texts)

    X_tr = hstack([X_tr_word, X_tr_char, X_tr_meta]).tocsr()
    X_va = hstack([X_va_word, X_va_char, X_va_meta]).tocsr()
    X_te = hstack([X_te_word, X_te_char, X_te_meta]).tocsr()

    return X_tr, X_va, X_te
