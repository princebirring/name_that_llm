"""TF-IDF cosine similarity of arbitrary texts to a fixed reference set.

Features are hashed (no vocabulary to hold in RAM) and idf is estimated on the
reference set only, so the measure never depends on pool content. Two blocks are
used, word 1-2 grams and char 3-5 grams. Each block is sublinear-tf, idf weighted
and L2 normalised; the reported similarity is the mean of the two block cosines.
Hash collisions can only raise a similarity, so the leak filter errs safe.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer

WORD_FEATURES = 2 ** 21
CHAR_FEATURES = 2 ** 22


def _vectorizers():
    word = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=WORD_FEATURES,
                             alternate_sign=False, norm=None, lowercase=True, dtype=np.float32)
    char = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=CHAR_FEATURES,
                             alternate_sign=False, norm=None, lowercase=True, dtype=np.float32)
    return word, char


def _weigh(X: sp.csr_matrix, idf: np.ndarray) -> sp.csr_matrix:
    X = X.tocsr()
    X.data = np.log1p(X.data).astype(np.float32)
    X = X.multiply(idf[None, :]).tocsr()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags((1.0 / norms).astype(np.float32)) @ X


class RefIndex:
    """Reference corpus (train passages or train prompts) in TF-IDF space."""

    def __init__(self, texts: list[str]):
        self.n = len(texts)
        wv, cv = _vectorizers()
        raw = [wv.transform(texts), cv.transform(texts)]
        self.idf = []
        for X in raw:
            df = np.bincount(X.tocsr().indices, minlength=X.shape[1]).astype(np.float64)
            self.idf.append((np.log((1 + self.n) / (1 + df)) + 1).astype(np.float32))
        self.refT = [_weigh(X, i).T.tocsc() for X, i in zip(raw, self.idf)]

    def sims(self, texts: list[str]) -> np.ndarray:
        """Dense (len(texts) x n_ref) float32 mean cosine."""
        wv, cv = _vectorizers()
        out = None
        for vec, idf, refT in zip((wv, cv), self.idf, self.refT):
            S = (_weigh(vec.transform(texts), idf) @ refT).toarray()
            out = S if out is None else out + S
        return (out * 0.5).astype(np.float32)


def _chunk_job(index: RefIndex, texts: list[str], groups: np.ndarray | None, k: int):
    S = index.sims(texts)
    mx = S.max(axis=1)
    arg = S.argmax(axis=1)
    per_group = None
    if groups is not None:
        per_group = np.stack([S[:, groups == g].max(axis=1) for g in range(k)], axis=1)
    return mx, arg, per_group


def max_sims(index: RefIndex, texts: list[str], groups: np.ndarray | None = None,
             chunk: int = 2000, n_jobs: int = 4):
    """Max cosine of each text to the reference set, plus argmax and optional
    per-group (e.g. fold) maxima. `groups[j]` is the group of reference item j."""
    k = int(groups.max()) + 1 if groups is not None else 0
    jobs = (delayed(_chunk_job)(index, texts[i:i + chunk], groups, k)
            for i in range(0, len(texts), chunk))
    res = Parallel(n_jobs=n_jobs, backend="loky", batch_size=1)(jobs)
    mx = np.concatenate([r[0] for r in res]) if res else np.zeros(0, np.float32)
    arg = np.concatenate([r[1] for r in res]) if res else np.zeros(0, np.int64)
    pg = np.concatenate([r[2] for r in res]) if groups is not None and res else None
    return mx, arg, pg
