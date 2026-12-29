import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score


def blend_predictions(
    oof_logreg: np.ndarray,
    oof_bert: np.ndarray,
    test_logreg: np.ndarray,
    test_bert: np.ndarray,
    y: np.ndarray,
    w_bert: float = 0.5,
):
    w_logreg = 1.0 - w_bert
    oof_blend = w_logreg * oof_logreg + w_bert * oof_bert
    test_blend = w_logreg * test_logreg + w_bert * test_bert

    blend_cv = balanced_accuracy_score(y, oof_blend.argmax(axis=1))
    print(f"Weighted Ensemble (w_bert={w_bert:.2f}) 5-Fold OOF Balanced Accuracy: {blend_cv:.5f}")
    return oof_blend, test_blend


def save_submission(
    test_df: pd.DataFrame,
    test_probs: np.ndarray,
    id2label: dict,
    output_path: str = "submission.parquet",
) -> pd.DataFrame:
    sub = pd.DataFrame({
        "id": test_df["id"],
        "model": [id2label[i] for i in test_probs.argmax(axis=1)],
    })
    sub.to_parquet(output_path, index=False)
    print(f"Saved {output_path}: {sub.shape}")
    return sub
