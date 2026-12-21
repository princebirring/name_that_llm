import glob, os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Verify mount layout (logged so path problems are visible)
for p in glob.glob("/kaggle/input/**", recursive=True)[:50]:
    print(p)

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found under /kaggle/input"
    return hits[0]

train = pd.read_csv(find("train.csv"))
test = pd.read_csv(find("test.csv"))
print("train", train.shape, "test", test.shape, "test path", find("test.csv"))

clf = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300000),
    LogisticRegression(C=10, max_iter=1000),
)
clf.fit(train["text"], train["model"])
sub = pd.DataFrame({"id": test["id"], "model": clf.predict(test["text"])})
assert sub["id"].is_unique and not sub.isnull().any().any()
assert set(sub["model"]) <= set(train["model"].unique())
sub.to_parquet("/kaggle/working/submission.parquet", index=False)
print(sub.head(), len(sub))
