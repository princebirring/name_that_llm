"""Build kaggle_refit_submit/ntl_refit_submit.ipynb: the G0 fork with the PB115 head swapped
for the PRI-13 refit head, plus an option flag to drop the Kimi stage.

    python tools/build_refit_submit_notebook.py [--out PATH]

Same approach as the PR #12 runtime patch: every edit is an exact-anchor replacement on the
fork's own text and aborts if an anchor is missing or ambiguous, so the result differs from
`kaggle_fork/ntl_fork_who_wrote_it.ipynb` only where listed below.

  cell 1   flags: DROP_KIMI (new), USE_REFIT_HEAD (new), REFIT_HEAD_DIR (new); `USE_KIMI = not DROP_KIMI`
  new cell after cell 1: writes refit_head_rt.py, fail-fast dataset check (before any GPU work)
  cell 30  v1_stage.py: `predict_pb115` becomes `_predict_pb115_shipped`; a wrapper of the same name
           picks the shipped head (NTL_REFIT_HEAD != 1) or the refit head
  cell 41  copies refit_head_rt.py next to v1_stage.py; passes NTL_REFIT_HEAD / NTL_REFIT_HEAD_DIR
           to the V1 subprocess environment
"""
import argparse
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fork_modules as fm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle_refit_submit" / "ntl_refit_submit.ipynb"
RT = ROOT / "refit_submit" / "refit_head_rt.py"

FLAGS_OLD = "USE_KIMI = True\n"
FLAGS_NEW = '''DROP_KIMI = False          # True skips the Kimi vote stage (3,603 s of the 20,161 s profile); see docs/KIMI_DROP.md
USE_REFIT_HEAD = True      # False = the shipped PB115 head, i.e. the G0 notebook
REFIT_HEAD_DIR = ""        # "" = search /kaggle/input for refit_head_meta.json (dataset pbirring/ntl-refit-head)
USE_KIMI = not DROP_KIMI
'''

PREDICT_OLD = "def predict_pb115(X_tr, y, X_te, classes):\n"
PREDICT_NEW = "def _predict_pb115_shipped(X_tr, y, X_te, classes):\n"
WRAPPER_ANCHOR = "\n\ndef fit_and_predict_pb115("
WRAPPER = '''

def predict_pb115(X_tr, y, X_te, classes):
    """Shipped PB115 head, or (NTL_REFIT_HEAD=1) the same head fitted on train + PRI-13 pool rows."""
    import os

    if os.environ.get("NTL_REFIT_HEAD") != "1":
        return _predict_pb115_shipped(X_tr, y, X_te, classes)
    import refit_head_rt

    return refit_head_rt.predict_with_fallback(X_tr, y, X_te, classes, _predict_pb115_shipped)
'''

COPY_OLD = '        "kimi_plan.py",\n        "ll_model.json",\n    ]:\n'
COPY_NEW = '        "kimi_plan.py",\n        "ll_model.json",\n        "refit_head_rt.py",\n    ]:\n'
ENV_OLD = '        NTL_KIMI="1" if USE_KIMI else "0",\n'
ENV_NEW = ENV_OLD + ('        NTL_REFIT_HEAD="1" if USE_REFIT_HEAD else "0",\n'
                     '        NTL_REFIT_HEAD_DIR=REFIT_HEAD_DIR,\n')

PREFLIGHT = '''# Refit head (PRI-13): runtime module and a fail-fast dataset check, before any model is loaded.
import sys
from pathlib import Path

Path("refit_head_rt.py").write_text(%(rt)s)
sys.path.insert(0, str(Path.cwd()))
import refit_head_rt

if USE_REFIT_HEAD:
    _train_ids = pd.read_csv(Path(DATA) / "train.csv", usecols=["id"], dtype={"id": str}).id.tolist()
    REFIT_HEAD_INFO = refit_head_rt.preflight(VALID_LABELS, _train_ids, EXPECTED_IDS, REFIT_HEAD_DIR)
    REFIT_HEAD_DIR = REFIT_HEAD_INFO["head_dir"]
print("Refit head:", USE_REFIT_HEAD, "| Kimi stage:", USE_KIMI, flush=True)
'''


def replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"anchor for {what} matched {n} times (expected 1); the fork changed")
    return text.replace(old, new)


def set_source(cell, text):
    cell["source"] = text.splitlines(True)


def build(fork_path=fm.FORK):
    nb = json.loads(Path(fork_path).read_text())
    cells = nb["cells"]
    mods = fm.module_cells(cells)
    i_stage = mods["v1_stage.py"][0]
    c1 = fm.cell_source(cells[1])
    set_source(cells[1], replace_once(c1, FLAGS_OLD, FLAGS_NEW, "USE_KIMI flag"))
    s = fm.cell_source(cells[i_stage])
    s = replace_once(s, PREDICT_OLD, PREDICT_NEW, "predict_pb115 def")
    s = replace_once(s, WRAPPER_ANCHOR, WRAPPER + WRAPPER_ANCHOR, "wrapper position")
    set_source(cells[i_stage], s)
    big = next(c for c in cells if c["cell_type"] == "code" and COPY_OLD in fm.cell_source(c))
    b = fm.cell_source(big)
    b = replace_once(b, COPY_OLD, COPY_NEW, "module copy list")
    b = replace_once(b, ENV_OLD, ENV_NEW, "V1 env")
    set_source(big, b)
    pre = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
           "source": (PREFLIGHT % {"rt": repr(RT.read_text())}).splitlines(True)}
    cells.insert(2, pre)
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    nb = build()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(nb, ensure_ascii=False))
    print("wrote", a.out, len(nb["cells"]), "cells")


if __name__ == "__main__":
    main()
