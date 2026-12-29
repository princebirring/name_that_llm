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
FLAGS_NEW = '''DROP_KIMI = True           # True skips the Kimi vote stage (3,603 s of the 20,161 s profile); see docs/KIMI_DROP.md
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

# Clock guard, copied unchanged from PR #12 (tools/runtime_patch.py GUARD); `_run_limited` is new.
GUARD = '''
def _stage_guard(name, latest_start_h, now=None):
    """True while the notebook clock is before the stage's latest start; prints the decision."""
    import os as _o, time as _t
    limit = float(_o.environ.get("NTL_%s_LATEST_START_H" % name.upper(), latest_start_h))
    hours = ((now if now is not None else _t.time()) - NB_T0) / 3600
    ok = hours <= limit
    print("STAGE GUARD %s: %.2f h since the notebook started, latest start %.2f h -> %s"
          % (name, hours, limit, "run" if ok else "SKIPPED"), flush=True)
    return ok


SOFT_END_H = 7.5           # the run should be finished by this notebook time
FINAL_RESERVE_S = 900      # kept free for the stages after the GLM pass and the final write
GLM_MAX_S = 8400           # the GLM pass takes 5,016 s in the profile; 1.7x as a ceiling


def _glm_timeout(now=None):
    """Seconds the GLM subprocess may run: its ceiling, cut so that it ends before SOFT_END_H - reserve."""
    import time as _t
    elapsed = (now if now is not None else _t.time()) - NB_T0
    return max(60.0, min(GLM_MAX_S, SOFT_END_H * 3600 - FINAL_RESERVE_S - elapsed))


def _run_limited(cmd, env, timeout_s):
    """subprocess.run(check=True) with a wall-clock limit. On expiry the whole process group (the
    GLM reader and its ntl-segrun children, which hold the GPUs) is killed and TimeoutExpired is raised;
    the fork's own `except Exception` then keeps the checked base predictions."""
    import os as _o, signal as _s, subprocess as _sp
    p = _sp.Popen(cmd, env=env, start_new_session=True)
    try:
        rc = p.wait(timeout=timeout_s)
    except _sp.TimeoutExpired:
        try:
            _o.killpg(p.pid, _s.SIGKILL)
        finally:
            p.wait()
        print("GLM stage killed after %.0f s (wall-clock limit)" % timeout_s, flush=True)
        raise
    if rc:
        raise _sp.CalledProcessError(rc, cmd)
    return rc
'''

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


# (anchor, replacement) pairs on the big run cell, each must match exactly once
GUARD_PATCHES = [
    ("    V1_ENABLED = True\n", "    V1_ENABLED = True\n    V1_ENABLED = _stage_guard(\"glm\", 5.3)\n"),
    ("            subprocess.run(_cmd,env=V1_ENV,check=True)\n",
     "            _run_limited(_cmd, V1_ENV, _glm_timeout())\n"),
    ("    if USE_KIMI:\n        from kimi_apply import run as run_kimi\n",
     "    if USE_KIMI and _stage_guard(\"kimi\", 5.9):\n        from kimi_apply import run as run_kimi\n"),
    ("    _clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)\n",
     "    _clm_report = (_clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)\n"
     "                   if _stage_guard(\"clm\", 7.2) else {\"status\": \"skipped_time\"})\n"),
    ("    _cross = None\n    if USE_ATLAS and _report.get(\"status\") == \"applied\":\n",
     "    _cross = None\n    _ATLAS_OK = USE_ATLAS and _stage_guard(\"atlas\", 7.3)\n"
     "    if _ATLAS_OK and _report.get(\"status\") == \"applied\":\n"),
    ("    atlas_report = {\"status\": \"disabled\"}\n    if USE_ATLAS:\n",
     "    atlas_report = {\"status\": \"disabled\"}\n    if _ATLAS_OK:\n"),
    ("if not FAST_COMMIT:\n    import numpy as np,pandas as pd,os\n    _orig=validate_submission(OUT)\n",
     "if not FAST_COMMIT and _stage_guard(\"revise\", 7.6):\n    import numpy as np,pandas as pd,os\n    _orig=validate_submission(OUT)\n"),
    ('        "--bicl_twin",\n        "0.15",\n    ]\n',
     '        "--bicl_twin",\n        "0.15",\n        "--bicl_latest_start_h",\n        "3.5",\n    ]\n'),
]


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
    for old, new in GUARD_PATCHES:
        b = replace_once(b, old, new, old.strip()[:40])
    set_source(big, b)
    pre = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
           "source": (PREFLIGHT % {"rt": repr(RT.read_text())} + GUARD).splitlines(True)}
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
