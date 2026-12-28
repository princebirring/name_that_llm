"""Build kaggle_refit/ntl_refit_features.ipynb from the fork notebook (kaggle_fork/).

It keeps only what the fork needs to *reach* its V1 (paired GLM-5.3 INT4 + Flash IQ3) stage:
the flag cell, the mounts/stage-9 cell, the setup cell, the module-writing cells and the
two V1 set-up blocks of the big run cell. The base readers (r27, Bi-Cluster, native), the
review passes and Kimi are not run. The V1 command line is copied from the fork cell.

    python tools/build_refit_notebook.py            # writes the notebook, checks coverage
"""
import ast
import json
import textwrap
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORK = ROOT / "kaggle_fork" / "ntl_fork_who_wrote_it.ipynb"
OUT = ROOT / "kaggle_refit" / "ntl_refit_features.ipynb"
CELLS = [1, 2, 20, 27, 29, 30]          # flags, mounts, setup, segio/features, glm/stream/kimi_plan, paired_reader/v1_stage
MODULES = ["segio.py", "run_pipeline.py", "features.py", "v1_token_features.py", "v1_stage.py",
           "glm_reader.py", "stream_author.py", "paired_reader.py", "kimi_plan.py", "ll_model.json"]
FIRST = "import time\nNB_T0 = time.time()\n"


def src(cell):
    return "".join(cell["source"])


def run_cell_blocks(code):
    """Top-level blocks of the big run cell: the two V1 set-up blocks (constants, binaries and segments)."""
    tree, lines = ast.parse(code), code.split("\n")
    blocks = ["\n".join(lines[n.lineno - 1:n.end_lineno]) for n in tree.body]
    pick = [b for b in blocks if "V1_ENABLED = True" in b or "V1_DIR = Path(" in b]
    assert len(pick) == 2, len(pick)
    return pick


def v1_command(code):
    """The list literal `_cmd = [...]` plus the option lines that follow it, from the fork cell."""
    i = code.index("_cmd = [\n            sys.executable,")
    j = code.index("        try:\n            subprocess.run(_cmd", i)
    return textwrap.dedent(" " * 8 + code[i:j])


RUN_CELL = '''
import json, os, subprocess, sys
import pandas as pd
sys.path.insert(0, "/kaggle/working/refit_code")
from refit import driver, sampling

POOL = next(Path("/kaggle/input").glob("**/pool_clean.parquet"))
PANEL = next(Path("/kaggle/input").glob("**/holdout_panel.parquet"))
pool = pd.read_parquet(POOL, columns=["id", "text", "model", "prompt_cluster"])
panel = pd.read_parquet(PANEL, columns=["id", "text", "model", "prompt_cluster"])
rows_pool = sampling.priority_order(sampling.sample_balanced(pool, N_POOL, seed=13), seed=13)
rows_panel = sampling.priority_order(sampling.sample_balanced(panel, N_PANEL, seed=14), seed=14)
rows = pd.concat([rows_pool.assign(part="pool"), rows_panel.assign(part="panel")], ignore_index=True)
rows.to_parquet("/kaggle/working/rows.parquet")
rows[["id", "model", "prompt_cluster", "part"]].to_csv("/kaggle/working/rows_meta.csv", index=False)   # labels only, no text
print(rows.part.value_counts().to_dict(), flush=True)

V1_OUT.mkdir(parents=True, exist_ok=True)
temporary_output = V1_OUT / "candidate.parquet"
%(cmd)s
# the driver supplies these per queue
for _k in ("--test-csv", "--final-logits", "--report", "--out", "--max-cover", "--post-logits"):
    if _k in _cmd:
        _j = _cmd.index(_k); del _cmd[_j:_j + 2]
_prev = [str(p.parent) for p in Path("/kaggle/input").glob("**/queue_*.npz")]
_labels = sorted(pd.read_csv(os.path.join(DATA, "train.csv"), usecols=["model"]).model.unique())
_base = _cmd[2:]                                    # drop python + v1_stage.py: the wrapper takes the stage path first
_log = driver.main("/kaggle/working/rows.parquet", _labels, [str(V1_DIR / "v1_stage.py")] + _base, V1_ENV,
                   "/kaggle/temp/refit-work", "/kaggle/working/features", MAX_QUEUES, STOP_AFTER_S,
                   prev_dirs=sorted(set(_prev)), session=SESSION)
print(json.dumps(_log, indent=1))
'''


def main():
    session = sys.argv[1] if len(sys.argv) > 1 else "s1"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    nb = json.loads(FORK.read_text())
    cells = nb["cells"]
    code = []
    for i in CELLS:
        code.append(src(cells[i]))
        if i == 2:   # the preview check would skip every V1 block: force the full path
            code.append("FAST_COMMIT = False\n")
    big = src(cells[41])
    code.extend(run_cell_blocks(big))
    code.append(RUN_CELL % {"cmd": v1_command(big)})
    # coverage check: every module the V1 stage copies must be written by a kept cell
    joined = "\n".join(code)
    missing = [m for m in MODULES if m not in joined]
    if missing:
        sys.exit(f"modules not written by kept cells: {missing}")
    for c in code:                                   # cell magics aside, every block must parse
        if not c.lstrip().startswith("%%"):
            ast.parse(re.sub(r"^%.*$", "", c, flags=re.M))
    head = ("N_POOL, N_PANEL = 10000, 2000     # approved plan; change only with a PRI-13 comment\n"
            "SESSION, MAX_QUEUES, STOP_AFTER_S = %r, 4, 7.5 * 3600\n" % session)
    ref_files = {p.name: p.read_text() for p in sorted((ROOT / "refit").glob("*.py"))}
    stage = ("import json, pathlib\nfor _n, _t in json.loads(%r).items():\n"
             "    pathlib.Path('/kaggle/working/refit_code/refit').mkdir(parents=True, exist_ok=True)\n"
             "    pathlib.Path('/kaggle/working/refit_code/refit', _n).write_text(_t)\n") % json.dumps(ref_files)
    out_cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
                 for s in [FIRST + head, stage, *code]]
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"cells": out_cells, "metadata": nb.get("metadata", {}), "nbformat": 4, "nbformat_minor": 5}))
    print("wrote", out_path, len(out_cells), "cells")


if __name__ == "__main__":
    main()
