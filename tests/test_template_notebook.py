import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_template_notebook as b  # noqa: E402


def test_committed_notebook_is_in_sync_with_harness():
    assert json.loads(b.OUT.read_text()) == b.build(), "run: python tools/build_template_notebook.py"


def run_notebook(tmp_path, rows=None, input_root=None):
    nb = json.loads(b.OUT.read_text())
    work = tmp_path / "nbcwd"
    work.mkdir()
    code = []
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code":
            continue
        if src.startswith("%%writefile "):  # like IPython: no parent folders are created
            path, body = src.split("\n", 1)
            code.append(f"open({path.split()[1]!r}, 'w', encoding='utf-8').write({body!r})")
        else:
            code.append(src.replace("REHEARSE_ROWS = None", f"REHEARSE_ROWS = {rows}"))
    env = dict(os.environ, NTL_INPUT_ROOT=str(input_root), NTL_WORKING_DIR=str(tmp_path / "working"), PYTHONPATH="")
    return subprocess.run([sys.executable, "-I", "-c", "\n".join(code)], cwd=work, env=env, capture_output=True, text=True)


def test_notebook_runs_offline_end_to_end(comp, tmp_path):
    root, test = comp
    res = run_notebook(tmp_path, input_root=root)
    assert res.returncode == 0, res.stderr[-2000:]
    sub = pd.read_parquet(tmp_path / "working" / "submission.parquet")
    assert sub["id"].tolist() == test["id"].tolist() and list(sub.columns) == ["id", "model"]
    assert "[inputs] LOADED competition" in res.stdout and "WITHIN" in res.stdout


def test_notebook_fails_without_inputs(tmp_path):
    res = run_notebook(tmp_path, input_root=tmp_path / "nothing")
    assert res.returncode != 0 and "MissingInputError" in res.stderr
    assert not (tmp_path / "working" / "submission.parquet").exists()


def test_notebook_scaled_rehearsal(comp, tmp_path):
    root, _ = comp
    res = run_notebook(tmp_path, rows=500, input_root=root)
    assert res.returncode == 0, res.stderr[-2000:]
    assert len(pd.read_parquet(tmp_path / "working" / "rehearsal" / "submission_scaled.parquet")) == 500
    assert len(pd.read_parquet(tmp_path / "working" / "submission.parquet")) == 12  # real submission untouched
