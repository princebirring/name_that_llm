"""Offline smoke tests for the refit submission kernel (kaggle_refit_submit/)."""
import ast
import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "refit_submit"))
sys.path.insert(0, str(ROOT / "tools"))
import build_head_dataset as bhd  # noqa: E402
import build_refit_submit_notebook as bnb  # noqa: E402
import check_submission_schema as css  # noqa: E402
import fork_modules as fm  # noqa: E402
import refit_head_rt as rt  # noqa: E402

LABELS = sorted(f"m{i:02d}" for i in range(18))


def _magics_stripped(src):
    return re.sub(r"^[%!].*$", "", src, flags=re.M)


@pytest.fixture(scope="module")
def nb():
    return bnb.build()


def cell_text(nb, i):
    return fm.cell_source(nb["cells"][i])


# ---------------------------------------------------------------- notebook patching
def test_notebook_differs_from_fork_only_where_documented(nb):
    fork = fm.load_cells()
    new = nb["cells"]
    assert len(new) == len(fork) + 1
    pairs = list(zip(fork[:2] + [None] + fork[2:], new))
    changed = [i for i, (a, b) in enumerate(pairs) if a is not None and fm.cell_source(a) != fm.cell_source(b)]
    stage_idx = fm.module_cells(fork)["v1_stage.py"][0] + 1          # +1 for the inserted cell
    assert changed == [1, stage_idx, 42], changed
    assert pairs[2][0] is None and "refit_head_rt" in fm.cell_source(pairs[2][1])


def test_every_code_cell_parses(nb):
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse(_magics_stripped(fm.cell_source(c)), filename=f"cell{i}")


def test_flags_and_kimi_switch(nb):
    flags = cell_text(nb, 1)
    for want in ("DROP_KIMI = True", "USE_REFIT_HEAD = True", 'REFIT_HEAD_DIR = ""', "USE_KIMI = not DROP_KIMI"):
        assert want in flags
    # evaluate just the flag lines: DROP_KIMI flips USE_KIMI, nothing else in the fork's flags moves
    lines = [l for l in flags.splitlines() if re.match(r"(DROP_KIMI|USE_\w+|REFIT_HEAD_DIR|MIX_FROM|GLM_ALPHA|CLM_W)\b", l)]
    for drop in (False, True):
        ns = {}
        exec("\n".join(lines).replace("DROP_KIMI = True", f"DROP_KIMI = {drop}"), ns)
        assert ns["USE_KIMI"] is (not drop)
        assert ns["USE_STREAMED_GLM"] is True and ns["USE_ATLAS"] is True and ns["GLM_ALPHA"] == 0.55


def test_io_contract_unchanged(nb):
    joined = "\n".join(fm.cell_source(c) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'OUT = "/kaggle/working/submission.parquet"' in joined
    assert "/kaggle/input/competitions/name-that-llm" in joined
    meta = json.loads((ROOT / "kaggle_refit_submit" / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] is False and meta["enable_gpu"] is True
    assert "pbirring/ntl-refit-head" in meta["dataset_sources"]
    assert meta["competition_sources"] == ["name-that-llm"]
    fork_meta = json.loads((ROOT / "kaggle_fork" / "kernel-metadata.json").read_text())
    for k in ("model_sources", "kernel_sources", "machine_shape", "docker_image"):
        assert meta[k] == fork_meta[k]
    assert set(meta["dataset_sources"]) - set(fork_meta["dataset_sources"]) == {"pbirring/ntl-refit-head"}
    assert meta["code_file"] == "ntl_refit_submit.ipynb" and (ROOT / "kaggle_refit_submit" / meta["code_file"]).is_file()


def test_committed_notebook_is_current(nb):
    committed = json.loads((ROOT / "kaggle_refit_submit" / "ntl_refit_submit.ipynb").read_text())
    assert committed == json.loads(json.dumps(nb)), "rerun: python tools/build_refit_submit_notebook.py"


def test_builder_aborts_on_a_moved_anchor(tmp_path):
    fork = json.loads(fm.FORK.read_text())
    fork["cells"][1]["source"] = [fm.cell_source(fork["cells"][1]).replace("USE_KIMI = True\n", "USE_KIMI = False\n")]
    p = tmp_path / "fork.ipynb"
    p.write_text(json.dumps(fork))
    with pytest.raises(SystemExit, match="USE_KIMI"):
        bnb.build(p)


def test_embedded_runtime_module_is_the_repo_file(nb):
    src = cell_text(nb, 2)
    m = re.search(r'Path\("refit_head_rt.py"\)\.write_text\((.*)\)\n', src)
    assert ast.literal_eval(m.group(1)) == (ROOT / "refit_submit" / "refit_head_rt.py").read_text()


# ---------------------------------------------------------------- the head swap (patched v1_stage.py)
def synth_rows(n_per, seed, d=115, shift=1.5):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(18), n_per)
    X = rng.normal(size=(len(y), d))
    X[np.arange(len(y)), y % d] += shift
    return X, y


def head_dataset(path, n_per=20, seed=5):
    X, y = synth_rows(n_per, seed)
    ids = np.array([f"pool-{i}" for i in range(len(y))])
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / rt.ROWS, ids=ids, X=X, y=y)
    (path / rt.META).write_text(json.dumps({"format": rt.FORMAT, "n_rows": len(y), "n_features": 115, "labels": LABELS,
                                            "rows_sha256": rt.rows_sha256(ids, X, y), "sessions": ["queue_s1_000.npz"]}))
    return ids, X, y


@pytest.fixture(scope="module")
def patched_stage(nb):
    pytest.importorskip("lightgbm")
    pytest.importorskip("scipy")
    idx = fm.module_cells(fm.load_cells())["v1_stage.py"][0] + 1
    src = fm.module_cells(nb["cells"])["v1_stage.py"][1]
    assert idx == [i for i, c in enumerate(nb["cells"]) if "def _predict_pb115_shipped" in fm.cell_source(c)][0]
    mod = types.ModuleType("v1_stage_patched")
    exec(compile(src, "v1_stage.py", "exec"), mod.__dict__)
    return mod


def test_shipped_mode_is_the_unpatched_head(patched_stage, monkeypatch):
    monkeypatch.delenv("NTL_REFIT_HEAD", raising=False)
    Xtr, ytr = synth_rows(15, 1)
    Xte, _ = synth_rows(2, 2)
    a = patched_stage.predict_pb115(Xtr, ytr, Xte, 18)
    b = patched_stage._predict_pb115_shipped(Xtr, ytr, Xte, 18)
    assert np.array_equal(a, b) and a.shape == (36, 18) and np.isfinite(a).all()


def test_refit_mode_trains_the_shipped_head_on_train_plus_pool(patched_stage, monkeypatch, tmp_path):
    d = tmp_path / "ds"
    _, Xp, yp = head_dataset(d)
    monkeypatch.setenv("NTL_REFIT_HEAD", "1")
    monkeypatch.setenv("NTL_REFIT_HEAD_DIR", str(d))
    monkeypatch.setenv("NTL_REFIT_REPORT", str(tmp_path / "rep.json"))
    monkeypatch.setattr(rt, "REPORT", str(tmp_path / "rep.json"))
    Xtr, ytr = synth_rows(15, 1)
    Xte, _ = synth_rows(2, 2)
    got = patched_stage.predict_pb115(Xtr, ytr, Xte, 18)
    want = patched_stage._predict_pb115_shipped(np.vstack([Xtr, Xp]), np.concatenate([ytr, yp]), Xte, 18)
    train_only = patched_stage._predict_pb115_shipped(Xtr, ytr, Xte, 18)
    assert np.allclose(got, want)
    assert not np.allclose(got, train_only)
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["used"] is True and rep["fallback"] is False and rep["n_pool"] == len(yp)


def test_missing_dataset_falls_back_loudly(patched_stage, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("NTL_REFIT_HEAD", "1")
    monkeypatch.setenv("NTL_REFIT_HEAD_DIR", str(tmp_path / "nowhere"))
    monkeypatch.setattr(rt, "REPORT", str(tmp_path / "rep.json"))
    monkeypatch.setattr(rt, "CANDIDATE_DIRS", ())
    monkeypatch.setattr(rt, "find_head_dir", lambda explicit="", input_root="": "")
    Xtr, ytr = synth_rows(10, 1)
    Xte, _ = synth_rows(1, 2)
    got = patched_stage.predict_pb115(Xtr, ytr, Xte, 18)
    assert np.array_equal(got, patched_stage._predict_pb115_shipped(Xtr, ytr, Xte, 18))
    assert "REFIT HEAD FALLBACK" in capsys.readouterr().out
    assert json.loads((tmp_path / "rep.json").read_text())["fallback"] is True


# ---------------------------------------------------------------- dataset validation
def test_load_rows_and_preflight_guards(tmp_path):
    d = tmp_path / "ds"
    ids, X, y = head_dataset(d)
    assert rt.find_head_dir("", input_root=str(tmp_path)) == str(d)
    info = rt.preflight(LABELS, train_ids=["t1"], test_ids=["x1"], head_dir=str(d))
    assert info["n_pool"] == len(y) and info["ids_also_in_train"] == 0
    with pytest.raises(ValueError, match="test ids"):
        rt.preflight(LABELS, test_ids=[ids[3]], head_dir=str(d))
    with pytest.raises(ValueError, match="label order"):
        rt.load_rows(d, LABELS[::-1])
    meta = json.loads((d / rt.META).read_text())
    for key, bad in (("rows_sha256", "0" * 64), ("n_rows", 5), ("format", "x")):
        (d / rt.META).write_text(json.dumps({**meta, key: bad}))
        with pytest.raises(ValueError):
            rt.load_rows(d, LABELS)
    (d / rt.META).write_text(json.dumps(meta))
    with np.load(d / rt.ROWS) as z:
        Xn = z["X"].copy()
    Xn[0, 0] = np.nan
    np.savez(d / rt.ROWS, ids=ids, X=Xn, y=y)
    with pytest.raises(ValueError, match="non-finite"):
        rt.load_rows(d, LABELS)
    with pytest.raises(FileNotFoundError):
        rt.preflight(LABELS, head_dir=str(tmp_path / "empty"))


def test_build_head_dataset_excludes_panel_and_duplicates(tmp_path):
    rng = np.random.default_rng(0)
    q = tmp_path / "q"
    q.mkdir()
    ids = [f"p{i}" for i in range(30)] + [f"w{i}" for i in range(10)]
    np.savez(q / "queue_s1_000.npz", ids=np.array(ids[:25]), X=rng.normal(size=(25, 115)))
    np.savez(q / "queue_s1_001.npz", ids=np.array(ids[20:]), X=rng.normal(size=(20, 115)))   # 5 ids read twice
    meta = pd.DataFrame({"id": ids, "model": [LABELS[i % 18] for i in range(40)],
                         "prompt_cluster": 0, "part": ["pool"] * 30 + ["panel"] * 10})
    meta.to_csv(tmp_path / "rows_meta.csv", index=False)
    pd.DataFrame({"model": LABELS}).to_csv(tmp_path / "train.csv", index=False)
    out = tmp_path / "out"
    bhd.main(["--queues", str(q), "--rows-meta", str(tmp_path / "rows_meta.csv"), "--train-csv", str(tmp_path / "train.csv"),
              "--out", str(out)])
    got_ids, X, y, m = rt.load_rows(out, LABELS)
    assert len(got_ids) == 30 and not any(i.startswith("w") for i in got_ids) and m["n_panel_rows"] == 0
    out2 = tmp_path / "out2"
    bhd.main(["--queues", str(q), "--rows-meta", str(tmp_path / "rows_meta.csv"), "--train-csv", str(tmp_path / "train.csv"),
              "--out", str(out2), "--include-panel"])
    assert len(rt.load_rows(out2, LABELS)[0]) == 40


# ---------------------------------------------------------------- output schema == G0 submission schema
def test_output_schema_matches_g0(tmp_path):
    ids = ["00353fb1c541", "005f5a9a6139", "0062a53d5487"]
    labels = ["gemini-3.6-flash", "gpt-5.6-sol", "gemini-3.7-flash"]
    good = tmp_path / "submission.parquet"
    pd.DataFrame({"id": ids, "model": labels}).to_parquet(good, index=False)     # how the fork writes OUT
    assert css.check(good, ids, set(labels) | {"x"}) == []
    g0 = Path("/tmp/g0out/submission.parquet")                                   # the shipped 3-row preview, if present
    if g0.exists():
        import pyarrow.parquet as pq
        assert [(f.name, css._norm(f.type)) for f in pq.ParquetFile(g0).schema_arrow] == [(f.name, css._norm(f.type)) for f in pq.ParquetFile(good).schema_arrow]
    bad_cols = tmp_path / "a.parquet"
    pd.DataFrame({"id": ids, "label": labels}).to_parquet(bad_cols, index=False)
    assert css.check(bad_cols, ids, labels)
    bad_idx = tmp_path / "b.parquet"
    pd.DataFrame({"id": ids, "model": labels}, index=[5, 6, 7]).to_parquet(bad_idx)
    assert any("index" in e for e in css.check(bad_idx, ids, labels))
    bad_order = tmp_path / "c.parquet"
    pd.DataFrame({"id": ids[::-1], "model": labels}).to_parquet(bad_order, index=False)
    assert any("test order" in e for e in css.check(bad_order, ids, labels))
    bad_lab = tmp_path / "d.parquet"
    pd.DataFrame({"id": ids, "model": ["nope"] * 3}).to_parquet(bad_lab, index=False)
    assert any("outside" in e for e in css.check(bad_lab, ids, labels))
    bad_type = tmp_path / "e.parquet"
    pd.DataFrame({"id": [1, 2, 3], "model": labels}).to_parquet(bad_type, index=False)
    assert any("fields" in e for e in css.check(bad_type, ["1", "2", "3"], labels))


def test_notebook_validator_agrees_with_schema_check(nb, tmp_path):
    """Run the fork's own `validate_submission` (from cell 1) on a tiny fixture file."""
    src = cell_text(nb, 1)
    fn = src[src.index("def validate_submission"):]
    ids = ["a", "b"]
    ns = {"pd": pd, "EXPECTED_IDS": ids, "VALID_LABELS": ["u", "v"]}
    exec(fn, ns)
    p = tmp_path / "s.parquet"
    pd.DataFrame({"id": ids, "model": ["u", "v"]}).to_parquet(p, index=False)
    assert ns["validate_submission"](p).columns.tolist() == ["id", "model"]
    assert css.check(p, ids, ["u", "v"]) == []


# ---------------------------------------------------------------- v2: wall-clock guards
def guard_ns(nb, nb_t0=0.0):
    ns = {"NB_T0": nb_t0}
    src = cell_text(nb, 2)
    exec(src[src.index("def _stage_guard"):], ns)
    return ns


def test_stage_guard_is_the_pr12_guard_verbatim(nb):
    import subprocess
    r = subprocess.run(["git", "show", "origin/princebirring/pri-27-runtime:tools/runtime_patch.py"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        pytest.skip("PR #12 branch not fetched")
    pr12 = r.stdout.split("GUARD = '''")[1].split("'''")[0]
    body = pr12[pr12.index("def _stage_guard"):].strip()
    assert body in cell_text(nb, 2)


def test_stage_guard_decisions_and_env_override(nb, monkeypatch, capsys):
    g = guard_ns(nb)["_stage_guard"]
    assert g("glm", 5.6, now=5.5 * 3600) is True
    assert g("glm", 5.6, now=5.7 * 3600) is False
    assert "SKIPPED" in capsys.readouterr().out
    monkeypatch.setenv("NTL_GLM_LATEST_START_H", "9")
    assert g("glm", 5.6, now=8 * 3600) is True


def test_glm_timeout_is_cut_to_the_soft_end(nb):
    f = guard_ns(nb)["_glm_timeout"]
    assert f(now=4 * 3600) == 8400
    assert f(now=5.3 * 3600) == 7.5 * 3600 - 900 - 5.3 * 3600
    assert f(now=9 * 3600) == 60.0


def test_run_limited_kills_the_whole_process_group(nb, tmp_path):
    import subprocess
    import time
    run = guard_ns(nb)["_run_limited"]
    marker = tmp_path / "grandchild.pid"
    t0 = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        run(["bash", "-c", f"sleep 300 & echo $! > {marker}; wait"], dict(os.environ), 1.5)
    assert time.time() - t0 < 20
    pid = int(marker.read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert run(["true"], dict(os.environ), 5) == 0
    with pytest.raises(subprocess.CalledProcessError):
        run(["false"], dict(os.environ), 5)


def test_guards_are_wired_into_every_optional_stage(nb):
    big = cell_text(nb, 42)
    for want in ('V1_ENABLED = _stage_guard("glm", 5.3)', "_run_limited(_cmd, V1_ENV, _glm_timeout())",
                 'if USE_KIMI and _stage_guard("kimi", 5.9):', '_stage_guard("clm", 7.2)',
                 '_ATLAS_OK = USE_ATLAS and _stage_guard("atlas", 7.3)', "if _ATLAS_OK:",
                 'if not FAST_COMMIT and _stage_guard("revise", 7.6):', '"--bicl_latest_start_h",\n        "3.5"'):
        assert want in big, want
    assert "subprocess.run(_cmd,env=V1_ENV" not in big


def test_thresholds_leave_room_before_the_soft_end():
    """latest start + expected seconds (4,000-row profile x 1.3 for a larger hidden set) + what must still
    run after it stays below 7.5 h. Seconds from docs/PROFILING.md (PRI-11)."""
    scale, soft_end = 1.3, 7.5 * 3600
    after_glm = 358 * scale
    assert 5.3 * 3600 + 5016 * scale + after_glm <= soft_end
    assert 5.9 * 3600 + 3603 * scale + after_glm <= soft_end
    assert 7.2 * 3600 + 250 * scale + 104 * scale <= soft_end
    assert 7.3 * 3600 + 104 * scale <= soft_end
    assert 7.6 * 3600 <= 9 * 3600 - 3600
