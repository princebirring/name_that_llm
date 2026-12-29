import ast
import json
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import runtime_patch as rp  # noqa: E402

NB = json.loads((ROOT / "kaggle_fork" / "ntl_fork_who_wrote_it.ipynb").read_text())


def _files(nb):
    """Python files the notebook writes at run time, plus the code cells themselves."""
    out = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = "".join(cell["source"])
        for m in re.finditer(r'Path\("([\w.]+\.py)"\)\.write_text\(r\'\'\'(.*?)\'\'\'', text, re.S):
            out[m.group(1)] = m.group(2)
    return out


def test_patched_files_still_parse():
    patched = rp.patch(NB, timing=True, guard=True)
    files = _files(patched)
    for name in ("glm_reader.py", "stream_author.py", "paired_reader.py", "run_pipeline.py", "v1_stage.py"):
        assert name in files
        ast.parse(files[name], name)
    for cell in patched["cells"]:
        if cell["cell_type"] == "code" and "V1_ENABLED = _stage_guard" in "".join(cell["source"]):
            ast.parse("".join(cell["source"]))


def test_input_notebook_is_not_edited():
    before = json.dumps(NB, sort_keys=True)
    rp.patch(NB, timing=True, guard=True)
    assert json.dumps(NB, sort_keys=True) == before


def test_only_additions():
    """Every original line of every patched file is still there, in order: nothing is removed or rewritten."""
    old, new = _files(NB), _files(rp.patch(NB, timing=True))
    for name in ("glm_reader.py", "stream_author.py", "paired_reader.py", "run_pipeline.py", "v1_stage.py"):
        new_lines = new[name].splitlines()
        it = iter(new_lines)
        for line in old[name].splitlines():
            assert any(line == x for x in it), (name, line)


def test_anchor_mismatch_aborts():
    nb = json.loads(json.dumps(NB))
    for c in nb["cells"]:
        c["source"] = ["".join(c["source"]).replace("    del emb\n", "    pass\n")]
    with pytest.raises(ValueError):
        rp.patch(nb, timing=True)


def test_tl_helper_writes_jsonl_and_never_raises(tmp_path, monkeypatch):
    log = tmp_path / "tlog.jsonl"
    monkeypatch.setenv("NTL_TLOG", str(log))
    ns = {}
    exec(rp.TL, ns)
    ns["_tl"]("layer", i=3, s=1.5)
    ns["_tl"]("odd", obj=object())
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["ev"] for r in rows] == ["layer", "odd"] and rows[0]["i"] == 3
    monkeypatch.setenv("NTL_TLOG", str(tmp_path / "no" / "such" / "dir" / "x"))
    ns["_tl"]("lost")  # unwritable path: swallowed


def _guard(now_h, env=None, monkeypatch=None, limit=6.0):
    ns = {"NB_T0": 1000.0}
    exec(rp.GUARD, ns)
    return ns["_stage_guard"]("glm", limit, now=1000.0 + now_h * 3600)


def test_guard_runs_before_limit_and_skips_after(capsys):
    assert _guard(3.1) is True
    assert _guard(6.0) is True
    assert _guard(6.01) is False
    out = capsys.readouterr().out
    assert "SKIPPED" in out and "run" in out


def test_guard_env_override(monkeypatch):
    monkeypatch.setenv("NTL_GLM_LATEST_START_H", "2.0")
    assert _guard(3.1) is False


def test_guard_patch_sits_inside_the_fork_block_and_keeps_fallback():
    patched = rp.patch(NB, guard=True)
    text = next("".join(c["source"]) for c in patched["cells"] if "V1_ENABLED = _stage_guard" in "".join(c["source"]))
    assert text.count("V1_ENABLED = True") == 1 and text.count("def _stage_guard") == 1
    # the fork's own consumers of V1_ENABLED / report.json already handle a skipped stage
    assert "if V1_ENABLED and not FAST_COMMIT:" in text
    assert '(V1_OUT / "report.json").is_file()' in text


def test_tlog_report(tmp_path):
    import tlog_report as tr

    ev = [
        (0, "v1_paired_begin", {}), (10, "int4_begin", {}), (12, "int4_proc_ready", {}),
        (13, "run_groups_begin", {}), (20, "embed_done", {}),
        (30, "layer", dict(i=0, s=9.0, wait=1.0, deq=2.0, read_gb=5.0, read_s=6.0)),
        (40, "layer", dict(i=1, s=11.0, wait=3.0, deq=8.0, read_gb=10.0, read_s=12.0)),
        (50, "layers_done", {}), (55, "final_done", {}), (56, "int4_scored", {}),
        (58, "int4_store_closed", {}), (60, "int4_saved", {}), (61, "int4_end", {}),
        (62, "flash_begin", {}),
        (70, "segrun", dict(model="a", load_s=20.0, total_s=100.0)),
        (80, "segrun", dict(model="b", load_s=30.0, total_s=120.0)),
        (200, "flash_end", {}), (210, "fit_done", {}), (215, "v1_done", {}),
    ]
    f = tmp_path / "t.jsonl"
    f.write_text("\n".join(json.dumps(dict(t=t, ev=e, **kw)) for t, e, kw in ev) + "\n{cut")
    s = tr.summarise(tr.load(f))
    assert s["stage_s"] == 215 and s["prepare_s"] == 10 and s["int4_total_s"] == 51
    assert s["int4_layers_s"] == 30 and s["int4_wait_s"] == 3.0 and s["int4_slowest_layer_s"] == 11.0
    assert s["flash_total_s"] == 138 and s["features_fit_s"] == 10
    assert s["flash_load_s"] == 50.0 and s["flash_segrun_s"] == 220.0
    assert s["flash_segments"][1]["score_s"] == 90.0
    assert s["int4_store_close_s"] == 2 and s["int4_save_s"] == 2


def test_kimi_guard_is_one_added_line_before_the_kimi_stage():
    patched = rp.patch(NB, guard=True)
    old = "".join("".join(c["source"]) for c in NB["cells"] if "V1_ENABLED = True" in "".join(c["source"])).splitlines()
    new = "".join("".join(c["source"]) for c in patched["cells"] if "V1_ENABLED = _stage_guard" in "".join(c["source"])).splitlines()
    text = "\n".join(new)
    i = new.index('    USE_KIMI = USE_KIMI and _stage_guard("kimi", 6.8)')
    assert new[i - 1] == '    kimi_report = {"status": "disabled"}' and new[i + 1] == "    if USE_KIMI:"
    assert text.count('_stage_guard("kimi"') == 1 and text.count('_stage_guard("glm"') == 1
    it = iter(new)  # nothing original removed or rewritten: only lines were added
    for line in old:
        assert any(line == x for x in it), line


def test_kimi_guard_decisions_and_env_override(monkeypatch):
    ns = {"NB_T0": 1000.0}
    exec(rp.GUARD, ns)
    g = lambda h: ns["_stage_guard"]("kimi", 6.8, now=1000.0 + h * 3600)
    assert g(4.2) is True and g(6.8) is True and g(6.81) is False
    monkeypatch.setenv("NTL_KIMI_LATEST_START_H", "4.0")
    assert g(4.2) is False
