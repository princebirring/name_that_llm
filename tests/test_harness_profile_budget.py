import json
import time

import pandas as pd
import pytest

from ntl_harness.budget import LIMIT_S, budget_table, extrapolate, report_from_file
from ntl_harness.profile import StageProfiler
from ntl_harness.scale import scale_test


def test_profiler_tracks_peaks_and_wall():
    mem = iter([100, 100, 900, 300, 300, 300, 300, 300])
    gpu = iter([[10.0], [10.0], [50.0, 5.0], [20.0], [20.0], [20.0], [20.0], [20.0]])
    prof = StageProfiler(interval=0.01, gpu_fn=lambda: next(gpu, [20.0]), ram_fn=lambda: next(mem, 300), read_fn=lambda: 0)
    with prof.stage("m", rows=10):
        time.sleep(0.1)
    r = prof.records[0]
    assert r["rows"] == 10 and r["wall_s"] >= 0.1
    assert r["peak_ram_mib"] >= 900 and r["peak_vram_mib"][0] >= 50 and len(r["peak_vram_mib"]) == 2


def test_profiler_records_error_and_reraises():
    prof = StageProfiler(interval=0.01, gpu_fn=lambda: [], ram_fn=lambda: 1, read_fn=lambda: 0)
    with pytest.raises(ValueError):
        with prof.stage("boom"):
            raise ValueError("x")
    assert "ValueError" in prof.records[0]["error"]


def test_profiler_disk_read_rate():
    reads = iter([0, 2**20 * 50])
    prof = StageProfiler(interval=5, gpu_fn=lambda: [], ram_fn=lambda: 1, read_fn=lambda: next(reads))
    with prof.stage("load", kind="load"):
        time.sleep(0.05)
    assert prof.records[0]["read_mib"] == 50.0


def rec(stage, kind, rows, wall, ram=1024, vram=(2048,), **kw):
    return dict(stage=stage, kind=kind, rows=rows, wall_s=wall, peak_ram_mib=ram, peak_vram_mib=list(vram), read_mib_per_s=1.0, **kw)


def test_extrapolation_methods():
    rows = extrapolate(
        [rec("a:load", "load", None, 100), rec("a:infer", "infer", 100, 10), rec("b:infer", "infer", 50, 30),
         rec("b:infer", "infer", 150, 50), rec("c:infer", "infer", 10, 1, est_s_fixed=7000)],
        target_rows=4000,
    )
    by = {r["stage"]: r for r in rows}
    assert by["a:load"]["est_s"] == 100 and by["a:load"]["method"] == "fixed"
    assert by["a:infer"]["est_s"] == pytest.approx(400)  # 0.1 s/row
    assert by["b:infer"]["est_s"] == pytest.approx(0.2 * 4000) and by["b:infer"]["method"] == "slope of two sizes"
    assert by["c:infer"]["est_s"] == 7000 and by["c:infer"]["method"] == "given"


def test_budget_table_verdict_within_and_over():
    ok = budget_table(extrapolate([rec("a", "infer", 100, 100)], 4000))
    assert "WITHIN" in ok and "| a |" in ok and "| **Total**" in ok
    over = budget_table(extrapolate([rec("a", "infer", 100, 100 * LIMIT_S / 4000 / 100 * 1.2 * 100)], 4000))
    assert "OVER" in over


def test_report_from_file(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"stages": [rec("a", "infer", 10, 1)]}))
    assert "Total" in report_from_file(str(p))


def test_scale_test_unique_ids_and_first_copy_untouched():
    test = pd.DataFrame({"id": ["a", "b", "c"], "text": ["w1 w2 w3 w4 w5 " * 20] * 3})
    big = scale_test(test, 4000)
    assert len(big) == 4000 and big["id"].is_unique
    assert big.iloc[:3].equals(test)
    assert big.iloc[3]["text"] != test.iloc[0]["text"]
    assert scale_test(test, 4000).equals(big)  # deterministic


def test_missing_psutil_is_reported(monkeypatch):
    import sys

    from ntl_harness import profile

    monkeypatch.setitem(sys.modules, "psutil", None)  # makes `import psutil` raise ImportError
    logged = []
    assert "psutil missing" in profile.telemetry_modes()["ram"]
    profile._warn_if_degraded(log=logged.append)
    assert logged and "psutil" in logged[0]
