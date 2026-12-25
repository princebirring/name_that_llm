import json
import sys
import time
from pathlib import Path

from ntl_harness.profile import Timeline, load_timeline, window_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import instrument_fork  # noqa: E402

FORK = Path(__file__).resolve().parents[1] / "kaggle_fork" / "ntl_fork_who_wrote_it.ipynb"


def test_timeline_samples_and_window_peaks(tmp_path):
    vals = iter([[1.0], [9.0, 2.0], [4.0]])
    tl = Timeline(tmp_path / "t.jsonl", interval=0.05, gpu_fn=lambda: next(vals, [3.0]), ram_fn=lambda: 5.0, read_fn=lambda: 0).start()
    time.sleep(0.3)
    tl.stop()
    samples = load_timeline(tmp_path / "t.jsonl")
    assert len(samples) >= 3
    peaks = window_peaks(samples, 0, 10)
    assert peaks["peak_vram_mib"][0] == 9.0 and peaks["peak_vram_mib"][1] == 2.0
    assert window_peaks(samples, 100, 200) is None


def test_instrumented_fork_copy_adds_two_cells_and_keeps_original():
    nb = json.loads(FORK.read_text())
    before = json.dumps(nb)
    out = instrument_fork.instrument(nb)
    assert json.dumps(nb) == before
    assert len(out["cells"]) == len(nb["cells"]) + 2
    assert "Timeline" in "".join(out["cells"][0]["source"]) and "_TIMELINE.stop()" in "".join(out["cells"][-1]["source"])
    assert out["cells"][1:-1] == nb["cells"]
    compile("".join(out["cells"][0]["source"]), "start", "exec")


def test_standin_patches_exactly_the_data_assignment():
    nb = json.loads(FORK.read_text())
    out = instrument_fork.instrument(nb, standin_rows=4000)
    start = "".join(out["cells"][0]["source"])
    compile(start, "start", "exec")
    assert "scale_test(_train" in start and "augment_first=True" in start and "stdout_tee.jsonl" in start
    changed = [(a, b) for a, b in zip(out["cells"][1:-1], nb["cells"]) if a != b]
    assert len(changed) == 1
    new, old = "".join(changed[0][0]["source"]), "".join(changed[0][1]["source"])
    assert "DATA = STANDIN_DIR\nOUT =" in new and "DATA = str(" in old
    assert new.replace("DATA = STANDIN_DIR\n", "", 1).splitlines()[-3:] == old.splitlines()[-3:]


def test_scale_augment_first_changes_every_row():
    import pandas as pd

    from ntl_harness.scale import scale_test

    t = pd.DataFrame({"id": ["a", "b"], "text": ["w1 w2 w3 w4 w5 w6 w7 w8 " * 40] * 2})
    out = scale_test(t, 4, augment_first=True)
    assert all(out["text"] != t["text"].iloc[0])
