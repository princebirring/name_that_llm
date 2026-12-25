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
