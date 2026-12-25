"""Make an instrumented copy of the fork notebook (the original is never edited).

Adds a first cell that writes ntl_harness/profile.py and starts a background Timeline
(RAM of the whole process tree incl. infer.py subprocesses, VRAM per GPU, disk reads), and a
last cell that stops it. Per-stage seconds then come from the kernel log
(`python -m ntl_harness log LOG.json`), peaks from `window_peaks` over the log's stage windows.

    python tools/instrument_fork.py kaggle_fork/ntl_fork_who_wrote_it.ipynb OUT.ipynb
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

START = '''import os, sys
os.makedirs("ntl_harness", exist_ok=True)
open("ntl_harness/__init__.py", "w").write("")
open("ntl_harness/profile.py", "w").write({src!r})
sys.path.insert(0, ".")
from ntl_harness.profile import Timeline
_TIMELINE = Timeline("/kaggle/working/timeline.jsonl", interval=10.0).start()
'''
STOP = '''_TIMELINE.stop()
print("timeline written to /kaggle/working/timeline.jsonl")
'''


def code_cell(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)}


def instrument(nb):
    out = json.loads(json.dumps(nb))
    src = (ROOT / "ntl_harness" / "profile.py").read_text()
    out["cells"].insert(0, code_cell(START.format(src=src)))
    out["cells"].append(code_cell(STOP))
    return out


def main(argv=None):
    a = argv or sys.argv[1:]
    nb = json.loads(Path(a[0]).read_text())
    Path(a[1]).write_text(json.dumps(instrument(nb), indent=1) + "\n")
    print(f"wrote {a[1]}")


if __name__ == "__main__":
    main()
