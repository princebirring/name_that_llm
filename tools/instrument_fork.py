"""Make an instrumented copy of the fork notebook (the original is never edited).

Adds a first cell that writes ntl_harness/profile.py and starts a background Timeline
(RAM of the whole process tree incl. infer.py subprocesses, VRAM per GPU, disk reads), and a
last cell that stops it. Per-stage seconds then come from the kernel log
(`python -m ntl_harness log LOG.json`), peaks from `window_peaks` over the log's stage windows.

    python tools/instrument_fork.py kaggle_fork/ntl_fork_who_wrote_it.ipynb OUT.ipynb [--standin 4000]

--standin N: for an interactive (not submitted) full-pipeline run at hidden-test scale. A cell builds
/kaggle/working/standin/ with the real train.csv (symlink) and a test.csv of N train rows with
random words dropped, and the one `DATA = ...` assignment in the fork is pointed there. The fork's
own preview check then sees a non-preview test file and runs every stage. No model logic changes.
The first cell also tees notebook stdout to /kaggle/working/stdout_tee.jsonl (flushed per line).
"""
import re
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
TEE = '''
import json as _json, time as _time
class _Tee:
    def __init__(self, base):
        self.base, self.f, self.t0 = base, open("/kaggle/working/stdout_tee.jsonl", "a"), _time.time()
    def write(self, s):
        self.base.write(s)
        if s.strip():
            self.f.write(_json.dumps({"t": round(_time.time() - self.t0, 1), "line": s[:300]}) + "\\n")
            self.f.flush()
        return len(s)
    def flush(self):
        self.base.flush()
    def __getattr__(self, name):
        return getattr(self.base, name)
sys.stdout = _Tee(sys.stdout)
'''

STANDIN = '''
import pandas as pd
from pathlib import Path
from ntl_harness.scale import scale_test
_real = next(r for r in (Path("/kaggle/input/competitions/name-that-llm"), Path("/kaggle/input/name-that-llm")) if (r / "train.csv").is_file())
STANDIN_DIR = "/kaggle/working/standin"
os.makedirs(STANDIN_DIR, exist_ok=True)
if not os.path.exists(STANDIN_DIR + "/train.csv"):
    os.symlink(str(_real / "train.csv"), STANDIN_DIR + "/train.csv")
_train = pd.read_csv(_real / "train.csv", dtype={{"id": str}})
scale_test(_train[["id", "text"]], {rows}, augment_first=True).to_csv(STANDIN_DIR + "/test.csv", index=False)
print("standin test rows:", {rows})
'''

STOP = '''_TIMELINE.stop()
print("timeline written to /kaggle/working/timeline.jsonl")
'''


def code_cell(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)}


DATA_BLOCK = re.compile(r"DATA = str\(.*?\n\)\n(?=OUT =)", re.S)


def instrument(nb, standin_rows=None):
    out = json.loads(json.dumps(nb))
    src = (ROOT / "ntl_harness" / "profile.py").read_text()
    start = START.format(src=src) + TEE
    if standin_rows:
        scale_src = (ROOT / "ntl_harness" / "scale.py").read_text()
        start = start.replace("sys.path.insert", f"open('ntl_harness/scale.py', 'w').write({scale_src!r})\nsys.path.insert", 1)
        start += STANDIN.format(rows=int(standin_rows))
        patched = 0
        for cell in out["cells"]:
            text = "".join(cell["source"])
            if cell["cell_type"] == "code" and DATA_BLOCK.search(text):
                cell["source"] = DATA_BLOCK.sub("DATA = STANDIN_DIR\n", text, count=1).splitlines(keepends=True)
                patched += 1
        if patched != 1:
            raise ValueError(f"expected exactly one DATA assignment to patch, found {{patched}}")
    out["cells"].insert(0, code_cell(start))
    out["cells"].append(code_cell(STOP))
    return out


def main(argv=None):
    a = argv or sys.argv[1:]
    nb = json.loads(Path(a[0]).read_text())
    rows = int(a[a.index("--standin") + 1]) if "--standin" in a else None
    Path(a[1]).write_text(json.dumps(instrument(nb, rows), indent=1) + "\n")
    print(f"wrote {a[1]}")


if __name__ == "__main__":
    main()
