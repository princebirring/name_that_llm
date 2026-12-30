"""Generate kaggle_template/ntl_offline_template.ipynb from ntl_harness/.

The notebook embeds the harness with %%writefile cells, so it needs no attached code dataset
and works with internet off. Run `python tools/build_template_notebook.py` after editing the
harness; a test fails if the committed notebook is stale.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__", "inputs", "profile", "budget", "scale", "validate", "runner", "members"]
OUT = ROOT / "kaggle_template" / "ntl_offline_template.ipynb"

INTRO = """# NTL offline submission template (PRI-11)

Internet OFF. Reads the competition data, resolves every attached input explicitly (any mount
layout), fails loudly and before any compute if one is missing, runs each member under a
profiler, writes `/kaggle/working/submission.parquet` and validates it.

Replace `members.char_nb()` in the last cell with real members: a `Spec(Member(name, candidates,
files), predict, weight, load)`. Profiling output (`profile.json`, `budget.md`) lands next to the submission.
Set `REHEARSE_ROWS = 4000` (profiling kernels only, never a real submission kernel) to also
rehearse the 9 h budget on repeated/augmented test rows; that run writes `rehearsal/` (profile, budget, `submission_scaled.parquet`) and never touches `submission.parquet`."""

RUN = """import sys
sys.path.insert(0, ".")
from ntl_harness import members, runner

SPECS = [members.char_nb()]
runner.run(SPECS)  # the real submission: /kaggle/working/submission.parquet

# PROFILING KERNELS ONLY. Leave None in a real submission kernel: the rehearsal runs after
# submission.parquet is written but repeats the full load and inference pass (about 5.6 h for 4,000
# rows on the fork), which would push a real submission past the 9 h limit.
REHEARSE_ROWS = None  # e.g. 4000: also profile at hidden-test scale into /kaggle/working/rehearsal
if REHEARSE_ROWS:
    runner.run(SPECS, rows=REHEARSE_ROWS, out_dir=runner.working_dir() / "rehearsal")
"""


def cell(kind, source):
    base = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def build():
    cells = [cell("markdown", INTRO), cell("code", 'import os\n\nos.makedirs("ntl_harness", exist_ok=True)  # %%writefile does not create folders\n')]
    for name in MODULES:
        src = (ROOT / "ntl_harness" / f"{name}.py").read_text()
        cells.append(cell("code", f"%%writefile ntl_harness/{name}.py\n{src}"))
    cells.append(cell("code", RUN))
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
