"""Runtime patches for the forked notebook (PRI-27). Model logic and outputs are not touched.

    python tools/runtime_patch.py IN.ipynb OUT.ipynb [--timing] [--guard]

--timing  passive timing lines (`_tl`) inside the GLM stage: appended as JSON lines to
          /kaggle/working/tlog.jsonl (override with NTL_TLOG), flushed per line, no GPU sync, no extra
          reads. Covers GLM INT4 load / per-layer / final head, the IQ3 flash segment loads and runs,
          token prep, scoring and cleanup. Never raises.
--guard   a clock guard in front of the GLM stage: if the notebook has already run longer than
          NTL_GLM_LATEST_START_H (default 6.0 h) the stage is skipped through the fork's own
          `V1_ENABLED = False` path (base predictions are kept). In a normal run (GLM starts at about
          3.1 h) it never fires. A second guard sits in front of the Kimi-K3 stage (about 1.0 h):
          if the notebook is past NTL_KIMI_LATEST_START_H (default 6.8 h) `USE_KIMI` is turned off for
          that stage and the fork's own disabled path (`kimi_report = {"status": "disabled"}`) is used.

Every patch states its anchor and the number of times it must match; any mismatch aborts, so a changed
notebook cannot be patched silently. The input notebook is never edited.
"""
import json
import sys
from pathlib import Path

# One self-contained helper, pasted into each file that runs in its own process.
TL = '''
def _tl(ev, **kw):
    """Passive timing line (PRI-27). Never raises."""
    try:
        import json as _j, os as _o, time as _t
        with open(_o.environ.get("NTL_TLOG", "/kaggle/working/tlog.jsonl"), "a") as _f:
            _f.write(_j.dumps(dict(t=round(_t.time(), 2), pid=_o.getpid(), ev=ev, **kw), default=str) + "\\n")
    except Exception:
        pass

'''

# The clock guard, as the notebook will run it. Tests exec this text.
GUARD = '''
def _stage_guard(name, latest_start_h, now=None):
    """True while the notebook clock is before the stage's latest start; prints the decision."""
    import os as _o, time as _t
    limit = float(_o.environ.get("NTL_%s_LATEST_START_H" % name.upper(), latest_start_h))
    hours = ((now if now is not None else _t.time()) - NB_T0) / 3600
    ok = hours <= limit
    print("STAGE GUARD %s: %.2f h since the notebook started, latest start %.2f h -> %s"
          % (name, hours, limit, "run" if ok else "SKIPPED"), flush=True)
    return ok
'''

# (cell marker, anchor, replacement, expected matches)
TIMING = [
    # glm_reader.py: INT4 layer store
    ("glm_reader.py", "import os, json, struct, math, time, threading, queue\n",
     "import os, json, struct, math, time, threading, queue\n" + TL, 1),
    ("glm_reader.py", "    L = cfg.L if layers is None else layers\n    plan = [",
     '    _tl("run_groups_begin", layers=cfg.L if layers is None else layers, groups=len(groups))\n'
     "    L = cfg.L if layers is None else layers\n    plan = [", 1),
    ("glm_reader.py", "    emb = pf.get((\"emb\",))[PFX + \"embed_tokens.weight\"]\n",
     '    _tl("states_ready")\n    emb = pf.get(("emb",))[PFX + "embed_tokens.weight"]\n', 1),
    ("glm_reader.py", "    del emb\n    t_start = time.time()\n",
     '    del emb\n    _tl("embed_done", wait=round(pf.wait, 2), read_gb=round(store.bytes / 1e9, 2))\n'
     "    t_start = time.time()\n", 1),
    ("glm_reader.py", "        del Wd\n        if stats_every and i % stats_every == 0:\n",
     '        del Wd\n        _tl("layer", i=i, s=round(time.time() - t0, 2), wait=round(pf.wait, 2),'
     ' deq=round(T["deq"], 2), read_gb=round(store.bytes / 1e9, 2), read_s=round(store.secs, 2))\n'
     "        if stats_every and i % stats_every == 0:\n", 1),
    ("glm_reader.py", '    Wfh = pf.get(("final",))\n    out = []\n',
     '    _tl("layers_done", total=round(times["total"], 1), wait=round(pf.wait, 1))\n'
     '    Wfh = pf.get(("final",))\n    out = []\n', 1),
    ("glm_reader.py", '    for r in out:\n        r["times"] = times\n    return out\n',
     '    for r in out:\n        r["times"] = times\n    _tl("final_done")\n    return out\n', 1),
    # stream_author.py: the process that runs the INT4 pass
    ("stream_author.py", '    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n    import torch\n',
     '    _t_main = __import__("time").time()\n'
     '    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n    import torch\n', 1),
    ("stream_author.py", "    store = reader.Store(list(map(str, args.roots)), threads=32, piece_mb=8)\n    try:\n",
     "    store = reader.Store(list(map(str, args.roots)), threads=32, piece_mb=8)\n"
     '    reader._tl("int4_proc_ready", import_s=round(__import__("time").time() - _t_main, 1), rows=len(rows))\n'
     "    try:\n", 1),
    ("stream_author.py", "    finally:\n        store.close()\n    offsets = np.concatenate(",
     '    finally:\n        reader._tl("int4_scored")\n        store.close()\n        reader._tl("int4_store_closed")\n'
     "    offsets = np.concatenate(", 1),
    ("stream_author.py", "    os.replace(tmp, args.out)\n\n\nif __name__",
     '    os.replace(tmp, args.out)\n    reader._tl("int4_saved")\n\n\nif __name__', 1),
    # paired_reader.py: queue, IQ3 flash and the paired features
    ("paired_reader.py", "import hashlib\nimport json\nimport os\nfrom pathlib import Path\nimport subprocess\n",
     "import hashlib\nimport json\nimport os\nfrom pathlib import Path\nimport subprocess\n" + TL, 1),
    ("paired_reader.py", "    candidates = order[: int(a.max_cover * len(frame))]\n",
     '    _tl("prepared", s=round(time.monotonic() - start, 1))\n'
     "    candidates = order[: int(a.max_cover * len(frame))]\n", 1),
    ("paired_reader.py", "        stream_command(shared, job / \"int4.npz\", roots)\n        main = check_scores(",
     '        _tl("int4_begin", rows=len(rows))\n        stream_command(shared, job / "int4.npz", roots)\n'
     '        _tl("int4_end")\n        main = check_scores(', 1),
    ("paired_reader.py", "        flash_command(a, job, shared, passages.iloc[:n])\n",
     '        _tl("flash_begin")\n        flash_command(a, job, shared, passages.iloc[:n])\n        _tl("flash_end")\n', 1),
    ("paired_reader.py", "    ll = predict(X, y, XT, len(labels))\n",
     '    _tl("paired_matrix_done")\n    ll = predict(X, y, XT, len(labels))\n    _tl("fit_done")\n', 1),
    # run_pipeline.py: one ntl-segrun call per IQ3 segment (model load vs scoring)
    ("run_pipeline.py", "import argparse\nimport glob\nimport json\nimport os\nimport re\nimport shutil\nimport struct\nimport subprocess\n",
     "import argparse\nimport glob\nimport json\nimport os\nimport re\nimport shutil\nimport struct\nimport subprocess\n" + TL, 1),
    ("run_pipeline.py", "    lines = []\n    for line in p.stdout:\n        lines.append(line)\n",
     "    lines = []\n    _ready = []\n    for line in p.stdout:\n        lines.append(line)\n"
     '        if not _ready and "context ready" in line:\n            _ready.append(round(time.time() - t0, 1))\n', 1),
    ("run_pipeline.py", "    dt = time.time() - t0\n    if p.returncode != 0:\n",
     "    dt = time.time() - t0\n"
     '    _tl("segrun", model=os.path.basename(cmd[cmd.index("--model") + 1]) if "--model" in cmd else "",'
     ' load_s=_ready[0] if _ready else None, total_s=round(dt, 1), rc=p.returncode)\n'
     "    if p.returncode != 0:\n", 1),
    # v1_stage.py: the process around the whole GLM pass
    ("v1_stage.py", "    from paired_reader import paired_read\n    sel, ll, times = paired_read(",
     '    _tl("v1_paired_begin", rows=len(ids))\n    from paired_reader import paired_read\n'
     "    sel, ll, times = paired_read(", 1),
    ("v1_stage.py", "    ll_m3_override = marginal_logodds(ll, labels)\n    sel_ids = ",
     '    _tl("v1_paired_done", **{k: round(v, 1) for k, v in times.items()})\n'
     "    ll_m3_override = marginal_logodds(ll, labels)\n    sel_ids = ", 1),
    ("v1_stage.py", "        times=times,\n        total_s=time.monotonic() - t0,\n    )\n",
     "        times=times,\n        total_s=time.monotonic() - t0,\n    )\n"
     '    _tl("v1_done", total_s=round(time.monotonic() - t0, 1))\n', 1),
]
# v1_stage.py has no helper of its own; it imports nothing from paired_reader at module level before main().
TIMING.append(("v1_stage.py", "import argparse\nimport glob\nimport json\nimport subprocess\nimport sys\nimport time\n",
               "import argparse\nimport glob\nimport json\nimport subprocess\nimport sys\nimport time\n" + TL, 1))

def _indent_guard():
    # the guard sits in an `if not FAST_COMMIT:` block, so indent the helper by 4
    body = "".join(("    " + l if l.strip() else l) for l in GUARD.splitlines(keepends=True))
    return body + '    V1_ENABLED = _stage_guard("glm", 6.0)\n'


def _apply(cells, patches):
    for marker, anchor, repl, want in patches:
        hits = [c for c in cells if c["cell_type"] == "code" and marker in "".join(c["source"])]
        if not hits:
            raise ValueError(f"no cell contains {marker!r}")
        total = 0
        for c in hits:
            text = "".join(c["source"])
            n = text.count(anchor)
            if n:
                total += n
                c["source"] = text.replace(anchor, repl).splitlines(keepends=True)
        if total != want:
            raise ValueError(f"{marker}: anchor {anchor[:60]!r} matched {total} times, expected {want}")


def patch(nb, timing=False, guard=False):
    out = json.loads(json.dumps(nb))
    cells = out["cells"]
    if timing:
        _apply(cells, TIMING)
    if guard:
        _apply(cells, [("V1_ENABLED = True\n", "    V1_ENABLED = True\n",
                        "    V1_ENABLED = True\n" + _indent_guard(), 1),
                       ("V1_ENABLED = True\n", '    kimi_report = {"status": "disabled"}\n    if USE_KIMI:\n',
                        '    kimi_report = {"status": "disabled"}\n'
                        '    USE_KIMI = USE_KIMI and _stage_guard("kimi", 6.8)\n    if USE_KIMI:\n', 1)])
    return out


def main(argv=None):
    a = list(argv if argv is not None else sys.argv[1:])
    nb = json.loads(Path(a[0]).read_text())
    Path(a[1]).write_text(json.dumps(patch(nb, "--timing" in a, "--guard" in a), indent=1) + "\n")
    print(f"wrote {a[1]}")


if __name__ == "__main__":
    main()
