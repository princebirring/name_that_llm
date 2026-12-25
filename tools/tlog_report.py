"""Summarise the `tlog.jsonl` written by tools/runtime_patch.py --timing (PRI-27).

    python tools/tlog_report.py tlog.jsonl [--json]

Prints seconds between the GLM-stage events (INT4 pass, IQ3 flash pass, features and fit), the INT4
per-layer totals (wait on reads, dequantisation) and, for each flash segment, how much of the
`ntl-segrun` call was model load (up to its `context ready` line) and how much scoring.
"""
import json
import sys
from pathlib import Path


def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a line cut by a kill; the rest are intact
    return sorted(rows, key=lambda r: r["t"])


def first(rows, ev):
    return next((r for r in rows if r["ev"] == ev), None)


def last(rows, ev):
    return next((r for r in reversed(rows) if r["ev"] == ev), None)


def gap(rows, a, b):
    x, y = first(rows, a), last(rows, b)
    return None if x is None or y is None else round(y["t"] - x["t"], 1)


def summarise(rows):
    layers = [r for r in rows if r["ev"] == "layer"]
    segs = [r for r in rows if r["ev"] == "segrun"]
    out = {
        "stage_s": gap(rows, "v1_paired_begin", "v1_done"),
        "prepare_s": gap(rows, "v1_paired_begin", "int4_begin"),
        "int4_total_s": gap(rows, "int4_begin", "int4_end"),
        "int4_process_start_s": gap(rows, "int4_begin", "int4_proc_ready"),
        "int4_states_embed_s": gap(rows, "run_groups_begin", "embed_done"),
        "int4_layers_s": gap(rows, "embed_done", "layers_done"),
        "int4_final_head_s": gap(rows, "layers_done", "final_done"),
        "int4_store_close_s": gap(rows, "int4_scored", "int4_store_closed"),
        "int4_save_s": gap(rows, "int4_store_closed", "int4_saved"),
        "int4_after_process_s": gap(rows, "int4_saved", "int4_end"),
        "flash_total_s": gap(rows, "flash_begin", "flash_end"),
        "features_fit_s": gap(rows, "flash_end", "fit_done"),
        "int4_layers": len(layers),
        "int4_wait_s": layers[-1]["wait"] if layers else None,
        "int4_deq_s": layers[-1]["deq"] if layers else None,
        "int4_read_gb": layers[-1]["read_gb"] if layers else None,
        "int4_read_s": layers[-1]["read_s"] if layers else None,
        "flash_segments": [
            {"model": s.get("model"), "load_s": s.get("load_s"), "total_s": s.get("total_s"),
             "score_s": None if s.get("load_s") is None else round(s["total_s"] - s["load_s"], 1)}
            for s in segs
        ],
    }
    loads = [s["load_s"] for s in segs if s.get("load_s") is not None]
    out["flash_load_s"] = round(sum(loads), 1) if loads else None
    out["flash_segrun_s"] = round(sum(s["total_s"] for s in segs), 1) if segs else None
    if layers:
        out["int4_slowest_layer_s"] = max(r["s"] for r in layers)
    return out


def main(argv=None):
    a = list(argv if argv is not None else sys.argv[1:])
    s = summarise(load(a[0]))
    if "--json" in a:
        print(json.dumps(s, indent=1))
        return
    for k, v in s.items():
        if k != "flash_segments":
            print(f"{k:24s} {v}")
    for i, g in enumerate(s["flash_segments"]):
        print(f"flash segment {i + 1}: load {g['load_s']} s, score {g['score_s']} s, call {g['total_s']} s ({g['model']})")


if __name__ == "__main__":
    main()
