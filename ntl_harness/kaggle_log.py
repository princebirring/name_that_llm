"""Read per-stage numbers out of a Kaggle kernel log (the JSON list from `kaggle kernels output`).

Works on logs we already have, including G0 preview runs, without re-running anything.
"""
import json
import re

SMOKE_OK = re.compile(r"bicl smoke ok: (\S+) accuracy ([\d.]+) on (\d+) train rows, (\d+) s")
LOAD = re.compile(r"bicl (\S+): .*?(\d+) tokens, load (\d+) s")
INFER = re.compile(r"bicl (\S+): (\d+) texts, .*?(\d+) tokens at (\d+) tok/s, (\d+) s")
GPU = re.compile(r"bicl base (?:\(NF4\) )?\S+ layers \d+ gpu GiB \[([\d., ]+)\]")
VERIFIED = re.compile(r"Verified (\d+) data, output and model mounts")


def load_events(path):
    with open(path) as f:
        return json.load(f)


def _lines(events):
    """(time, text) for each log line, with consecutive exact duplicates dropped."""
    seen, out = set(), []
    for ev in events:
        for line in ev.get("data", "").splitlines():
            key = (round(ev["time"], 1), line)
            if key in seen:
                continue
            seen.add(key)
            out.append((ev["time"], line))
    return out


def parse_bicl_smoke(events):
    """Per-reader load/infer seconds, throughput and GPU memory from a bicl smoke run."""
    readers, last_gpu, order = {}, None, []
    for _t, line in _lines(events):
        m = GPU.search(line)
        if m:
            last_gpu = [float(x) for x in m.group(1).split(",")]
            continue
        m = LOAD.search(line)
        if m:
            name = m.group(1)
            readers.setdefault(name, {})["load_s"] = int(m.group(3))
            readers[name]["gpu_gib"] = last_gpu
            if name not in order:
                order.append(name)
            continue
        m = INFER.search(line)
        if m:
            r = readers.setdefault(m.group(1), {})
            r.update(texts=int(m.group(2)), tokens=int(m.group(3)), tok_per_s=int(m.group(4)), infer_s=int(m.group(5)))
            continue
        m = SMOKE_OK.search(line)
        if m:
            r = readers.setdefault(m.group(1), {})
            r.update(accuracy=float(m.group(2)), smoke_rows=int(m.group(3)), smoke_total_s=int(m.group(4)))
    return {name: readers[name] for name in order}


def mount_check_seconds(events):
    """Seconds between the last log line before the mount check and its 'Verified N ... mounts' line."""
    prev = None
    for t, line in _lines(events):
        if VERIFIED.search(line):
            return round(t - prev, 1) if prev is not None else None
        if line.strip():
            prev = t
    return None


def extrapolate_bicl(readers, rows=4000, avg_tokens_per_text=None):
    """Estimate full-test seconds per reader from smoke throughput: load + tokens / tok_per_s.

    Smoke throughput includes warm-up on a tiny batch, so treat this as an upper-ish bound
    for steady state; the real value needs a full run.
    """
    out = {}
    for name, r in readers.items():
        if not {"tokens", "texts", "tok_per_s", "load_s"} <= r.keys():
            continue
        per_text = avg_tokens_per_text or r["tokens"] / r["texts"]
        infer = per_text * rows / r["tok_per_s"]
        out[name] = {"load_s": r["load_s"], "est_infer_s": round(infer), "est_total_s": round(r["load_s"] + infer)}
    return out


PREVIEW = re.compile(r"Exact public format preview")


def stage_windows(events):
    """Stage windows in log seconds: setup (to the mount check), then one per smoke-tested reader.

    The timeline starts in the first cell, a second or two before the 'Exact public format
    preview' line, which is used as zero, so windows carry about +-2 s of alignment error.
    """
    zero = verified = None
    ends = []
    for t, line in _lines(events):
        if zero is None and PREVIEW.search(line):
            zero = t
        elif verified is None and VERIFIED.search(line):
            verified = t
        m = SMOKE_OK.search(line)
        if m and m.group(1) not in [n for n, _ in ends]:
            ends.append((m.group(1), t))
    if zero is None or verified is None:
        return {}
    wins, start = {"setup (inputs, mount check)": (0.0, verified - zero)}, verified - zero
    for name, t in ends:
        wins[name] = (start, t - zero)
        start = t - zero
    return wins
