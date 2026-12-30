"""Per-stage wall time, peak RAM, peak VRAM and bytes read from disk.

Stdlib only. VRAM comes from `nvidia-smi` (all processes on each GPU, which also covers
subprocess stages such as the fork's infer.py); RAM from /proc or psutil when present.
Disk reads come from /proc/self/io plus psutil's system counters when present, so a
stage that waits on slow input mounts shows low MB/s with a long wall time.
"""
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager


def telemetry_modes():
    """Which sources the RAM and read counters use: 'process tree' / 'system' need psutil.

    Without psutil, RAM covers this process only (it misses subprocess stages such as the
    fork's infer.py) and reads are this process's /proc/self/io, so figures are under-reported.
    """
    try:
        import psutil  # noqa: F401

        return {"ram": "process tree", "read": "system"}
    except ImportError:
        return {"ram": "this process only (psutil missing, under-reports subprocesses)",
                "read": "this process only (psutil missing, under-reports)"}


def _warn_if_degraded(log=print):
    modes = telemetry_modes()
    if not modes["ram"].startswith("process tree"):
        log(f"[profile] WARNING: psutil unavailable; RAM = {modes['ram']}; reads = {modes['read']}")
    return modes


def gpu_mem_mib():
    """Used MiB per GPU, [] when there is no GPU or nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode:
            return []
        return [float(x) for x in out.stdout.split() if x.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def ram_used_mib():
    """Resident memory of this process tree is not portable; report this process RSS and system use."""
    try:
        import psutil

        proc = psutil.Process()
        total = proc.memory_info().rss + sum(
            c.memory_info().rss for c in proc.children(recursive=True) if c.is_running()
        )
        return total / 2**20
    except Exception:
        pass
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1024 if os.uname().sysname != "Darwin" else peak / 2**20
    except Exception:
        return 0.0


def read_bytes():
    """Bytes read from storage so far (system-wide when psutil exists, else this process)."""
    try:
        import psutil

        counters = psutil.disk_io_counters()
        if counters:
            return counters.read_bytes
    except Exception:
        pass
    try:
        with open("/proc/self/io") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


class StageProfiler:
    """Collects one record per stage. Use `with prof.stage("name", rows=n): ...`."""

    def __init__(self, interval=2.0, gpu_fn=gpu_mem_mib, ram_fn=ram_used_mib, read_fn=read_bytes):
        self.interval = interval
        self.gpu_fn, self.ram_fn, self.read_fn = gpu_fn, ram_fn, read_fn
        self.records = []
        self.started = time.time()
        self.modes = _warn_if_degraded()

    @contextmanager
    def stage(self, name, rows=None, kind="infer", **extra):
        """kind: 'load' (fixed cost, does not scale with rows) or 'infer' (scales with rows)."""
        peak = {"ram": self.ram_fn(), "gpu": list(self.gpu_fn())}
        stop = threading.Event()

        def sample():
            while not stop.wait(self.interval):
                self._fold(peak)

        thread = threading.Thread(target=sample, daemon=True)
        read0, t0 = self.read_fn(), time.time()
        thread.start()
        error = None
        try:
            yield
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            stop.set()
            thread.join(timeout=self.interval + 5)
            self._fold(peak)
            wall = time.time() - t0
            read_mib = (self.read_fn() - read0) / 2**20
            record = {
                "stage": name, "kind": kind, "rows": rows, "wall_s": round(wall, 3),
                "peak_ram_mib": round(peak["ram"], 1),
                "peak_vram_mib": [round(v, 1) for v in peak["gpu"]],
                "read_mib": round(read_mib, 1),
                "read_mib_per_s": round(read_mib / wall, 2) if wall > 0 else 0.0,
                "error": error,
            }
            record.update(extra)
            self.records.append(record)

    def _fold(self, peak):
        peak["ram"] = max(peak["ram"], self.ram_fn())
        gpu = list(self.gpu_fn())
        if len(gpu) > len(peak["gpu"]):
            peak["gpu"] += [0.0] * (len(gpu) - len(peak["gpu"]))
        for i, v in enumerate(gpu):
            peak["gpu"][i] = max(peak["gpu"][i], v)

    def to_json(self, path, **meta):
        payload = {"started": self.started, "total_wall_s": round(time.time() - self.started, 3),
                   "telemetry_modes": self.modes, "meta": meta, "stages": self.records}
        with open(path, "w") as f:
            json.dump(payload, f, indent=1)
        return payload


class Timeline:
    """Background sampler for a long notebook we do not want to edit stage by stage.

    Appends one JSON line per interval: seconds since start, RAM MiB (process tree), VRAM MiB per
    GPU, cumulative MiB read from disk. `window_peaks` then reads off any stage window, for
    example the start/end times of a stage taken from the kernel log.
    """

    def __init__(self, path, interval=10.0, gpu_fn=gpu_mem_mib, ram_fn=ram_used_mib, read_fn=read_bytes):
        self.path, self.interval = path, interval
        self.gpu_fn, self.ram_fn, self.read_fn = gpu_fn, ram_fn, read_fn
        self._stop = threading.Event()
        self._thread = None
        self.t0 = None
        self.modes = _warn_if_degraded()

    def _sample(self, f):
        row = {"t": round(time.time() - self.t0, 1), "ram_mib": round(self.ram_fn(), 1),
               "vram_mib": self.gpu_fn(), "read_mib": round(self.read_fn() / 2**20, 1)}
        f.write(json.dumps(row) + "\n")
        f.flush()

    def start(self):
        self.t0 = time.time()

        def loop():
            with open(self.path, "w") as f:
                self._sample(f)
                while not self._stop.wait(self.interval):
                    self._sample(f)
                self._sample(f)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 5)


def load_timeline(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def window_peaks(samples, start, end):
    """Peak RAM, peak VRAM per GPU and mean read MiB/s between two times (seconds since start)."""
    win = [s for s in samples if start <= s["t"] <= end]
    if not win:
        return None
    gpus = max(len(s["vram_mib"]) for s in win)
    peak_vram = [max((s["vram_mib"][i] if i < len(s["vram_mib"]) else 0) for s in win) for i in range(gpus)]
    span = win[-1]["t"] - win[0]["t"]
    rate = (win[-1]["read_mib"] - win[0]["read_mib"]) / span if span > 0 else 0.0
    return {"peak_ram_mib": max(s["ram_mib"] for s in win), "peak_vram_mib": peak_vram,
            "read_mib_per_s": round(rate, 2), "seconds": round(span, 1)}
