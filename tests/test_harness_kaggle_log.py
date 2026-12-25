import json
from pathlib import Path

from ntl_harness.kaggle_log import extrapolate_bicl, mount_check_seconds, parse_bicl_smoke

FIX = Path(__file__).parent / "fixtures" / "g0_preview_log_excerpt.json"


def events():
    return json.loads(FIX.read_text())


def test_parse_g0_smoke_numbers():
    r = parse_bicl_smoke(events())
    assert list(r) == ["bicl_phi4", "bicl_q14", "bicl_mistral"]
    assert r["bicl_phi4"]["load_s"] == 88 and r["bicl_phi4"]["smoke_total_s"] == 131
    assert r["bicl_q14"]["load_s"] == 93 and r["bicl_q14"]["smoke_total_s"] == 120
    assert r["bicl_mistral"]["load_s"] == 331 and r["bicl_mistral"]["smoke_total_s"] == 368
    assert r["bicl_mistral"]["tok_per_s"] == 359 and r["bicl_phi4"]["gpu_gib"] == [12.7, 12.7]
    assert r["bicl_mistral"]["gpu_gib"] == [7.07, 5.82]


def test_mount_check_and_extrapolation():
    assert 3 <= mount_check_seconds(events()) <= 4
    est = extrapolate_bicl(parse_bicl_smoke(events()), rows=4000)
    assert est["bicl_phi4"]["est_infer_s"] == round(8284 / 53 * 4000 / 614)
    assert est["bicl_mistral"]["est_total_s"] > est["bicl_phi4"]["est_total_s"]


def test_stage_windows_and_peaks_from_timeline():
    from ntl_harness.kaggle_log import stage_windows
    from ntl_harness.profile import window_peaks

    wins = stage_windows(events())
    assert list(wins) == ["setup (inputs, mount check)", "bicl_phi4", "bicl_q14", "bicl_mistral"]
    assert wins["bicl_phi4"][0] == wins["setup (inputs, mount check)"][1]
    assert wins["bicl_mistral"][1] > wins["bicl_q14"][1] > wins["bicl_phi4"][1]
    samples = [{"t": float(t), "ram_mib": 100 + t, "vram_mib": [t, t / 2], "read_mib": t * 10} for t in range(0, 700)]
    p = window_peaks(samples, *wins["bicl_q14"])
    assert p["read_mib_per_s"] == 10.0 and p["peak_vram_mib"][0] <= wins["bicl_q14"][1]
