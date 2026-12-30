import json

import numpy as np
import pandas as pd
import pytest

from ntl_harness import members
from ntl_harness.inputs import Member, MissingInputError
from ntl_harness.runner import Spec, run
from ntl_harness.validate import check_submission

QUIET = dict(log=lambda *_: None, profile_interval=0.05)


def test_end_to_end_produces_valid_submission(comp, tmp_path):
    root, test = comp
    sub = run([members.char_nb()], **QUIET)
    out = tmp_path / "working"
    assert (out / "submission.parquet").exists()
    train = pd.read_csv(root / "competitions/name-that-llm/train.csv")
    assert check_submission(out / "submission.parquet", test["id"], sorted(train["model"].unique())) == []
    assert sub["model"].tolist() == ["alpha", "beta", "gamma"] * 4  # separable toy data
    prof = json.loads((out / "profile.json").read_text())
    assert [s["stage"] for s in prof["stages"]] == ["char_nb:load", "char_nb:infer"]
    assert "Total" in (out / "budget.md").read_text()


def test_flat_mount_layout_also_works(tmp_path, monkeypatch):
    from conftest import make_comp

    root = tmp_path / "flat"
    make_comp(root, layout="flat")
    monkeypatch.setenv("NTL_INPUT_ROOT", str(root))
    monkeypatch.setenv("NTL_WORKING_DIR", str(tmp_path / "w"))
    run([members.char_nb()], **QUIET)
    assert (tmp_path / "w" / "submission.parquet").exists()


def test_missing_member_input_fails_loudly_before_any_compute(comp, tmp_path):
    called = []
    needs = Spec(Member("big_model", ["models/x/big/1", "big"], {"model.safetensors": 10}),
                 lambda ctx: called.append(1))
    also = Spec(Member("other", ["other"], {"w.bin": None}), lambda ctx: called.append(2))
    with pytest.raises(MissingInputError) as e:
        run([needs, also], **QUIET)
    assert "2 of 3 inputs missing" in str(e.value)
    assert "big_model" in str(e.value) and "other" in str(e.value)
    assert not called
    assert not (tmp_path / "working" / "submission.parquet").exists()


def test_missing_competition_data_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("NTL_INPUT_ROOT", str(tmp_path / "empty"))
    monkeypatch.setenv("NTL_WORKING_DIR", str(tmp_path / "w"))
    with pytest.raises(MissingInputError, match="competition"):
        run([members.char_nb()], **QUIET)


def test_wrong_size_member_file_is_detected(comp):
    root, _ = comp
    d = root / "models" / "m"
    d.mkdir(parents=True)
    (d / "w.bin").write_bytes(b"1234")
    spec = Spec(Member("m", ["models/m"], {"w.bin": 5}), lambda ctx: None)
    with pytest.raises(MissingInputError, match="has 4 bytes, expected 5"):
        run([spec], **QUIET)


def test_bad_member_output_rejected_and_nothing_written(comp, tmp_path):
    bad = Spec(Member("bad", [], {}), lambda ctx: np.zeros((1, 1)))
    with pytest.raises(ValueError, match="bad probability array"):
        run([bad], **QUIET)
    assert not (tmp_path / "working" / "submission.parquet").exists()


def test_invalid_submission_is_removed(comp, tmp_path, monkeypatch):
    import ntl_harness.runner as runner

    monkeypatch.setattr(runner, "check_submission", lambda *a, **k: ["forced failure"])
    with pytest.raises(ValueError, match="file removed"):
        run([members.char_nb()], **QUIET)
    assert not (tmp_path / "working" / "submission.parquet").exists()


def test_scaled_run_leaves_real_submission_alone_and_profiles_4000_rows(comp, tmp_path):
    out = tmp_path / "working"
    run([members.char_nb()], rows=4000, **QUIET)
    assert (out / "submission_scaled.parquet").exists() and not (out / "submission.parquet").exists()
    prof = json.loads((out / "profile.json").read_text())
    assert prof["meta"]["test_rows"] == 4000
    infer = [s for s in prof["stages"] if s["stage"].endswith("infer")][0]
    assert infer["rows"] == 4000 and infer["wall_s"] > 0


def test_validate_catches_each_defect(tmp_path):
    p = tmp_path / "s.parquet"
    ids, labels = ["1", "2"], ["a", "b"]

    def chk(df):
        df.to_parquet(p, index=False)
        return check_submission(p, ids, labels)

    assert chk(pd.DataFrame({"id": ids, "model": ["a", "b"]})) == []
    assert chk(pd.DataFrame({"id": ids, "model": ["a", None]}))
    assert chk(pd.DataFrame({"id": ["1", "1"], "model": ["a", "b"]}))
    assert chk(pd.DataFrame({"id": ids, "model": ["a", "zzz"]}))
    assert chk(pd.DataFrame({"id": ["1"], "model": ["a"]}))
    assert chk(pd.DataFrame({"id": ["2", "1"], "model": ["a", "b"]}))
    assert chk(pd.DataFrame({"id": ids, "m": ["a", "b"]}))


def test_cli_log_and_report(tmp_path, capsys):
    from pathlib import Path

    from ntl_harness.__main__ import main

    fix = Path(__file__).parent / "fixtures" / "g0_preview_log_excerpt.json"
    assert main(["log", str(fix)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["readers"]["bicl_phi4"]["load_s"] == 88 and "extrapolated_4000_rows" in out


def test_partial_profile_written_when_a_member_fails(comp, tmp_path):
    ok = members.char_nb()

    def boom(ctx):
        raise RuntimeError("member crashed")

    bad = Spec(Member("bad", ["competitions/name-that-llm"], {}), boom)
    with pytest.raises(RuntimeError, match="member crashed"):
        run([ok, bad], **QUIET)
    out = tmp_path / "working"
    prof = json.loads((out / "profile.json").read_text())
    assert prof["meta"]["partial"] is True
    assert [s["stage"] for s in prof["stages"]] == ["char_nb:load", "char_nb:infer", "bad:infer"]
    assert prof["stages"][-1]["error"]
    assert not (out / "submission.parquet").exists()
    assert "telemetry_modes" in prof
