import pytest

from ntl_harness.inputs import Member, MissingInputError, competition_member, resolve_all, resolve_member


def put(root, rel, files):
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(content)
    return d


def test_resolves_either_layout(tmp_path):
    m = Member("w", ["datasets/o/w", "w"], {"a.bin": 3})
    put(tmp_path, "datasets/o/w", {"a.bin": b"abc"})
    assert resolve_member(m, tmp_path, log=lambda *_: None) == tmp_path / "datasets/o/w"
    flat = tmp_path / "flat"
    put(flat, "w", {"a.bin": b"abc"})
    assert resolve_member(m, flat, log=lambda *_: None) == flat / "w"


def test_glob_candidate(tmp_path):
    put(tmp_path, "datasets/pbirring/ntl-pri12-pool", {"manifest.json": b"{}"})
    m = Member("pool", ["datasets/*/ntl-pri12-pool", "ntl-pri12-pool"], {"manifest.json": None})
    assert resolve_member(m, tmp_path, log=lambda *_: None).name == "ntl-pri12-pool"


def test_missing_folder_raises_with_tried_paths(tmp_path):
    with pytest.raises(MissingInputError) as e:
        resolve_member(Member("w", ["datasets/o/w", "w"], {"a": None}), tmp_path, log=lambda *_: None)
    assert "datasets/o/w" in str(e.value) and str(tmp_path / "w") in str(e.value)


def test_missing_file_wrong_size_and_empty_are_all_caught(tmp_path):
    put(tmp_path, "w", {"a.bin": b"abc", "empty.bin": b""})
    for files in ({"nope.bin": None}, {"a.bin": 99}, {"empty.bin": None}):
        with pytest.raises(MissingInputError):
            resolve_member(Member("w", ["w"], files), tmp_path, log=lambda *_: None)


def test_glob_with_no_match_raises(tmp_path):
    with pytest.raises(MissingInputError, match="no match"):
        resolve_member(Member("p", ["datasets/*/p"], {}), tmp_path, log=lambda *_: None)


def test_resolve_all_reports_every_missing_member(tmp_path):
    put(tmp_path, "ok", {"a": b"x"})
    members = [Member("ok", ["ok"], {"a": None}), Member("bad1", ["b1"], {}), Member("bad2", ["b2"], {})]
    logs = []
    with pytest.raises(MissingInputError) as e:
        resolve_all(members, tmp_path, log=logs.append)
    msg = str(e.value)
    assert "2 of 3 inputs missing" in msg and "bad1" in msg and "bad2" in msg
    assert any("LOADED ok" in l for l in logs) and any("MISSING bad1" in l for l in logs)


def test_competition_member_both_layouts(tmp_path):
    for layout in ("competitions/name-that-llm", "name-that-llm"):
        root = tmp_path / layout.replace("/", "_")
        put(root, layout, {"train.csv": b"x", "test.csv": b"y"})
        assert resolve_member(competition_member(), root, log=lambda *_: None).name == "name-that-llm"
