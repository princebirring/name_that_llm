"""Resolve Kaggle inputs across mount layouts and fail loudly on anything missing.

Kaggle has mounted the same input at different paths over time, for example
/kaggle/input/datasets/<owner>/<slug> and the flat /kaggle/input/<slug>. A silent
fallback to the wrong place cost a leaderboard entry (k1ngW, -0.007), so every
member is resolved explicitly, logged, and all problems are reported together.
"""
import glob
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_INPUT_ROOT = "/kaggle/input"


class MissingInputError(RuntimeError):
    """One or more required inputs were not found or are incomplete."""


@dataclass
class Member:
    """A required input.

    candidates: paths relative to the input root, or glob patterns, tried in order.
    files: required files under the chosen folder, as {relative_path: expected_size or None}.
    An empty candidates list means the member needs no attached input.
    """

    name: str
    candidates: list
    files: dict = field(default_factory=dict)


def input_root():
    return Path(os.environ.get("NTL_INPUT_ROOT", DEFAULT_INPUT_ROOT))


def _expand(root, candidate):
    pattern = str(root / candidate)
    if any(ch in candidate for ch in "*?["):
        return sorted(Path(p) for p in glob.glob(pattern))
    return [root / candidate]


def check_folder(folder, files):
    """Return a list of problems with `folder` (empty if it is complete)."""
    if not folder.is_dir():
        return [f"{folder} is not a directory"]
    problems = []
    for rel, size in files.items():
        path = folder / rel
        if not path.is_file():
            problems.append(f"missing file {path}")
        elif size is not None and path.stat().st_size != size:
            problems.append(f"{path} has {path.stat().st_size} bytes, expected {size}")
        elif path.stat().st_size == 0:
            problems.append(f"{path} is empty")
    return problems


def resolve_member(member, root=None, log=print):
    """Return the first folder that holds every required file, or raise."""
    root = Path(root) if root else input_root()
    if not member.candidates:  # needs nothing beyond the competition data
        return None
    tried = []
    for candidate in member.candidates:
        for folder in _expand(root, candidate):
            problems = check_folder(folder, member.files)
            if not problems:
                log(f"[inputs] LOADED {member.name} -> {folder}")
                return folder
            tried.append(f"{folder}: {problems[0]}" + (f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""))
        if not _expand(root, candidate):
            tried.append(f"{root / candidate}: no match")
    raise MissingInputError(f"{member.name}: not found. Tried:\n  " + "\n  ".join(tried))


def resolve_all(members, root=None, log=print):
    """Resolve every member; raise one error naming all that failed."""
    found, errors = {}, []
    for member in members:
        try:
            found[member.name] = resolve_member(member, root, log)
        except MissingInputError as exc:
            errors.append(str(exc))
            log(f"[inputs] MISSING {member.name}")
    if errors:
        raise MissingInputError(f"{len(errors)} of {len(members)} inputs missing:\n" + "\n".join(errors))
    log(f"[inputs] verified {len(found)} inputs")
    return found


def competition_member(slug="name-that-llm"):
    """The competition data: train.csv and test.csv under either known layout."""
    return Member(
        "competition",
        [f"competitions/{slug}", slug],
        {"train.csv": None, "test.csv": None},
    )
