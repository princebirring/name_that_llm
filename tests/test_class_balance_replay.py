import sys
from pathlib import Path

import numpy as np

# the script prepends scripts/ to sys.path; restore it so other tests' imports are unaffected
_path, _mods = list(sys.path), set(sys.modules)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import class_balance_replay as cb  # noqa: E402

sys.path[:] = _path
for _m in set(sys.modules) - _mods - {"class_balance_replay"}:
    if getattr(sys.modules[_m], "__file__", "") and "/scripts/" in sys.modules[_m].__file__:
        del sys.modules[_m]


def _P(n=300, c=18, seed=0):
    r = np.random.default_rng(seed)
    P = r.dirichlet(np.ones(c) * 0.3, n)
    return P


def test_strength_zero_is_log_p():
    P = _P()
    prior = np.full(18, 1 / 18)
    z = cb.sinkhorn_scores(P, prior, 0.0, 1.0)
    assert np.allclose(z, np.log(P + 1e-12))


def test_full_target_equalises_shares():
    P = _P()
    prior = np.full(18, 1 / 18)
    z = cb.sinkhorn_scores(P, prior, 1.0, 1.0)
    share = np.bincount(z.argmax(1), minlength=18) / len(z)
    base = np.bincount(P.argmax(1), minlength=18) / len(P)
    assert share.std() < base.std()


def test_decider_returns_labels():
    labels = [f"c{i}" for i in range(18)]
    import pandas as pd
    P = _P(60)
    df = pd.DataFrame(np.log(P), columns=[f"lp_{l}" for l in labels])
    d = cb.make_decider(labels, list(df.columns), 0.75, 1.0)
    out = d(df, pd.Series(labels * 3))
    assert len(out) == 60 and set(out) <= set(labels)
