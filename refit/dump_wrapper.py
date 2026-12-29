"""Run the fork's own `v1_stage.main()` unchanged, except that the head fit is replaced by a
dump of the 115-column test matrix (`XT`) that the fork would have fed to its head.

Usage (inside the Kaggle kernel, same CLI as the fork notebook):
    REFIT_DUMP=/path/xt.npy python dump_wrapper.py /kaggle/temp/v1/v1_stage.py <v1_stage args...>
Everything before the head (token queue, INT4 GLM-5.3 and IQ3 Flash passes, feature
construction, token limit) is the shipped code path. Steps after the head may fail; the
driver only needs the dump and report.json (status paired_complete, n_selected).
"""
import importlib.util
import os
import sys

import numpy as np


def _allow_pickle_load():
    """The fork reads `final_logits.npz` with an explicit allow_pickle=False, but pandas<3 hands us
    object-dtype ids. Force allow_pickle=True for np.load calls made inside this process (our own
    files only); a default patch would not help because the fork passes the flag explicitly."""
    real = np.load

    def load(*args, **kw):
        kw["allow_pickle"] = True
        return real(*args, **kw)

    np.load = load
    return real


def main():
    _allow_pickle_load()
    stage = os.path.abspath(sys.argv[1])
    sys.path.insert(0, os.path.dirname(stage))
    spec = importlib.util.spec_from_file_location("v1_stage", stage)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dump = os.environ["REFIT_DUMP"]

    def dump_head(X_tr, y, X_te, classes):
        np.save(dump, np.asarray(X_te, dtype=np.float64))
        return np.full((len(X_te), classes), -np.log(classes))

    mod.predict_pb115 = dump_head
    sys.argv = [stage] + sys.argv[2:]
    mod.main()


if __name__ == "__main__":
    main()
