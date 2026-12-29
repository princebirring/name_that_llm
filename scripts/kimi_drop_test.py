"""CLI for the Kimi drop test.

    python scripts/kimi_drop_test.py --store oof_store/ --base blend_prekimi \
        --votes oof_store/kimi_votes.parquet --out docs/kimi_drop_result.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kimi_drop_test as kd  # noqa: E402
import replay_cv as rc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--base", required=True, help="OOF store member with the pre-Kimi blend scores")
    ap.add_argument("--votes", required=True, help="kimi votes parquet (see kimi_drop_test.py)")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--allow-leaky", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    oof, labels = kd.load_inputs(a.store, a.base, a.votes, allow_leaky=a.allow_leaky)
    res = kd.run_drop_test(oof, labels, n_seeds=a.seeds, n_boot=a.boot)
    for r in ("default", "k1", "k3"):
        x = res[r]
        print(f"{r:8s} BA full {x['ba_a']:.4f}  drop {x['ba_b']:.4f}  dBA {x['mean']:+.4f}  "
              f"seeds drop>full {x['p_pos']:.2f}  CI95 {x['ci95']}")
    print("drop ok:", res["drop_ok"], res["checks"], "frees (s):", res["frees_s"])
    if a.out:
        rc.dump_json(a.out, res)


if __name__ == "__main__":
    main()
