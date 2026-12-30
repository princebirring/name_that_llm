"""python -m ntl_harness run [--rows N]   |   python -m ntl_harness report profile.json [--rows N]"""
import argparse
import sys

from . import budget


def main(argv=None):
    p = argparse.ArgumentParser(prog="ntl_harness")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--rows", type=int, default=None, help="repeat/augment test to this many rows (profiling)")
    r.add_argument("--out", default=None)
    g = sub.add_parser("report")
    g.add_argument("profile")
    g.add_argument("--rows", type=int, default=4000)
    k = sub.add_parser("log", help="per-stage numbers from a Kaggle kernel log JSON")
    k.add_argument("log")
    k.add_argument("--rows", type=int, default=4000)
    a = p.parse_args(argv)
    if a.cmd == "log":
        import json

        from . import kaggle_log as kl

        ev = kl.load_events(a.log)
        readers = kl.parse_bicl_smoke(ev)
        print(json.dumps({"mount_check_s": kl.mount_check_seconds(ev), "readers": readers,
                          f"extrapolated_{a.rows}_rows": kl.extrapolate_bicl(readers, a.rows)}, indent=1))
        return 0
    if a.cmd == "report":
        print(budget.report_from_file(a.profile, a.rows))
        return 0
    from . import members, runner

    runner.run([members.char_nb()], rows=a.rows, out_dir=a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
