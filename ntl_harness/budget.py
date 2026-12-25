"""Extrapolate a profile to the hidden-test size and tabulate the 9 h budget."""
import json

LIMIT_S = 9 * 3600
TARGET_ROWS = 4000


def _per_row(rec):
    return rec["wall_s"] / rec["rows"] if rec.get("rows") else None


def extrapolate(stages, target_rows=TARGET_ROWS):
    """Return rows with `est_s` at target_rows.

    A 'load' stage is a fixed cost. An 'infer' stage scales linearly with rows. If both
    a small and a large run of the same stage are present, the per-row slope comes from
    the difference, which removes warm-up from the estimate. Stages with `est_s_fixed`
    (measured at full scale elsewhere) are passed through unscaled.
    """
    by_name = {}
    for rec in stages:
        by_name.setdefault(rec["stage"], []).append(rec)
    out = []
    for name, recs in by_name.items():
        recs = sorted(recs, key=lambda r: r.get("rows") or 0)
        last = recs[-1]
        row = {
            "stage": name, "kind": last.get("kind", "infer"), "rows": last.get("rows"),
            "measured_s": last["wall_s"], "peak_ram_mib": max(r["peak_ram_mib"] for r in recs),
            "peak_vram_mib": max((max(r["peak_vram_mib"], default=0) for r in recs), default=0),
            "read_mib_per_s": last.get("read_mib_per_s"),
        }
        if "est_s_fixed" in last:
            row["est_s"], row["method"] = last["est_s_fixed"], "given"
        elif row["kind"] == "load":
            row["est_s"], row["method"] = last["wall_s"], "fixed"
        elif len(recs) >= 2 and recs[0]["rows"] and recs[-1]["rows"] > recs[0]["rows"]:
            slope = (recs[-1]["wall_s"] - recs[0]["wall_s"]) / (recs[-1]["rows"] - recs[0]["rows"])
            row["est_s"] = max(slope, 0) * target_rows
            row["method"] = "slope of two sizes"
        elif _per_row(last):
            row["est_s"], row["method"] = _per_row(last) * target_rows, "linear from one size"
        else:
            row["est_s"], row["method"] = last["wall_s"], "no rows given, fixed"
        out.append(row)
    return out


def budget_table(rows, limit_s=LIMIT_S, target_rows=TARGET_ROWS):
    """Markdown table plus a verdict line."""
    total = sum(r["est_s"] for r in rows)
    lines = [
        f"| Stage | Kind | Measured rows | Measured s | Est. s at {target_rows} rows | Est. h | Peak RAM GiB | Peak VRAM GiB | Method |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['kind']} | {r['rows'] if r['rows'] is not None else '-'} | {r['measured_s']:.0f} | "
            f"{r['est_s']:.0f} | {r['est_s'] / 3600:.2f} | {r['peak_ram_mib'] / 1024:.1f} | "
            f"{r['peak_vram_mib'] / 1024:.1f} | {r['method']} |"
        )
    margin = limit_s - total
    lines.append(f"| **Total** | | | | **{total:.0f}** | **{total / 3600:.2f}** | | | |")
    lines.append("")
    lines.append(
        f"Budget {limit_s / 3600:.0f} h: {'WITHIN' if margin >= 0 else 'OVER'} by {abs(margin) / 3600:.2f} h "
        f"({total / limit_s:.0%} of the limit)."
    )
    return "\n".join(lines)


def report_from_file(path, target_rows=TARGET_ROWS):
    with open(path) as f:
        data = json.load(f)
    return budget_table(extrapolate(data["stages"], target_rows), target_rows=target_rows)
