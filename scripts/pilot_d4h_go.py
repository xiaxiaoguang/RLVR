"""Report the fixed d2-L / d4-H pilot go criterion after the label merge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from rlvr import pilot  # noqa: E402
from rlvr.config import load_config, resolve  # noqa: E402

CELLS = [(2, "L"), (4, "H")]
SECONDARY_CELLS = [(2, "mixed"), (2, "H")]
MIN_MATCHED = 500


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("merged_labels", help="merged pilot label parquet from merge_labels.py")
    ap.add_argument("old_pilot", help="original pilot.json with the d2-L / d4-H pair")
    ap.add_argument("ckpt", help="original checkpoint directory with run_config.yaml")
    ap.add_argument("--out", required=True, help="new pilot_go.json path")
    args = ap.parse_args(argv)

    merged_path = resolve(args.merged_labels)
    pilot_path = resolve(args.old_pilot)
    ckpt = resolve(args.ckpt)
    config_path = ckpt / "run_config.yaml"
    out = resolve(args.out)
    p_range = load_config(config_path)["gate"]["p_range"]
    old = json.loads(pilot_path.read_text())
    model_id = ckpt.name
    if old["model_id"] != model_id or old["p_range"] != p_range or old["min_matched"] != MIN_MATCHED:
        ap.error("original pilot must match the checkpoint model, gate.p_range and pilot minimum")

    d_name, e_name = (pilot.cell_name(*cell) for cell in CELLS)
    matches = [pair for pair in old["pairs"] if (pair["d"], pair["e"]) == (d_name, e_name)]
    if len(matches) != 1:
        ap.error(f"{pilot_path} must contain exactly one pair for {d_name} / {e_name}")
    pair = {"d": CELLS[0], "e": CELLS[1], "score": matches[0]["calib_score"]}

    pool = pd.read_parquet(merged_path)
    if set(pool["model_id"]) != {model_id}:
        ap.error(f"{merged_path} must contain labels for {model_id} only")
    if pool["pid"].isna().any() or pool["pid"].duplicated().any():
        ap.error(f"{merged_path} contains a missing or duplicate PID")

    report = pilot.report(pool, CELLS, [pair], p_range, MIN_MATCHED)
    supply = report["pairs"][0]["shared_mix_supply"]
    for cell in report["cells"].values():
        cell["shared_mix_supply"] = supply

    reference_cells = pilot.report(pool, SECONDARY_CELLS, [], p_range, MIN_MATCHED)["cells"]
    e_stats = report["cells"][e_name]
    secondary = []
    for name, stats in reference_cells.items():
        secondary.append({
            "d": name,
            "e": e_name,
            "shared_mix_supply": pilot.shared_mix_supply(stats["n_in_range_by_len"], e_stats["n_in_range_by_len"]),
            "n_in_range": {name: stats["n_in_range"], e_name: e_stats["n_in_range"]},
        })

    result = {
        "model_id": model_id,
        "inputs": {"merged_labels": str(merged_path), "old_pilot": str(pilot_path), "config": str(config_path)},
        **report,
        "secondary": secondary,
    }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("x", encoding="utf-8") as f:
            f.write(payload)
    except FileExistsError:
        ap.error(f"{out} exists; not replaced")
    print(f"go={report['go']} shared_mix_supply={supply} min_matched={MIN_MATCHED} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
