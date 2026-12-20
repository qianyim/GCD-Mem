#!/usr/bin/env python3
"""Run memory capacity evaluation at first recurrence (Section VI-D, Table VI & Fig. 7)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gcd_mem.data import ADSBFederatedStream
from gcd_mem.trainer import GCDMemConfig, GCDMemFederatedTrainer

VALIDATION_EDGES = [f"E{i:02d}" for i in range(8)]      # 8 validation edge servers
HELDOUT_EDGES = [f"E{i:02d}" for i in range(8, 17)]     # 9 held-out edge servers


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("ADSBiq", "Pirolley"), default="ADSBiq")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--setting", choices=("drift_only", "non_iid_drift"), default="non_iid_drift")
    p.add_argument("--modes", type=int, choices=(3, 5, 10), default=5)
    p.add_argument("--slots", type=int, nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--split", choices=("validation", "heldout"), default="heldout")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    edges = VALIDATION_EDGES if args.split == "validation" else HELDOUT_EDGES
    stream = ADSBFederatedStream(
        args.data_root / args.dataset,
        setting=args.setting,
        num_modes=args.modes,
        edges_subset=edges,
    )

    out = {}
    for n_slots in args.slots:
        f1s, recalls, kibs = [], [], []
        for seed in args.seeds:
            cfg = GCDMemConfig(
                backbone="lstm",
                variant="full",
                seed=seed,
                memory_slots=n_slots,
                max_rounds=args.max_rounds,
                device=args.device,
            )
            res = GCDMemFederatedTrainer(stream, cfg).run()
            f1s.append(res["macro_f1"])
            if res["first_recurrence_recall"] is not None:
                recalls.append(res["first_recurrence_recall"])
            kibs.append(res["max_edge_prototype_kib"])
            rec_str = f"{res['first_recurrence_recall']:.2f}%" if res["first_recurrence_recall"] is not None else "N/A"
            print(
                f"[{args.dataset} | {args.setting} | modes={args.modes} | n={n_slots} | seed={seed}] "
                f"Macro-F1={res['macro_f1']:.2f}%, First-Recurrence Recall={rec_str}"
            )
        out[str(n_slots)] = {
            "macro_f1_mean": float(np.mean(f1s)),
            "first_recurrence_recall_mean": float(np.mean(recalls)) if recalls else None,
            "max_edge_prototype_kib": float(np.max(kibs)),
        }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2))
        print(f"Saved capacity evaluation to {args.output}")


if __name__ == "__main__":
    main()
