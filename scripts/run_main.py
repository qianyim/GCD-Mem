#!/usr/bin/env python3
"""Train and evaluate GCD-Mem across detector backbones and distribution-shift regimes (Section VI-B)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gcd_mem.data import ADSBFederatedStream, SETTINGS
from gcd_mem.models import BACKBONE_SPECS
from gcd_mem.trainer import GCDMemConfig, GCDMemFederatedTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("ADSBiq", "Pirolley"), default="ADSBiq")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--setting", choices=SETTINGS, default="non_iid_drift")
    p.add_argument("--backbone", choices=tuple(BACKBONE_SPECS), default="lstm")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stream = ADSBFederatedStream(args.data_root / args.dataset, setting=args.setting, num_modes=3)

    runs = []
    for seed in args.seeds:
        cfg = GCDMemConfig(
            backbone=args.backbone,
            variant="full",
            seed=seed,
            max_rounds=args.max_rounds,
            device=args.device,
        )
        res = GCDMemFederatedTrainer(stream, cfg).run()
        runs.append(res)
        print(
            f"[{args.dataset} | {args.setting} | {args.backbone} | seed={seed}] "
            f"Macro-F1={res['macro_f1']:.2f}%, Rec={res['attack_recall']:.2f}%, "
            f"FPR={res['normal_fpr']:.2f}%, R@1%={res['recall_at_1pct_fpr']:.2f}%, AUROC={res['auroc']:.2f}%"
        )

    f1s = [r["macro_f1"] for r in runs]
    summary = {
        "dataset": args.dataset,
        "setting": args.setting,
        "backbone": args.backbone,
        "method": "GCD-Mem",
        "seeds": args.seeds,
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_sd": float(np.std(f1s)),
        "attack_recall_mean": float(np.mean([r["attack_recall"] for r in runs])),
        "normal_fpr_mean": float(np.mean([r["normal_fpr"] for r in runs])),
        "recall_at_1pct_fpr_mean": float(np.mean([r["recall_at_1pct_fpr"] for r in runs])),
        "auroc_mean": float(np.mean([r["auroc"] for r in runs])),
        "runs": runs,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
