"""
CLI: run quantitative XAI metrics on random synthetic samples (default) or print help.
Example:
  python run_xai_metrics.py --samples 5
  python run_xai_metrics.py --samples 3 --plots-dir xai_report_figures
"""

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch

from xai_utils import load_model, preprocess_input
from xai_metrics import aggregate_metrics, evaluate_sample, export_xai_visual_bundle


def main():
    p = argparse.ArgumentParser(description="XAI quantitative metrics benchmark")
    p.add_argument("--samples", type=int, default=5, help="Number of random matrices")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", type=str, default="ensemble_model_2_low_dropout.pth")
    p.add_argument("--json", type=str, default="", help="Optional path to write aggregated JSON")
    p.add_argument(
        "--plots-dir",
        type=str,
        default="",
        help="Directory to save XAI PNGs (deletion/insertion, attribution grid, faithfulness bars) per sample",
    )
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = load_model(args.model, device=device)

    rng = np.random.default_rng(args.seed)
    rows = []
    plots_root = Path(args.plots_dir) if args.plots_dir else None

    for i in range(args.samples):
        raw = rng.standard_normal((200, 200)).astype(np.float32)
        t, resized = preprocess_input(raw)
        if plots_root is not None:
            sub = plots_root / f"sample_{i:03d}"
            m = export_xai_visual_bundle(model, t, resized, device, sub)
            print(f"Saved XAI figures under {sub}")
            rows.append(m)
        else:
            rows.append(evaluate_sample(model, t, resized, device))

    agg = aggregate_metrics(rows)

    print(f"\nPer-sample rows: {len(rows)}")
    print("\n--- Aggregated ---")
    for k in sorted(agg.keys()):
        print(f"  {k}: {agg[k]:.6f}")

    if args.json:
        out = {"aggregated": agg, "per_sample": rows}
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
