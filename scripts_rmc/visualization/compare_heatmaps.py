#!/usr/bin/env python3
"""Compare two directories of heatmap .npy files and compute MAE/MSE per-pair.

Usage examples:
  python scripts_rmc/compare_heatmaps.py --dir_a outputs/visualization_attention/real_left/diffusion/frames \
    --dir_b outputs/visualization_attention/zero_left/diffusion/frames --out_csv outputs/visualization_attention/left_compare.csv

Provides functions:
  - compare_dirs(dir_a, dir_b): returns per-file metrics and summary
  - load_heatmap(path): loads a .npy heatmap
"""
import argparse
from pathlib import Path
import numpy as np
import csv
import json
from typing import List, Dict, Tuple


def load_heatmap(p: Path) -> np.ndarray:
    return np.load(str(p))


def compare_dirs(dir_a: Path, dir_b: Path, pattern: str = "heatmap_frame_*.npy") -> Tuple[List[Tuple[str, float, float]], Dict]:
    """Compare matching .npy files in dir_a and dir_b.

    Returns (pairs, summary) where pairs is list of (filename, mae, mse) and summary contains aggregated stats.
    """
    dir_a = Path(dir_a)
    dir_b = Path(dir_b)
    files_a = sorted(dir_a.glob(pattern))
    map_b = {p.name: p for p in dir_b.glob(pattern)}

    results = []
    for pa in files_a:
        name = pa.name
        pb = map_b.get(name)
        if pb is None:
            continue
        a = load_heatmap(pa)
        b = load_heatmap(pb)
        if a.shape != b.shape:
            # skip mismatched shapes
            continue
        diff = a - b
        mae = float(np.mean(np.abs(diff)))
        mse = float(np.mean(diff * diff))
        results.append((name, mae, mse))

    if not results:
        summary = {"count": 0}
        return results, summary

    maes = np.array([r[1] for r in results])
    mses = np.array([r[2] for r in results])
    summary = {
        "count": int(len(results)),
        "mae_mean": float(maes.mean()),
        "mae_std": float(maes.std()),
        "mse_mean": float(mses.mean()),
        "mse_std": float(mses.std()),
    }
    return results, summary


def write_csv(pairs: List[Tuple[str, float, float]], out_csv: Path):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "mae", "mse"])
        for name, mae, mse in pairs:
            w.writerow([name, f"{mae:.8f}", f"{mse:.8f}"])


def save_summary(summary: Dict, out_path: Path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dir_a", required=True, help="First directory (e.g. real heatmaps)")
    p.add_argument("--dir_b", required=True, help="Second directory (e.g. zero heatmaps)")
    p.add_argument("--pattern", default="heatmap_frame_*.npy")
    p.add_argument("--out_csv", default=None, help="Write per-file metrics to CSV")
    p.add_argument("--out_summary", default=None, help="Write JSON summary")
    p.add_argument("--verbose", action="store_true")
    return p


def main():
    args = make_parser().parse_args()
    dir_a = Path(args.dir_a)
    dir_b = Path(args.dir_b)
    if not dir_a.exists():
        raise FileNotFoundError(f"dir_a not found: {dir_a}")
    if not dir_b.exists():
        raise FileNotFoundError(f"dir_b not found: {dir_b}")

    pairs, summary = compare_dirs(dir_a, dir_b, pattern=args.pattern)

    if args.verbose:
        for name, mae, mse in pairs:
            print(f"{name}: MAE={mae:.8f}, MSE={mse:.8f}")
        print("Summary:", summary)

    if args.out_csv:
        write_csv(pairs, Path(args.out_csv))
    if args.out_summary:
        save_summary(summary, Path(args.out_summary))

    # also print a brief summary
    print(f"Compared {summary.get('count',0)} pairs")
    print(f"MAE mean: {summary.get('mae_mean',0):.8f}, MSE mean: {summary.get('mse_mean',0):.8f}")


if __name__ == '__main__':
    main()
