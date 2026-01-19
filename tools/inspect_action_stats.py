#!/usr/bin/env python3
"""
Inspect action normalization statistics stored in safetensors processor state files.

Usage:
  python tools/inspect_action_stats.py --model-dir /path/to/model_dir [--which pre|post] [--json]
  python tools/inspect_action_stats.py --safetensors /path/to/*.safetensors [--json]

It will look for one of:
  - policy_postprocessor_step_0_unnormalizer_processor.safetensors (default)
  - policy_preprocessor_step_2_normalizer_processor.safetensors

and print mean/std for the 'action' feature if present.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

try:
    # Use numpy backend to avoid requiring torch just for reading stats
    from safetensors.numpy import load_file as load_safetensors
    import numpy as np  # noqa: F401
except Exception as e:  # pragma: no cover - better message when missing
    print("[ERROR] This tool requires 'safetensors'. Please install it first.")
    print("Hint: pip install safetensors")
    raise


DEFAULT_POST = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
DEFAULT_PRE = "policy_preprocessor_step_2_normalizer_processor.safetensors"


def find_stats_file(model_dir: Path, which: str) -> Path:
    """Pick a stats safetensors file inside model_dir."""
    if which == "post":
        candidates = [model_dir / DEFAULT_POST]
    elif which == "pre":
        candidates = [model_dir / DEFAULT_PRE]
    else:
        raise ValueError("which must be 'pre' or 'post'")

    # If the exact name doesn't exist, try globbing for any *normalizer_processor.safetensors
    for p in candidates:
        if p.is_file():
            return p
    # Fallbacks
    globs = [
        "policy_postprocessor_step_*_unnormalizer_processor.safetensors",
        "policy_preprocessor_step_*_normalizer_processor.safetensors",
    ]
    for pattern in globs:
        matches = sorted(model_dir.glob(pattern))
        if matches:
            # Prefer post if requested, else pre
            return matches[0]
    raise FileNotFoundError(f"No processor safetensors found in {model_dir}")


def extract_action_stats(state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract 'action.mean' and 'action.std' if present; list available keys otherwise."""
    out: Dict[str, Any] = {"available_keys": sorted(state.keys())}
    # keys look like 'action.mean', 'action.std', etc.
    mean_key = "action.mean"
    std_key = "action.std"
    if mean_key in state:
        # state values are numpy arrays with safetensors.numpy
        mean = state[mean_key].tolist()
        out["action.mean"] = mean
    if std_key in state:
        std = state[std_key].tolist()
        out["action.std"] = std
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect action mean/std from safetensors stats")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-dir", type=Path, help="Directory containing processor safetensors files")
    src.add_argument("--safetensors", type=Path, help="Path to a specific safetensors file to read")
    parser.add_argument(
        "--which",
        choices=["pre", "post"],
        default="post",
        help="Prefer pre(normalizer) or post(unnormalizer) file when using --model-dir",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON for machine parsing")

    args = parser.parse_args()

    if args.safetensors is not None:
        stats_path = args.safetensors
        if not stats_path.is_file():
            print(f"[ERROR] File not found: {stats_path}")
            return 2
    else:
        stats_path = find_stats_file(args.model_dir, args.which)

    # Load state dict from safetensors
    try:
        state = load_safetensors(str(stats_path))
    except Exception as e:
        print(f"[ERROR] Failed to load safetensors: {stats_path}: {e}")
        return 3

    out = {
        "file": str(stats_path),
    }
    out.update(extract_action_stats(state))

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"File: {out['file']}")
        if "action.mean" in out:
            print(f"action.mean: {out['action.mean']}")
        else:
            print("action.mean: <missing>")
        if "action.std" in out:
            print(f"action.std:  {out['action.std']}")
        else:
            print("action.std:  <missing>")
        # If action keys are missing, show available keys to guide the user
        if "action.mean" not in out and "action.std" not in out:
            print("available keys:")
            for k in out["available_keys"]:
                print(f"  - {k}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
