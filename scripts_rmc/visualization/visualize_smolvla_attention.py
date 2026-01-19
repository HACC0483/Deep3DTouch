#!/usr/bin/env python3
"""Visualize image attention heatmaps for SmolVLA-style policies.

This mirrors scripts_rmc/visualize_diffusion_attention.py but tries to
automatically locate the policy's RGB encoder and spatial pooling layers.

Usage example:
  python scripts_rmc/visualize_smolvla_attention.py \
    --model_dir outputs/smolvla/pretrained_model \
    --video_file ../datasets/transform_topview20251207/videos/observation.images.topview_camera/chunk-000/file-000.mp4 \
    --camera observation.images.topview_camera --frames 0 10 20 --device cuda
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--video_file", required=True)
    p.add_argument("--camera", default="observation.images.topview_camera")
    p.add_argument("--frames", nargs="+", type=int, default=[0])
    p.add_argument("--episode_index", type=int, default=None)
    p.add_argument("--force_zero_state", action="store_true")
    p.add_argument("--max_frames_per_file", type=int, default=None)
    p.add_argument("--out_dir", default="outputs/visualization_attention")
    p.add_argument("--device", default="cpu")
    return p


def overlay_heatmap_on_image(img_np, heatmap_np, alpha=0.6, cmap="jet"):
    import matplotlib.cm as cm
    cmap = cm.get_cmap(cmap)
    colored = cmap(heatmap_np)
    colored = (colored[:, :, :3] * 255).astype(np.uint8)
    overlay = (img_np * (1 - alpha) + colored * alpha).astype(np.uint8)
    return overlay


def _locate_smolvla_policy():
    # try importing known SmolVLA policy locations
    candidates = [
        ("lerobot.policies.smolvla.modeling_smolvla", "SmolVlaPolicy"),
        ("lerobot.policies.smolvla.modeling_smolvla", "SmolVLA"),
        ("lerobot.policies.smolvla", "SmolVlaPolicy"),
        ("lerobot.policies.smolvla", "SmolVLA"),
    ]
    for modname, clsname in candidates:
        try:
            mod = __import__(modname, fromlist=[clsname])
            cls = getattr(mod, clsname, None)
            if cls is not None:
                return cls
        except Exception:
            continue
    # fallback: try a generic policy loader if available
    try:
        from lerobot.policies.base import PreTrainedPolicy as _PTP
        return _PTP
    except Exception:
        return None


def _get_rgb_encoder(policy):
    # try common attribute paths
    paths = [
        ("diffusion", "rgb_encoder"),
        ("rgb_encoder",),
        ("encoder",),
        ("vision_encoder",),
        ("policy", "rgb_encoder"),
    ]
    for p in paths:
        cur = policy
        ok = True
        for attr in p:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok:
            return cur
    return None


def _load_state_for_frame(parquet_path: Path, frame_idx: int):
    try:
        import pandas as _pd
    except Exception:
        return None
    if not parquet_path.exists():
        return None
    try:
        df = _pd.read_parquet(parquet_path)
    except Exception:
        return None
    if "observation.state" in df.columns:
        sel = df[df.get("frame_index") == frame_idx]
        if not sel.empty:
            val = sel.iloc[0]["observation.state"]
            return np.asarray(val, dtype=np.float32)
    for col in df.columns:
        if "observation.state" in col or col.endswith(".state") or col == "state":
            sel = df[df.get("frame_index") == frame_idx]
            if not sel.empty:
                val = sel.iloc[0][col]
                return np.asarray(val, dtype=np.float32)
    return None


def main():
    args = make_parser().parse_args()
    device = torch.device(args.device)
    out_base = Path(args.out_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    # lazy imports
    from lerobot.processor import PolicyProcessorPipeline
    from torchvision import io as tv_io

    # load policy class
    PolicyCls = _locate_smolvla_policy()
    if PolicyCls is None or not hasattr(PolicyCls, "from_pretrained"):
        try:
            from lerobot.policies.smolvla import modeling_smolvla as _ms
            PolicyCls = getattr(_ms, "SmolVlaPolicy", None) or getattr(_ms, "SmolVLA", None)
        except Exception:
            PolicyCls = None

    if PolicyCls is None:
        raise RuntimeError("Could not locate SmolVLA policy class; please import path manually.")

    preprocessor = PolicyProcessorPipeline.from_pretrained(
        args.model_dir, config_filename="policy_preprocessor.json", local_files_only=True,
        overrides={"device_processor": {"device": str(device)}},
    )

    policy = PolicyCls.from_pretrained(args.model_dir, local_files_only=True)
    policy.to(device)
    policy.eval()

    rgb_encoder = _get_rgb_encoder(policy)
    if rgb_encoder is None:
        raise RuntimeError("Could not find rgb encoder on policy; check policy structure")

    pool = getattr(rgb_encoder, "pool", None)

    # derive policy name
    policy_name = policy.__class__.__name__.lower()
    if policy_name.endswith("policy"):
        policy_name = policy_name[: -len("policy")]
    policy_out_base = out_base / policy_name
    policy_out_base.mkdir(parents=True, exist_ok=True)

    # Single-frame mode
    vpath = Path(args.video_file)
    vframes, _, _ = tv_io.read_video(str(vpath))
    out_dir = policy_out_base / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    for fi in args.frames:
        if fi < 0 or fi >= vframes.shape[0]:
            print(f"skip frame {fi}, out of range")
            continue
        frame = vframes[fi]
        frame_t = torch.as_tensor(frame).permute(2, 0, 1).float() / 255.0

        # load obs_state
        obs_state = None
        try:
            dataset_root = vpath.parents[3]
            chunk = vpath.parents[0].name
            file_base = vpath.stem
            parquet_path = dataset_root / "data" / chunk / f"{file_base}.parquet"
            if not args.force_zero_state:
                obs_state = _load_state_for_frame(parquet_path, fi)
        except Exception:
            obs_state = None
        if obs_state is None:
            obs_state = np.zeros(8, dtype=np.float32)

        batch = {"observation.state": obs_state, args.camera: frame_t}
        preproc_out = preprocessor(batch)
        img_norm = preproc_out.get(args.camera)
        if isinstance(img_norm, np.ndarray):
            img_norm = torch.as_tensor(img_norm)
        if img_norm.ndim == 3:
            img_norm = img_norm.unsqueeze(0)
        img_norm = img_norm.to(device)

        with torch.no_grad():
            feat = rgb_encoder.backbone(img_norm)
            if pool is not None and hasattr(pool, "nets") and pool.nets is not None:
                kmaps = pool.nets(feat)
            else:
                kmaps = feat
            B, K, Hf, Wf = kmaps.shape
            att = F.softmax(kmaps.reshape(B, K, -1), dim=-1).reshape(B, K, Hf, Wf)
            agg = att.max(dim=1).values
            agg_up = F.interpolate(agg.unsqueeze(1), size=img_norm.shape[-2:], mode="bilinear", align_corners=False)
            agg_up = agg_up.squeeze(1)[0].cpu().numpy()

        img_np = (frame_t.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        hm = agg_up
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
        overlay = overlay_heatmap_on_image(img_np, hm, alpha=0.55)

        out_path = out_dir / f"heatmap_frame_{fi}.png"
        Image.fromarray(overlay).save(out_path)
        np.save(out_dir / f"heatmap_frame_{fi}.npy", hm)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
