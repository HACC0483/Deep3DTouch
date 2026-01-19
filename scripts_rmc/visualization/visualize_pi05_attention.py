#!/usr/bin/env python3
"""Visualize spatial attention heatmaps for PI05 policies.

This script loads a PI05 policy (from a local pretrained folder), reads video frames
from the dataset, runs the preprocessor, obtains vision features via the PI05
paligemma vision tower, computes a spatial softmax over feature maps, upsamples
to image size, and overlays the heatmap on the original frames.

Usage example:
  python scripts_rmc/visualization/visualize_pi05_attention.py \
    --model_dir /workspace/lerobot/model_saved/pi05_libero_fintuned \
    --video_file /workspace/datasets/libero/videos/observation.images.image/chunk-000/file-000.mp4 \
    --camera observation.images.image --frames 0 10 20 --device cuda --out_dir outputs/visualization_pi05
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import math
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
    p.add_argument("--out_dir", default="outputs/visualization_pi05")
    p.add_argument("--device", default="cpu")
    return p


def overlay_heatmap_on_image(img_np, heatmap_np, alpha=0.6, cmap="jet"):
    import matplotlib.cm as cm

    cmap = cm.get_cmap(cmap)
    colored = cmap(heatmap_np)
    colored = (colored[:, :, :3] * 255).astype(np.uint8)
    overlay = (img_np * (1 - alpha) + colored * alpha).astype(np.uint8)
    return overlay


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
    out_base = Path(args.out_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    # lazy imports
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.processor import PolicyProcessorPipeline
    from torchvision import io as tv_io

    device = torch.device(args.device)

    # load preprocessor
    preprocessor = PolicyProcessorPipeline.from_pretrained(
        args.model_dir,
        config_filename="policy_preprocessor.json",
        local_files_only=True,
        overrides={"device_processor": {"device": str(device)}},
    )

    # load policy
    policy = PI05Policy.from_pretrained(args.model_dir, local_files_only=True)
    policy.to(device)
    policy.eval()

    policy_name = policy.__class__.__name__.lower()
    if policy_name.endswith("policy"):
        policy_name = policy_name[: -len("policy")]
    policy_out_base = out_base / policy_name
    policy_out_base.mkdir(parents=True, exist_ok=True)

    # single-file mode
    video_path = Path(args.video_file)
    vframes, _, _ = tv_io.read_video(str(video_path))
    out_dir = policy_out_base / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    for fi in args.frames:
        if fi < 0 or fi >= vframes.shape[0]:
            print(f"skip frame {fi}, out of range")
            continue
        frame = vframes[fi]
        # ensure numpy HWC uint8 for overlay, and CHW float tensor for model
        if isinstance(frame, torch.Tensor):
            frame_np = frame.cpu().numpy()
        else:
            frame_np = np.asarray(frame)
        frame_t = torch.as_tensor(frame_np).permute(2, 0, 1).float() / 255.0

        # load obs_state if available
        obs_state = None
        try:
            dataset_root = video_path.parents[3]
            chunk = video_path.parents[0].name
            file_base = video_path.stem
            parquet_path = dataset_root / "data" / chunk / f"{file_base}.parquet"
            if not args.force_zero_state:
                obs_state = _load_state_for_frame(parquet_path, fi)
        except Exception:
            obs_state = None
        if obs_state is None:
            obs_state = np.zeros(8, dtype=np.float32)

        # PI05 preprocessor expects an EnvTransition-like dict with
        # 'observation' and complementary data (task prompt list).
        # Important types for the PI05 pipeline:
        #  - `observation.state` must be a torch.Tensor (1D) so the AddBatchDimension
        #    step can add a leading batch dimension before the tokenizer.
        #  - images should be a CHW torch.Tensor (3D) without batch dim.
        # ensure writable copy to avoid torch warning about non-writable numpy arrays
        obs_state_tensor = torch.tensor(np.ascontiguousarray(obs_state), dtype=torch.float32)
        batch = {"observation.state": obs_state_tensor, args.camera: frame_t, "task": "pick and place"}
        preproc_out = preprocessor(batch)

        img_norm = preproc_out.get(args.camera)
        if isinstance(img_norm, np.ndarray):
            img_norm = torch.as_tensor(img_norm)
        if img_norm.ndim == 3:
            img_norm = img_norm.unsqueeze(0)
        img_norm = img_norm.to(device)

        with torch.no_grad():
            # Try the canonical paligemma_with_expert embed API first
            try:
                feat = policy.model.paligemma_with_expert.embed_image(img_norm)
            except Exception as e:
                # If embedding fails due to position-embedding size mismatch,
                # try a few fallbacks: call get_image_features with an
                # interpolate flag if available, otherwise resize input to the
                # model's expected spatial resolution computed from position
                # embedding length and patch size.
                pal = getattr(policy.model, "paligemma_with_expert", None)
                # fallback direct method
                feat = None
                if pal is not None:
                    # try direct get_image_features with interpolate flag
                    try:
                        get_img_fn = getattr(pal.paligemma.model, "get_image_features", None)
                        if get_img_fn is not None:
                            try:
                                feat = get_img_fn(img_norm, interpolate_pos_encoding=True)
                            except TypeError:
                                feat = get_img_fn(img_norm)
                    except Exception:
                        feat = None

                    if feat is None:
                        # compute expected grid from position embedding
                        try:
                            pos_w = pal.paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight
                            n_pos = pos_ w.shape[0]
                            side = int(n_pos ** 0.5)
                        except Exception:
                            side = None

                        # try to get patch size
                        try:
                            patch_emb = pal.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding
                            patch_size = (
                                patch_emb.kernel_size[0]
                                if hasattr(patch_emb, "kernel_size")
                                else getattr(patch_emb, "patch_size", 16)
                            )
                        except Exception:
                            patch_size = 16

                        if side is not None:
                            expected_px = side * int(patch_size)
                            # resize img_norm to expected_px
                            img_resized = F.interpolate(img_norm, size=(expected_px, expected_px), mode="bilinear", align_corners=False)
                            try:
                                feat = policy.model.paligemma_with_expert.embed_image(img_resized)
                            except Exception:
                                feat = None

                # last fallback: try older attribute on policy.model
                if feat is None:
                    feat_fn = getattr(policy.model, "embed_image", None)
                    if feat_fn is None:
                        raise e
                    feat = feat_fn(img_norm)

            # feat can be either [B, K, H, W] or [B, K, N] (flattened spatial)
            if feat.ndim == 4:
                B, K, Hf, Wf = feat.shape
                att = F.softmax(feat.reshape(B, K, -1), dim=-1).reshape(B, K, Hf, Wf)
            elif feat.ndim == 3:
                B, K, N = feat.shape
                # try square grid first
                Hf = int(math.isqrt(N))
                if Hf * Hf == N:
                    Wf = Hf
                else:
                    # find a factor close to sqrt(N)
                    Wf = None
                    for h in range(Hf, 0, -1):
                        if N % h == 0:
                            Hf = h
                            Wf = N // h
                            break
                    if Wf is None:
                        # fallback: keep as 1 x N
                        Hf, Wf = 1, N
                att = F.softmax(feat.reshape(B, K, -1), dim=-1).reshape(B, K, Hf, Wf)
            else:
                print(f"Unexpected feature map ndim: {feat.ndim}, shape {feat.shape}, skipping frame {fi}")
                continue
            agg = att.max(dim=1).values
            agg_up = F.interpolate(agg.unsqueeze(1), size=img_norm.shape[-2:], mode="bilinear", align_corners=False)
            agg_up = agg_up.squeeze(1)[0].cpu().to(torch.float32).numpy()

        img_np = (frame_np).astype(np.uint8)
        hm = agg_up
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
        overlay = overlay_heatmap_on_image(img_np, hm, alpha=0.55)

        out_path = out_dir / f"heatmap_frame_{fi}.png"
        Image.fromarray(overlay).save(out_path)
        np.save(out_dir / f"heatmap_frame_{fi}.npy", hm)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
