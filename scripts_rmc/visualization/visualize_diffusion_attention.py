#!/usr/bin/env python3
"""可视化 Diffusion policy 对输入视觉的空间注意力热力图。

用法示例:
  python scripts_rmc/visualize_diffusion_attention.py \
    --model_dir outputs/diffusion_training_20251209_231526/best_diffusion_117000steps/pretrained_model \
    --video_file datasets/transform_topview20251207/videos/observation.images.topview_camera/chunk-000/file-000.mp4 \
    --camera observation.images.topview_camera \
    --frames 0 30 60 \
    --out_dir outputs/visualization_diffusion --device cpu

说明:
 - 脚本会读取视频帧，使用 policy 的 preprocessor 对图像做相同的归一化，然后通过 RGB encoder 的 backbone
   计算 feature map 并复现 SpatialSoftmax 的 attention（softmax over spatial dims），上采样并覆盖到原图保存。
"""
import argparse
import os
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from torchvision import io as tv_io
from torchvision import transforms
from PIL import Image


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--video_file", required=True)
    p.add_argument("--camera", default="observation.images.topview_camera")
    p.add_argument("--frames", nargs="+", type=int, default=[0])
    p.add_argument("--all_cameras", action="store_true", help="Generate heatmaps for all cameras (left/right/topview)")
    p.add_argument("--episode_index", type=int, default=None, help="If set, process all frames from this episode automatically")
    p.add_argument("--force_zero_state", action="store_true", help="Force using zero observation.state instead of loading from dataset")
    p.add_argument("--max_frames_per_file", type=int, default=None, help="Limit number of frames processed per data file/chunk (episode mode)")
    p.add_argument("--out_dir", default="outputs/visualization_attention")
    p.add_argument("--device", default="cpu")
    return p


def tensor_to_pil(img_t: torch.Tensor) -> Image.Image:
    # img_t: C,H,W in [0,1]
    arr = (img_t.detach().cpu().numpy() * 255.0).astype(np.uint8)
    arr = np.transpose(arr, (1, 2, 0))
    return Image.fromarray(arr)


def overlay_heatmap_on_image(img_np, heatmap_np, alpha=0.6, cmap="jet"):
    import matplotlib
    import matplotlib.cm as cm

    cmap = cm.get_cmap(cmap)
    colored = cmap(heatmap_np)
    colored = (colored[:, :, :3] * 255).astype(np.uint8)
    overlay = (img_np * (1 - alpha) + colored * alpha).astype(np.uint8)
    return overlay


def main():
    args = make_parser().parse_args()
    base_out = Path(args.out_dir)
    base_out.mkdir(parents=True, exist_ok=True)

    # lazy imports from repo
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.processor import PolicyProcessorPipeline

    device = torch.device(args.device)

    # Load preprocessor (use local files only)
    preprocessor = PolicyProcessorPipeline.from_pretrained(
        args.model_dir,
        config_filename="policy_preprocessor.json",
        local_files_only=True,
        overrides={"device_processor": {"device": str(device)}},
    )

    # Load diffusion policy
    policy = DiffusionPolicy.from_pretrained(args.model_dir, local_files_only=True)
    policy.to(device)
    policy.eval()

    # Get rgb encoder and spatial pool
    rgb_encoder = policy.diffusion.rgb_encoder
    pool = rgb_encoder.pool

    # derive policy name for output grouping
    policy_name = policy.__class__.__name__.lower()
    if policy_name.endswith("policy"):
        policy_name = policy_name[: -len("policy")]

    # top-level out dir: outputs/visualization_attention/<policy_name>/...
    # will create more specific subdirs below (episode or frames)
    # base_out already exists
    policy_out_base = base_out / policy_name
    policy_out_base.mkdir(parents=True, exist_ok=True)

    # If episode_index is provided, discover frame indices from dataset parquet files
    frames_to_process = list(args.frames)
    # helper: load state vector for a given parquet file and frame index
    def _load_state_for_frame(parquet_path: Path, frame_idx: int):
        try:
            import pandas as _pd
        except Exception:
            return None
        if not parquet_path.exists():
            return None
        try:
            # try to read minimal columns first
            df = _pd.read_parquet(parquet_path)
        except Exception:
            return None
        # try common column names
        if "observation.state" in df.columns:
            sel = df[df.get("frame_index") == frame_idx]
            if not sel.empty:
                val = sel.iloc[0]["observation.state"]
                return np.asarray(val, dtype=np.float32)

        # search for any column that looks like state
        for col in df.columns:
            if "observation.state" in col or col.endswith(".state") or col == "state":
                sel = df[df.get("frame_index") == frame_idx]
                if not sel.empty:
                    val = sel.iloc[0][col]
                    return np.asarray(val, dtype=np.float32)
        return None
    if args.episode_index is not None:
        # locate dataset root from video path pattern
        # assume video_file is under datasets/<dataset>/videos/<video_key>/chunk-XXX/file-YYY.mp4
        video_path = Path(args.video_file)
        dataset_root = video_path.parents[3]
        # scan data chunk files and collect frame indices for this episode
        try:
            import pandas as pd
        except Exception:
            raise RuntimeError("pandas is required to read dataset parquet files for --episode_index")

        frames_to_process = []
        data_dir = dataset_root / "data"
        for chunk_dir in sorted(data_dir.glob("chunk-*")):
            for data_file in sorted(chunk_dir.glob("file-*.parquet")):
                try:
                    df = pd.read_parquet(data_file, columns=["episode_index", "frame_index"]) 
                except Exception:
                    continue
                mask = df["episode_index"] == args.episode_index
                if mask.any():
                    # frame_index values are assumed to be frame numbers in the corresponding video file
                    selected = df.loc[mask, "frame_index"].tolist()
                    # we need to prefix with the chunk/file to later map to video file
                    # store tuple (data_file_chunk_parent, data_file_name, list_of_frame_idxs)
                    rel_chunk = chunk_dir.name
                    rel_file = data_file.name.replace('.parquet', '')
                    frames_to_process.append((rel_chunk, rel_file, selected))

        if not frames_to_process:
            print(f"No frames found for episode {args.episode_index}")
            return

        # set episode-specific output dir
        out_dir = policy_out_base / f"episode_{args.episode_index}"
        out_dir.mkdir(parents=True, exist_ok=True)

    # If not episode mode, normalize frames_to_process to uniform list of ints
    if args.episode_index is None:
        # read full video to validate indices
        vframes, _, info = tv_io.read_video(args.video_file)
        # file-based output directory for single-frame run
        out_dir = policy_out_base / "frames"
        out_dir.mkdir(parents=True, exist_ok=True)

        for fi in args.frames:
            if fi < 0 or fi >= vframes.shape[0]:
                print(f"skip frame {fi}, out of range")
                continue
            frame = vframes[fi]  # H,W,C
            # convert to CHW float [0,1]
            frame_t = torch.as_tensor(frame).permute(2, 0, 1).float() / 255.0

            # build a minimal batch for preprocessor; try to use real observation.state from dataset
            obs_state = None
            try:
                video_path = Path(args.video_file)
                dataset_root = video_path.parents[3]
                chunk = video_path.parents[0].name
                file_base = video_path.stem
                parquet_path = dataset_root / "data" / chunk / f"{file_base}.parquet"
                if not args.force_zero_state:
                    obs_state = _load_state_for_frame(parquet_path, fi)
                    if obs_state is None:
                        print(f"warning: could not load observation.state from {parquet_path} for frame {fi}, using zeros")
            except Exception:
                obs_state = None

            if obs_state is None:
                obs_state = np.zeros(8, dtype=np.float32)

            batch = {
                "observation.state": obs_state,
                args.camera: frame_t,
            }

            # run preprocessor -> returns normalized batch (dict)
            preproc_out = preprocessor(batch)

            # Extract the normalized image tensor (likely a torch.Tensor)
            img_key = args.camera
            img_norm = preproc_out.get(img_key)
            if isinstance(img_norm, np.ndarray):
                img_norm = torch.as_tensor(img_norm)

            # Ensure CHW and batch dim
            if img_norm.ndim == 3:
                img_norm = img_norm.unsqueeze(0)
            # img_norm: B,C,H,W

            img_norm = img_norm.to(device)

            # run backbone to obtain feature map
            with torch.no_grad():
                feat = rgb_encoder.backbone(img_norm)

                # if SpatialSoftmax has a nets conv to reduce to keypoints, apply it
                if hasattr(pool, "nets") and pool.nets is not None:
                    kmaps = pool.nets(feat)
                else:
                    kmaps = feat

                B, K, Hf, Wf = kmaps.shape
                att = F.softmax(kmaps.reshape(B, K, -1), dim=-1).reshape(B, K, Hf, Wf)

                # aggregate across keypoints: use max over channels to highlight strongest.
                agg = att.max(dim=1).values  # B, Hf, Wf

                # upsample to original image size
                agg_up = F.interpolate(agg.unsqueeze(1), size=img_norm.shape[-2:], mode="bilinear", align_corners=False)
                agg_up = agg_up.squeeze(1)[0].cpu().numpy()

            # original image as numpy H,W,C in [0,255]
            img_np = (frame_t.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

            # normalize heatmap to [0,1]
            hm = agg_up
            hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)

            overlay = overlay_heatmap_on_image(img_np, hm, alpha=0.55)

            out_path = out_dir / f"heatmap_frame_{fi}.png"
            Image.fromarray(overlay).save(out_path)
            # save raw normalized heatmap for quantitative comparison
            np.save(out_dir / f"heatmap_frame_{fi}.npy", hm)
            print(f"saved {out_path}")

    # episode mode: process each data file chunk and corresponding video files for all cameras
    if args.episode_index is not None:
        # frames_to_process is list of (chunk_dir_name, file-XXX, [frame_idxs])
        cameras = ["observation.images.left_camera", "observation.images.right_camera", "observation.images.topview_camera"]
        if not args.all_cameras:
            cameras = [args.camera]

        for rel_chunk, rel_file, idxs in frames_to_process:
            for cam in cameras:
                video_file = dataset_root / "videos" / cam / rel_chunk / (rel_file.replace('file','file') + '.mp4')
                if not video_file.exists():
                    print(f"video missing: {video_file}, skipping")
                    continue
                vframes, _, _ = tv_io.read_video(str(video_file))
                # optionally limit number of frames per file
                if args.max_frames_per_file is not None:
                    idxs_proc = idxs[: args.max_frames_per_file]
                else:
                    idxs_proc = idxs

                for fi in idxs_proc:
                    if fi < 0 or fi >= vframes.shape[0]:
                        continue
                    frame = vframes[fi]
                    frame_t = torch.as_tensor(frame).permute(2, 0, 1).float() / 255.0
                    # try to load observation.state from corresponding parquet
                    parquet_path = dataset_root / "data" / rel_chunk / f"{rel_file}.parquet"
                    obs_state = None
                    if not args.force_zero_state:
                        obs_state = _load_state_for_frame(parquet_path, fi)
                        if obs_state is None:
                            print(f"warning: could not load observation.state from {parquet_path} for frame {fi}, using zeros")
                    if obs_state is None:
                        obs_state = np.zeros(8, dtype=np.float32)
                    batch = {"observation.state": obs_state, cam: frame_t}
                    preproc_out = preprocessor(batch)
                    img_norm = preproc_out.get(cam)
                    if isinstance(img_norm, np.ndarray):
                        img_norm = torch.as_tensor(img_norm)
                    if img_norm.ndim == 3:
                        img_norm = img_norm.unsqueeze(0)
                    img_norm = img_norm.to(device)
                    with torch.no_grad():
                        feat = rgb_encoder.backbone(img_norm)
                        if hasattr(pool, "nets") and pool.nets is not None:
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
                    out_path = policy_out_base / f"episode_{args.episode_index}" / f"{rel_chunk}_{rel_file}_{cam.split('.')[-1]}_frame_{fi}.png"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(overlay).save(out_path)
                    np.save(out_path.with_suffix(".npy"), hm)
                    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
