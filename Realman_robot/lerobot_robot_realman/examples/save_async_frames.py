"""
Save initial frames from RealSense cameras for async deployment verification.

Usage:
python -m lerobot_robot_realman.examples.save_async_frames \
  --cam realsense:<serial>:left_camera \
  --cam realsense:<serial>:right_camera \
  --cam realsense:<serial>:topview_camera \
  --count 3 \
  --out outputs/captured_images
"""
from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime
import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Save initial frames from RealSense cameras")
    p.add_argument(
        "--cam",
        action="append",
        default=[],
        help="Spec as realsense:<serial>:<role> OR /dev/videoX:<role>"
    )
    p.add_argument("--count", type=int, default=3, help="Frames to save per camera")
    p.add_argument("--out", default="outputs/captured_images", help="Output directory")
    p.add_argument("--warmup", type=int, default=10, help="Number of frames to discard per camera before saving")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        import pyrealsense2 as rs
        import cv2
        import numpy as np
    except Exception as e:
        raise RuntimeError(f"pyrealsense2/cv2 unavailable: {e}")

    # Enumerate available devices
    ctx = rs.context()
    avail = [d.get_info(rs.camera_info.serial_number) for d in ctx.query_devices()]
    print(f"[info] Available RealSense serials: {avail}")

    # Load recording_config for per-camera settings (width/height/fps, depth_stream)
    role_cfg: dict[str, dict] = {}
    try:
        cfg_path = Path.cwd() / "Realman_video" / "recording_config.yaml"
        if cfg_path.exists():
            rcfg = yaml.safe_load(cfg_path.read_text()) or {}
            cams_cfg = rcfg.get('cameras', {}) or {}
            role_cfg = cams_cfg
    except Exception:
        pass

    # Open pipelines or UVC captures
    cams = {}
    for spec in args.cam:
        if spec.startswith("realsense:"):
            try:
                _, serial, role = spec.split(":", 2)
            except ValueError:
                print(f"[warn] bad spec: {spec}")
                continue
            # capture sizes by role from recording_config or defaults
            rconf = role_cfg.get(role, {})
            cap_w = int(rconf.get('width', 1280 if role in ("left_camera", "right_camera") else 640))
            cap_h = int(rconf.get('height', 720 if role in ("left_camera", "right_camera") else 480))
            fps = int(rconf.get('fps', 30))
            # 强制关闭深度，确保颜色流稳定且与推理保持一致
            want_depth = False
            pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, cap_w, cap_h, rs.format.bgr8, fps)
            # 深度已关闭
            try:
                pipeline.start(cfg)
            except Exception as e:
                print(f"[warn] failed to start {role} {serial}: {e}")
                continue
            align = rs.align(rs.stream.color)
            cams[role] = ("realsense", pipeline, align, {
                'serial': serial,
                'cap_w': cap_w,
                'cap_h': cap_h,
                'fps': fps,
                'want_depth': want_depth,
            })
        else:
            # /dev/videoX:<role>
            try:
                dev, role = spec.split(":", 1)
            except ValueError:
                print(f"[warn] bad spec: {spec}")
                continue
            cap = cv2.VideoCapture(dev)
            rconf = role_cfg.get(role, {})
            cap_w = int(rconf.get('width', 1280 if role in ("left_camera", "right_camera") else 640))
            cap_h = int(rconf.get('height', 720 if role in ("left_camera", "right_camera") else 480))
            fps = int(rconf.get('fps', 30))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            if not cap.isOpened():
                print(f"[warn] failed to open UVC {role} {dev}")
                continue
            cams[role] = ("uvc", cap, None, {
                'device': dev,
                'cap_w': cap_w,
                'cap_h': cap_h,
                'fps': fps,
            })
    if not cams:
        print("[error] No cameras opened")
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def read(cam_kind, handle, align, timeout_ms: int = 10000):
        if cam_kind == "realsense":
            try:
                frames = handle.wait_for_frames(timeout_ms)
            except Exception:
                return None
            frames = align.process(frames)
            color = frames.get_color_frame()
            if color:
                return np.asanyarray(color.get_data())
            return None
        else:
            ok, img = handle.read()
            return img if ok else None

    # Warm-up a few frames to stabilize streams
    # Warm-up: discard first N frames per camera (no saving)
    for role, (kind, handle, align, meta) in cams.items():
        for _ in range(max(0, args.warmup)):
            _ = read(kind, handle, align, timeout_ms=2000)

    for role, (kind, handle, align, meta) in cams.items():
        for i in range(args.count):
            img = read(kind, handle, align, timeout_ms=5000)
            if img is None:
                # Retry a couple times in case of transient timeout
                retries = 3
                for _ in range(retries):
                    img = read(kind, handle, align, timeout_ms=5000)
                    if img is not None:
                        break
                if img is None:
                    # Fallback: for realsense, try restarting without depth if depth was requested
                    if kind == "realsense" and meta.get('want_depth', True):
                        try:
                            handle.stop()
                        except Exception:
                            pass
                        # restart without depth
                        pipeline = rs.pipeline()
                        cfg = rs.config()
                        cfg.enable_device(meta['serial'])
                        cfg.enable_stream(rs.stream.color, meta['cap_w'], meta['cap_h'], rs.format.bgr8, meta['fps'])
                        try:
                            pipeline.start(cfg)
                            align2 = rs.align(rs.stream.color)
                            cams[role] = ("realsense", pipeline, align2, {
                                **meta,
                                'want_depth': False,
                            })
                            handle = pipeline
                            align = align2
                            # retry once after restart
                            img = read(kind, handle, align, timeout_ms=5000)
                        except Exception as e:
                            print(f"[warn] restart {role} without depth failed: {e}")
                    if img is None:
                        print(f"[warn] skip {role} frame{i+1}: timeout")
                    continue
            ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            path = out_dir / f"async_{role}_frame{i+1}_{ts}.jpg"
            try:
                cv2.imwrite(str(path), img)
                print(f"[save] {path}")
            except Exception as e:
                print(f"[warn] failed to save {role} frame{i+1}: {e}")

    # stop pipelines
    for kind, handle, align, meta in cams.values():
        try:
            if kind == "realsense":
                handle.stop()
            else:
                handle.release()
        except Exception:
            pass


if __name__ == "__main__":
    main()
