"""
Async RobotClient launcher for Realman + ACT.

Example:
python -m lerobot_robot_realman.examples.run_async_realman_act \
  --server 127.0.0.1:8080 \
  --pretrained /workspace/lerobot/model_save/act_training_20251114_151101/checkpoints/010000/pretrained_model \
  --device cuda \
  --actions-per-chunk 30 \
  --chunk-threshold 0.6 \
  --fps 20 \
  --arm left_arm \
  --left-ip 192.168.0.18 --right-ip 192.168.0.19 --rmc-port 8080 \
  --action-mode osc_delta \
  --cam /dev/video10:camera1 --cam /dev/video16:camera2 --cam /dev/video4:camera3
"""
from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.helpers import visualize_action_queue_size
from lerobot.async_inference.robot_client import RobotClient

from lerobot_robot_realman.lerobot_robot_realman.realman_config import (
    RealmanRobotConfig,
    SimpleCameraConfig,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Realman async RobotClient (ACT)")
    # Server / policy
    p.add_argument("--server", default="127.0.0.1:8080")
    p.add_argument("--pretrained", required=True, help="Path to ACT checkpoint directory")
    p.add_argument("--device", default="cuda")
    p.add_argument("--actions-per-chunk", dest="k", type=int, default=30)
    p.add_argument("--chunk-threshold", dest="g", type=float, default=0.6)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--aggregate", default="weighted_average")
    p.add_argument("--debug-queue", action="store_true")
    p.add_argument("--task", default="")

    # Realman robot
    p.add_argument("--arm", default="left_arm", choices=["left_arm", "right_arm"])
    p.add_argument("--left-ip", default="192.168.0.18")
    p.add_argument("--right-ip", default="192.168.0.19")
    p.add_argument("--rmc-port", type=int, default=8080)
    p.add_argument("--action-mode", default="osc_delta", choices=["osc_delta", "joint_delta"]) 

    p.add_argument(
        "--cam",
        action="append",
        default=[],
        help="camera_spec in form /dev/videoX:name or index:name (names must match policy image keys)",
    )

    # scales
    p.add_argument("--scale-trans", type=float, default=1.0)
    p.add_argument("--scale-rot", type=float, default=1.0)
    p.add_argument("--scale-joint", type=float, default=1.0)
    p.add_argument("--scale-gripper", type=float, default=1.0)

    return p.parse_args()


def build_cameras(cam_specs: list[str]) -> dict[str, SimpleCameraConfig]:
    cams: dict[str, SimpleCameraConfig] = {}
    for spec in cam_specs:
        if ":" not in spec:
            raise ValueError(f"Invalid --cam format: {spec}; expected path_or_index:name")
        path, name = spec.split(":", 1)
        try:
            src = int(path)
        except ValueError:
            src = path
        cams[name] = SimpleCameraConfig(index_or_path=src, fps=30, width=1280, height=720)
    return cams


def read_policy_expected_cams(pretrained_path: str) -> list[str] | None:
    cfg = Path(pretrained_path) / "config.json"
    if not cfg.exists():
        return None
    try:
        data = json.loads(cfg.read_text())
        feats = data.get("input_features", {})
        return sorted([k for k, v in feats.items() if isinstance(v, dict) and v.get("type") == "VISUAL"])
    except Exception:
        return None


def read_policy_chunk_limit(pretrained_path: str) -> int | None:
    cfg = Path(pretrained_path) / "config.json"
    if not cfg.exists():
        return None
    try:
        data = json.loads(cfg.read_text())
        # ACT 通常使用 n_action_steps 或 chunk_size 做上限提示
        return data.get("n_action_steps") or data.get("chunk_size")
    except Exception:
        return None


def main():
    args = parse_args()

    cam_cfgs = build_cameras(args.cam)

    # friendly hints from policy config
    expected = read_policy_expected_cams(args.pretrained)
    if expected is not None:
        expected_simple = [ek.split("observation.images.")[-1] for ek in expected]
        client_simple = list(cam_cfgs.keys())
        if set(expected_simple) != set(client_simple):
            print(
                "[Hint] Camera key mismatch:\n"
                f"  - Policy expects: {expected_simple}\n"
                f"  - Client provides: {client_simple}\n"
                "  -> Auto-mapping client cameras onto the first N expected keys.\n"
            )
            # Auto-map client cams onto the first N expected keys (preserve order)
            mapped: dict[str, SimpleCameraConfig] = {}
            take = min(len(expected_simple), len(client_simple))
            for i, (_, cfg) in enumerate(list(cam_cfgs.items())[:take]):
                mapped[expected_simple[i]] = cfg
            cam_cfgs = mapped

    kmax = read_policy_chunk_limit(args.pretrained)
    if isinstance(kmax, int) and args.k > kmax:
        print(f"[Hint] actions-per-chunk ({args.k}) exceeds policy limit ({kmax}); it will be truncated server-side.")

    robot_cfg = RealmanRobotConfig(
        left_ip=args.left_ip,
        right_ip=args.right_ip,
        port=args.rmc_port,
        arm=args.arm,
        use_dual=False,
        action_mode=args.action_mode,
        scale_trans=args.scale_trans,
        scale_rot=args.scale_rot,
        scale_joint=args.scale_joint,
        scale_gripper=args.scale_gripper,
        cameras=cam_cfgs,
    )

    client_cfg = RobotClientConfig(
        robot=robot_cfg,
        server_address=args.server,
        policy_type="act",
        pretrained_name_or_path=args.pretrained,
        policy_device=args.device,
        actions_per_chunk=args.k,
        chunk_size_threshold=args.g,
        fps=args.fps,
        aggregate_fn_name=args.aggregate,
        task=args.task,
        debug_visualize_queue_size=args.debug_queue,
    )

    client = RobotClient(client_cfg)

    if client.start():
        t = threading.Thread(target=client.receive_actions, daemon=True)
        t.start()
        try:
            client.control_loop(task=args.task)
        except KeyboardInterrupt:
            pass
        finally:
            client.stop()
            t.join()
            if args.debug_queue:
                visualize_action_queue_size(client.action_queue_size)


if __name__ == "__main__":
    main()
