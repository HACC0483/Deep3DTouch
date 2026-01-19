"""
Async RobotClient launcher for Realman robots.

Usage example:

python -m lerobot_robot_realman.examples.run_async_realman_client \
  --server 127.0.0.1:8080 \
  --policy-type smolvla \
  --pretrained /workspace/lerobot/model_save/smolvla_training_20251116_200135/smolvla_training_20251116_200135/checkpoints/008000/pretrained_model \
  --device cuda \
  --actions-per-chunk 30 \
  --chunk-threshold 0.6 \
  --fps 20 \
  --arm left_arm \
  --left-ip 192.168.0.18 --right-ip 192.168.0.19 --rmc-port 8080 \
  --action-mode osc_delta \
  --cam /dev/video10:left --cam /dev/video16:right --cam /dev/video4:top

Press Ctrl+C to stop.
"""
from __future__ import annotations

import argparse
import threading

from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.robot_client import RobotClient
from lerobot.async_inference.helpers import visualize_action_queue_size

from lerobot_robot_realman.lerobot_robot_realman.realman_config import (
    RealmanRobotConfig,
    SimpleCameraConfig,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Realman async RobotClient")
    # Server / policy
    p.add_argument("--server", dest="server", default="127.0.0.1:8080")
    p.add_argument("--policy-type", dest="policy_type", default="smolvla")
    p.add_argument("--pretrained", dest="pretrained", required=True)
    p.add_argument("--device", dest="device", default="cuda")
    p.add_argument("--actions-per-chunk", dest="k", type=int, default=30)
    p.add_argument("--chunk-threshold", dest="g", type=float, default=0.6)
    p.add_argument("--fps", dest="fps", type=int, default=20)
    p.add_argument("--aggregate", dest="aggregate", default="weighted_average")
    p.add_argument("--debug-queue", dest="debug_queue", action="store_true")
    p.add_argument("--task", dest="task", default="")

    # Realman robot
    p.add_argument("--arm", dest="arm", default="left_arm", choices=["left_arm", "right_arm"])
    p.add_argument("--left-ip", dest="left_ip", default="192.168.0.18")
    p.add_argument("--right-ip", dest="right_ip", default="192.168.0.19")
    p.add_argument("--rmc-port", dest="rmc_port", type=int, default=8080)
    p.add_argument("--action-mode", dest="action_mode", default="osc_delta", choices=["osc_delta", "joint_delta"]) 

    p.add_argument(
        "--cam",
        action="append",
        default=[],
        help="camera_spec in form /dev/videoX:name or index:name",
    )
    p.add_argument("--use-realsense", dest="use_realsense", action="store_true", help="Use realsense pipelines (from run_realman_realsense) to provide frames")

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
        # try parse index
        try:
            idx = int(path)
            src: int | str = idx
        except ValueError:
            src = path
        cams[name] = SimpleCameraConfig(index_or_path=src, fps=30, width=1280, height=720)
    return cams


def read_policy_expected_cams(pretrained_path: str) -> list[str] | None:
    """Best-effort read of policy image feature keys from config.json.
    Returns keys like ["observation.images.camera1", ...] or None if unavailable."""
    import json
    from pathlib import Path

    cfg = Path(pretrained_path) / "config.json"
    if not cfg.exists():
        return None
    try:
        data = json.loads(cfg.read_text())
        feats = data.get("input_features", {})
        image_keys = [k for k, v in feats.items() if isinstance(v, dict) and v.get("type") == "VISUAL"]
        return sorted(image_keys)
    except Exception:
        return None


def main():
    args = parse_args()

    cam_cfgs = build_cameras(args.cam)

    # Friendly check: compare client camera names with policy expected keys
    expected = read_policy_expected_cams(args.pretrained)
    if expected is not None:
        # reduce to simple names by stripping prefix
        expected_simple = [ek.split("observation.images.")[-1] for ek in expected]
        client_simple = list(cam_cfgs.keys())
        if set(expected_simple) != set(client_simple):
            print(
                "[Hint] Camera key mismatch:\n"
                f"  - Policy expects: {expected_simple}\n"
                f"  - Client provides: {client_simple}\n"
                "  -> Auto-mapping client cameras onto the first N expected keys.\n"
            )
            mapped: dict[str, SimpleCameraConfig] = {}
            take = min(len(expected_simple), len(client_simple))
            for i, (_, cfg) in enumerate(list(cam_cfgs.items())[:take]):
                mapped[expected_simple[i]] = cfg
            cam_cfgs = mapped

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
        policy_type=args.policy_type,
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

        # Optionally use the realsense helper functions from examples/run_realman_realsense.py
        if args.use_realsense:
            try:
                from lerobot_robot_realman.examples.run_realman_realsense import (
                    open_realsense_for_serial,
                    read_aligned_frames,
                )
            except Exception as e:
                print(f"[warn] Cannot import realsense helpers: {e}")
                open_realsense_for_serial = None
                read_aligned_frames = None

            if open_realsense_for_serial is not None and read_aligned_frames is not None:
                # read recording_config to map serials -> names and proc sizes
                try:
                    import yaml
                    from pathlib import Path

                    cfg_path = Path.cwd() / "Realman_video" / "recording_config.yaml"
                    serial_to_name = {}
                    cam_cfgs = {}
                    if cfg_path.exists():
                        rcfg = yaml.safe_load(cfg_path.read_text()) or {}
                        for name, c in (rcfg.get('cameras', {}) or {}).items():
                            t = str(c.get('type', '')).lower()
                            if 'realsense' in t:
                                cap_h = int(c.get('height', 480))
                                cap_w = int(c.get('width', 640))
                                proc_h = int(c.get('process_height', cap_h))
                                proc_w = int(c.get('process_width', cap_w))
                                depth_scale = float(c.get('depth_scale', 0.001))
                                cam_cfgs[name] = {'capture_size': (cap_h, cap_w), 'proc_size': (proc_h, proc_w), 'depth_scale': depth_scale}
                                serial = str(c.get('serial', '')).strip()
                                if serial:
                                    serial_to_name[serial] = name
                    # choose serials: prefer --cam args (cam_cfgs keys from client creation), else use YAML serials
                    # Extract serials from robot config cameras if available
                    provided_serials = []
                    # if user passed cam_specs via --cam, cam_cfgs variable earlier contains SimpleCameraConfig names, but not serials.
                    # For async client, prefer YAML serials
                    serials = list(serial_to_name.keys())
                    if not serials:
                        print('[warn] No realsense serials found in recording_config.yaml')
                    else:
                        # open pipelines for first up to 3 serials and assign to runtime cam keys
                        pipes = {}
                        aligns = {}
                        cam_targets = {}
                        for s in serials[:3]:
                            cfg_name = serial_to_name.get(s)
                            if cfg_name and cfg_name in cam_cfgs:
                                cap_h, cap_w = cam_cfgs[cfg_name]['capture_size']
                                proc_h, proc_w = cam_cfgs[cfg_name]['proc_size']
                                scale = cam_cfgs[cfg_name]['depth_scale']
                            else:
                                cap_h, cap_w = (480, 640)
                                proc_h, proc_w = (480, 640)
                                scale = 0.001
                            pipe, align = open_realsense_for_serial(s, cap_width=cap_w, cap_height=cap_h, fps=30)
                            pipes[s] = pipe
                            aligns[s] = align
                            cam_targets[s] = {'capture_size': (cap_h, cap_w), 'proc_size': (proc_h, proc_w), 'depth_scale': scale}

                        # wrapper exposing read/connect/disconnect/is_connected
                        class _RSWrapper:
                            def __init__(self, pipe, align, proc_size, depth_scale):
                                self.pipe = pipe
                                self.align = align
                                self.proc_size = proc_size
                                self.depth_scale = depth_scale

                            @property
                            def is_connected(self):
                                return self.pipe is not None

                            def connect(self):
                                return

                            def disconnect(self):
                                try:
                                    if self.pipe is not None:
                                        self.pipe.stop()
                                except Exception:
                                    pass

                            def read(self):
                                try:
                                    color_orig, color_proc, depth = read_aligned_frames(self.pipe, self.align, self.proc_size, self.depth_scale)
                                    # return processed color (BGR uint8) to match robot expectations
                                    return color_proc
                                except Exception:
                                    return None

                        # assign wrappers to robot._cams keys cam_1..cam_3
                        runtime_keys = ['cam_1', 'cam_2', 'cam_3']
                        for i, s in enumerate(list(pipes.keys())[:3]):
                            runtime_key = runtime_keys[i]
                            info = cam_targets[s]
                            wrapper = _RSWrapper(pipes[s], aligns[s], info['proc_size'], info['depth_scale'])
                            client.robot._cams[runtime_key] = wrapper
                        print(f"[info] Realsense pipelines assigned to robot._cams: {list(pipes.keys())}")
                except Exception as e:
                    print(f"[warn] Failed to start realsense integration: {e}")

if __name__ == "__main__":
    main()
