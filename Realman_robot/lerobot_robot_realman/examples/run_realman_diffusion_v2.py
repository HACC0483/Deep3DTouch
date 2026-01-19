"""
运行 Diffusion 策略于 Realman 机械臂，严格对齐数据采集管线：
- 支持 RealSense 串号 realsense:<serial>，并按 recording_config 的 process_width/height 对齐
- 再次备用：UVC 路径 /dev/videoX 读取

控制：
- 连接左右臂控制器（可配 IP/端口），支持 osc_delta / joint_delta 模式
- 支持安全模式（仅打印动作不下发）与仅连摄像头模式

示例：
  python -m lerobot_robot_realman.examples.run_realman_diffusion_v2 \
    --model-dir model_save/diffusion_training_20251209_231526 \
    --arm left_arm \
    --use-data-cam \
    --no-send
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation as R
import yaml

# 兼容导入：确保可以在从仓库根或 Realman_robot 目录执行
_ROOT = Path(__file__).resolve().parents[3]
_REALMAN_ROOT = Path(__file__).resolve().parents[2]
for p in [_ROOT, _REALMAN_ROOT]:
    if str(p) not in sys.path:
        sys.path.append(str(p))

try:
    import pyrealsense2 as rs
except Exception:
    rs = None
# 已移除数据采集 CameraManager 路径，统一使用本脚本内的 RealSense/常规相机采集

from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.robots import make_robot_from_config
try:
    from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
    from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig
except Exception as e:
    # 延迟错误，在 main 中给出更清晰提示
    RealmanRobotConfig = None  # type: ignore
    SimpleCameraConfig = None  # type: ignore
    _IMPORT_ERR = e


def _load_input_features(model_dir: str) -> dict:
    cfg = Path(model_dir) / "config.json"
    if not cfg.exists():
        return {}
    try:
        data = json.loads(cfg.read_text())
        return data.get("input_features", {}) or {}
    except Exception:
        return {}


def _extract_visual_specs_from_input_features(input_features: dict) -> dict[str, Tuple[int, int, int]]:
    specs: Dict[str, Tuple[int, int, int]] = {}
    for k, v in input_features.items():
        if isinstance(v, dict) and str(v.get("type", "")).upper() == "VISUAL":
            shape = v.get("shape")
            if isinstance(shape, (list, tuple)) and len(shape) == 3:
                C, H, W = int(shape[0]), int(shape[1]), int(shape[2])
                specs[k] = (C, H, W)
    return specs


def _extract_state_dim_from_input_features(input_features: dict, default_dim: int = 8) -> int:
    for k, v in input_features.items():
        if isinstance(v, dict) and str(v.get("type", "")).upper() == "STATE":
            shape = v.get("shape")
            if isinstance(shape, (list, tuple)) and len(shape) >= 1:
                try:
                    return int(shape[0])
                except Exception:
                    pass
    return default_dim


def _bgr_to_model_chw(img_bgr: Optional[np.ndarray], target_chw: Tuple[int, int, int]) -> np.ndarray:
    C, H, W = target_chw
    if img_bgr is None:
        return np.zeros((C, H, W), dtype=np.float32)
    in_h, in_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    if (in_h, in_w) != (H, W):
        interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
        img_bgr = cv2.resize(img_bgr, (W, H), interpolation=interp)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


def _open_realsense_for_serial(serial: str, cap_width: int, cap_height: int, fps: int = 30):
    if rs is None:
        raise RuntimeError("pyrealsense2 not available")
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    # 仅启用颜色流，关闭深度，提升稳定性并与推理一致
    cfg.enable_stream(rs.stream.color, cap_width, cap_height, rs.format.bgr8, fps)
    try:
        pipeline.start(cfg)
    except Exception as e:
        # 若启动失败，尝试重新创建并启动一次
        pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, cap_width, cap_height, rs.format.bgr8, fps)
        pipeline.start(cfg)
    align = rs.align(rs.stream.color)
    return pipeline, align

def _read_aligned_frames(pipe, align, proc_size: Tuple[int, int], timeout_ms: int):
    try:
        frames = pipe.wait_for_frames(timeout_ms)
    except Exception:
        return None, None
    try:
        frames = align.process(frames)
        color = frames.get_color_frame()
        color_bgr = None
        if color:
            color_bgr = np.asanyarray(color.get_data())
        Wt, Ht = int(proc_size[0]), int(proc_size[1])
        color_proc = None
        if color_bgr is not None:
            in_h, in_w = color_bgr.shape[0], color_bgr.shape[1]
            if (in_h, in_w) != (Ht, Wt):
                interp = cv2.INTER_AREA if (in_h >= Ht and in_w >= Wt) else cv2.INTER_LINEAR
                color_proc = cv2.resize(color_bgr, (Wt, Ht), interpolation=interp)
            else:
                color_proc = color_bgr
        return color_bgr, color_proc
    except Exception:
        return None, None


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int) -> np.ndarray:
    xyz = np.zeros(3, dtype=np.float32)
    rotvec = np.zeros(3, dtype=np.float32)
    g = -1.0
    try:
        if getattr(robot, "_controller", None) is not None and robot._controller is not None:
            state = robot._controller.robot_arms[arm].rm_get_current_arm_state()
            pose_euler = state[1].get("pose") if isinstance(state, (list, tuple)) and len(state) > 1 else None
            if pose_euler is not None and len(pose_euler) >= 6:
                xyz = np.asarray(pose_euler[:3], dtype=np.float32)
                Rm = R.from_euler("xyz", pose_euler[3:6])
                rotvec = Rm.as_rotvec().astype(np.float32)
            try:
                if robot._controller.robot_configs.get(arm, {}).get("has_gripper", False):
                    _, gdict = robot._controller._get_gripper_state(arm)
                    mode = gdict.get("mode", 0)
                    g = 1.0 if mode in [2, 4, 6] else -1.0
            except Exception:
                g = float(obs.get("gripper", -1.0))
    except Exception:
        pass

    base = np.concatenate([xyz, rotvec, np.array([g, -g], dtype=np.float32)])
    if base.shape[0] < state_dim:
        base = np.pad(base, (0, state_dim - base.shape[0]))
    return base.astype(np.float32)[:state_dim]


def main():
    if RealmanRobotConfig is None:
        raise ModuleNotFoundError(
            f"无法导入 RealmanRobotConfig: {_IMPORT_ERR}. 请从仓库根或 Realman_robot 目录执行，或检查 PYTHONPATH。"
        )

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--action-mode", choices=["osc_delta", "joint_delta"], default="osc_delta")
    ap.add_argument("--left-ip", default="192.168.0.18")
    ap.add_argument("--right-ip", default="192.168.0.19")
    ap.add_argument("--rmc-port", type=int, default=8080)
    ap.add_argument("--cam1", default=None, help="cam_1: /dev/videoX 或 realsense:<serial>")
    ap.add_argument("--cam2", default=None, help="cam_2: /dev/videoX 或 realsense:<serial>")
    ap.add_argument("--cam3", default=None, help="cam_3: /dev/videoX 或 realsense:<serial>")
    ap.add_argument("--num-inference-steps", type=int, default=50)
    ap.add_argument("--dry-preproc", action="store_true")
    ap.add_argument("--debug-preproc", action="store_true")
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--connect-cams-only", action="store_true")
    ap.add_argument("--use-data-cam", action="store_true")
    ap.add_argument("--save-frames", type=int, default=0, help="保存前 N 次循环的摄像头图像（每路 cam_1/2/3 各一帧）")
    ap.add_argument("--save-dir", type=str, default=str((_REALMAN_ROOT / "outputs" / "captured_images").resolve()), help="保存图像的目录")
    ap.add_argument("--warmup", type=int, default=10, help="RealSense 暖机：每路相机丢弃前 N 帧")
    ap.add_argument("--read-timeout", type=int, default=5000, help="RealSense 单次读取的超时毫秒数")
    ap.add_argument("--read-retries", type=int, default=3, help="RealSense 读取失败后的重试次数")
    args = ap.parse_args()

    device = torch.device(args.device)
    policy_class = get_policy_class("diffusion")
    policy = policy_class.from_pretrained(args.model_dir)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)

    # 视觉键与状态维度
    input_features = _load_input_features(args.model_dir)
    vis_specs = _extract_visual_specs_from_input_features(input_features)
    state_dim = _extract_state_dim_from_input_features(input_features, default_dim=8)
    if args.num_inference_steps is None:
        try:
            cfg_steps = getattr(policy.config, "num_inference_steps", None)
            if cfg_steps is not None:
                args.num_inference_steps = int(cfg_steps)
        except Exception:
            pass

    # 实例化机器人
    cam_cfgs = {}
    def _mk_cam_cfg(src):
        if src is None:
            return None
        return SimpleCameraConfig(index_or_path=src, fps=30, width=640, height=480)
    for rk, src in {"cam_1": args.cam1, "cam_2": args.cam2, "cam_3": args.cam3}.items():
        cfg = _mk_cam_cfg(src)
        if cfg is not None:
            cam_cfgs[rk] = cfg
    robot_cfg = RealmanRobotConfig(
        arm=args.arm,
        cameras=cam_cfgs,
        action_mode=args.action_mode,
        left_ip=args.left_ip,
        right_ip=args.right_ip,
        port=args.rmc_port,
    )
    robot = make_robot_from_config(robot_cfg)

    # 连接设备：在 no_send 或 connect_cams_only 情况下默认仅连接摄像头；发送模式强制连接控制器
    if not args.dry_preproc:
        if args.connect_cams_only or args.no_send:
            for cam in getattr(robot, "_cams", {}).values():
                try:
                    cam.connect()
                except Exception:
                    pass
        else:
            try:
                robot.connect()
            except Exception as e:
                print(f"[warn] robot.connect 失败: {e}")
            # 尝试显式连接控制器（若存在）
            try:
                ctrl = getattr(robot, "_controller", None)
                if ctrl is not None:
                    # 若控制器具有通用 connect 方法则调用
                    if hasattr(ctrl, "connect"):
                        try:
                            ctrl.connect()
                        except Exception:
                            pass
                    # 简要打印连接状态
                    try:
                        print(f"[controller] configs: {getattr(ctrl, 'robot_configs', {})}")
                        print(f"[controller] arms: {list(getattr(ctrl, 'robot_arms', {}).keys())}")
                    except Exception:
                        pass
            except Exception:
                pass

    # 初始化：暂时跳过，避免控制器类型问题；需要时可改为 --do-init 开关
    # if not args.dry_preproc and (not args.connect_cams_only) and (not args.no_send) and getattr(robot, "_controller", None) is not None:
    #     try:
    #         ok = robot._controller.initialize_arm_pose(args.arm)
    #         print(f"[init] initialize_arm_pose({args.arm}) => {ok}")
    #     except Exception as e:
    #         print(f"[init] 初始化失败(跳过): {e}")

    # 已移除 CameraManager 方式，保留读取 recording_config.yaml 的处理尺寸以保持一致
    data_cam_manager = None

    # RealSense 预开启（仅颜色流），并准备处理尺寸
    rs_pipes, rs_aligns, rs_proc_sizes = {}, {}, {}
    try:
        cfg_path = _REALMAN_ROOT / "Realman_video" / "recording_config.yaml"
        rcfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        cams_cfg = rcfg.get('cameras', {}) if isinstance(rcfg, dict) else {}
        def _proc_size(name):
            c = cams_cfg.get(name, {})
            pw = int(c.get('process_width', c.get('width', c.get('capture_width', 640))))
            ph = int(c.get('process_height', c.get('height', c.get('capture_height', 480))))
            return (pw, ph)
        def _capture_size(name):
            c = cams_cfg.get(name, {})
            # 默认：left/right 使用 1280x720；topview 使用 640x480
            if name in ("left_camera", "right_camera"):
                def_w, def_h = 1280, 720
            else:
                def_w, def_h = 640, 480
            cw = int(c.get('capture_width', c.get('width', def_w)))
            ch = int(c.get('capture_height', c.get('height', def_h)))
            return (cw, ch)
        mapping = {
            'cam_1': ('left_camera', args.cam1),
            'cam_2': ('right_camera', args.cam2),
            'cam_3': ('topview_camera', args.cam3),
        }
        for rk, (name, spec) in mapping.items():
            if isinstance(spec, str) and spec.startswith('realsense:'):
                serial = spec.split(':', 1)[1]
                try:
                    cap_w, cap_h = _capture_size(name)
                    pipe, align = _open_realsense_for_serial(serial, cap_width=cap_w, cap_height=cap_h, fps=30)
                    rs_pipes[rk] = pipe
                    rs_aligns[rk] = align
                    rs_proc_sizes[rk] = _proc_size(name)
                    print(f"[realsense] opened {rk} serial={serial}")
                except Exception as e:
                    print(f"[realsense] failed to open {rk}: {e}")
    except Exception:
        pass

    # 暖机：丢弃前 N 帧以稳定曝光/白平衡
    try:
        WARMUP = int(max(0, args.warmup))
        if WARMUP > 0 and rs_pipes:
            for rk, pipe in rs_pipes.items():
                align = rs_aligns.get(rk)
                proc_wh = rs_proc_sizes.get(rk, (640, 480))
                for _ in range(WARMUP):
                    _ = _read_aligned_frames(pipe, align, proc_size=proc_wh, timeout_ms=max(2000, args.read_timeout))
    except Exception:
        pass

    try:
        # 单次干预模式
        if args.dry_preproc:
            obs = {}
            for k, (C, H, W) in vis_specs.items():
                obs[k] = np.zeros((H, W, 3), dtype=np.uint8)
            obs.setdefault("cam_1", np.zeros((480, 640, 3), dtype=np.uint8))
            obs.setdefault("cam_2", np.zeros((480, 640, 3), dtype=np.uint8))
            obs.setdefault("cam_3", np.zeros((480, 640, 3), dtype=np.uint8))
            obs["gripper"] = -1.0
            do_loop = False
        else:
            do_loop = True

        save_left = int(args.save_frames)
        save_dir = Path(args.save_dir)
        if save_left > 0:
            try:
                save_dir.mkdir(parents=True, exist_ok=True)
                print(f"[save] 将保存前 {save_left} 次循环的摄像头帧到 {save_dir}")
            except Exception as e:
                print(f"[save] 创建目录失败: {e}")
        loop_idx = 0
        while True:
            # 获取观测：统一使用摄像头帧，不依赖 get_observation（避免未连接时反复报错）
            if not args.dry_preproc:
                obs = {}
                for k, cam in getattr(robot, "_cams", {}).items():
                    try:
                        frame = cam.read()
                    except Exception:
                        frame = None
                    if frame is None:
                        h, w, _ = robot.observation_features.get(k, (480, 640, 3))
                        obs[k] = np.zeros((h, w, 3), dtype=np.uint8)
                    else:
                        obs[k] = frame
                obs.setdefault("gripper", -1.0)

            # 不再使用 CameraManager 覆盖，直接使用本脚本的 RealSense/UVC 采集

            # RealSense 覆盖（处理尺寸一致）
            if rs_pipes:
                for rk, pipe in rs_pipes.items():
                    try:
                        align = rs_aligns.get(rk)
                        proc_wh = rs_proc_sizes.get(rk, (640, 480))
                        # 带超时与重试的稳定读取
                        color_bgr, color_proc_bgr = _read_aligned_frames(pipe, align, proc_size=proc_wh, timeout_ms=args.read_timeout)
                        if color_proc_bgr is None:
                            for _ in range(max(0, args.read_retries)):
                                color_bgr, color_proc_bgr = _read_aligned_frames(pipe, align, proc_size=proc_wh, timeout_ms=args.read_timeout)
                                if color_proc_bgr is not None:
                                    break
                        if color_proc_bgr is not None:
                            obs[rk] = color_proc_bgr
                    except Exception:
                        pass

            # 选项：保存原始摄像头帧（与数采处理尺寸一致后）
            if save_left > 0:
                try:
                    fn_base = f"loop{loop_idx:04d}"
                    for rk in ("cam_1", "cam_2", "cam_3"):
                        img = obs.get(rk)
                        if img is not None:
                            out_path = save_dir / f"{fn_base}_{rk}.png"
                            try:
                                # 确保为 BGR uint8
                                if img.dtype != np.uint8:
                                    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
                                else:
                                    img_u8 = img
                                cv2.imwrite(str(out_path), img_u8)
                            except Exception:
                                pass
                    save_left -= 1
                except Exception:
                    pass

            # 组 batch
            batch = {"task": ""}
            key_to_src = {}
            for k in vis_specs.keys():
                lk = k.lower()
                if "left_camera" in lk and "cam_1" in obs:
                    key_to_src[k] = obs["cam_1"]
                elif "right_camera" in lk and "cam_2" in obs:
                    key_to_src[k] = obs["cam_2"]
                elif ("topview" in lk or "top_camera" in lk or "topview_camera" in lk) and "cam_3" in obs:
                    key_to_src[k] = obs["cam_3"]
                elif "camera1" in lk and "cam_1" in obs:
                    key_to_src[k] = obs["cam_1"]
                elif "camera2" in lk and "cam_2" in obs:
                    key_to_src[k] = obs["cam_2"]
                elif "camera3" in lk and "cam_3" in obs:
                    key_to_src[k] = obs["cam_3"]

            for k, (C, H, W) in vis_specs.items():
                img_bgr = key_to_src.get(k)
                img_chw = _bgr_to_model_chw(img_bgr, (C, H, W))
                batch[k] = torch.from_numpy(img_chw).unsqueeze(0).to(device)

            state_np = _build_state_axis_angle(robot, args.arm, obs, state_dim=state_dim)
            batch["observation.state"] = torch.from_numpy(state_np).unsqueeze(0).to(device)

            # 采样与后处理
            with torch.inference_mode():
                proc = preprocessor(batch)
                action = None
                sample_kwargs = {}
                if args.num_inference_steps is not None:
                    sample_kwargs["num_inference_steps"] = int(args.num_inference_steps)
                if hasattr(policy, "sample_action"):
                    try:
                        action = policy.sample_action(proc, **sample_kwargs)
                    except TypeError:
                        action = policy.sample_action(proc)
                elif hasattr(policy, "sample"):
                    try:
                        action = policy.sample(proc, **sample_kwargs)
                    except TypeError:
                        action = policy.sample(proc)
                elif hasattr(policy, "select_action"):
                    try:
                        action = policy.select_action(proc, **sample_kwargs)
                    except TypeError:
                        action = policy.select_action(proc)
                else:
                    raise RuntimeError("Policy 不支持采样 API: sample_action/sample/select_action")

                if postprocessor is not None:
                    try:
                        action = postprocessor(action)
                    except Exception:
                        pass

            # 动作整形 7 维
            if isinstance(action, torch.Tensor):
                a_np = action.detach().float().cpu().numpy().reshape(-1)
            else:
                try:
                    a_np = np.asarray(action).reshape(-1)
                except Exception:
                    a_np = np.zeros(7, dtype=np.float32)
            if a_np.shape[0] < 7:
                a_np = np.pad(a_np, (0, 7 - a_np.shape[0]))
            a_np = a_np[:7]
            act_dict = {**{f"a{i}": float(a_np[i]) for i in range(6)}, "grip": float(a_np[6])}

            if args.dry_preproc:
                print(f"[dry-preproc] action: {act_dict}")
                return
            # 注意：argparse 将 --no-send 解析为属性 no_send
            if args.no_send or args.connect_cams_only:
                print(f"[no-send] action: {act_dict}")
            else:
                try:
                    robot.send_action(act_dict)
                except Exception as e:
                    print(f"[error] send_action 失败: {e}")
            loop_idx += 1
            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        # CameraManager 已移除，无需停止
        try:
            if 'rs_pipes' in locals():
                for pipe in rs_pipes.values():
                    try:
                        pipe.stop()
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            robot.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
