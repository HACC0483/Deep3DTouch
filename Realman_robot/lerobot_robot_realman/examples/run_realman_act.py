"""
示例：使用 RealmanRobot + ACT 策略做在线（同步）推理，并下发到真机。

用法：
    python -m lerobot_robot_realman.examples.run_realman_act \
        --model-dir /path/to/act_model_dir \
        --arm left_arm --action-mode osc_delta --device cuda \
        --cam1 /dev/video12 --cam2 /dev/video18 [--cam3 /dev/video4]

说明：
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import yaml
from pathlib import Path as _Path
try:
    import Realman_video.camera_manager as rv_cam_manager
except Exception:
    rv_cam_manager = None
from typing import Dict

import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation as R

from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.robots import make_robot_from_config
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig


def _load_input_features(model_dir: str) -> dict:
    cfg = Path(model_dir) / "config.json"
    if not cfg.exists():
        return {}
    try:
        data = json.loads(cfg.read_text())
        return data.get("input_features", {}) or {}
    except Exception:
        return {}


def _extract_visual_specs_from_input_features(input_features: dict) -> dict[str, tuple[int, int, int]]:
    specs: Dict[str, tuple[int, int, int]] = {}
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


def _bgr_to_model_chw(img_bgr: np.ndarray | None, target_chw: tuple[int, int, int]) -> np.ndarray:
    C, H, W = target_chw
    if img_bgr is None:
        return np.zeros((C, H, W), dtype=np.float32)
    if (img_bgr.shape[0], img_bgr.shape[1]) != (H, W):
            in_h, in_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
            if (in_h, in_w) != (H, W):
                # 使用和 CameraManager 一致的缩放策略
                interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
                img_bgr = cv2.resize(img_bgr, (W, H), interpolation=interp)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


def _ensure_state_ready(robot, arm: str, timeout: float = 5.0) -> bool:
    """等待底层状态就绪：优先通过 controller.get_state，其次直接读取底层状态。"""
    start = time.time()
    ctrl = getattr(robot, "_controller", None)
    while time.time() - start < timeout:
        try:
            if ctrl is not None:
                st = ctrl.get_state(arm)
                if st and isinstance(st, dict) and "joint_positions" in st:
                    return True
                # 尝试底层 API
                if arm in ctrl.robot_arms:
                    res = ctrl.robot_arms[arm].rm_get_current_arm_state()
                    if isinstance(res, (list, tuple)) and len(res) >= 2 and isinstance(res[1], dict):
                        if any(k in res[1] for k in ("joints", "joint", "pose")):
                            return True
        except Exception:
            pass
        time.sleep(0.05)
    return False


def _read_current_joints(robot, arm: str) -> np.ndarray | None:
    ctrl = getattr(robot, "_controller", None)
    try:
        if ctrl is not None and arm in ctrl.robot_arms:
            res = ctrl.robot_arms[arm].rm_get_current_arm_state()
            if isinstance(res, (list, tuple)) and len(res) >= 2 and isinstance(res[1], dict):
                if "joints" in res[1]:
                    q = np.array(res[1]["joints"], dtype=np.float32)
                elif "joint" in res[1]:
                    q = np.array(res[1]["joint"], dtype=np.float32)
                else:
                    q = None
                if q is not None and q.size >= 7:
                    return q[:7]
    except Exception:
        pass
    try:
        if ctrl is not None:
            st = ctrl.get_state(arm)
            if st and "joint_positions" in st:
                q = np.asarray(st["joint_positions"], dtype=np.float32)
                if q.size >= 7:
                    return q[:7]
    except Exception:
        pass
    return None


def _wait_init_reached(robot, arm: str, target_q: np.ndarray, timeout: float = 25.0, threshold_deg: float = 2.0) -> tuple[bool, float]:
    start = time.time()
    last_err = float("inf")
    while time.time() - start < timeout:
        cur = _read_current_joints(robot, arm)
        if cur is not None:
            err = float(np.max(np.abs(cur - target_q)))
            last_err = err
            if err <= threshold_deg:
                return True, err
        time.sleep(0.2)
    return False, last_err


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int) -> np.ndarray:
    """构造 observation.state（默认 8 维）：[x,y,z, rx,ry,rz, g, -g]
    - 位置 xyz + 旋转轴角 rotvec（由欧拉转换）
    - g 为夹爪符号 {-1,1}，最后两维互为相反数
    若策略期望维度与 8 不同，将在末尾零填充/截断。
    """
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
            # 夹爪读取（若不可得则退化为 obs 或 -1）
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--action-mode", choices=["osc_delta", "joint_delta"], default="osc_delta")
    ap.add_argument("--cam1", default=None, help="第一路 RGB 摄像头 -> camera1")
    ap.add_argument("--cam2", default=None, help="第二路 RGB 摄像头 -> camera2")
    ap.add_argument("--use-data-cam", action="store_true", help="Use Realman_video/recording_config.yaml CameraManager to read frames (match data collection)")
    ap.add_argument("--cam3", default=None, help="第三路 RGB 摄像头 -> camera3")
    ap.add_argument("--init", dest="do_init", action="store_true")
    ap.add_argument("--no-init", dest="do_init", action="store_false")
    ap.set_defaults(do_init=True)
    args = ap.parse_args()

    print(f"[cfg] cams: cam1={args.cam1}, cam2={args.cam2}, cam3={args.cam3}")

    # 1) 加载 ACT 策略与预处理/后处理
    device = torch.device(args.device)
    policy_class = get_policy_class("act")
    policy = policy_class.from_pretrained(args.model_dir)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
    try:
        print("[policy] loaded:", policy.__class__.__name__)
    except Exception:
        pass

    # 2) 解析策略 input_features，提取视觉键与状态维度
    input_features = _load_input_features(args.model_dir)
    vis_specs = _extract_visual_specs_from_input_features(input_features)
    state_dim = _extract_state_dim_from_input_features(input_features, default_dim=8)
    print(f"[cfg] visual keys: {list(vis_specs.keys())}")
    print(f"[cfg] state dim: {state_dim}")

    # 3) 实例化机器人（不在此处打开本地摄像头），图像由 Realman_video 的 CameraManager 提供以保证与数据采集一致
    cam_cfgs = {}
    robot_cfg = RealmanRobotConfig(
        arm=args.arm,
        cameras=cam_cfgs,
        action_mode=args.action_mode,
    )
    robot = make_robot_from_config(robot_cfg)
    robot.connect()

    # 4) 初始化（可选，按 test_send_action 方式安全处理）
    if args.do_init and getattr(robot, "_controller", None) is not None:
        ctrl = robot._controller
        arm_to_use = args.arm
        # 若目标臂未连接，尽量切换到已连接的另一侧，避免直接报错
        try:
            connected = list(getattr(ctrl, "connected_arms", set()))
        except Exception:
            connected = []
        if arm_to_use not in connected and connected:
            alt = connected[0]
            print(f"[init] 提示：{arm_to_use} 未连接，改用已连接的 {alt} 进行初始化与控制")
            arm_to_use = alt
            try:
                # 同步更新 robot 配置，确保后续 send_action 走同一只臂
                robot._config.arm = arm_to_use
            except Exception:
                pass

        # 等状态就绪
        ready = _ensure_state_ready(robot, arm_to_use, timeout=5.0)
        if not ready:
            print(f"[init] 警告：{arm_to_use} 状态未在超时内就绪，仍尝试初始化。")

        # 读取目标关节（若配置可得）
        target_q = None
        try:
            cfg = ctrl.robot_configs.get(arm_to_use, {})
            target_q = np.asarray(cfg.get("init_pose", {}).get("joint_positions"), dtype=np.float32)
        except Exception:
            target_q = None
        try:
            ok = ctrl.initialize_arm_pose(arm_to_use)
            print(f"[init] initialize_arm_pose({arm_to_use}) => {ok}")
            # 仅在初始化成功且存在目标关节时做到位校验，避免无效等待
            if ok and target_q is not None and isinstance(target_q, np.ndarray) and target_q.size >= 7:
                reached, err = _wait_init_reached(robot, arm_to_use, target_q, timeout=25.0, threshold_deg=2.0)
                print(f"[init] verify reached={reached} max_joint_err={err:.3f} deg")
            time.sleep(0.5)
        except Exception as e:
            print(f"[init] 初始化失败(跳过): {e}")

    try:
        # 强制使用 Realman_video 的 CameraManager（与数据采集一致），失败则报错退出
        data_cam_manager = None
        if rv_cam_manager is None:
            raise RuntimeError("Realman_video.camera_manager not importable: inference requires data-camera manager to match training frames")
        cfg_path = _Path.cwd() / "Realman_video" / "recording_config.yaml"
        if not cfg_path.exists():
            raise RuntimeError(f"recording_config.yaml not found at {cfg_path}: inference requires data-camera configuration to match training frames")
        try:
            rcfg = yaml.safe_load(cfg_path.read_text()) or {}
            cams = rcfg.get('cameras', {})
            data_cam_manager = rv_cam_manager.CameraManager(cams)
            print("[cfg] data CameraManager started from Realman_video/recording_config.yaml")
        except Exception as e:
            raise RuntimeError(f"failed to start data CameraManager: {e}")

        while True:
            obs = robot.get_observation()
            # 使用 data_cam_manager 提供的帧（与数据采集 pipeline 保持一致）
            latest = data_cam_manager.get_latest_frames()
            if 'left_camera' in latest:
                obs['cam_1'] = latest['left_camera'].get('color')
            if 'right_camera' in latest:
                obs['cam_2'] = latest['right_camera'].get('color')
            if 'topview_camera' in latest:
                obs['cam_3'] = latest['topview_camera'].get('color')

            # 5) 组装 batch：图像 + 状态
            batch = {"task": ""}

            # 将本地 cam_1/2/3 对应到 policy 视觉键（camera1/2/3 等）
            key_to_src = {}
            if "observation.images.camera1" in vis_specs and "cam_1" in obs:
                key_to_src["observation.images.camera1"] = obs["cam_1"]
            if "observation.images.camera2" in vis_specs and "cam_2" in obs:
                key_to_src["observation.images.camera2"] = obs["cam_2"]
            if "observation.images.camera3" in vis_specs and "cam_3" in obs:
                key_to_src["observation.images.camera3"] = obs["cam_3"]

            for k, (C, H, W) in vis_specs.items():
                img_bgr = key_to_src.get(k)
                img_chw = _bgr_to_model_chw(img_bgr, (C, H, W))
                batch[k] = torch.from_numpy(img_chw).unsqueeze(0).to(device)

            state_np = _build_state_axis_angle(robot, args.arm, obs, state_dim=state_dim)
            batch["observation.state"] = torch.from_numpy(state_np).unsqueeze(0).to(device)

            # 6) 同步推理
            with torch.inference_mode():
                proc = preprocessor(batch)
                action = policy.select_action(proc)
                action = postprocessor(action)

            # 7) 下发动作（7 维：a0..a5, grip）
            a_np = action.detach().float().cpu().numpy().reshape(-1)
            if a_np.shape[0] < 7:
                a_np = np.pad(a_np, (0, 7 - a_np.shape[0]))
            a_np = a_np[:7]
            act_dict = {**{f"a{i}": float(a_np[i]) for i in range(6)}, "grip": float(a_np[6])}

            robot.send_action(act_dict)

            # 控制频率（可按需调节）
            time.sleep(0.05)

    except KeyboardInterrupt:
        try:
            if 'data_cam_manager' in locals() and data_cam_manager is not None:
                data_cam_manager.stop_streaming()
        except Exception:
            pass
        pass
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
