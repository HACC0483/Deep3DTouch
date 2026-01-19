"""
示例：使用 RealmanRobot + PI0 策略做在线推理，并下发到真机。

用法：
  python -m lerobot_robot_realman.examples.run_realman_pi0 \
    --model-dir /path/to/pi0_model_dir \
    --arm left_arm --action-mode osc_delta --device cuda \
    --cam1 /dev/video18 --cam2 /dev/video24 [--cam3 /dev/video12]

注意：
- 该脚本专为 PI0Policy，自动从模型目录加载预/后处理器，保证与训练一致（归一化、tokenizer 等）。
- 相机帧会以 CHW float32 且在 [0,1] 范围送入，模型内部再进行 [-1,1] 与等比缩放+填边。
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.factory import make_pre_post_processors
from lerobot.robots import make_robot_from_config
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig
from lerobot.configs.types import PolicyFeature, FeatureType


def _extract_visual_specs_from_policy(policy) -> dict:
    """从 policy.config 读取 VISUAL 输入键与 (C,H,W)。"""
    specs = {}
    cfg = getattr(policy, "config", None)
    feats = getattr(cfg, "input_features", None) if cfg is not None else None
    if isinstance(feats, dict):
        for k, v in feats.items():
            vtype = (v.get("type") if isinstance(v, dict) else getattr(v, "type", None))
            shape = (v.get("shape") if isinstance(v, dict) else getattr(v, "shape", None))
            if str(vtype).upper().endswith("VISUAL") and isinstance(shape, (list, tuple)) and len(shape) == 3:
                C, H, W = int(shape[0]), int(shape[1]), int(shape[2])
                specs[k] = (C, H, W)
    return specs


def _bgr_to_model_chw(img_bgr: np.ndarray, target_chw: tuple[int, int, int]) -> np.ndarray:
    """
    将相机 BGR 帧转换为模型期望的 CHW、float32 且在 [0,1] 范围。
    PI0 内部会将 [0,1] 映射至 [-1,1] 并按配置做等比缩放+填边。
    """
    C, H, W = target_chw
    if img_bgr is None:
        return np.zeros((C, H, W), dtype=np.float32)
    in_h, in_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    if (in_h, in_w) != (H, W):
        # 使用和 CameraManager 一致的缩放策略
        interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
        img_bgr = cv2.resize(img_bgr, (W, H), interpolation=interp)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


essential_pi0_fields = set(PI0Config().__dataclass_fields__.keys())


def _safe_load_pi0_config(model_dir: str | Path) -> PI0Config:
    """当 checkpoint 中 config.json 的 type 字段不为 'pi0' 时，尝试按字段交集构造 PI0Config。"""
    cfg_path = Path(model_dir) / "config.json"
    try:
        with open(cfg_path, "r") as f:
            raw = json.load(f)
    except Exception as e:
        raise RuntimeError(f"无法读取 {cfg_path}: {e}")

    # 过滤未知字段，只保留 PI0Config 接受的键
    filtered = {k: v for k, v in raw.items() if k in essential_pi0_fields}
    # 保持设备自动/外部传入
    if "device" not in filtered:
        filtered["device"] = ("cuda" if torch.cuda.is_available() else "cpu")
    config = PI0Config(**filtered)
    # 将 JSON 反序列化后的 input_features/output_features 的 dict 转为 PolicyFeature
    def _coerce_features(feat_map):
        if not isinstance(feat_map, dict) or not feat_map:
            return feat_map
        first_val = next(iter(feat_map.values()))
        if isinstance(first_val, PolicyFeature):
            return feat_map
        rebuilt = {}
        for k, v in feat_map.items():
            if isinstance(v, dict):
                ftype = v.get("type")
                # 允许传入字符串或已有枚举
                if isinstance(ftype, str):
                    ftype = FeatureType(ftype)
                shape = v.get("shape")
                rebuilt[k] = PolicyFeature(type=ftype, shape=tuple(shape) if shape is not None else None)
            else:
                # 已经是对象则直接用
                rebuilt[k] = v
        return rebuilt

    config.input_features = _coerce_features(config.input_features)
    config.output_features = _coerce_features(config.output_features)
    return config


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int = 8) -> np.ndarray:
    """构造 8 维 observation.state：[x,y,z, rx,ry,rz, g, -g]"""
    try:
        if getattr(robot, "_controller", None) is not None and hasattr(robot._controller, "get_infer_state"):
            s = robot._controller.get_infer_state(arm)
            if isinstance(s, np.ndarray) and s.shape[0] >= 8:
                return s.astype(np.float32)[:state_dim]
    except Exception:
        pass

    xyz = np.zeros(3, dtype=np.float32)
    rotvec = np.zeros(3, dtype=np.float32)
    g = -1.0
    try:
        if getattr(robot, "_controller", None) is not None and robot._controller is not None:
            state = robot._controller.robot_arms[arm].rm_get_current_arm_state()
            pose_euler = state[1]["pose"]  # [x,y,z, rx,ry,rz]
            xyz = np.asarray(pose_euler[:3], dtype=np.float32)
            Rm = R.from_euler("xyz", pose_euler[3:])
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

    s = np.concatenate([xyz, rotvec, np.array([g, -g], dtype=np.float32)])
    if s.shape[0] < state_dim:
        s = np.pad(s, (0, state_dim - s.shape[0]))
    return s.astype(np.float32)[:state_dim]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--action-mode", choices=["osc_delta", "joint_delta"], default="osc_delta")
    ap.add_argument("--cam1", required=True, help="左手RGB摄像头设备路径（建议左手）")
    ap.add_argument("--cam2", required=True, help="右手RGB摄像头设备路径（建议右手）")
    ap.add_argument("--cam3", default=None, help="第三路RGB摄像头（可选，top）")
    ap.add_argument("--init", dest="do_init", action="store_true")
    ap.add_argument("--no-init", dest="do_init", action="store_false")
    ap.set_defaults(do_init=True)
    args = ap.parse_args()

    print(f"[cfg] 使用相机: left/cam1={args.cam1}, right/cam2={args.cam2}, top/cam3={args.cam3}")

    # 1) 加载配置与策略（兼容错误的 type 字段）
    device = torch.device(args.device)
    cfg = _safe_load_pi0_config(args.model_dir)
    cfg.device = str(device)
    # 优先用我们构造的 PI0Config，避免 config.json 的 type=pi05 造成不一致
    policy: PI0Policy = PI0Policy.from_pretrained(args.model_dir, config=cfg, strict=False)
    policy.to(device).eval()

    # 2) 处理器与归一化（从模型目录加载，确保与训练一致）
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
    try:
        action_norm_mode = policy.config.normalization_mapping.get("ACTION")
        state_norm_mode = policy.config.normalization_mapping.get("STATE")
        print(f"[processor] loaded from {args.model_dir} | ACTION norm={action_norm_mode} STATE norm={state_norm_mode}")
    except Exception as e:
        print(f"[processor] normalization mapping print failed: {e}")

    # 3) 视觉输入规范
    vis_specs = _extract_visual_specs_from_policy(policy)
    vis_keys = list(vis_specs.keys())
    print(f"[cfg] 视觉输入键: {vis_keys} -> {vis_specs}")

    # 4) 实例化机器人（不在此处打开本地摄像头），图像由 Realman_video 的 CameraManager 提供以保证与数据采集一致
    cam_cfgs = {}
    robot_cfg = RealmanRobotConfig(arm=args.arm, cameras=cam_cfgs, action_mode=args.action_mode)
    robot = make_robot_from_config(robot_cfg)
    robot.connect()

    if args.do_init and getattr(robot, "_controller", None) is not None:
        try:
            ok = robot._controller.initialize_arm_pose(args.arm)
            time.sleep(0.5)
            print(f"[init] initialize_arm_pose({args.arm}) => {ok}")
        except Exception as e:
            print(f"[init] 初始化失败(跳过): {e}")

    # 强制使用数据采集时的 CameraManager 来读取帧
    if rv_cam_manager is None:
        raise RuntimeError("Realman_video.camera_manager not importable: inference requires data-camera manager to match training frames")
    cfg_path = Path.cwd() / "Realman_video" / "recording_config.yaml"
    if not cfg_path.exists():
        raise RuntimeError(f"recording_config.yaml not found at {cfg_path}: inference requires data-camera configuration to match training frames")
    try:
        import yaml
        rcfg = yaml.safe_load(cfg_path.read_text()) or {}
        cams = rcfg.get('cameras', {})
        data_cam_manager = rv_cam_manager.CameraManager(cams)
        print("[cfg] data CameraManager started from Realman_video/recording_config.yaml")
    except Exception as e:
        raise RuntimeError(f"failed to start data CameraManager: {e}")

    try:
        while True:
            obs = robot.get_observation()
            latest = data_cam_manager.get_latest_frames()
            if 'left_camera' in latest:
                obs['cam_1'] = latest['left_camera'].get('color')
            if 'right_camera' in latest:
                obs['cam_2'] = latest['right_camera'].get('color')
            if 'topview_camera' in latest:
                obs['cam_3'] = latest['topview_camera'].get('color')

            # 5) 构造 batch：按键名映射 cam -> left/right/top
            batch = {"task": "Place the cylinder into the circle hole in the first row"}
            key_to_frame = {}
            # 显式根据 key 名称匹配，避免顺序不一致
            if "observation.images.left_camera" in vis_specs and "cam_1" in obs:
                key_to_frame["observation.images.left_camera"] = obs["cam_1"]
            if "observation.images.right_camera" in vis_specs and "cam_2" in obs:
                key_to_frame["observation.images.right_camera"] = obs["cam_2"]
            # 可选第三路
            for k in vis_specs:
                if k not in key_to_frame and "cam_3" in obs:
                    key_to_frame[k] = obs["cam_3"]

            # 转换成模型张量
            for k, (C, H, W) in vis_specs.items():
                img_bgr = key_to_frame.get(k)
                img_chw = _bgr_to_model_chw(img_bgr, (C, H, W))
                batch[k] = torch.from_numpy(img_chw).to(device)

            state_np = _build_state_axis_angle(robot, args.arm, obs, state_dim=8)
            batch["observation.state"] = torch.from_numpy(state_np).to(device)

            # 6) 推理
            with torch.inference_mode():
                proc = preprocessor(batch)
                action = policy.select_action(proc)
                action = postprocessor(action)

            # 7) 下发动作（PI0 输出 7 维，映射为 a0..a5 + grip）
            a_np = action.detach().float().cpu().numpy().reshape(-1)
            if a_np.shape[0] < 7:
                a_np = np.pad(a_np, (0, 7 - a_np.shape[0]))
            a_np = a_np[:7]
            act_dict = {**{f"a{i}": float(a_np[i]) for i in range(6)}, "grip": float(a_np[6])}

            print(f"[infer] action={a_np.tolist()} | state_head={[float(x) for x in state_np[:6]]}")
            robot.send_action(act_dict)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
