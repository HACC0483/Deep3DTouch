"""
示例：使用 RealmanRobot + PI05 策略做在线推理，并下发到真机。

用法：
  python -m lerobot_robot_realman.examples.run_realman_pi05 \
    --model-dir /path/to/model_dir \
    --arm right_arm --action-mode osc_delta --device cuda
"""

import argparse
import time
import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation as R

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.robots import make_robot_from_config
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig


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
    注意：PI05 内部会将 [0,1] 再映射为 [-1,1] 并做等比缩放+填边；
    若直接传入 uint8 0..255，会在内部被错误地裁剪到 [-1,1]，导致全白图像 → 动作异常。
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


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int = 8) -> np.ndarray:
    """构造 8 维 observation.state：
    [x, y, z, rx, ry, rz, g, -g]
    - 位姿 xyz + 轴角 (rotvec) 3，共 6 维，取自当前末端绝对位姿
    - g 为夹爪开合的符号量 {-1, 1}，最后两维互为相反数
    """
    # 优先用控制器提供的便捷接口
    try:
        if getattr(robot, "_controller", None) is not None and hasattr(robot._controller, "get_infer_state"):
            s = robot._controller.get_infer_state(arm)
            if isinstance(s, np.ndarray) and s.shape[0] >= 8:
                return s.astype(np.float32)[:state_dim]
    except Exception:
        pass

    # 兜底：直接读底层欧拉位姿并转 rotvec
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
            # 夹爪：若可读，按模式映射；否则从 obs 或默认 -1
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
    # 截断或填充到 state_dim
    if s.shape[0] < state_dim:
        s = np.pad(s, (0, state_dim - s.shape[0]))
    return s.astype(np.float32)[:state_dim]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--action-mode", choices=["osc_delta", "joint_delta"], default="osc_delta")
    ap.add_argument("--cam1", default="/dev/video12", help="左手RGB摄像头设备路径 (默认 /dev/video12)")
    ap.add_argument("--cam2", default="/dev/video18", help="右手RGB摄像头设备路径 (默认 /dev/video18)")
    ap.add_argument("--cam3", default="/dev/video24", help="topview RGB摄像头设备路径 (默认 /dev/video24)")
    # 初始化选项：默认执行初始化，可用 --no-init 关闭
    ap.add_argument("--init", dest="do_init", action="store_true")
    ap.add_argument("--no-init", dest="do_init", action="store_false")
    ap.set_defaults(do_init=True)
    # 新增：同时初始化双臂
    ap.add_argument("--init-both", action="store_true", help="启动时同时恢复左右臂初始位姿")
    args = ap.parse_args()

    print(f"[cfg] 使用相机: cam1={args.cam1} (左), cam2={args.cam2} (右), cam3={args.cam3}")

    # 1) 加载策略与预处理/后处理
    device = torch.device(args.device)
    policy: PI05Policy = PI05Policy.from_pretrained(args.model_dir)
    policy.to(device).eval()
    # 加载训练期保存的预处理/后处理器（确保归一化方式与训练一致，如 MEAN_STD / QUANTILES 等）
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
    try:
        action_norm_mode = policy.config.normalization_mapping.get("ACTION")
        state_norm_mode = policy.config.normalization_mapping.get("STATE")
        print(f"[processor] loaded from {args.model_dir} | ACTION norm={action_norm_mode} STATE norm={state_norm_mode}")
    except Exception as e:
        print(f"[processor] normalization mapping print failed: {e}")

    # 2) 提取视觉输入规范：键与 (C,H,W)
    vis_specs = _extract_visual_specs_from_policy(policy)
    vis_keys = list(vis_specs.keys())
    if not vis_keys:
        raise RuntimeError("策略未声明任何视觉输入键，请检查模型配置 input_features 中的 VISUAL 类型条目。")
    print(f"[cfg] 视觉输入键: {vis_keys} -> {vis_specs}")

    # 3) 实例化机器人（不在此处打开本地摄像头），图像由 Realman_video 的 CameraManager 提供以保证与数据采集一致
    cam_cfgs = {}
    robot_cfg = RealmanRobotConfig(
        arm=args.arm,
        cameras=cam_cfgs,
        action_mode=args.action_mode,
    )
    robot = make_robot_from_config(robot_cfg)
    robot.connect()

    # 4) 初始化（若底层驱动不兼容，可用 --no-init 跳过）
    if args.do_init and getattr(robot, "_controller", None) is not None:
        def _init_one(arm_name: str):
            try:
                ok = robot._controller.initialize_arm_pose(arm_name)
                time.sleep(0.5)
                print(f"[init] initialize_arm_pose({arm_name}) => {ok}")
            except Exception as e:
                print(f"[init] 初始化 {arm_name} 失败(跳过): {e}")
        if args.init_both:
            for arm_name in ("left_arm", "right_arm"):
                _init_one(arm_name)
        else:
            _init_one(args.arm)

    # 强制使用 Realman_video CameraManager 提供帧（与数据采集一致）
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

            # 5) 构造 batch：视觉与状态
            batch = {"task": "Place the cylinder into the circle hole in the first row"}
            cam_frames = []
            if "cam_1" in obs:
                cam_frames.append(obs["cam_1"])  # BGR
            if "cam_2" in obs:
                cam_frames.append(obs["cam_2"])
            # 按策略视觉键顺序填充图像（不足用 None 占位）
            while len(cam_frames) < len(vis_keys):
                cam_frames.append(None)
            for i, k in enumerate(vis_keys):
                C, H, W = vis_specs[k]
                img_chw = _bgr_to_model_chw(cam_frames[i], (C, H, W))
                batch[k] = torch.from_numpy(img_chw).to(device)

            state_np = _build_state_axis_angle(robot, args.arm, obs, state_dim=8)
            batch["observation.state"] = torch.from_numpy(state_np).to(device)

            # 6) 推理
            with torch.inference_mode():
                proc = preprocessor(batch)
                action = policy.select_action(proc)
                action = postprocessor(action)

            # 7) 发送动作
            a_np = action.detach().float().cpu().numpy().reshape(-1)
            if a_np.shape[0] < 7:
                a_np = np.pad(a_np, (0, 7 - a_np.shape[0]))
            a_np = a_np[:7]
            act_dict = {**{f"a{i}": float(a_np[i]) for i in range(6)}, "grip": float(a_np[6])}

            xyzr = state_np[:6]
            gg = state_np[6:]
            print(f"[infer] state(xyz+rotvec,g)={[float(x) for x in xyzr]} + {[float(x) for x in gg]} -> action={a_np.tolist()}")

            robot.send_action(act_dict)
            time.sleep(0.033)  # ~30 FPS
    except KeyboardInterrupt:
        pass
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
